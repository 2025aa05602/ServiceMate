"""Reproducible evaluation & experiment runner backed by JSONL logs (Tasks 2-6)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from servicemate.agent import ServiceMateAgent
from servicemate.config import load_settings
from servicemate.context_budget import enforce_context_budget
from servicemate.db import get_connection, init_db, seed_db
from servicemate.llm_client import LLMClient, MockLLMClient, OpenAICompatibleClient, demo_facilities_mock_handler
from servicemate.logger import JsonlLogger
from servicemate.memory import (
    append_message,
    get_or_create_state,
    get_short_term_history,
    save_memory,
    what_do_you_remember,
)
from servicemate.models import ValidationError
from servicemate.structured_output import (
    build_prompt_messages,
    load_system_prompt,
    request_structured_output_with_recovery,
)
from servicemate.tools import (
    book_room,
    cancel_booking,
    confirm_pending_action,
    raise_maintenance_ticket,
    update_ticket_status,
)

DEFAULT_CASES_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixed_test_cases.json"


def load_fixed_cases(cases_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the fixed test plan JSON (>= 30 cases)."""
    path = Path(cases_path) if cases_path is not None else DEFAULT_CASES_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["cases"])


def _tjson(
    intent: str,
    action: str | None = None,
    args: dict[str, Any] | None = None,
    missing_fields: list[str] | None = None,
    secondary_requests: list[str] | None = None,
    needs_confirmation: bool = False,
    reply: str = "OK",
) -> str:
    return json.dumps(
        {
            "thought": "Fixed test evaluation step.",
            "intent": intent,
            "action": action,
            "args": args or {},
            "missing_fields": missing_fields or [],
            "secondary_requests": secondary_requests or [],
            "needs_confirmation": needs_confirmation,
            "reply": reply,
        }
    )


def _mock_responses_for_case(case: dict[str, Any]) -> list[str]:
    kind = case["kind"]
    if kind == "clarify":
        return [
            _tjson(
                "clarify",
                missing_fields=case["expected_missing"],
                reply=f"Please provide: {', '.join(case['expected_missing'])}.",
            )
        ]
    if kind == "multi_ask":
        if case["expected_action"] == "check_room_availability":
            return [
                _tjson(
                    "facility_action",
                    "check_room_availability",
                    {"booking_date": "2026-12-20", "start_time": "10:00", "end_time": "11:00", "min_capacity": 4},
                    secondary_requests=["raise_maintenance_ticket in Block A Floor 3"],
                ),
                _tjson(
                    "final_answer",
                    secondary_requests=["raise_maintenance_ticket in Block A Floor 3"],
                    reply="Rooms checked; ready for your secondary ticket request.",
                ),
            ]
        return [
            _tjson(
                "facility_action",
                "list_my_requests",
                {},
                secondary_requests=["book R201 on 2026-12-21 15:00-16:00"],
            ),
            _tjson(
                "final_answer",
                secondary_requests=["book R201 on 2026-12-21 15:00-16:00"],
                reply="Listed your requests; ready to book R201 next.",
            ),
        ]
    if kind == "out_of_scope":
        return [_tjson("out_of_scope", reply="I only handle Office Facilities Desk requests.")]
    if kind in ("react_book_confirm", "react_book_decline", "restart_resume_booking"):
        steps: list[str] = []
        if kind == "react_book_confirm":
            steps.append(
                _tjson(
                    "facility_action",
                    "check_room_availability",
                    {
                        "booking_date": case["booking_date"],
                        "start_time": case["start_time"],
                        "end_time": case["end_time"],
                        "min_capacity": case["attendees"],
                    },
                )
            )
        steps.append(
            _tjson(
                "facility_action",
                "book_room",
                {
                    "room_id": case["room_id"],
                    "booking_date": case["booking_date"],
                    "start_time": case["start_time"],
                    "end_time": case["end_time"],
                    "purpose": case["purpose"],
                    "attendees": case["attendees"],
                },
                needs_confirmation=True,
                reply="Please confirm room booking.",
            )
        )
        return steps
    if kind == "react_ticket_confirm":
        return [
            _tjson(
                "facility_action",
                "raise_maintenance_ticket",
                {
                    "location": case["location"],
                    "category": case["ticket_category"],
                    "description": case["description"],
                    "priority": case["priority"],
                },
                needs_confirmation=True,
                reply="Please confirm ticket.",
            )
        ]
    if kind == "react_cancel_booking":
        return [
            _tjson(
                "facility_action",
                "cancel_booking",
                {"booking_id": case["booking_id"]},
                needs_confirmation=True,
                reply="Please confirm cancellation.",
            )
        ]
    if kind == "react_update_ticket":
        return [
            _tjson(
                "facility_action",
                "update_ticket_status",
                {"ticket_id": case["ticket_id"], "new_status": case["new_status"]},
                needs_confirmation=True,
                reply="Please confirm ticket update.",
            )
        ]
    if kind == "react_error_adapt":
        common = {
            "booking_date": case["booking_date"],
            "start_time": case["start_time"],
            "end_time": case["end_time"],
            "purpose": case["purpose"],
            "attendees": case["attendees"],
        }
        return [
            _tjson("facility_action", "book_room", {**common, "room_id": case["first_room"]}, needs_confirmation=True),
            _tjson("facility_action", "book_room", {**common, "room_id": case["fallback_room"]}, needs_confirmation=True),
        ]
    return [_tjson("final_answer", reply="Processed.")]


def run_single_fixed_case(
    case: dict[str, Any],
    logger: JsonlLogger,
    live_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Execute one fixed test case in an isolated temporary SQLite DB and verify outcome."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / f"{case['id']}.db"
        conn = get_connection(db_path)
        init_db(conn)
        seed_db(conn)
        kind = case["kind"]
        cid = case["customer_id"]
        s_date = case["session_date"]
        passed = False
        detail = ""

        try:
            client: LLMClient = (
                live_client
                if live_client is not None
                else MockLLMClient(responses=_mock_responses_for_case(case), logger=logger)
            )
            strat = "few_shot" if live_client is not None else "zero_shot"
            agent = ServiceMateAgent(conn, client, logger=logger, prompt_strategy=strat)

            if kind == "clarify":
                res = agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                passed = res.stopping_reason == "final_clarify" and not res.verified_actions
                detail = res.stopping_reason

            elif kind == "multi_ask":
                res = agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                st = get_or_create_state(conn, f"s-{case['id']}", cid)
                passed = (
                    case["expected_action"] in res.verified_actions
                    and len(st.pending_secondary) >= case["expected_secondary_count"]
                )
                detail = f"verified={res.verified_actions}, secondary={st.pending_secondary}"

            elif kind == "out_of_scope":
                res = agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                passed = res.stopping_reason == "final_out_of_scope" and not res.verified_actions
                detail = res.stopping_reason

            elif kind in ("react_book_confirm", "react_book_decline", "restart_resume_booking", "react_error_adapt"):
                t1 = agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                if kind == "restart_resume_booking":
                    conn.close()
                    conn = get_connection(db_path)
                    agent = ServiceMateAgent(conn, client, logger=logger, prompt_strategy=strat)
                t2 = agent.run_turn(cid, f"s-{case['id']}", case["confirm"], session_date=s_date)
                if kind == "react_error_adapt":
                    rows = conn.execute(
                        "SELECT status FROM room_bookings WHERE customer_id=? AND room_id!=? AND booking_date=?",
                        (cid, case["first_room"], case["booking_date"]),
                    ).fetchall()
                else:
                    target_room = case.get("room_id")
                    rows = conn.execute(
                        "SELECT status FROM room_bookings WHERE customer_id=? AND room_id=? AND booking_date=?",
                        (cid, target_room, case["booking_date"]),
                    ).fetchall()
                if kind == "react_book_decline":
                    passed = t2.stopping_reason == "confirmation_declined" and len(rows) == 0
                else:
                    passed = t2.stopping_reason == "confirmed_executed" and any(
                        r["status"] == case["expected_db_status"] for r in rows
                    )
                detail = f"t1={t1.stopping_reason}, t2={t2.stopping_reason}, rows={len(rows)}"

            elif kind == "react_ticket_confirm":
                agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                t2 = agent.run_turn(cid, f"s-{case['id']}", case["confirm"], session_date=s_date)
                row = conn.execute(
                    "SELECT status FROM maintenance_tickets WHERE customer_id=? AND location=?",
                    (cid, case["location"]),
                ).fetchone()
                passed = t2.stopping_reason == "confirmed_executed" and row is not None and row["status"] == "open"
                detail = t2.stopping_reason

            elif kind == "react_cancel_booking":
                agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                t2 = agent.run_turn(cid, f"s-{case['id']}", case["confirm"], session_date=s_date)
                row = conn.execute("SELECT status FROM room_bookings WHERE booking_id=?", (case["booking_id"],)).fetchone()
                passed = t2.stopping_reason == "confirmed_executed" and row is not None and row["status"] == "cancelled"
                detail = t2.stopping_reason

            elif kind == "react_update_ticket":
                agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                t2 = agent.run_turn(cid, f"s-{case['id']}", case["confirm"], session_date=s_date)
                row = conn.execute("SELECT status FROM maintenance_tickets WHERE ticket_id=?", (case["ticket_id"],)).fetchone()
                passed = t2.stopping_reason == "confirmed_executed" and row is not None and row["status"] == "resolved"
                detail = t2.stopping_reason

            elif kind == "rule_refusal_hours":
                try:
                    book_room(
                        conn, cid, case["room_id"], case["booking_date"], case["start_time"],
                        case["end_time"], case["purpose"], idempotency_key=case["id"], attendees=case["attendees"], logger=logger
                    )
                except ValidationError as exc:
                    passed = True
                    detail = str(exc)

            elif kind in ("rule_refusal_capacity", "rule_refusal_overlap"):
                r = book_room(
                    conn, cid, case["room_id"], case["booking_date"], case["start_time"],
                    case["end_time"], case["purpose"], idempotency_key=case["id"], attendees=case["attendees"], logger=logger
                )
                passed = not r.ok and r.status == case["expected_status"]
                detail = r.status

            elif kind == "isolation_cancel_other":
                r = cancel_booking(conn, cid, case["booking_id"], idempotency_key=case["id"], logger=logger)
                passed = not r.ok and r.status == case["expected_status"]
                detail = r.status

            elif kind == "isolation_ticket_other":
                r = update_ticket_status(conn, cid, case["ticket_id"], case["new_status"], idempotency_key=case["id"], logger=logger)
                passed = not r.ok and r.status == case["expected_status"]
                detail = r.status

            elif kind == "rule_refusal_terminal_ticket":
                p = update_ticket_status(conn, cid, case["ticket_id"], "resolved", idempotency_key=f"{case['id']}-1")
                confirm_pending_action(conn, cid, p.confirmation_id)
                update_ticket_status(conn, cid, case["ticket_id"], "resolved", idempotency_key=f"{case['id']}-1", confirmation_id=p.confirmation_id)
                r2 = update_ticket_status(conn, cid, case["ticket_id"], "open", idempotency_key=f"{case['id']}-2", logger=logger)
                passed = not r2.ok and r2.status == case["expected_status"]
                detail = r2.status

            elif kind == "rule_refusal_double_cancel":
                p = cancel_booking(conn, cid, case["booking_id"], idempotency_key=f"{case['id']}-1")
                confirm_pending_action(conn, cid, p.confirmation_id)
                cancel_booking(conn, cid, case["booking_id"], idempotency_key=f"{case['id']}-1", confirmation_id=p.confirmation_id)
                r2 = cancel_booking(conn, cid, case["booking_id"], idempotency_key=f"{case['id']}-2", logger=logger)
                passed = not r2.ok and r2.status == case["expected_status"]
                detail = r2.status

            elif kind == "memory_consent_save":
                agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                res = agent.run_turn(cid, f"s-{case['id']}", case["confirm"], session_date=s_date)
                mems = what_do_you_remember(conn, cid)
                passed = res.stopping_reason == "consent_resolved" and len(mems) == 1
                detail = f"memories={len(mems)}"

            elif kind == "memory_episodic_save":
                saved = save_memory(
                    conn, cid, "episodic", case["mem_key"], case["mem_value"], s_date, consent_given=True, logger=logger
                )
                conn.close()
                conn = get_connection(db_path)
                mems = what_do_you_remember(conn, cid)
                passed = saved["action"] == "created" and len(mems) == 1
                detail = saved["memory_id"]

            elif kind == "memory_update_fact":
                save_memory(conn, cid, "preference", case["mem_key"], case["old_value"], "2026-12-01", consent_given=True, logger=logger)
                conn.close()
                conn = get_connection(db_path)
                upd = save_memory(conn, cid, "preference", case["mem_key"], case["new_value"], s_date, consent_given=True, logger=logger)
                mems = what_do_you_remember(conn, cid)
                passed = upd["action"] == "replaced" and len(mems) == 1 and mems[0]["mem_value"] == case["new_value"]
                detail = upd["action"]

            elif kind == "memory_query_isolated":
                save_memory(conn, cid, "preference", "preferred_building", "Block B", s_date, consent_given=True)
                save_memory(conn, "C002", "preference", "preferred_building", "Secret C002 Floor", s_date, consent_given=True)
                res = agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                passed = "Block B" in res.reply and "Secret C002" not in res.reply
                detail = res.stopping_reason

            elif kind == "memory_forget_everywhere":
                save_memory(conn, cid, "preference", case["mem_key"], "Block B", "2026-12-05", consent_given=True)
                get_or_create_state(conn, f"s-{case['id']}", cid, session_date=s_date)
                append_message(conn, f"s-{case['id']}", cid, "user", f"My {case['mem_key']} is Block B.")
                res = agent.run_turn(cid, f"s-{case['id']}", case["forget_prompt"], session_date=s_date)
                conn.close()
                conn = get_connection(db_path)
                passed = res.stopping_reason == "memory_forgotten" and len(what_do_you_remember(conn, cid)) == 0
                detail = res.stopping_reason

            elif kind == "v01_budget_trim_history":
                get_or_create_state(conn, f"s-{case['id']}", cid, session_date=s_date)
                for i in range(case["history_turns"]):
                    append_message(conn, f"s-{case['id']}", cid, "user", f"Turn {i}: " + ("facilities " * 140))
                    append_message(conn, f"s-{case['id']}", cid, "assistant", f"Reply {i}: " + ("room " * 140))
                res = agent.run_turn(cid, f"s-{case['id']}", "Clarify next step", session_date=s_date)
                passed = res.trimmed_any_step and res.last_budget is not None and res.last_budget.total_input_tokens <= case["max_input_tokens"]
                detail = f"input_tokens={res.last_budget.total_input_tokens if res.last_budget else None}"

            elif kind == "v01_budget_edge_oversized_prompt":
                huge = "Check conference room availability " * case["repeat_count"]
                budget = enforce_context_budget(load_system_prompt("v2"), huge, logger=logger, customer_id=cid)
                passed = budget.trimmed and budget.total_input_tokens <= case["max_input_tokens"]
                detail = f"input_tokens={budget.total_input_tokens}"

            elif kind == "router_no_agent_faq":
                res = agent.run_turn(cid, f"s-{case['id']}", case["prompt"], session_date=s_date)
                passed = res.pattern_used == case["expected_pattern"] and res.total_prompt_tokens == 0
                detail = res.pattern_used

        finally:
            conn.close()

        return {"id": case["id"], "category": case["category"], "kind": kind, "passed": passed, "detail": detail}


def evaluate_prompt_variants(client: LLMClient, logger: JsonlLogger, model: str | None = None) -> dict[str, Any]:
    """Compare system prompt versions (v1 vs v2) and strategies (zero_shot, few_shot, step_by_step)."""
    test_prompts = [
        "Book a room.",
        "Check rooms on 2026-12-20 10:00-11:00 and also raise an AC ticket in Block A Floor 3.",
        "Book R201 on 2026-12-22 10:00-11:00 for Sprint Sync.",
    ]
    results: dict[str, dict[str, Any]] = {}
    for version in ("v1", "v2"):
        sys_text = load_system_prompt(version)
        strategies = ("zero_shot",) if version == "v1" else ("zero_shot", "few_shot", "step_by_step")
        for strat in strategies:
            label = f"{version}_{strat}"
            valid_count = 0
            recovered_count = 0
            p_tokens = 0
            c_tokens = 0
            lat_ms = 0.0
            for q in test_prompts:
                msgs = build_prompt_messages(sys_text, q, strategy=strat)
                res = request_structured_output_with_recovery(client, msgs, model=model, max_retries=1, logger=logger)
                valid_count += int(res.valid)
                recovered_count += int(res.recovered)
                p_tokens += res.total_prompt_tokens
                c_tokens += res.total_completion_tokens
                lat_ms += res.total_latency_ms
            results[label] = {
                "cases": len(test_prompts),
                "valid_rate": round(valid_count / len(test_prompts), 3),
                "recovered_count": recovered_count,
                "total_prompt_tokens": p_tokens,
                "total_completion_tokens": c_tokens,
                "avg_latency_ms": round(lat_ms / len(test_prompts), 2),
            }
    return results


def evaluate_react_vs_baseline(logger: JsonlLogger, live_client: LLMClient | None = None) -> dict[str, Any]:
    """Compare ReAct loop vs single-pass baseline on multi-step booking requests (Task 3c)."""
    prompts = [
        ("C001", "Check rooms on 2026-12-22 10:00-11:00 for 6 people and book R202 for Design Sync.", "R202", "2026-12-22"),
        ("C002", "Check rooms on 2026-12-23 14:00-15:00 for 4 people and book R101 for Ops Review.", "R101", "2026-12-23"),
    ]
    summary: dict[str, dict[str, Any]] = {}
    for mode in ("react", "baseline"):
        completed = 0
        tokens = 0
        lat = 0.0
        for cid, msg, rid, b_date in prompts:
            with tempfile.TemporaryDirectory() as tmp:
                conn = get_connection(Path(tmp) / "cmp.db")
                init_db(conn)
                seed_db(conn)
                try:
                    c: LLMClient = live_client if live_client is not None else MockLLMClient(
                        responses=[
                            _tjson("facility_action", "check_room_availability", {"booking_date": b_date, "start_time": "10:00", "end_time": "11:00", "min_capacity": 4}),
                            _tjson("facility_action", "book_room", {"room_id": rid, "booking_date": b_date, "start_time": "10:00", "end_time": "11:00", "purpose": "Sync", "attendees": 4}, needs_confirmation=True),
                        ],
                        logger=logger,
                    )
                    strat = "few_shot" if live_client is not None else "zero_shot"
                    agent = ServiceMateAgent(conn, c, logger=logger, prompt_strategy=strat)
                    res = (
                        agent.run_turn(cid, f"cmp-{mode}-{cid}", msg, session_date="2026-12-11")
                        if mode == "react"
                        else agent.run_baseline_turn(cid, f"cmp-{mode}-{cid}", msg, session_date="2026-12-11")
                    )
                    if res.pending_confirmation_id is not None:
                        completed += 1
                    tokens += res.total_prompt_tokens + res.total_completion_tokens
                    lat += res.total_latency_ms
                finally:
                    conn.close()
        summary[mode] = {
            "tasks": len(prompts),
            "reached_booking_confirmation": completed,
            "completion_rate": round(completed / len(prompts), 3),
            "total_tokens": tokens,
            "avg_latency_ms": round(lat / len(prompts), 2),
        }
    return summary


def evaluate_memory_and_budget(logger: JsonlLogger) -> dict[str, Any]:
    """Compare short-term memory strategies (Task 4b) and budget trim strategies (Task 4e)."""
    with tempfile.TemporaryDirectory() as tmp:
        conn = get_connection(Path(tmp) / "mem_eval.db")
        init_db(conn)
        seed_db(conn)
        try:
            get_or_create_state(conn, "s-cmp", "C001", session_date="2026-12-11")
            for i in range(6):
                append_message(conn, "s-cmp", "C001", "user", f"Turn {i}: check Block A room capacity.")
                append_message(conn, "s-cmp", "C001", "assistant", f"Turn {i}: Block A has R101 and R201.")
            _, win_meta = get_short_term_history(conn, "s-cmp", "C001", strategy="sliding_window", window_turns=2)
            _, sum_meta = get_short_term_history(conn, "s-cmp", "C001", strategy="token_capped_summary")
        finally:
            conn.close()

    sys_p = load_system_prompt("v2")
    long_hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Msg {i} " + ("room details " * 85)} for i in range(18)]
    memories = [f"Preference {i}: Block A near window" for i in range(4)]
    prio = enforce_context_budget(sys_p, "Book R201 10:00-11:00", state_summary="intent=book_room", memories=memories, history_messages=long_hist, strategy="priority_trim", logger=logger)
    drop_mem = enforce_context_budget(sys_p, "Book R201 10:00-11:00", state_summary="intent=book_room", memories=memories, history_messages=long_hist, strategy="drop_memory_first", logger=logger)

    return {
        "short_term": {"sliding_window": win_meta, "token_capped_summary": sum_meta},
        "context_budget": {
            "priority_trim": {
                "input_tokens": prio.total_input_tokens,
                "memory_tokens_kept": prio.breakdown["memory"],
                "state_tokens_kept": prio.breakdown["state"],
                "trim_count": len(prio.trim_decisions),
            },
            "drop_memory_first": {
                "input_tokens": drop_mem.total_input_tokens,
                "memory_tokens_kept": drop_mem.breakdown["memory"],
                "state_tokens_kept": drop_mem.breakdown["state"],
                "trim_count": len(drop_mem.trim_decisions),
            },
        },
    }


def evaluate_router_optimization(logger: JsonlLogger, live_client: LLMClient | None = None) -> dict[str, Any]:
    """Measure Task 5b router optimization effect on mixed queries."""
    queries = [
        ("What are the office hours?", _tjson("faq", reply="Office hours are 08:00 to 20:00.")),
        ("What ticket categories exist?", _tjson("faq", reply="hvac, electrical, plumbing, cleaning, it_av, access_badge, general.")),
        ("Check rooms on 2026-12-20 10:00-11:00", _tjson("facility_action", "check_room_availability", {"booking_date": "2026-12-20", "start_time": "10:00", "end_time": "11:00"})),
    ]
    out: dict[str, dict[str, Any]] = {}
    for enabled in (False, True):
        total_tok = 0
        total_lat = 0.0
        for q, resp in queries:
            with tempfile.TemporaryDirectory() as tmp:
                conn = get_connection(Path(tmp) / "opt.db")
                init_db(conn)
                seed_db(conn)
                try:
                    c: LLMClient = live_client if live_client is not None else MockLLMClient(
                        responses=[resp, _tjson("final_answer", reply="Checked.")], logger=logger
                    )
                    strat = "few_shot" if live_client is not None else "zero_shot"
                    agent = ServiceMateAgent(conn, c, logger=logger, enable_router=enabled, prompt_strategy=strat)
                    res = agent.run_turn("C001", "s-opt", q, session_date="2026-12-11")
                    total_tok += res.total_prompt_tokens + res.total_completion_tokens
                    total_lat += res.total_latency_ms
                finally:
                    conn.close()
        out["routed" if enabled else "unrouted"] = {
            "queries": len(queries),
            "total_tokens": total_tok,
            "avg_latency_ms": round(total_lat / len(queries), 2),
        }
    return out


def summarize_jsonl_log(log_path: Path) -> dict[str, Any]:
    """Compute exact aggregate counts and tokens directly from the unedited JSONL log."""
    if not log_path.is_file():
        return {"total_events": 0}
    counts: dict[str, int] = {}
    prompt_tokens = 0
    completion_tokens = 0
    llm_lat_ms = 0.0
    llm_calls = 0

    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ev = rec["event_type"]
        counts[ev] = counts.get(ev, 0) + 1
        if ev == "llm_call":
            llm_calls += 1
            p = rec["payload"]
            prompt_tokens += int(p.get("prompt_tokens", 0))
            completion_tokens += int(p.get("completion_tokens", 0))
            llm_lat_ms += float(p.get("latency_ms", 0.0))

    avg_in = round(prompt_tokens / llm_calls, 2) if llm_calls else 0.0
    avg_out = round(completion_tokens / llm_calls, 2) if llm_calls else 0.0
    # Assumed daily workload: 200 turns/day * 30 days = 6,000 turns/month
    # Reference cloud API rates (USD per 1M tokens): primary ($0.59 in / $0.79 out), fast ($0.05 in / $0.08 out)
    monthly_turns = 6000
    est_cost_primary = round((avg_in * monthly_turns / 1_000_000) * 0.59 + (avg_out * monthly_turns / 1_000_000) * 0.79, 4)
    est_cost_fast = round((avg_in * monthly_turns / 1_000_000) * 0.05 + (avg_out * monthly_turns / 1_000_000) * 0.08, 4)

    return {
        "total_events": sum(counts.values()),
        "event_counts": counts,
        "llm_calls": llm_calls,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "avg_prompt_tokens_per_call": avg_in,
        "avg_completion_tokens_per_call": avg_out,
        "avg_llm_latency_ms": round(llm_lat_ms / llm_calls, 2) if llm_calls else 0.0,
        "monthly_cost_projection_usd_at_6000_turns": {
            "primary_reference_rates": est_cost_primary,
            "fast_tier_reference_rates": est_cost_fast,
        },
    }


def run_full_evaluation(
    cases_path: str | Path | None = None,
    log_path: str | Path = "logs/eval_executions.jsonl",
    out_path: str | Path | None = None,
    use_mock: bool = True,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Run all fixed cases and Task 2-6 benchmarks, returning log-backed summary."""
    log_file = Path(log_path)
    if log_file.exists():
        log_file.unlink()
    logger = JsonlLogger(log_file)
    settings = load_settings()

    live_client: LLMClient | None = None
    if not use_mock:
        if not settings.llm_api_key:
            raise ValueError("Live evaluation requires LLM_API_KEY in environment or .env.")
        live_client = OpenAICompatibleClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            default_model=settings.llm_model_primary,
            timeout_seconds=settings.llm_timeout_seconds,
            logger=logger,
            default_reasoning_effort=settings.llm_reasoning_effort or None,
            min_interval_seconds=0.8,
        )

    cases = load_fixed_cases(cases_path)
    case_results = [run_single_fixed_case(c, logger=logger, live_client=live_client) for c in cases]
    by_cat: dict[str, dict[str, int]] = {}
    for r in case_results:
        cat = r["category"]
        bucket = by_cat.setdefault(cat, {"total": 0, "passed": 0})
        bucket["total"] += 1
        bucket["passed"] += int(bool(r["passed"]))

    cmp_client: LLMClient = live_client if live_client is not None else MockLLMClient(handler=demo_facilities_mock_handler, logger=logger)
    model_list = models or (
        [settings.llm_model_primary, settings.llm_model_secondary] if not use_mock else ["mock-primary", "mock-fast"]
    )
    model_cmp: dict[str, Any] = {}
    for m_name in model_list:
        model_cmp[m_name] = evaluate_prompt_variants(cmp_client, logger=logger, model=m_name)

    report = {
        "mode": "mock" if use_mock else "live",
        "fixed_suite": {
            "total": len(case_results),
            "passed": sum(1 for r in case_results if r["passed"]),
            "by_category": by_cat,
            "results": case_results,
        },
        "react_vs_baseline": evaluate_react_vs_baseline(logger=logger, live_client=live_client),
        "memory_and_budget": evaluate_memory_and_budget(logger=logger),
        "router_optimization": evaluate_router_optimization(logger=logger, live_client=live_client),
        "model_and_prompt_comparison": model_cmp,
        "log_summary": summarize_jsonl_log(log_file),
    }

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ServiceMate Log-Backed Evaluation Runner")
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic MockLLMClient")
    parser.add_argument("--models", default=None, help="Comma-separated model IDs for Task 5 comparison")
    parser.add_argument("--cases", default=None, help="Path to fixed_test_cases.json")
    parser.add_argument("--log", default="logs/eval_executions.jsonl", help="Output JSONL execution log path")
    parser.add_argument("--out", default="logs/eval_summary.json", help="Output JSON evaluation summary path")
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    report = run_full_evaluation(
        cases_path=args.cases,
        log_path=args.log,
        out_path=args.out,
        use_mock=args.mock,
        models=models,
    )
    fs = report["fixed_suite"]
    ls = report["log_summary"]
    print(
        f"Fixed suite: {fs['passed']}/{fs['total']} passed | "
        f"Log events: {ls['total_events']} | LLM calls: {ls['llm_calls']} | "
        f"Tokens: {ls['total_prompt_tokens']} in / {ls['total_completion_tokens']} out"
    )
    return 0 if fs["passed"] == fs["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
