"""Custom ReAct orchestration loop, deterministic router, and baseline runner."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

from servicemate.config import Settings, load_settings
from servicemate.context_budget import BudgetResult, enforce_context_budget
from servicemate.logger import JsonlLogger
from servicemate.memory import (
    ConversationState,
    append_message,
    forget_memory,
    format_state_summary,
    get_or_create_state,
    get_short_term_history,
    resolve_preference_consent,
    retrieve_memories,
    save_memory,
    save_state,
    stage_preference_consent,
    what_do_you_remember,
)
from servicemate.models import ToolResult, ValidationError
from servicemate.structured_output import (
    FEW_SHOT_EXAMPLES,
    AgentTurnOutput,
    generation_config_for_turn,
    load_system_prompt,
    request_structured_output_with_recovery,
)
from servicemate.tools import (
    book_room,
    cancel_booking,
    cancel_pending_action,
    check_room_availability,
    confirm_pending_action,
    list_my_requests,
    raise_maintenance_ticket,
    update_ticket_status,
)

_CONFIRM_WORDS = frozenset({"yes", "y", "confirm", "confirmed", "approve", "proceed", "go ahead", "ok", "okay"})
_REJECT_WORDS = frozenset({"no", "n", "cancel", "stop", "abort", "dont", "don't", "nevermind"})
_PREF_RE = re.compile(r"\b(?:remember|save)\b.*?\b(?:prefer|preferred|preference|favorite)\b", re.IGNORECASE)

_STATIC_FAQ: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("office hours", "booking hours", "operating hours", "open hours", "what hours"),
        "Office meeting rooms can be booked during operating hours: 08:00 to 20:00.",
    ),
    (
        ("ticket categories", "maintenance categories", "types of tickets"),
        "Supported maintenance ticket categories are: hvac, electrical, plumbing, cleaning, it_av, access_badge, and general.",
    ),
)


@dataclass(frozen=True)
class LifecycleStep:
    """Single step inside the agent lifecycle trace (Task 1d)."""

    step_index: int
    stage: str
    detail: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    trimmed: bool = False
    trim_decisions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AgentTurnResult:
    """Complete observable output of one ServiceMate turn."""

    reply: str
    pattern_used: str
    stopping_reason: str
    lifecycle: list[LifecycleStep]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_latency_ms: float
    trimmed_any_step: bool
    trim_decisions: list[str]
    last_budget: BudgetResult | None
    pending_confirmation_id: str | None
    verified_actions: list[str]


def _get_redact_terms(conn: sqlite3.Connection, customer_id: str) -> list[str]:
    row = conn.execute(
        "SELECT full_name, email FROM customers WHERE customer_id = ?",
        (customer_id,),
    ).fetchone()
    if row is None:
        return []
    return [str(row["full_name"]), str(row["email"])]


def _make_idempotency_key(session_id: str, action: str, args: dict[str, Any]) -> str:
    payload_str = json.dumps(args, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{session_id}:{action}:{payload_str}".encode("utf-8")).hexdigest()[:12]
    return f"idem-{action[:8]}-{digest}"


def _execute_tool(
    conn: sqlite3.Connection,
    customer_id: str,
    session_id: str,
    action: str,
    args: dict[str, Any],
    confirmation_id: str | None = None,
    idempotency_key: str | None = None,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Dispatch a validated action name and args to the pure business tools."""
    key = idempotency_key or _make_idempotency_key(session_id, action, args)
    try:
        if action == "check_room_availability":
            return check_room_availability(
                conn,
                customer_id=customer_id,
                booking_date=args["booking_date"],
                start_time=args["start_time"],
                end_time=args["end_time"],
                min_capacity=int(args.get("min_capacity", 1)),
                building=args.get("building"),
                logger=logger,
            )
        if action == "list_my_requests":
            return list_my_requests(conn, customer_id=customer_id, logger=logger)
        if action == "book_room":
            return book_room(
                conn,
                customer_id=customer_id,
                room_id=args["room_id"],
                booking_date=args["booking_date"],
                start_time=args["start_time"],
                end_time=args["end_time"],
                purpose=args["purpose"],
                attendees=int(args.get("attendees", 1)),
                idempotency_key=key,
                confirmation_id=confirmation_id,
                logger=logger,
            )
        if action == "cancel_booking":
            return cancel_booking(
                conn,
                customer_id=customer_id,
                booking_id=args["booking_id"],
                idempotency_key=key,
                confirmation_id=confirmation_id,
                logger=logger,
            )
        if action == "raise_maintenance_ticket":
            return raise_maintenance_ticket(
                conn,
                customer_id=customer_id,
                location=args["location"],
                category=args["category"],
                description=args["description"],
                priority=args.get("priority", "medium"),
                idempotency_key=key,
                confirmation_id=confirmation_id,
                logger=logger,
            )
        if action == "update_ticket_status":
            return update_ticket_status(
                conn,
                customer_id=customer_id,
                ticket_id=args["ticket_id"],
                new_status=args["new_status"],
                idempotency_key=key,
                confirmation_id=confirmation_id,
                logger=logger,
            )
        return ToolResult(ok=False, status="unknown_action", message=f"Unsupported action '{action}'.")
    except (ValidationError, KeyError, TypeError, ValueError) as exc:
        return ToolResult(ok=False, status="validation_error", message=str(exc))


def _normalize_yn(text: str) -> str:
    cleaned = re.sub(r"[^a-z\s']", "", text.lower()).strip()
    if cleaned in _CONFIRM_WORDS or cleaned.startswith("yes "):
        return "yes"
    if cleaned in _REJECT_WORDS or cleaned.startswith("no "):
        return "no"
    return ""


def _record_episodic_outcome(
    conn: sqlite3.Connection,
    customer_id: str,
    action: str,
    tool_res: ToolResult,
    session_date: str,
    logger: JsonlLogger | None,
) -> None:
    if not (tool_res.ok and tool_res.verified):
        return
    if action in ("book_room", "cancel_booking", "raise_maintenance_ticket", "update_ticket_status"):
        save_memory(
            conn,
            customer_id=customer_id,
            memory_type="episodic",
            mem_key=f"last_{action}",
            mem_value=tool_res.message,
            session_date=session_date,
            salience=1.1,
            consent_given=True,
            logger=logger,
        )


def _format_tool_reply(tool_res: ToolResult) -> str:
    """Format verified read tool data into concise, human-readable lines."""
    lines = [tool_res.message]
    data = tool_res.data or {}
    if "rooms" in data:
        for r in data["rooms"]:
            av = "AV" if r.get("has_av") else "no AV"
            lines.append(
                f"- {r['room_id']} ({r['room_name']}, {r['building']} Floor {r['floor']}, cap {r['capacity']}, {av})"
            )
    if "bookings" in data:
        for b in data["bookings"]:
            lines.append(
                f"- Booking {b['booking_id']}: {b['room_id']} on {b['booking_date']} {b['start_time']}-{b['end_time']} [{b['status']}]"
            )
    if "tickets" in data:
        for t in data["tickets"]:
            lines.append(
                f"- Ticket {t['ticket_id']}: {t['category']} at {t['location']} ({t['priority']}, {t['status']})"
            )
    return "\n".join(lines)


def _format_remembered_items(items: list[dict[str, Any]]) -> str:
    if not items:
        return "I do not have any saved long-term memories for your account."
    lines = [f"- {m['mem_key']} ({m['memory_type']}, {m['session_date']}): {m['mem_value']}" for m in items]
    return "Here is what I remember for your account:\n" + "\n".join(lines)


class ServiceMateAgent:
    """Custom ReAct orchestrator with router, baseline mode, and V01 budget control."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        llm_client: Any,
        logger: JsonlLogger | None = None,
        settings: Settings | None = None,
        prompt_version: str = "v2",
        prompt_strategy: str = "zero_shot",
        history_strategy: str = "sliding_window",
        memory_strategy: str = "hybrid",
        budget_strategy: str = "priority_trim",
        enable_router: bool = True,
        max_steps: int = 5,
    ) -> None:
        self.conn = conn
        self.llm_client = llm_client
        self.logger = logger
        self.settings = settings or load_settings()
        self.prompt_version = prompt_version
        self.prompt_strategy = prompt_strategy
        self.history_strategy = history_strategy
        self.memory_strategy = memory_strategy
        self.budget_strategy = budget_strategy
        self.enable_router = enable_router
        self.max_steps = max_steps

    def _finish_turn(
        self,
        state: ConversationState,
        reply: str,
        pattern_used: str,
        stopping_reason: str,
        lifecycle: list[LifecycleStep],
        total_prompt: int,
        total_completion: int,
        started_at: float,
        last_budget: BudgetResult | None,
        verified_actions: list[str],
        redact_terms: list[str],
    ) -> AgentTurnResult:
        append_message(self.conn, state.session_id, state.customer_id, "assistant", reply)
        save_state(self.conn, state)
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        all_trims: list[str] = []
        trimmed_any = False
        for step in lifecycle:
            if step.trimmed:
                trimmed_any = True
                all_trims.extend(step.trim_decisions)

        if self.logger is not None:
            self.logger.log_event(
                "agent_turn",
                {
                    "session_id": state.session_id,
                    "customer_id": state.customer_id,
                    "pattern": pattern_used,
                    "stopping_reason": stopping_reason,
                    "steps": len(lifecycle),
                    "total_prompt_tokens": total_prompt,
                    "total_completion_tokens": total_completion,
                    "latency_ms": latency_ms,
                    "trimmed_any_step": trimmed_any,
                    "verified_actions": verified_actions,
                },
                redact_terms=redact_terms,
            )

        return AgentTurnResult(
            reply=reply,
            pattern_used=pattern_used,
            stopping_reason=stopping_reason,
            lifecycle=lifecycle,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_latency_ms=latency_ms,
            trimmed_any_step=trimmed_any,
            trim_decisions=all_trims,
            last_budget=last_budget,
            pending_confirmation_id=state.pending_confirmation_id,
            verified_actions=verified_actions,
        )

    def _handle_pending_states_or_direct_routes(
        self,
        state: ConversationState,
        user_message: str,
        redact_terms: list[str],
        started_at: float,
    ) -> AgentTurnResult | None:
        lower_msg = user_message.lower().strip()
        yn = _normalize_yn(user_message)

        # 1. Pending explicit confirmation (survives restarts via SQLite!)
        if state.pending_confirmation_id and yn in ("yes", "no"):
            conf_id = state.pending_confirmation_id
            if yn == "yes":
                conf_res = confirm_pending_action(self.conn, state.customer_id, conf_id, logger=self.logger)
                if not conf_res.ok:
                    state.pending_confirmation_id = None
                    return self._finish_turn(
                        state,
                        f"Could not confirm action: {conf_res.message}",
                        "state_resume",
                        "confirmation_failed",
                        [LifecycleStep(1, "act_observe", conf_res.message)],
                        0,
                        0,
                        started_at,
                        None,
                        [],
                        redact_terms,
                    )
                action = str(conf_res.data["action"])
                payload = dict(conf_res.data["payload"])
                exec_res = _execute_tool(
                    self.conn,
                    customer_id=state.customer_id,
                    session_id=state.session_id,
                    action=action,
                    args=payload,
                    confirmation_id=conf_id,
                    idempotency_key=f"conf-{conf_id}",
                    logger=self.logger,
                )
                state.pending_confirmation_id = None
                state.active_intent = None
                state.slots = {}
                verified_actions: list[str] = []
                if exec_res.ok and exec_res.verified:
                    verified_actions.append(action)
                    _record_episodic_outcome(
                        self.conn, state.customer_id, action, exec_res, state.session_date, self.logger
                    )
                    reply = f"Verified: {exec_res.message}"
                    if state.pending_secondary:
                        reply += f" Next pending request: {', '.join(state.pending_secondary)}."
                else:
                    reply = f"Action was not completed: {exec_res.message}"
                return self._finish_turn(
                    state,
                    reply,
                    "state_resume",
                    "confirmed_executed" if exec_res.ok else "execution_failed",
                    [LifecycleStep(1, "act_observe", exec_res.message)],
                    0,
                    0,
                    started_at,
                    None,
                    verified_actions,
                    redact_terms,
                )

            cancel_res = cancel_pending_action(self.conn, state.customer_id, conf_id, logger=self.logger)
            state.pending_confirmation_id = None
            state.active_intent = None
            state.slots = {}
            reply = f"Cancelled pending request ({cancel_res.message}). No database changes were made."
            return self._finish_turn(
                state,
                reply,
                "state_resume",
                "confirmation_declined",
                [LifecycleStep(1, "act_observe", cancel_res.message)],
                0,
                0,
                started_at,
                None,
                [],
                redact_terms,
            )

        # 2. Pending preference consent (Task 4d)
        if state.pending_memory and yn in ("yes", "no"):
            res = resolve_preference_consent(self.conn, state, approved=(yn == "yes"), logger=self.logger)
            reply = (
                f"Saved your preference '{res['mem_key']}'."
                if res and res.get("saved")
                else "Understood—I did not save that preference."
            )
            return self._finish_turn(
                state,
                reply,
                "memory_consent",
                "consent_resolved",
                [LifecycleStep(1, "act_observe", reply)],
                0,
                0,
                started_at,
                None,
                [],
                redact_terms,
            )

        if not self.enable_router:
            return None

        # 3. Direct non-agent routes (Task 1c + Task 5b token/latency optimization)
        if "what do you remember about me" in lower_msg or "what do you remember" in lower_msg:
            items = what_do_you_remember(self.conn, state.customer_id)
            reply = _format_remembered_items(items)
            return self._finish_turn(
                state,
                reply,
                "direct_workflow",
                "memory_reported",
                [LifecycleStep(1, "act_observe", f"Retrieved {len(items)} memory record(s)")],
                0,
                0,
                started_at,
                None,
                ["what_do_you_remember"],
                redact_terms,
            )

        if lower_msg.startswith("forget "):
            target = user_message[7:].strip().rstrip(".!?")
            if target:
                counts = forget_memory(self.conn, state.customer_id, target, logger=self.logger)
                reply = (
                    f"Done. Removed matching memory everywhere "
                    f"(long-term: {counts['deleted_long_term']}, messages: {counts['deleted_messages']}, "
                    f"states scrubbed: {counts['scrubbed_states']})."
                )
                return self._finish_turn(
                    state,
                    reply,
                    "direct_workflow",
                    "memory_forgotten",
                    [LifecycleStep(1, "act_observe", reply)],
                    0,
                    0,
                    started_at,
                    None,
                    ["forget_memory"],
                    redact_terms,
                )

        for keywords, answer in _STATIC_FAQ:
            if any(kw in lower_msg for kw in keywords):
                return self._finish_turn(
                    state,
                    answer,
                    "direct_faq_no_agent",
                    "faq_answered",
                    [LifecycleStep(1, "respond", "Matched static Office Facilities policy FAQ")],
                    0,
                    0,
                    started_at,
                    None,
                    [],
                    redact_terms,
                )
        return None

    def run_turn(
        self,
        customer_id: str,
        session_id: str,
        user_message: str,
        session_date: str | None = None,
        model: str | None = None,
    ) -> AgentTurnResult:
        """Process one user turn with routing, ReAct loop, V01 budgeting, and persistence."""
        started_at = time.perf_counter()
        state = get_or_create_state(self.conn, session_id, customer_id, session_date=session_date)
        redact_terms = _get_redact_terms(self.conn, state.customer_id)
        append_message(self.conn, state.session_id, state.customer_id, "user", user_message)

        routed = self._handle_pending_states_or_direct_routes(state, user_message, redact_terms, started_at)
        if routed is not None:
            return routed

        # Check explicit preference save request ("Remember I prefer ...") -> ask consent first (Task 4d)
        if _PREF_RE.search(user_message):
            stage_preference_consent(self.conn, state, "user_preference", user_message.strip())
            reply = "Would you like me to save this personal preference to your long-term memory? (yes/no)"
            return self._finish_turn(
                state,
                reply,
                "memory_consent",
                "consent_requested",
                [LifecycleStep(1, "respond", "Asked explicit consent before storing preference")],
                0,
                0,
                started_at,
                None,
                [],
                redact_terms,
            )

        sys_prompt = load_system_prompt(self.prompt_version)
        memories = retrieve_memories(self.conn, state.customer_id, query=user_message, strategy=self.memory_strategy, limit=5)
        memory_lines = [f"{m['mem_key']} ({m['memory_type']}): {m['mem_value']}" for m in memories]
        history, _ = get_short_term_history(
            self.conn,
            state.session_id,
            state.customer_id,
            strategy=self.history_strategy,
            window_turns=10,
            max_history_tokens=self.settings.max_input_tokens,
        )

        lifecycle: list[LifecycleStep] = []
        observations: list[str] = []
        failed_signatures: set[str] = set()
        succeeded_signatures: set[str] = set()
        last_success_msg: str = ""
        verified_actions: list[str] = []
        total_prompt = 0
        total_completion = 0
        last_budget: BudgetResult | None = None

        for step in range(1, self.max_steps + 1):
            effective_history = (
                list(FEW_SHOT_EXAMPLES) + history
                if self.prompt_strategy == "few_shot"
                else history
            )
            budget = enforce_context_budget(
                system_prompt=sys_prompt,
                user_message=user_message,
                state_summary=format_state_summary(state),
                memories=memory_lines,
                history_messages=effective_history,
                tool_observations=observations,
                max_context_tokens=self.settings.max_context_tokens,
                response_reserve_tokens=self.settings.response_reserve_tokens,
                strategy=self.budget_strategy,
                logger=self.logger,
                customer_id=state.customer_id,
            )
            last_budget = budget

            messages = list(budget.messages)
            if self.prompt_strategy == "step_by_step" and messages and messages[0]["role"] == "system":
                messages[0] = {
                    "role": "system",
                    "content": messages[0]["content"] + "\nReason step by step inside 'thought' before choosing action.",
                }

            call_res = request_structured_output_with_recovery(
                self.llm_client,
                messages,
                model=model,
                gen_config=generation_config_for_turn("extraction"),
                max_retries=1,
                logger=self.logger,
                redact_terms=redact_terms,
                response_reserve_tokens=self.settings.response_reserve_tokens,
            )
            total_prompt += call_res.total_prompt_tokens
            total_completion += call_res.total_completion_tokens
            out: AgentTurnOutput = call_res.output

            lifecycle.append(
                LifecycleStep(
                    step_index=step,
                    stage="understand_plan",
                    detail=f"intent={out.intent}, action={out.action}",
                    prompt_tokens=call_res.total_prompt_tokens,
                    completion_tokens=call_res.total_completion_tokens,
                    trimmed=budget.trimmed,
                    trim_decisions=list(budget.trim_decisions),
                )
            )

            if out.secondary_requests:
                state.pending_secondary = list(out.secondary_requests)

            if out.intent in ("clarify", "out_of_scope", "faq", "final_answer"):
                state.active_intent = out.intent if out.intent != "clarify" else state.active_intent
                return self._finish_turn(
                    state,
                    out.reply,
                    "react_agent",
                    f"final_{out.intent}",
                    lifecycle,
                    total_prompt,
                    total_completion,
                    started_at,
                    last_budget,
                    verified_actions,
                    redact_terms,
                )

            if out.intent == "memory_query":
                items = what_do_you_remember(self.conn, state.customer_id)
                reply = _format_remembered_items(items)
                return self._finish_turn(
                    state,
                    reply,
                    "react_agent",
                    "memory_reported",
                    lifecycle,
                    total_prompt,
                    total_completion,
                    started_at,
                    last_budget,
                    verified_actions,
                    redact_terms,
                )

            if out.intent == "memory_forget":
                target = str(out.args.get("target") or user_message.replace("forget", "")).strip() or "*"
                counts = forget_memory(self.conn, state.customer_id, target, logger=self.logger)
                reply = f"Removed matching memory everywhere (long-term: {counts['deleted_long_term']})."
                return self._finish_turn(
                    state,
                    reply,
                    "react_agent",
                    "memory_forgotten",
                    lifecycle,
                    total_prompt,
                    total_completion,
                    started_at,
                    last_budget,
                    verified_actions,
                    redact_terms,
                )

            if out.intent == "facility_action" and out.action:
                sig = f"{out.action}:{json.dumps(out.args, sort_keys=True)}"
                if sig in failed_signatures:
                    observations.append(
                        f"Blocked duplicate call {out.action} with identical failed args; adapt plan or clarify."
                    )
                    lifecycle.append(
                        LifecycleStep(step, "act_observe", f"Blocked duplicate failed tool call: {out.action}")
                    )
                    continue
                if sig in succeeded_signatures:
                    lifecycle.append(
                        LifecycleStep(step, "respond", f"Stopped duplicate read call {out.action}; returning verified data.")
                    )
                    return self._finish_turn(
                        state,
                        last_success_msg or out.reply,
                        "react_agent",
                        "final_answer",
                        lifecycle,
                        total_prompt,
                        total_completion,
                        started_at,
                        last_budget,
                        verified_actions,
                        redact_terms,
                    )

                tool_res = _execute_tool(
                    self.conn,
                    customer_id=state.customer_id,
                    session_id=state.session_id,
                    action=out.action,
                    args=out.args,
                    logger=self.logger,
                )
                obs_text = f"{out.action} -> status={tool_res.status}, ok={tool_res.ok}, msg={tool_res.message}"
                if tool_res.data:
                    obs_text += f", data={json.dumps(tool_res.data, sort_keys=True)}"
                observations.append(obs_text)
                lifecycle.append(LifecycleStep(step, "act_observe", obs_text))

                if tool_res.status == "confirmation_required" and tool_res.confirmation_id:
                    state.pending_confirmation_id = tool_res.confirmation_id
                    state.active_intent = out.action
                    state.slots = dict(out.args)
                    reply = f"{tool_res.message} Reply 'yes' to confirm or 'no' to cancel."
                    return self._finish_turn(
                        state,
                        reply,
                        "react_agent",
                        "awaiting_confirmation",
                        lifecycle,
                        total_prompt,
                        total_completion,
                        started_at,
                        last_budget,
                        verified_actions,
                        redact_terms,
                    )

                if tool_res.ok and tool_res.verified:
                    verified_actions.append(out.action)
                    succeeded_signatures.add(sig)
                    last_success_msg = _format_tool_reply(tool_res)
                else:
                    failed_signatures.add(sig)
                continue

            return self._finish_turn(
                state,
                out.reply,
                "react_agent",
                "final_response",
                lifecycle,
                total_prompt,
                total_completion,
                started_at,
                last_budget,
                verified_actions,
                redact_terms,
            )

        # Max steps reached without explicit final response: return grounded observation summary
        fallback_reply = (
            observations[-1]
            if observations
            else "I could not finish the request within the allowed steps. Please provide more specific details."
        )
        return self._finish_turn(
            state,
            fallback_reply,
            "react_agent",
            "max_steps_reached",
            lifecycle,
            total_prompt,
            total_completion,
            started_at,
            last_budget,
            verified_actions,
            redact_terms,
        )

    def run_baseline_turn(
        self,
        customer_id: str,
        session_id: str,
        user_message: str,
        session_date: str | None = None,
        model: str | None = None,
    ) -> AgentTurnResult:
        """Single-pass baseline (no multi-step ReAct loop) for Task 3c comparison."""
        started_at = time.perf_counter()
        state = get_or_create_state(self.conn, session_id, customer_id, session_date=session_date)
        redact_terms = _get_redact_terms(self.conn, state.customer_id)
        append_message(self.conn, state.session_id, state.customer_id, "user", user_message)

        sys_prompt = load_system_prompt(self.prompt_version)
        budget = enforce_context_budget(
            system_prompt=sys_prompt,
            user_message=user_message,
            state_summary=format_state_summary(state),
            max_context_tokens=self.settings.max_context_tokens,
            response_reserve_tokens=self.settings.response_reserve_tokens,
            strategy=self.budget_strategy,
            logger=self.logger,
            customer_id=state.customer_id,
        )
        call_res = request_structured_output_with_recovery(
            self.llm_client,
            budget.messages,
            model=model,
            gen_config=generation_config_for_turn("extraction"),
            max_retries=1,
            logger=self.logger,
            redact_terms=redact_terms,
            response_reserve_tokens=self.settings.response_reserve_tokens,
        )
        out = call_res.output
        lifecycle = [
            LifecycleStep(
                1,
                "single_pass",
                f"intent={out.intent}, action={out.action}",
                call_res.total_prompt_tokens,
                call_res.total_completion_tokens,
                budget.trimmed,
                list(budget.trim_decisions),
            )
        ]
        verified: list[str] = []
        reply = out.reply
        if out.intent == "facility_action" and out.action:
            tool_res = _execute_tool(
                self.conn,
                customer_id=state.customer_id,
                session_id=state.session_id,
                action=out.action,
                args=out.args,
                logger=self.logger,
            )
            lifecycle.append(LifecycleStep(1, "act_observe", tool_res.message))
            if tool_res.status == "confirmation_required" and tool_res.confirmation_id:
                state.pending_confirmation_id = tool_res.confirmation_id
                reply = f"{tool_res.message} Reply 'yes' to confirm or 'no' to cancel."
            elif tool_res.ok and tool_res.verified:
                verified.append(out.action)
                reply = tool_res.message
            else:
                reply = f"Unable to complete: {tool_res.message}"

        return self._finish_turn(
            state,
            reply,
            "baseline_single_pass",
            "single_pass_done",
            lifecycle,
            call_res.total_prompt_tokens,
            call_res.total_completion_tokens,
            started_at,
            budget,
            verified,
            redact_terms,
        )
