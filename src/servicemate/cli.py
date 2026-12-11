"""Interactive CLI runner for ServiceMate (Python 3.10+ stdlib)."""

from __future__ import annotations

import argparse
import sys
from typing import TextIO

from servicemate.agent import AgentTurnResult, ServiceMateAgent
from servicemate.config import load_settings
from servicemate.db import get_connection, init_db, seed_db
from servicemate.llm_client import create_llm_client
from servicemate.logger import JsonlLogger
from servicemate.memory import what_do_you_remember
from servicemate.tools import list_my_requests


def format_turn_report(res: AgentTurnResult) -> str:
    """Format assistant reply alongside V01 budget and trimming decisions."""
    lines = [f"ServiceMate> {res.reply}"]
    budget_info = (
        f"input={res.last_budget.total_input_tokens}/2600, reserve=400, total={res.last_budget.total_input_tokens + 400}/3000"
        if res.last_budget is not None
        else "no_llm_call (0 input tokens)"
    )
    lines.append(
        f"  [pattern={res.pattern_used} | stop={res.stopping_reason} | "
        f"tokens_used={res.total_prompt_tokens}+{res.total_completion_tokens} | "
        f"latency={res.total_latency_ms}ms | {budget_info}]"
    )
    if res.trimmed_any_step:
        lines.append("  [V01 Trimming Decisions]:")
        for decision in res.trim_decisions:
            lines.append(f"    - {decision}")
    return "\n".join(lines)


def run_cli_session(
    customer_id: str = "C001",
    session_id: str = "cli-session-1",
    session_date: str = "2026-12-11",
    use_mock: bool = False,
    model: str | None = None,
    db_path: str | None = None,
    log_path: str | None = None,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
) -> int:
    """Run an interactive ServiceMate CLI loop on the given streams."""
    stdin = in_stream or sys.stdin
    stdout = out_stream or sys.stdout
    settings = load_settings()
    conn = get_connection(db_path or settings.db_path)
    init_db(conn)
    seed_db(conn)
    logger = JsonlLogger(log_path or settings.log_path)
    client = create_llm_client(settings, logger=logger, use_mock=use_mock)
    agent = ServiceMateAgent(conn, client, logger=logger, settings=settings, prompt_strategy="few_shot")

    mode = "mock" if (use_mock or not settings.llm_api_key) else f"live:{model or client.default_model}"
    stdout.write(
        f"ServiceMate CLI (customer={customer_id}, session={session_id}, date={session_date}, mode={mode})\n"
        "Type your request, ':state' to inspect DB/memory, or ':quit' to exit.\n"
    )
    stdout.flush()

    try:
        while True:
            stdout.write("You> ")
            stdout.flush()
            raw = stdin.readline()
            if not raw:
                break
            user_text = raw.strip()
            if not user_text:
                continue
            if user_text.lower() in (":quit", "quit", "exit"):
                stdout.write("Goodbye.\n")
                stdout.flush()
                break
            if user_text.lower() == ":state":
                reqs = list_my_requests(conn, customer_id)
                mems = what_do_you_remember(conn, customer_id)
                stdout.write(f"Bookings: {reqs.data['bookings']}\n")
                stdout.write(f"Tickets: {reqs.data['tickets']}\n")
                stdout.write(f"Pending confirmations: {reqs.data['pending_confirmations']}\n")
                stdout.write(f"Memories: {mems}\n")
                stdout.flush()
                continue

            result = agent.run_turn(
                customer_id=customer_id,
                session_id=session_id,
                user_message=user_text,
                session_date=session_date,
                model=model,
            )
            stdout.write(format_turn_report(result) + "\n")
            stdout.flush()
    finally:
        conn.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="ServiceMate Office Facilities Desk CLI")
    parser.add_argument("--customer", default="C001", help="Synthetic customer_id (C001, C002, C003)")
    parser.add_argument("--session", default="cli-session-1", help="Conversation session ID")
    parser.add_argument("--date", default="2026-12-11", help="Session date YYYY-MM-DD")
    parser.add_argument("--mock", action="store_true", help="Force offline deterministic MockLLMClient")
    parser.add_argument("--model", default=None, help="Override LLM model identifier")
    parser.add_argument("--db", default=None, help="Override SQLite DB path")
    parser.add_argument("--log", default=None, help="Override JSONL log path")
    args = parser.parse_args(argv)
    return run_cli_session(
        customer_id=args.customer,
        session_id=args.session,
        session_date=args.date,
        use_mock=args.mock,
        model=args.model,
        db_path=args.db,
        log_path=args.log,
    )


if __name__ == "__main__":
    raise SystemExit(main())
