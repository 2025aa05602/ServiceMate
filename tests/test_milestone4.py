"""Unit and integration tests for Milestone 4 (ReAct, Router, Baseline & Restart Recovery)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servicemate.agent import ServiceMateAgent
from servicemate.db import get_connection, init_db, seed_db
from servicemate.llm_client import MockLLMClient
from servicemate.logger import JsonlLogger
from servicemate.memory import append_message, get_or_create_state


def _turn_json(
    intent: str,
    action: str | None = None,
    args: dict | None = None,
    needs_confirmation: bool = False,
    reply: str = "OK",
    thought: str = "Step reasoning",
) -> str:
    return json.dumps(
        {
            "thought": thought,
            "intent": intent,
            "action": action,
            "args": args or {},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": needs_confirmation,
            "reply": reply,
        }
    )


class Milestone4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.tmp_dir.name)
        self.db_path = self.base_path / "test_m4.db"
        self.log_path = self.base_path / "executions.jsonl"
        self.logger = JsonlLogger(self.log_path)
        self.conn = get_connection(self.db_path)
        init_db(self.conn)
        seed_db(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp_dir.cleanup()

    def test_router_bypasses_agent_for_static_faq_and_saves_tokens(self) -> None:
        mock = MockLLMClient(
            responses=[_turn_json("faq", reply="Office hours are 08:00 to 20:00.")],
            logger=self.logger,
        )
        routed_agent = ServiceMateAgent(self.conn, mock, logger=self.logger, enable_router=True)
        res_fast = routed_agent.run_turn("C001", "s-faq-1", "What are the office hours?")
        self.assertEqual(res_fast.pattern_used, "direct_faq_no_agent")
        self.assertEqual(res_fast.total_prompt_tokens, 0)
        self.assertEqual(len(mock.calls), 0)

        unrouted_agent = ServiceMateAgent(self.conn, mock, logger=self.logger, enable_router=False)
        res_llm = unrouted_agent.run_turn("C001", "s-faq-2", "What are the office hours?")
        self.assertEqual(res_llm.pattern_used, "react_agent")
        self.assertGreater(res_llm.total_prompt_tokens, 0)
        self.assertEqual(len(mock.calls), 1)

    def test_multistep_react_check_book_confirm_survives_restart(self) -> None:
        mock = MockLLMClient(
            responses=[
                _turn_json(
                    "facility_action",
                    "check_room_availability",
                    {"booking_date": "2026-12-22", "start_time": "10:00", "end_time": "11:00", "min_capacity": 6},
                    reply="Checking rooms.",
                ),
                _turn_json(
                    "facility_action",
                    "book_room",
                    {
                        "room_id": "R202",
                        "booking_date": "2026-12-22",
                        "start_time": "10:00",
                        "end_time": "11:00",
                        "purpose": "Quarterly sync",
                        "attendees": 6,
                    },
                    needs_confirmation=True,
                    reply="Please confirm booking R202.",
                ),
            ],
            logger=self.logger,
        )
        agent = ServiceMateAgent(self.conn, mock, logger=self.logger)
        turn1 = agent.run_turn(
            "C001",
            "s-book-1",
            "Check available rooms on 2026-12-22 10:00-11:00 for 6 people and book one for Quarterly sync.",
            session_date="2026-12-11",
        )
        self.assertEqual(turn1.pattern_used, "react_agent")
        self.assertEqual(turn1.stopping_reason, "awaiting_confirmation")
        self.assertIsNotNone(turn1.pending_confirmation_id)
        self.assertEqual(len(turn1.lifecycle), 4)  # 2 understand_plan + 2 act_observe

        # Simulate full process restart before confirmation
        self.conn.close()
        self.conn = get_connection(self.db_path)
        restarted_agent = ServiceMateAgent(self.conn, MockLLMClient(logger=self.logger), logger=self.logger)

        turn2 = restarted_agent.run_turn("C001", "s-book-1", "yes, confirm", session_date="2026-12-11")
        self.assertEqual(turn2.stopping_reason, "confirmed_executed")
        self.assertIn("Verified:", turn2.reply)
        self.assertEqual(turn2.verified_actions, ["book_room"])

        # Verify persisted in SQLite
        row = self.conn.execute(
            "SELECT * FROM room_bookings WHERE customer_id = 'C001' AND booking_date = '2026-12-22' AND room_id = 'R202'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["status"], "confirmed")

    def test_react_adapts_on_tool_failure_and_blocks_duplicate_failed_call(self) -> None:
        # BK-1001 already occupies R101 on 2026-12-15 10:00-11:00.
        # LLM tries R101, tries identical R101 again (blocked by guard), then adapts to R201.
        r101_args = {
            "room_id": "R101",
            "booking_date": "2026-12-15",
            "start_time": "10:00",
            "end_time": "11:00",
            "purpose": "Team sync",
            "attendees": 2,
        }
        r201_args = {
            "room_id": "R201",
            "booking_date": "2026-12-15",
            "start_time": "10:00",
            "end_time": "11:00",
            "purpose": "Team sync",
            "attendees": 2,
        }
        mock = MockLLMClient(
            responses=[
                _turn_json("facility_action", "book_room", r101_args, needs_confirmation=True),
                _turn_json("facility_action", "book_room", r101_args, needs_confirmation=True),
                _turn_json("facility_action", "book_room", r201_args, needs_confirmation=True),
            ],
            logger=self.logger,
        )
        agent = ServiceMateAgent(self.conn, mock, logger=self.logger, max_steps=5)
        res = agent.run_turn("C003", "s-adapt", "Book a room on 2026-12-15 10:00-11:00 for Team sync.")
        self.assertEqual(res.stopping_reason, "awaiting_confirmation")
        self.assertTrue(any("Blocked duplicate failed tool call" in step.detail for step in res.lifecycle))
        self.assertIn("R201", res.reply)

    def test_react_vs_baseline_on_multistep_task(self) -> None:
        # Multi-step ask: check rooms -> book smallest available
        step1_resp = _turn_json(
            "facility_action",
            "check_room_availability",
            {"booking_date": "2026-12-23", "start_time": "14:00", "end_time": "15:00", "min_capacity": 6},
        )
        step2_resp = _turn_json(
            "facility_action",
            "book_room",
            {
                "room_id": "R202",
                "booking_date": "2026-12-23",
                "start_time": "14:00",
                "end_time": "15:00",
                "purpose": "Design review",
                "attendees": 6,
            },
            needs_confirmation=True,
        )

        baseline_mock = MockLLMClient(responses=[step1_resp], logger=self.logger)
        baseline_agent = ServiceMateAgent(self.conn, baseline_mock, logger=self.logger)
        base_res = baseline_agent.run_baseline_turn(
            "C001", "s-base", "Check free rooms on 2026-12-23 14:00-15:00 for 6 and book one."
        )
        self.assertEqual(base_res.pattern_used, "baseline_single_pass")
        self.assertIsNone(base_res.pending_confirmation_id)  # Baseline stopped after availability check

        react_mock = MockLLMClient(responses=[step1_resp, step2_resp], logger=self.logger)
        react_agent = ServiceMateAgent(self.conn, react_mock, logger=self.logger)
        react_res = react_agent.run_turn(
            "C001", "s-react", "Check free rooms on 2026-12-23 14:00-15:00 for 6 and book one."
        )
        self.assertEqual(react_res.pattern_used, "react_agent")
        self.assertIsNotNone(react_res.pending_confirmation_id)  # ReAct progressed to booking confirmation

    def test_preference_consent_what_do_you_remember_and_forget_flow(self) -> None:
        agent = ServiceMateAgent(self.conn, MockLLMClient(logger=self.logger), logger=self.logger)
        ask = agent.run_turn("C001", "s-mem", "Remember I prefer quiet Block B rooms.", session_date="2026-12-01")
        self.assertEqual(ask.stopping_reason, "consent_requested")

        # Approve consent
        saved = agent.run_turn("C001", "s-mem", "yes", session_date="2026-12-01")
        self.assertEqual(saved.stopping_reason, "consent_resolved")

        # Restart and ask in new session
        self.conn.close()
        self.conn = get_connection(self.db_path)
        agent2 = ServiceMateAgent(self.conn, MockLLMClient(logger=self.logger), logger=self.logger)
        mem_q = agent2.run_turn("C001", "s-mem-2", "What do you remember about me?", session_date="2026-12-05")
        self.assertIn("Block B", mem_q.reply)

        # Forget and verify after restart
        fg = agent2.run_turn("C001", "s-mem-2", "Forget user_preference", session_date="2026-12-05")
        self.assertEqual(fg.stopping_reason, "memory_forgotten")

        self.conn.close()
        self.conn = get_connection(self.db_path)
        agent3 = ServiceMateAgent(self.conn, MockLLMClient(logger=self.logger), logger=self.logger)
        mem_after = agent3.run_turn("C001", "s-mem-3", "What do you remember about me?", session_date="2026-12-10")
        self.assertIn("do not have any saved long-term memories", mem_after.reply)

    def test_react_surfaces_v01_trim_decisions_when_history_overflows(self) -> None:
        get_or_create_state(self.conn, "s-trim", "C001", session_date="2026-12-11")
        for i in range(6):
            append_message(self.conn, "s-trim", "C001", "user", f"Long historical query {i}: " + ("facilities " * 140))
            append_message(self.conn, "s-trim", "C001", "assistant", f"Long historical reply {i}: " + ("details " * 140))

        mock = MockLLMClient(
            responses=[_turn_json("final_answer", reply="Here are your current office options.")],
            logger=self.logger,
        )
        agent = ServiceMateAgent(self.conn, mock, logger=self.logger)
        res = agent.run_turn("C001", "s-trim", "Can you clarify the next step?", session_date="2026-12-11")
        self.assertTrue(res.trimmed_any_step)
        self.assertGreater(len(res.trim_decisions), 0)
        self.assertIsNotNone(res.last_budget)
        self.assertLessEqual(res.last_budget.total_input_tokens, 2600)


if __name__ == "__main__":
    unittest.main()
