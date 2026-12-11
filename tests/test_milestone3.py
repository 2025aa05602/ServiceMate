"""Unit and integration tests for Milestone 3 (State, Memory & V01 Context Budget)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servicemate.context_budget import enforce_context_budget
from servicemate.db import get_connection, init_db, seed_db
from servicemate.logger import JsonlLogger
from servicemate.memory import (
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
from servicemate.models import ValidationError
from servicemate.structured_output import load_system_prompt


class Milestone3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.tmp_dir.name)
        self.db_path = self.base_path / "test_m3.db"
        self.log_path = self.base_path / "executions.jsonl"
        self.logger = JsonlLogger(self.log_path)
        self.conn = get_connection(self.db_path)
        init_db(self.conn)
        seed_db(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp_dir.cleanup()

    def test_conversation_state_persists_across_restart_and_isolates_customers(self) -> None:
        state = get_or_create_state(self.conn, "sess-1", "C001", session_date="2026-12-01")
        state.active_intent = "book_room"
        state.slots = {"booking_date": "2026-12-18", "room_id": "R201"}
        state.pending_secondary = ["raise_maintenance_ticket"]
        save_state(self.conn, state)

        # Customer C002 cannot hijack C001's session
        with self.assertRaises(ValidationError):
            get_or_create_state(self.conn, "sess-1", "C002")

        # Reconnect simulating restart
        self.conn.close()
        self.conn = get_connection(self.db_path)
        reloaded = get_or_create_state(self.conn, "sess-1", "C001")
        self.assertEqual(reloaded.active_intent, "book_room")
        self.assertEqual(reloaded.slots["room_id"], "R201")
        self.assertIn("pending_secondary", format_state_summary(reloaded))

    def test_short_term_history_strategies_comparison(self) -> None:
        get_or_create_state(self.conn, "sess-st", "C001", session_date="2026-12-01")
        for i in range(1, 7):
            append_message(self.conn, "sess-st", "C001", "user", f"Turn {i}: check Block A room availability for team sync.")
            append_message(self.conn, "sess-st", "C001", "assistant", f"Turn {i}: Checked rooms for Block A.")

        win_msgs, win_meta = get_short_term_history(
            self.conn, "sess-st", "C001", strategy="sliding_window", window_turns=2
        )
        sum_msgs, sum_meta = get_short_term_history(
            self.conn, "sess-st", "C001", strategy="token_capped_summary"
        )
        self.assertEqual(len(win_msgs), 4)
        self.assertEqual(win_meta["forgotten_messages"], 8)
        self.assertEqual(sum_meta["kept_messages"], 2)
        self.assertEqual(sum_meta["summarized_messages"], 10)
        self.assertTrue(sum_msgs[0]["content"].startswith("Earlier turns summary:"))

    def test_long_term_memory_three_sessions_update_forget_consent_and_privacy(self) -> None:
        # Preference requires consent
        with self.assertRaises(ValidationError):
            save_memory(
                self.conn,
                customer_id="C001",
                memory_type="preference",
                mem_key="preferred_building",
                mem_value="Block A",
                session_date="2026-12-01",
                consent_given=False,
            )

        # Session 1 (2026-12-01): stage preference -> customer approves -> also save episodic event
        s1 = get_or_create_state(self.conn, "s1", "C001", session_date="2026-12-01")
        append_message(self.conn, "s1", "C001", "user", "Remember my preferred_building is Block A and I prefer quiet rooms.")
        stage_preference_consent(self.conn, s1, "preferred_building", "Block A")
        res = resolve_preference_consent(self.conn, s1, approved=True, logger=self.logger)
        self.assertTrue(res and res["saved"])
        save_memory(
            self.conn,
            customer_id="C001",
            memory_type="episodic",
            mem_key="last_hvac_issue",
            mem_value="Reported weak AC in Block A Floor 3 Desk 12",
            session_date="2026-12-01",
            salience=1.0,
            logger=self.logger,
        )
        # Separate customer C002 memory (must stay isolated)
        save_memory(
            self.conn,
            customer_id="C002",
            memory_type="preference",
            mem_key="preferred_building",
            mem_value="Block B",
            session_date="2026-12-01",
            consent_given=True,
        )

        # Fresh restart -> Session 2 (2026-12-05): update fact (Block A -> Block B)
        self.conn.close()
        self.conn = get_connection(self.db_path)
        s2 = get_or_create_state(self.conn, "s2", "C001", session_date="2026-12-05")
        s2.slots = {"preferred_building": "Block A"}
        save_state(self.conn, s2)
        upd = save_memory(
            self.conn,
            customer_id="C001",
            memory_type="preference",
            mem_key="preferred_building",
            mem_value="Block B",
            session_date="2026-12-05",
            salience=1.5,
            consent_given=True,
            logger=self.logger,
        )
        self.assertEqual(upd["action"], "replaced")

        # Retrieval comparison (hybrid vs recency)
        hybrid = retrieve_memories(self.conn, "C001", query="AC cooling issue", strategy="hybrid")
        recency = retrieve_memories(self.conn, "C001", query="AC cooling issue", strategy="recency")
        self.assertEqual(hybrid[0]["mem_key"], "last_hvac_issue")
        self.assertEqual(recency[0]["mem_key"], "preferred_building")

        # Fresh restart -> Session 3 (2026-12-10): inspect & forget preferred_building everywhere
        self.conn.close()
        self.conn = get_connection(self.db_path)
        remembered_c1 = what_do_you_remember(self.conn, "C001")
        self.assertEqual({m["mem_key"]: m["mem_value"] for m in remembered_c1}["preferred_building"], "Block B")

        counts = forget_memory(self.conn, "C001", "preferred_building", logger=self.logger)
        self.assertEqual(counts["deleted_long_term"], 1)
        self.assertEqual(counts["deleted_messages"], 1)
        self.assertEqual(counts["scrubbed_states"], 1)

        # Restart again and verify forgotten fact does NOT return while C002 stays intact
        self.conn.close()
        self.conn = get_connection(self.db_path)
        c1_after = what_do_you_remember(self.conn, "C001")
        c2_after = what_do_you_remember(self.conn, "C002")
        self.assertEqual([m["mem_key"] for m in c1_after], ["last_hvac_issue"])
        self.assertEqual([m["mem_value"] for m in c2_after], ["Block B"])

        # Task 4d: verify personal preference values did NOT enter JSONL logs
        raw_log = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn("Block A", raw_log)
        self.assertNotIn("Block B", raw_log)
        self.assertNotIn("weak AC", raw_log)

    def test_context_budget_enforces_2600_input_limit_and_logs_trimming(self) -> None:
        sys_prompt = load_system_prompt("v2")
        long_history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}: " + ("room details " * 45)}
            for i in range(16)
        ]
        memories = [f"Memory {i}: preferred room setup and past floor notes " * 3 for i in range(6)]
        observations = ["Observed room R201 available 10:00-11:00; " + ("extra metadata " * 60)]

        res_priority = enforce_context_budget(
            system_prompt=sys_prompt,
            user_message="Book R201 at 10:00 tomorrow for Sprint Review.",
            state_summary="session_date=2026-12-15 | intent=book_room",
            memories=memories,
            history_messages=long_history,
            tool_observations=observations,
            strategy="priority_trim",
            logger=self.logger,
            customer_id="C001",
        )
        self.assertLessEqual(res_priority.total_input_tokens, 2600)
        self.assertEqual(res_priority.total_input_tokens + res_priority.response_reserve_tokens <= 3000, True)
        self.assertTrue(res_priority.trimmed)
        self.assertGreater(len(res_priority.trim_decisions), 0)
        # priority_trim keeps state and top memories while trimming history first
        joined_roles = "\n".join(m["content"] for m in res_priority.messages)
        self.assertIn("Active state:", joined_roles)
        self.assertIn("Customer memory:", joined_roles)

        res_drop_mem = enforce_context_budget(
            system_prompt=sys_prompt,
            user_message="Book R201 at 10:00 tomorrow for Sprint Review.",
            state_summary="session_date=2026-12-15 | intent=book_room",
            memories=memories,
            history_messages=long_history,
            tool_observations=observations,
            strategy="drop_memory_first",
        )
        self.assertLessEqual(res_drop_mem.total_input_tokens, 2600)
        self.assertTrue(any("memory" in d.lower() for d in res_drop_mem.trim_decisions))

        # Edge case: single huge user prompt > 4,000 tokens still stays <= 2,600 input tokens
        huge_user = "Please check conference room availability " * 500
        edge = enforce_context_budget(system_prompt=sys_prompt, user_message=huge_user)
        self.assertLessEqual(edge.total_input_tokens, 2600)
        self.assertTrue(edge.trimmed)
        self.assertTrue(any("Truncated oversized user message" in d for d in edge.trim_decisions))

        log_records = [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(r["event_type"] == "context_budget" and r["payload"]["trimmed"] for r in log_records))


if __name__ == "__main__":
    unittest.main()
