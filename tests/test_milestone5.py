"""Unit and integration tests for Milestone 5 (Interactive CLI)."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servicemate.cli import run_cli_session
from servicemate.db import get_connection, init_db, seed_db
from servicemate.memory import append_message, get_or_create_state


class Milestone5Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.tmp_dir.name)
        self.db_path = str(self.base_path / "test_m5.db")
        self.log_path = str(self.base_path / "executions.jsonl")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_cli_interactive_booking_confirmation_and_state(self) -> None:
        inputs = io.StringIO(
            "\n".join(
                [
                    "What are the office hours?",
                    "Book R201 on 2026-12-24 10:00-11:00",
                    "yes",
                    ":state",
                    ":quit",
                ]
            )
            + "\n"
        )
        outputs = io.StringIO()
        code = run_cli_session(
            customer_id="C001",
            session_id="cli-test-1",
            session_date="2026-12-11",
            use_mock=True,
            db_path=self.db_path,
            log_path=self.log_path,
            in_stream=inputs,
            out_stream=outputs,
        )
        self.assertEqual(code, 0)
        text = outputs.getvalue()
        self.assertIn("08:00 to 20:00", text)
        self.assertIn("Confirmation required", text)
        self.assertIn("Verified: Room R201 booked", text)
        self.assertIn("2026-12-24", text)

    def test_cli_displays_v01_trimming_decisions_on_overflow(self) -> None:
        conn = get_connection(self.db_path)
        init_db(conn)
        seed_db(conn)
        get_or_create_state(conn, "cli-trim", "C001", session_date="2026-12-11")
        for i in range(6):
            append_message(conn, "cli-trim", "C001", "user", f"Turn {i}: " + ("facilities " * 140))
            append_message(conn, "cli-trim", "C001", "assistant", f"Reply {i}: " + ("rooms " * 140))
        conn.close()

        inputs = io.StringIO("Show my requests\n:quit\n")
        outputs = io.StringIO()
        code = run_cli_session(
            customer_id="C001",
            session_id="cli-trim",
            session_date="2026-12-11",
            use_mock=True,
            db_path=self.db_path,
            log_path=self.log_path,
            in_stream=inputs,
            out_stream=outputs,
        )
        self.assertEqual(code, 0)
        text = outputs.getvalue()
        self.assertIn("V01 Trimming Decisions", text)
        self.assertIn("Cut oldest history turn", text)


if __name__ == "__main__":
    unittest.main()
