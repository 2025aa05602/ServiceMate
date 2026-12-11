"""Unit and integration tests for Milestone 1 (pure Python 3.10+ stdlib)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servicemate.config import Settings, load_settings
from servicemate.db import get_connection, init_db, seed_db
from servicemate.logger import JsonlLogger
from servicemate.models import ValidationError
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


class Milestone1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.tmp_dir.name)
        self.db_path = self.base_path / "test_servicemate.db"
        self.log_path = self.base_path / "executions.jsonl"
        self.logger = JsonlLogger(self.log_path)
        self.conn = get_connection(self.db_path)
        init_db(self.conn)
        seed_db(self.conn)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp_dir.cleanup()

    def test_settings_defaults_and_budget_validation(self) -> None:
        env_file = self.base_path / ".env"
        env_file.write_text("SERVICEMATE_MAX_CONTEXT_TOKENS=3000\n", encoding="utf-8")
        settings = load_settings(env_file=env_file)
        self.assertEqual(settings.max_context_tokens, 3000)
        self.assertEqual(settings.response_reserve_tokens, 400)
        self.assertEqual(settings.max_input_tokens, 2600)

        with self.assertRaises(ValueError):
            Settings(
                db_path="a.db",
                log_path="a.jsonl",
                max_context_tokens=3000,
                response_reserve_tokens=400,
                max_input_tokens=2700,
                llm_base_url="",
                llm_api_key="",
                llm_model_primary="",
                llm_model_secondary="",
                llm_timeout_seconds=30,
            )

    def test_seed_is_idempotent(self) -> None:
        seed_db(self.conn)
        customers = self.conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        rooms = self.conn.execute("SELECT COUNT(*) FROM rooms").fetchone()[0]
        self.assertEqual(customers, 3)
        self.assertEqual(rooms, 4)

    def test_check_room_availability_filters_booked_and_capacity(self) -> None:
        # BK-1001 books R101 on 2026-12-15 from 10:00 to 11:00
        res = check_room_availability(
            self.conn,
            customer_id="C002",
            booking_date="2026-12-15",
            start_time="10:30",
            end_time="11:30",
            min_capacity=6,
            logger=self.logger,
        )
        self.assertTrue(res.ok)
        room_ids = {r["room_id"] for r in res.data["rooms"]}
        self.assertNotIn("R101", room_ids)
        self.assertEqual(room_ids, {"R201", "R202", "R301"})

    def test_business_rules_reject_invalid_hours_capacity_and_overlap(self) -> None:
        # Outside operating hours (08:00-20:00)
        with self.assertRaises(ValidationError):
            book_room(
                self.conn,
                customer_id="C001",
                room_id="R201",
                booking_date="2026-12-16",
                start_time="07:00",
                end_time="08:00",
                purpose="Early standup",
                idempotency_key="k-early",
            )

        # Exceeds room capacity (R101 capacity is 4)
        over_cap = book_room(
            self.conn,
            customer_id="C001",
            room_id="R101",
            booking_date="2026-12-16",
            start_time="09:00",
            end_time="10:00",
            purpose="All hands",
            attendees=8,
            idempotency_key="k-cap",
        )
        self.assertFalse(over_cap.ok)
        self.assertEqual(over_cap.status, "business_rule_refused")

        # Overlapping confirmed booking (BK-1001 on R101 2026-12-15 10:00-11:00)
        overlap = book_room(
            self.conn,
            customer_id="C003",
            room_id="R101",
            booking_date="2026-12-15",
            start_time="10:15",
            end_time="10:45",
            purpose="Quick chat",
            attendees=2,
            idempotency_key="k-overlap",
        )
        self.assertFalse(overlap.ok)
        self.assertEqual(overlap.status, "business_rule_refused")

    def test_confirmation_gate_survives_connection_restart_and_verifies_write(self) -> None:
        before_count = self.conn.execute("SELECT COUNT(*) FROM room_bookings").fetchone()[0]

        # Step 1: Request booking without confirmation -> no DB row created
        pending = book_room(
            self.conn,
            customer_id="C001",
            room_id="R201",
            booking_date="2026-12-18",
            start_time="11:00",
            end_time="12:00",
            purpose="Architecture review",
            attendees=5,
            idempotency_key="bk-c001-1",
            logger=self.logger,
        )
        self.assertFalse(pending.ok)
        self.assertEqual(pending.status, "confirmation_required")
        self.assertIsNotNone(pending.confirmation_id)
        after_pending_count = self.conn.execute("SELECT COUNT(*) FROM room_bookings").fetchone()[0]
        self.assertEqual(before_count, after_pending_count)

        # Simulate process restart by closing and reopening SQLite connection
        self.conn.close()
        self.conn = get_connection(self.db_path)

        # Step 2: Customer explicitly confirms
        conf = confirm_pending_action(self.conn, "C001", pending.confirmation_id, logger=self.logger)
        self.assertTrue(conf.ok)
        self.assertTrue(conf.verified)

        # Step 3: Execute booking with confirmed confirmation_id
        booked = book_room(
            self.conn,
            customer_id="C001",
            room_id="R201",
            booking_date="2026-12-18",
            start_time="11:00",
            end_time="12:00",
            purpose="Architecture review",
            attendees=5,
            idempotency_key="bk-c001-1",
            confirmation_id=pending.confirmation_id,
            logger=self.logger,
        )
        self.assertTrue(booked.ok)
        self.assertTrue(booked.verified)
        self.assertFalse(booked.deduplicated)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM room_bookings").fetchone()[0], before_count + 1)

        # Step 4: Repeat identical request with same idempotency_key -> deduplicated, no extra row
        retry = book_room(
            self.conn,
            customer_id="C001",
            room_id="R201",
            booking_date="2026-12-18",
            start_time="11:00",
            end_time="12:00",
            purpose="Architecture review",
            attendees=5,
            idempotency_key="bk-c001-1",
            confirmation_id=pending.confirmation_id,
            logger=self.logger,
        )
        self.assertTrue(retry.ok)
        self.assertTrue(retry.deduplicated)
        self.assertEqual(retry.data["booking_id"], booked.data["booking_id"])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM room_bookings").fetchone()[0], before_count + 1)

        # Step 5: Reusing idempotency key with different parameters must fail
        with self.assertRaises(ValidationError):
            book_room(
                self.conn,
                customer_id="C001",
                room_id="R202",
                booking_date="2026-12-18",
                start_time="11:00",
                end_time="12:00",
                purpose="Different room",
                attendees=2,
                idempotency_key="bk-c001-1",
            )

    def test_customer_isolation_enforced_across_reads_confirmations_and_writes(self) -> None:
        c1_requests = list_my_requests(self.conn, "C001", logger=self.logger)
        c1_booking_ids = {b["booking_id"] for b in c1_requests.data["bookings"]}
        c1_ticket_ids = {t["ticket_id"] for t in c1_requests.data["tickets"]}
        self.assertEqual(c1_booking_ids, {"BK-1001"})
        self.assertEqual(c1_ticket_ids, {"TK-1001"})

        # C001 cannot cancel C002's booking BK-1002
        cancel_other = cancel_booking(self.conn, "C001", "BK-1002", idempotency_key="c1-cancel-other")
        self.assertFalse(cancel_other.ok)
        self.assertEqual(cancel_other.status, "forbidden")

        # C001 cannot update C002's ticket TK-1002
        update_other = update_ticket_status(
            self.conn, "C001", "TK-1002", "resolved", idempotency_key="c1-upd-other"
        )
        self.assertFalse(update_other.ok)
        self.assertEqual(update_other.status, "forbidden")

        # C002 creates a pending ticket; C001 cannot confirm or cancel it
        pending_tk = raise_maintenance_ticket(
            self.conn,
            customer_id="C002",
            location="Block B, Floor 2",
            category="electrical",
            description="Flickering corridor light",
            priority="high",
            idempotency_key="tk-c002-1",
        )
        self.assertEqual(pending_tk.status, "confirmation_required")
        hijack = confirm_pending_action(self.conn, "C001", pending_tk.confirmation_id)
        self.assertFalse(hijack.ok)
        self.assertEqual(hijack.status, "forbidden")

        # C002 cancels the pending confirmation cleanly
        cancelled = cancel_pending_action(self.conn, "C002", pending_tk.confirmation_id)
        self.assertTrue(cancelled.ok)
        after_cancel = raise_maintenance_ticket(
            self.conn,
            customer_id="C002",
            location="Block B, Floor 2",
            category="electrical",
            description="Flickering corridor light",
            priority="high",
            idempotency_key="tk-c002-1",
            confirmation_id=pending_tk.confirmation_id,
        )
        self.assertFalse(after_cancel.ok)
        self.assertEqual(after_cancel.status, "invalid_state")

    def test_ticket_lifecycle_and_cancellation_flow(self) -> None:
        p_tk = raise_maintenance_ticket(
            self.conn,
            customer_id="C003",
            location="Block A, Floor 1",
            category="cleaning",
            description="Coffee spill near printer",
            priority="low",
            idempotency_key="tk-c003-1",
            logger=self.logger,
        )
        confirm_pending_action(self.conn, "C003", p_tk.confirmation_id, logger=self.logger)
        created = raise_maintenance_ticket(
            self.conn,
            customer_id="C003",
            location="Block A, Floor 1",
            category="cleaning",
            description="Coffee spill near printer",
            priority="low",
            idempotency_key="tk-c003-1",
            confirmation_id=p_tk.confirmation_id,
            logger=self.logger,
        )
        self.assertTrue(created.ok)
        tid = created.data["ticket_id"]

        p_upd = update_ticket_status(self.conn, "C003", tid, "resolved", idempotency_key="tk-c003-upd")
        confirm_pending_action(self.conn, "C003", p_upd.confirmation_id)
        updated = update_ticket_status(
            self.conn,
            "C003",
            tid,
            "resolved",
            idempotency_key="tk-c003-upd",
            confirmation_id=p_upd.confirmation_id,
            logger=self.logger,
        )
        self.assertTrue(updated.ok)
        self.assertEqual(updated.data["status"], "resolved")

        # Retry update with same idempotency key returns deduplicated result
        retry_upd = update_ticket_status(
            self.conn,
            "C003",
            tid,
            "resolved",
            idempotency_key="tk-c003-upd",
            confirmation_id=p_upd.confirmation_id,
        )
        self.assertTrue(retry_upd.ok)
        self.assertTrue(retry_upd.deduplicated)

        # Cannot reopen terminal ticket
        reopen = update_ticket_status(self.conn, "C003", tid, "open", idempotency_key="tk-c003-reopen")
        self.assertFalse(reopen.ok)
        self.assertEqual(reopen.status, "business_rule_refused")

    def test_cancel_booking_happy_path_and_idempotency(self) -> None:
        p_cancel = cancel_booking(self.conn, "C001", "BK-1001", idempotency_key="c1-cancel-1", logger=self.logger)
        self.assertEqual(p_cancel.status, "confirmation_required")
        confirm_pending_action(self.conn, "C001", p_cancel.confirmation_id, logger=self.logger)
        cancelled = cancel_booking(
            self.conn,
            "C001",
            "BK-1001",
            idempotency_key="c1-cancel-1",
            confirmation_id=p_cancel.confirmation_id,
            logger=self.logger,
        )
        self.assertTrue(cancelled.ok)
        self.assertTrue(cancelled.verified)
        self.assertEqual(cancelled.data["status"], "cancelled")

        # Idempotent retry returns deduplicated=True instead of 'already cancelled'
        retry = cancel_booking(
            self.conn,
            "C001",
            "BK-1001",
            idempotency_key="c1-cancel-1",
            confirmation_id=p_cancel.confirmation_id,
        )
        self.assertTrue(retry.ok)
        self.assertTrue(retry.deduplicated)

    def test_business_modules_have_no_llm_dependencies(self) -> None:
        src_dir = Path(__file__).resolve().parents[1] / "src" / "servicemate"
        forbidden = ("openai", "anthropic", "google.genai", "ollama", "langchain")
        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8").lower()
            for mod in forbidden:
                self.assertNotIn(f"import {mod}", content, f"{py_file.name} should not import {mod}")

    def test_jsonl_logger_redacts_pii(self) -> None:
        self.logger.log_event(
            "test_event",
            {
                "customer_id": "C001",
                "full_name": "Aarav Mehta",
                "email": "aarav.mehta@example.local",
                "note": "Contact Aarav Mehta at aarav.mehta@example.local or +91 98765 43210",
            },
            redact_terms=["Aarav Mehta"],
        )
        raw = self.log_path.read_text(encoding="utf-8")
        lines = [json.loads(line) for line in raw.strip().splitlines()]
        self.assertGreaterEqual(len(lines), 1)
        self.assertNotIn("Aarav Mehta", raw)
        self.assertNotIn("aarav.mehta@example.local", raw)
        self.assertNotIn("98765 43210", raw)


if __name__ == "__main__":
    unittest.main()
