"""Unit and integration tests for Milestone 2 (Prompting, LLM Client, Validation & Recovery)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servicemate.llm_client import (
    GenerationConfig,
    MockLLMClient,
    OpenAICompatibleClient,
    estimate_messages_tokens,
    estimate_tokens,
)
from servicemate.logger import JsonlLogger
from servicemate.structured_output import (
    OutputValidationError,
    build_prompt_messages,
    generation_config_for_turn,
    load_system_prompt,
    request_structured_output_with_recovery,
    validate_agent_output,
)


class Milestone2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp_dir.name) / "executions.jsonl"
        self.logger = JsonlLogger(self.log_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_system_prompts_load_and_strategies_build_messages(self) -> None:
        p1 = load_system_prompt("v1")
        p2 = load_system_prompt("v2")
        self.assertIn("Office Facilities Desk", p1)
        self.assertIn("08:00-20:00", p2)
        with self.assertRaises(FileNotFoundError):
            load_system_prompt("v99")

        zero = build_prompt_messages(p2, "Check rooms tomorrow", strategy="zero_shot")
        few = build_prompt_messages(p2, "Check rooms tomorrow", strategy="few_shot")
        sbs = build_prompt_messages(p2, "Check rooms tomorrow", strategy="step_by_step")

        self.assertEqual(len(zero), 2)
        self.assertGreater(len(few), len(zero))
        self.assertIn("Think step by step", sbs[0]["content"])
        self.assertGreater(estimate_messages_tokens(few), estimate_messages_tokens(zero))
        self.assertGreater(estimate_tokens("hello world"), 0)

    def test_generation_configs_and_reserve_cap(self) -> None:
        ext = generation_config_for_turn("extraction")
        rep = generation_config_for_turn("reply")
        self.assertEqual(ext.temperature, 0.0)
        self.assertEqual(rep.temperature, 0.2)

        client = MockLLMClient(logger=self.logger)
        client.chat(
            [{"role": "user", "content": "hi"}],
            gen_config=GenerationConfig(temperature=0.1, max_tokens=900, reasoning_effort="minimal"),
            response_reserve_tokens=400,
        )
        self.assertEqual(client.calls[0]["gen_config"].max_tokens, 400)
        self.assertEqual(client.calls[0]["gen_config"].reasoning_effort, "minimal")

    def test_validate_agent_output_accepts_fenced_json_and_enforces_rules(self) -> None:
        fenced = """Here is the plan:
```json
{
  "thought": "Customer wants to book R201 with all details present.",
  "intent": "facility_action",
  "action": "book_room",
  "args": {
    "room_id": "R201",
    "booking_date": "2026-12-20",
    "start_time": "10:00",
    "end_time": "11:00",
    "purpose": "Design sync",
    "attendees": 4
  },
  "missing_fields": [],
  "secondary_requests": [],
  "needs_confirmation": true,
  "reply": "Please confirm booking R201 on 2026-12-20 from 10:00 to 11:00 for Design sync."
}
```"""
        parsed = validate_agent_output(fenced)
        self.assertEqual(parsed.intent, "facility_action")
        self.assertEqual(parsed.action, "book_room")
        self.assertTrue(parsed.needs_confirmation)

        # Reject mutating action without needs_confirmation=true
        no_confirm = json.dumps({
            "thought": "Booking directly",
            "intent": "facility_action",
            "action": "book_room",
            "args": {
                "room_id": "R201",
                "booking_date": "2026-12-20",
                "start_time": "10:00",
                "end_time": "11:00",
                "purpose": "Sync",
            },
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "Booked.",
        })
        with self.assertRaises(OutputValidationError):
            validate_agent_output(no_confirm)

        # Reject booking outside 08:00-20:00 office hours
        early = json.dumps({
            "thought": "Early booking",
            "intent": "facility_action",
            "action": "book_room",
            "args": {
                "room_id": "R201",
                "booking_date": "2026-12-20",
                "start_time": "06:30",
                "end_time": "07:30",
                "purpose": "Early sync",
            },
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": True,
            "reply": "Please confirm.",
        })
        with self.assertRaises(OutputValidationError):
            validate_agent_output(early)

        # Reject missing required args
        missing_arg = json.dumps({
            "thought": "Missing purpose",
            "intent": "facility_action",
            "action": "book_room",
            "args": {
                "room_id": "R201",
                "booking_date": "2026-12-20",
                "start_time": "10:00",
                "end_time": "11:00",
            },
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": True,
            "reply": "Confirm?",
        })
        with self.assertRaises(OutputValidationError):
            validate_agent_output(missing_arg)

    def test_recovery_succeeds_after_initial_invalid_json(self) -> None:
        bad_first = "Sure, I can help with that! {not valid json"
        good_second = json.dumps({
            "thought": "Need date and time from customer.",
            "intent": "clarify",
            "action": None,
            "args": {},
            "missing_fields": ["booking_date", "start_time", "end_time"],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "What date and start/end time would you like to check?",
        })
        client = MockLLMClient(responses=[bad_first, good_second], logger=self.logger)
        msgs = build_prompt_messages(load_system_prompt("v2"), "Book a meeting room")
        res = request_structured_output_with_recovery(
            client, msgs, max_retries=1, logger=self.logger, redact_terms=["Aarav Mehta"]
        )
        self.assertTrue(res.valid)
        self.assertTrue(res.recovered)
        self.assertEqual(res.attempts, 2)
        self.assertEqual(res.output.intent, "clarify")

        log_lines = [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()]
        event_types = [entry["event_type"] for entry in log_lines]
        self.assertEqual(event_types, ["llm_call", "llm_call", "output_validation"])

    def test_recovery_exhausted_returns_safe_fallback(self) -> None:
        client = MockLLMClient(responses=["not json 1", "not json 2"], logger=self.logger)
        msgs = build_prompt_messages(load_system_prompt("v2"), "Raise AC ticket")
        res = request_structured_output_with_recovery(client, msgs, max_retries=1, logger=self.logger)
        self.assertFalse(res.valid)
        self.assertFalse(res.recovered)
        self.assertEqual(res.attempts, 2)
        self.assertEqual(res.output.intent, "clarify")
        self.assertIsNone(res.output.action)

    def test_openai_compatible_client_missing_key_fails_safely(self) -> None:
        client = OpenAICompatibleClient(
            base_url="https://api.groq.com/openai/v1",
            api_key="",
            default_model="llama-3.1-8b-instant",
            logger=self.logger,
        )
        resp = client.chat([{"role": "user", "content": "hello"}])
        self.assertFalse(resp.ok)
        self.assertIn("Missing LLM_API_KEY", resp.error or "")


if __name__ == "__main__":
    unittest.main()
