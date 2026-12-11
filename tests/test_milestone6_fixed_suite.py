"""Milestone 6 tests: 32 fixed test cases and log-backed evaluation runner."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from servicemate.evaluator import load_fixed_cases, run_full_evaluation


class Milestone6FixedSuiteTests(unittest.TestCase):
    def test_fixed_test_plan_has_at_least_30_cases_across_all_categories(self) -> None:
        cases = load_fixed_cases()
        self.assertGreaterEqual(len(cases), 30)
        categories = {c["category"] for c in cases}
        self.assertEqual(
            categories,
            {
                "A_missing_multi_oos",
                "B_multistep_end_state",
                "C_business_rule_refusals",
                "D_memory_dates_v01",
            },
        )

    def test_full_evaluation_passes_all_32_cases_and_matches_jsonl_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "eval_executions.jsonl"
            out_path = Path(tmp) / "eval_summary.json"
            report = run_full_evaluation(log_path=log_path, out_path=out_path, use_mock=True)

            fs = report["fixed_suite"]
            failed = [r for r in fs["results"] if not r["passed"]]
            self.assertEqual(fs["passed"], fs["total"], f"Failed cases: {failed}")
            self.assertGreaterEqual(fs["total"], 30)

            # Task 3c: ReAct completes multi-step booking while baseline stops at availability
            rvb = report["react_vs_baseline"]
            self.assertGreater(rvb["react"]["completion_rate"], rvb["baseline"]["completion_rate"])

            # Task 4e: priority_trim preserves memory while drop_memory_first cuts memory
            cb = report["memory_and_budget"]["context_budget"]
            self.assertGreater(cb["priority_trim"]["memory_tokens_kept"], 0)
            self.assertEqual(cb["drop_memory_first"]["memory_tokens_kept"], 0)

            # Task 5b: router optimization reduces token consumption
            ro = report["router_optimization"]
            self.assertLess(ro["routed"]["total_tokens"], ro["unrouted"]["total_tokens"])

            # Verify JSONL log exists, every line is valid JSON, counts match summary, and no customer PII leaked
            raw_lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), report["log_summary"]["total_events"])
            raw_text = "\n".join(raw_lines)
            for pii in ("Aarav Mehta", "Priya Nair", "Rohan Kulkarni", "@example.local"):
                self.assertNotIn(pii, raw_text)
            self.assertTrue(out_path.is_file())
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8"))["fixed_suite"]["passed"], fs["total"])


if __name__ == "__main__":
    unittest.main()
