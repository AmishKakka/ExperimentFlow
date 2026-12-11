import unittest
from types import SimpleNamespace

from token_usage import (
    empty_usage,
    estimate_cost_usd,
    extract_genai_usage,
    extract_langchain_usage,
    format_usage_lines,
    merge_usage,
)


class TokenUsageTests(unittest.TestCase):
    def test_extract_genai_usage_includes_thinking_tokens(self):
        response = SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=1000,
                candidates_token_count=200,
                thoughts_token_count=300,
                total_token_count=1500,
            )
        )
        usage = extract_genai_usage(response, model="gemini-3.8-flash")
        self.assertEqual(usage["calls"], 1)
        self.assertEqual(usage["input_tokens"], 1000)
        self.assertEqual(usage["output_tokens"], 500)
        self.assertEqual(usage["thought_tokens"], 300)
        self.assertEqual(usage["total_tokens"], 1500)
        self.assertAlmostEqual(
            usage["cost_usd"],
            estimate_cost_usd(1000, 500, "gemini-3.8-flash"),
            places=6,
        )

    def test_extract_langchain_usage_sums_multiple_turns_without_double_counting(self):
        msg1 = SimpleNamespace(
            usage_metadata={
                "input_tokens": 500,
                "output_tokens": 100,
                "total_tokens": 600,
            }
        )
        msg2 = SimpleNamespace(
            usage_metadata={
                "input_tokens": 1500,
                "output_tokens": 400,
                "total_tokens": 1900,
                "output_token_details": {"reasoning": 150},
            }
        )
        tool_msg = SimpleNamespace(content="tool output")
        usage = extract_langchain_usage({"messages": [msg1, tool_msg, msg2]}, model="gemini-3.8-flash")
        self.assertEqual(usage["calls"], 2)
        self.assertEqual(usage["input_tokens"], 2000)
        self.assertEqual(usage["output_tokens"], 500)
        self.assertEqual(usage["thought_tokens"], 150)
        self.assertEqual(usage["total_tokens"], 2500)

    def test_merge_usage_accumulates_per_thread_and_formats(self):
        total = empty_usage("gemini-3.8-flash")
        total = merge_usage(total, {"calls": 1, "input_tokens": 100_000, "output_tokens": 10_000, "total_tokens": 110_000})
        total = merge_usage(total, {"calls": 2, "input_tokens": 50_000, "output_tokens": 5_000, "total_tokens": 55_000})
        self.assertEqual(total["calls"], 3)
        self.assertEqual(total["input_tokens"], 150_000)
        self.assertEqual(total["output_tokens"], 15_000)
        self.assertEqual(total["total_tokens"], 165_000)
        # 0.15M * $0.75 + 0.015M * $3.75 = $0.1125 + $0.05625 = $0.16875
        self.assertAlmostEqual(total["cost_usd"], 0.16875, places=6)
        lines = "\n".join(format_usage_lines(total, thread_id="experimentflow-123"))
        self.assertIn("experimentflow-123", lines)
        self.assertIn("$0.168750 USD", lines)


if __name__ == "__main__":
    unittest.main()
