import unittest

from scheduling_probe import make_prompt, parse_metrics, percentile, summarize


class SchedulingProbeTests(unittest.TestCase):
    def test_parses_only_selected_engine_and_named_metrics(self):
        text = """# HELP vllm:num_requests_running running
vllm:num_requests_running{engine="1",model_name="model"} 9
vllm:num_requests_running{engine="0",model_name="model"} 2
vllm:unrelated{engine="0"} 8
"""
        self.assertEqual(
            parse_metrics(text, {"vllm:num_requests_running"}, "0"),
            {"vllm:num_requests_running": 2.0},
        )

    def test_reports_missing_and_ambiguous_metrics(self):
        with self.assertRaisesRegex(ValueError, "missing metrics"):
            parse_metrics("", {"vllm:num_requests_running"}, "0")
        text = """vllm:metric{engine="0",model_name="a"} 1
vllm:metric{engine="0",model_name="b"} 2"""
        with self.assertRaisesRegex(ValueError, "multiple samples"):
            parse_metrics(text, {"vllm:metric"}, "0")

    def test_percentile_interpolates_and_handles_empty(self):
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(summarize([10, 20, 30])["mean"], 20)
        self.assertAlmostEqual(percentile([30, 10, 20], 0.95), 29)

    def test_prompts_are_unique_but_repeat_the_same_payload(self):
        first = make_prompt(2, "run", 1)
        second = make_prompt(2, "run", 2)
        self.assertNotEqual(first, second)
        self.assertEqual(first.split(". ", 1)[1], second.split(". ", 1)[1])
        self.assertEqual(first.split(". ", 1)[1].count("A database index"), 2)


if __name__ == "__main__":
    unittest.main()
