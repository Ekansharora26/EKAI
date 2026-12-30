import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.run_benchmark import DEFAULT_DATASET, load_and_validate_dataset, run_benchmark


class TestBenchmarkFoundation(unittest.TestCase):
    def test_dataset_validates_with_32_scenarios(self) -> None:
        data = load_and_validate_dataset(DEFAULT_DATASET)
        self.assertEqual(len(data["scenarios"]), 32)
        ids = [s["id"] for s in data["scenarios"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_offline_runner_is_repeatable_and_makes_zero_gemini_calls(self) -> None:
        with patch("ekai_core.engine.GeminiProvider") as spy_gemini:
            r1 = run_benchmark(DEFAULT_DATASET, live=False, limit=6)
            r2 = run_benchmark(DEFAULT_DATASET, live=False, limit=6)
            spy_gemini.assert_not_called()

        self.assertEqual(r1["runner_mode"], "offline_deterministic")
        self.assertEqual(r1["total_scenarios"], 6)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
