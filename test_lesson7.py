"""Offline checks of benchmark metric arithmetic; does not require CUDA."""
import math
import unittest
from benchmark_worker import summarize_runs


class TestMetrics(unittest.TestCase):
    def test_aggregate_throughput(self):
        r = summarize_runs([1, 3], [10, 30])
        self.assertEqual(r['runs'], 2)
        self.assertAlmostEqual(r['new_tokens_per_second'], 10.0)
        self.assertEqual(r['median_seconds'], 2.0)

    def test_invalid_durations(self):
        for seconds, tokens in [([], []), ([0], [5]), ([math.inf], [5]), ([2], [0])]:
            with self.assertRaises(ValueError):
                summarize_runs(seconds, tokens)


if __name__ == '__main__':
    unittest.main(verbosity=2)
