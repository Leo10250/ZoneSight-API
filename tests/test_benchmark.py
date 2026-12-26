import unittest
from tools.benchmark import summarize


class BenchmarkTests(unittest.TestCase):
    def test_fps_uses_total_time(self):
        self.assertEqual(
            summarize([10, 20, 30, 40]),
            dict(fps=40, median_ms=25, p95_ms=38.5, iterations=4),
        )
