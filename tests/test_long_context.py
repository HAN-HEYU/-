import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment_module1'))
from long_context_refinement import Evidence, long_envelope, score_context, select


class LongContextTests(unittest.TestCase):
    def setUp(self):
        time = np.arange(91)
        self.wide = np.column_stack([2 * np.exp(-0.5 * ((time - 45) / 12) ** 2), np.zeros_like(time)])
        self.candidate = (41, 45, 49, 8.0, 'left_brow_inner', 'micro')

    def test_wide_activity_encloses_the_short_candidate(self):
        evidence = long_envelope(self.wide, 30, 45, 41, 49)
        self.assertIsNotNone(evidence)
        strength, start, end = evidence
        self.assertGreater(strength, 0.5)
        self.assertLess(start, 41)
        self.assertGreater(end, 49)

    def test_isolated_short_pulse_has_no_long_context(self):
        trace = np.zeros_like(self.wide)
        trace[42:49, 0] = 2
        self.assertIsNone(long_envelope(trace, 30, 45, 41, 49))

    def test_independent_fast_direction_reduces_penalty(self):
        trace = self.wide.copy()
        trace[44:47, 1] = 2
        regular = long_envelope(self.wide, 30, 45, 41, 49)[0]
        distinct = long_envelope(trace, 30, 45, 41, 49)[0]
        self.assertLess(distinct, regular)

    def test_uncertain_window_boundary_does_not_penalize(self):
        jpg = np.arange(91)
        flow = np.zeros((1, 13, 91, 2))
        flow[0, 0] = self.wide
        evidence = score_context(self.candidate, 30, jpg, np.array([0]), np.array([50]), flow)
        self.assertEqual(evidence, Evidence())

    def test_penalty_preserves_intervals_and_uses_same_threshold(self):
        self.assertEqual(select([(self.candidate, Evidence())], 4.0, 0.60, 1.0), [self.candidate])
        self.assertEqual(select([(self.candidate, Evidence(1.0, 20, 70, 1.5))], 4.0, 0.60, 1.0), [])


if __name__ == '__main__':
    unittest.main()
