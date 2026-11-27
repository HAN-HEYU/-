import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment_module1'))
from synchrony_hard_filter import ROI_GROUPS, filter_predictions, index_peaks, supporting_peaks


def candidate(frame, score, roi):
    return frame - 2, frame, frame + 2, score, roi, 'micro'


class SynchronyHardFilterTests(unittest.TestCase):
    def test_accepts_both_inclusive_lag_edges_and_exact_score_threshold(self):
        peaks = index_peaks([candidate(17, 2.5, 'right_brow_middle'), candidate(23, 2.5, 'mouth_left')], 2.5)
        result = supporting_peaks(20, 'left_brow_inner', peaks)
        self.assertEqual({peak.frame for peak in result.values()}, {17, 23})

    def test_ignores_same_group_weak_peaks_and_lag_outside_tolerance(self):
        peaks = index_peaks([candidate(20, 9, 'left_brow_outer'), candidate(20, 2.49, 'mouth_left'),
                             candidate(16, 10, 'nose_right'), candidate(24, 10, 'right_brow_middle')], 2.5)
        self.assertEqual(supporting_peaks(20, 'left_brow_inner', peaks), {})

    def test_keeps_only_best_peak_per_anatomical_group(self):
        peaks = index_peaks([candidate(20, 4, 'mouth_upper'), candidate(20, 5, 'mouth_left'),
                             candidate(19, 6, 'mouth_lower'), candidate(21, 6, 'mouth_inner')], 2.5)
        result = supporting_peaks(20, 'left_brow_inner', peaks)
        self.assertEqual(list(result), [ROI_GROUPS['mouth_left']])
        self.assertEqual(next(iter(result.values())).roi, 'mouth_lower')

    def test_preserves_rows_and_cannot_borrow_support_from_other_videos(self):
        row = dict(sequence_id='sample_a', subject_id='subject', apex_jpg='20', roi='left_brow_inner', score='4.00')
        other = dict(row, sequence_id='sample_b')
        indices = {'sample_a': {}, 'sample_b': index_peaks([candidate(21, 3, 'mouth_left')], 2.5)}
        kept, audit = filter_predictions([row, other], indices, {'subject': {'score_threshold': 5.0}})
        self.assertEqual(kept, [other])
        self.assertEqual([record['kept'] for record in audit], [0, 1])
        self.assertEqual(audit[1]['support_groups'], 'mouth')
        self.assertEqual(audit[1]['strongest_support_lag_jpg'], 1)
        self.assertEqual(audit[1]['score'], '4.00')


if __name__ == '__main__':
    unittest.main()
