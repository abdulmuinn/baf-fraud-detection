"""Small deterministic tests of business metrics (no full BAF file required)."""
import unittest
import numpy as np
from baf_pipeline import find_threshold, score_split


class MetricsTests(unittest.TestCase):
    def test_confusion_matrix_and_rates(self):
        y = np.array([1] * 500 + [0] * 9500)
        scores = np.array([0.9] * 400 + [0.1] * 100 +
                          [0.9] * 380 + [0.1] * 9120)
        result = score_split(y, scores, 0.5)
        self.assertEqual((result['TP'], result['FN'], result['FP'], result['TN']),
                         (400, 100, 380, 9120))
        self.assertAlmostEqual(result['TPR'], 0.8)
        self.assertAlmostEqual(result['FPR'], 0.04)

    def test_development_threshold_respects_fpr(self):
        y = np.array([1] * 25 + [0] * 100)
        scores = np.r_[np.linspace(0.9, 0.4, 25), np.linspace(0.7, 0, 100)]
        threshold, tpr, fpr = find_threshold(y, scores, 0.05)
        self.assertLessEqual(fpr, 0.05)
        m = score_split(y, scores, threshold)
        self.assertAlmostEqual(m['TPR'], tpr)
        self.assertAlmostEqual(m['FPR'], fpr)


if __name__ == '__main__':
    unittest.main()
