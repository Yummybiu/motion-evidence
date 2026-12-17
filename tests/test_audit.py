import json
import unittest
from dataclasses import replace

import numpy as np

from motion_evidence.audit import DATA, control_summary, forecast_table, paired_gains, summarize
from motion_evidence.evidence import Frame, raised_wrist_candidates
from motion_evidence.forecast import anchor, point_errors


class ForecastTests(unittest.TestCase):
    def test_shift_preserves_displacement_and_unseen_joints(self):
        current = np.array([[[12., 20.], [8., 12.]]])
        measured = np.array([[[10., 18.], [np.nan, np.nan]]])
        future = np.array([[[[13., 23.], [8., 11.]], [[18., 25.], [8., 10.]]]])
        raw = future.copy()
        out = anchor(future, current, measured, [[True, False]])
        np.testing.assert_array_equal(out[:, 0, 0], [[11., 21.]])
        np.testing.assert_array_equal(out[:, :, 1], future[:, :, 1])
        np.testing.assert_array_equal(np.diff(out, axis=1), np.diff(future, axis=1))
        np.testing.assert_array_equal(raw, future)

    def test_visible_origin_is_required(self):
        with self.assertRaises(ValueError):
            anchor(np.ones((1, 2, 1, 2)), [[[1, 2]]], [[[np.nan, 4]]], [[True]])

    def test_matched_scoring(self):
        pred = np.array([[[[3, 4], [0, 1]], [[10, 0], [5, 5]], [[1, 1], [0, 0]]]])
        gt = np.zeros((1, 3, 2))
        errs = point_errors(pred, gt, [[True, True, False]], [[True, False, True]])
        np.testing.assert_array_equal(errs, [[5., 1.]])

    def test_point_weighting(self):
        counts, mean = summarize(np.array([[2., 8.], [1., 1.]]))
        self.assertEqual(int(counts), 3)
        self.assertEqual(float(mean[0]), 3.)


class ReplayTests(unittest.TestCase):
    def test_pooled_development_scores(self):
        t = forecast_table()
        self.assertEqual(t.shape, (306, 2, 3, 5))
        counts, scores = summarize(t.sum(axis=2))
        np.testing.assert_array_equal(counts, [7447, 7289])
        np.testing.assert_allclose(scores, [[56.17, 19.02, 18.53, 12.32],
                                            [65.75, 35.51, 34.84, 22.95]], atol=.005)
        intervals = paired_gains(t)
        np.testing.assert_allclose(intervals[:, :, 0], [[32.73, 26.07], [42.39, 35.20]], atol=.005)
        self.assertTrue((intervals[:, :, 2] < 0).all())

    def test_qa_subgroups_and_controls(self):
        qa = json.loads((DATA / "qa.json").read_text(encoding="utf-8"))
        self.assertEqual(qa["n"], [13, 7, 2])
        self.assertEqual([r["rgb"][0] for r in qa["runs"]], [4, 5])
        for run, zero in zip(qa["runs"], (.09248, .09976), strict=True):
            controls = list(control_summary(run, qa["n"][0]))
            self.assertEqual(len(controls), 5)
            self.assertEqual(run["pose"][0], 4)
            self.assertTrue(all(row[-1] == 4 for row in controls))
            self.assertAlmostEqual(dict((c, tv) for c, tv, _, _ in controls)["zero"], zero, places=5)


class SourceFrameTests(unittest.TestCase):
    def test_evidence_requires_observation(self):
        hit = Frame(.4, (80, 85), (60, 70), (200, 201), "observed")
        self.assertEqual(raised_wrist_candidates([hit]), [.4])
        for change in (dict(source="predicted"), dict(source="reused"), dict(people=2),
                       dict(all_six_visible_in_image=False), dict(wrist_y=(90, 50))):
            self.assertFalse(raised_wrist_candidates([replace(hit, **change)]))

    def test_order(self):
        hit = Frame(.4, (80, 85), (60, 70), (200, 201), "observed")
        with self.assertRaises(ValueError):
            raised_wrist_candidates([hit, hit])
