import unittest

import numpy as np

from motion_evidence.qa import compare_options, require_same_frames


def row(key, p):
    return dict(key=key, options=["A", "B"], option_probabilities=[p, 1-p])


class PairedQATests(unittest.TestCase):
    def test_probability_change_without_answer_change(self):
        result = compare_options([row(1, .7)], [row(1, .9)], {1: "A"})
        self.assertAlmostEqual(result["mean_tv"], .2)
        self.assertEqual(result["flips"], 0)

    def test_two_flips_can_cancel(self):
        real = [row(1, .8), row(2, .2)]
        control = [row(2, .6), row(1, .4)]
        result = compare_options(real, control, {1: "A", 2: "A"})
        self.assertEqual(result["flips"], 2)
        self.assertEqual(result["improved"], 1)
        self.assertEqual(result["harmed"], 1)
        self.assertEqual(result["net_correct"], 0)

    def test_reject_incomplete_or_misordered_options(self):
        with self.assertRaises(ValueError):
            compare_options([row(1, .7)], [row(2, .6)], {1: "A"})
        with self.assertRaises(ValueError):
            compare_options([row(1, .7)], [dict(row(1, .6), options=["B", "A"])], {1: "A"})

    def test_same_shape_can_hide_a_different_image(self):
        a = dict(source_indices=[1, 4], timestamps=[0., .12], pixels=np.zeros((2, 8, 8, 3)))
        require_same_frames(a, dict(a))
        for change in (dict(source_indices=[1, 3]), dict(timestamps=[0., .10]),
                       dict(pixels=np.ones_like(a["pixels"]))):
            with self.assertRaises(ValueError):
                require_same_frames(a, dict(a, **change))
