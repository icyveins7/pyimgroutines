import unittest

import numpy as np

from pyimgroutines.xcorr import normalized_xcorr


class NormalizedXcorrTests(unittest.TestCase):
    def test_valid_output_matches_per_window_formula(self):
        candidate = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        template = np.array([2.0, -1.0])
        expected = []
        for start in range(candidate.size - template.size + 1):
            window = candidate[start : start + template.size]
            dot = np.dot(window, template)
            expected.append(dot**2 / (np.dot(window, window) * np.dot(template, template)))

        actual = normalized_xcorr(candidate, template)

        self.assertEqual(actual.size, candidate.size - template.size + 1)
        np.testing.assert_allclose(actual, expected)

    def test_unsquared_scores_keep_sign_and_squared_scores_do_not(self):
        template = np.array([1.0, 2.0, -1.0])
        candidate = np.array([2.0, 4.0, -2.0, -1.0, -2.0, 1.0])

        signed = normalized_xcorr(candidate, template, squared=False)
        squared = normalized_xcorr(candidate, template, squared=True)

        self.assertAlmostEqual(signed[0], 1.0)
        self.assertAlmostEqual(signed[3], -1.0)
        self.assertAlmostEqual(squared[0], 1.0)
        self.assertAlmostEqual(squared[3], 1.0)
        np.testing.assert_allclose(squared, signed**2)

    def test_scores_are_invariant_to_nonzero_gain(self):
        candidate = np.array([0.5, 1.0, 2.0, -1.0, 3.0])
        template = np.array([1.0, 2.0])

        expected = normalized_xcorr(candidate, template)
        actual = normalized_xcorr(4.0 * candidate, 0.5 * template)

        np.testing.assert_allclose(actual, expected)

    def test_zero_energy_candidate_windows_are_nan(self):
        actual = normalized_xcorr(
            np.array([0.0, 0.0, 1.0, 0.0]),
            np.array([1.0, 0.0]),
            squared=False,
        )

        self.assertTrue(np.isnan(actual[0]))
        self.assertEqual(actual[1], 0.0)
        self.assertEqual(actual[2], 1.0)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            normalized_xcorr(np.ones((2, 3)), np.ones(2))
        with self.assertRaises(ValueError):
            normalized_xcorr(np.ones(3), np.ones(3))
        with self.assertRaises(TypeError):
            normalized_xcorr(np.ones(3, dtype=np.complex128), np.ones(2))
        with self.assertRaises(ValueError):
            normalized_xcorr(np.array([1.0, np.nan, 2.0]), np.array([1.0]))
        with self.assertRaises(ValueError):
            normalized_xcorr(np.ones(3), np.zeros(1))


if __name__ == "__main__":
    unittest.main()
