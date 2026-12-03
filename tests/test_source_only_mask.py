"""Unit tests: python -m unittest discover -s tests."""
import unittest
import numpy as np

from hearing.source_only_mask import process_target_track, source_only_mask


class SourceOnlyMaskTests(unittest.TestCase):
    def setUp(self):
        self.sample_rate = 16000
        t = np.arange(2*self.sample_rate) / self.sample_rate
        self.target = 0.08*np.sin(2*np.pi*190*t)
        self.keep_a = 0.05*np.sin(2*np.pi*230*t)
        self.keep_b = 0.04*np.sin(2*np.pi*270*t)

    def test_zero_parameters_return_original(self):
        result = source_only_mask(
            self.target, self.sample_rate, strength=0,
            formant_warp=0, temporal_warp=0,
        )
        np.testing.assert_array_equal(result, self.target)

    def test_length_rms_and_finite_output(self):
        result = source_only_mask(
            self.target, self.sample_rate, strength=1.15,
            formant_warp=0.28, temporal_warp=0.015, seed=13,
        )
        self.assertEqual(len(result), len(self.target))
        self.assertTrue(np.isfinite(result).all())
        ratio = np.sqrt(np.mean(result**2))/np.sqrt(np.mean(self.target**2))
        self.assertAlmostEqual(float(ratio), 1.0, places=5)
        self.assertFalse(np.array_equal(result, self.target))

    def test_dialogue_track_alignment(self):
        mixture = self.target + self.keep_a + self.keep_b
        result, report = process_target_track(
            mixture, self.target, [self.keep_a, self.keep_b],
            sample_rate=self.sample_rate, seed=4,
        )
        self.assertEqual(len(result), len(mixture))
        self.assertTrue(np.isfinite(result).all())
        self.assertFalse(report["donor_audio_used"])
        self.assertFalse(report["time_warp_used"])


if __name__ == "__main__":
    unittest.main()
