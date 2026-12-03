import unittest

import numpy as np

from allosaurus_analysis import (
    calculate_detection_threshold,
    detect_speech_and_pauses,
    estimate_noise_floor,
    frame_rms,
)


class NoiseDetectionTests(unittest.TestCase):
    sample_rate = 16_000
    duration_seconds = 3.0

    def analyze(self, audio):
        rms, times = frame_rms(audio, self.sample_rate)
        noise_floor, noise_spread, _ = estimate_noise_floor(rms, times, 0.5)
        threshold = calculate_detection_threshold(noise_floor, noise_spread, 12.0)
        regions, segments, _ = detect_speech_and_pauses(
            rms, times, noise_floor, noise_spread, 12.0
        )
        return noise_floor, threshold, regions, segments

    def test_quiet_speech_below_detection_threshold_is_excluded(self):
        rng = np.random.default_rng(2026)
        samples = int(self.sample_rate * self.duration_seconds)
        times = np.arange(samples) / self.sample_rate
        audio = rng.normal(0.0, 0.001, samples)
        audio += np.where(
            (times >= 1.0) & (times < 1.6),
            0.002 * np.sin(2 * np.pi * 220 * times),
            0.0,
        )

        _, threshold, regions, _ = self.analyze(audio)

        self.assertGreater(threshold, 0.002 / np.sqrt(2))
        self.assertEqual(regions, [])

    def test_background_noise_rise_after_calibration_can_look_like_speech(self):
        rng = np.random.default_rng(2026)
        samples = int(self.sample_rate * self.duration_seconds)
        times = np.arange(samples) / self.sample_rate
        audio = np.where(
            times < 0.5,
            rng.normal(0.0, 0.001, samples),
            rng.normal(0.0, 0.006, samples),
        )

        _, threshold, regions, _ = self.analyze(audio)

        self.assertGreater(threshold, 0.0)
        self.assertEqual(len(regions), 1)
        self.assertLessEqual(regions[0][0], 0.5)
        self.assertGreaterEqual(regions[0][1], 2.9)

    def test_louder_synthetic_tone_crosses_the_threshold(self):
        rng = np.random.default_rng(2026)
        samples = int(self.sample_rate * self.duration_seconds)
        times = np.arange(samples) / self.sample_rate
        audio = rng.normal(0.0, 0.001, samples)
        audio += np.where(
            (times >= 1.0) & (times < 1.6),
            0.008 * np.sin(2 * np.pi * 220 * times),
            0.0,
        )

        _, _, regions, _ = self.analyze(audio)

        self.assertEqual(len(regions), 1)
        self.assertAlmostEqual(regions[0][0], 1.0, delta=0.02)
        self.assertAlmostEqual(regions[0][1], 1.60, delta=0.02)


if __name__ == "__main__":
    unittest.main()