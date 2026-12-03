import json
import unittest

import numpy as np

from noise_condition_experiment import analyze_noise_variant, compare_region_intervals


class NoiseConditionExperimentTests(unittest.TestCase):
    def test_analysis_keeps_source_unchanged_and_reports_segmentation_only(self):
        sample_rate = 16_000
        times = np.arange(sample_rate) / sample_rate
        source = (0.03 * np.sin(2 * np.pi * 220 * times)).astype(np.float32)
        original = source.copy()

        result = analyze_noise_variant(
            source,
            sample_rate,
            0.02,
            np.random.default_rng(42),
            0.25,
            12.0,
        )

        np.testing.assert_array_equal(source, original)
        self.assertIn("noise_floor_rms", result)
        self.assertIn("detection_threshold_rms", result)
        self.assertIn("speech_region_count", result)
        self.assertNotIn("phonemes", result)
        self.assertNotIn("transcription", result)

    def test_noise_measurements_are_separate_from_original_clipping(self):
        source = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float32)
        result = analyze_noise_variant(
            source,
            100,
            0.1,
            np.random.default_rng(3),
            0.02,
            12.0,
        )

        self.assertEqual(result["source_clipped_sample_fraction"], 0.0)
        self.assertGreaterEqual(result["variant_clipped_sample_fraction"], 0.0)
        self.assertGreaterEqual(result["newly_clipped_sample_fraction"], 0.0)

    def test_same_seed_reproduces_segmentation_metrics(self):
        source = np.zeros(16_000, dtype=np.float32)
        args = (source, 16_000, 0.003)
        first = analyze_noise_variant(
            *args, np.random.default_rng(99), 0.25, 12.0
        )
        second = analyze_noise_variant(
            *args, np.random.default_rng(99), 0.25, 12.0
        )

        self.assertEqual(first, second)

    def test_multiple_region_start_end_times_are_reported(self):
        sample_rate = 16_000
        times = np.arange(sample_rate * 3) / sample_rate
        source = np.zeros_like(times)
        source[(times >= 0.6) & (times < 1.0)] = (
            0.1 * np.sin(2 * np.pi * 220 * times[(times >= 0.6) & (times < 1.0)])
        )
        source[(times >= 1.8) & (times < 2.2)] = (
            0.1 * np.sin(2 * np.pi * 220 * times[(times >= 1.8) & (times < 2.2)])
        )

        result = analyze_noise_variant(
            source,
            sample_rate,
            0.0,
            np.random.default_rng(42),
            0.5,
            12.0,
        )
        intervals = json.loads(result["detected_region_intervals"])

        self.assertEqual(result["speech_region_count"], 2)
        self.assertEqual(len(intervals), 2)
        self.assertAlmostEqual(intervals[0]["start_seconds"], 0.59, delta=0.02)
        self.assertAlmostEqual(intervals[1]["start_seconds"], 1.79, delta=0.02)

    def test_no_detected_regions_serializes_as_empty_list(self):
        result = analyze_noise_variant(
            np.zeros(16_000, dtype=np.float32),
            16_000,
            0.0,
            np.random.default_rng(42),
            0.5,
            12.0,
        )

        self.assertEqual(result["speech_region_count"], 0)
        self.assertEqual(json.loads(result["detected_region_intervals"]), [])

    def test_comparison_identifies_split_and_new_outside_baseline_separately(self):
        comparison = compare_region_intervals(
            [
                {"start_seconds": 1.0, "end_seconds": 2.0},
                {"start_seconds": 4.0, "end_seconds": 5.0},
            ],
            [
                {"start_seconds": 1.0, "end_seconds": 1.4},
                {"start_seconds": 1.6, "end_seconds": 2.0},
                {"start_seconds": 4.2, "end_seconds": 4.8},
                {"start_seconds": 6.0, "end_seconds": 6.5},
            ],
        )

        self.assertEqual(
            comparison["baseline_regions_split"],
            [{"baseline_region": 1, "current_regions": [1, 2]}],
        )
        self.assertEqual(comparison["baseline_regions_disappeared"], [])
        self.assertEqual(comparison["current_regions_outside_baseline"], [4])
        self.assertEqual(comparison["current_regions_merged"], [])

    def test_comparison_identifies_disappeared_and_merged_intervals(self):
        comparison = compare_region_intervals(
            [
                {"start_seconds": 0.0, "end_seconds": 1.0},
                {"start_seconds": 2.0, "end_seconds": 3.0},
                {"start_seconds": 4.0, "end_seconds": 5.0},
            ],
            [{"start_seconds": 0.5, "end_seconds": 4.5}],
        )

        self.assertEqual(comparison["baseline_regions_split"], [])
        self.assertEqual(comparison["baseline_regions_disappeared"], [])
        self.assertEqual(
            comparison["current_regions_merged"],
            [{"current_region": 1, "baseline_regions": [1, 2, 3]}],
        )

    def test_comparison_marks_baseline_region_with_no_current_overlap(self):
        comparison = compare_region_intervals(
            [{"start_seconds": 0.0, "end_seconds": 1.0}],
            [],
        )

        self.assertEqual(comparison["baseline_regions_disappeared"], [1])
        self.assertEqual(comparison["current_regions_outside_baseline"], [])

    def test_baseline_coverage_reports_partial_split_and_uncovered_gap(self):
        comparison = compare_region_intervals(
            [{"start_seconds": 1.0, "end_seconds": 2.0}],
            [
                {"start_seconds": 1.0, "end_seconds": 1.4},
                {"start_seconds": 1.6, "end_seconds": 2.0},
            ],
        )

        coverage = comparison["baseline_interval_coverage"][0]
        self.assertAlmostEqual(coverage["baseline_duration_seconds"], 1.0)
        self.assertAlmostEqual(coverage["covered_duration_seconds"], 0.8)
        self.assertAlmostEqual(coverage["covered_fraction"], 0.8)
        self.assertEqual(
            coverage["uncovered_intervals"],
            [{"start_seconds": 1.4, "end_seconds": 1.6}],
        )

    def test_overlapping_current_intervals_do_not_double_count_coverage(self):
        comparison = compare_region_intervals(
            [{"start_seconds": 0.0, "end_seconds": 1.0}],
            [
                {"start_seconds": 0.0, "end_seconds": 0.7},
                {"start_seconds": 0.5, "end_seconds": 1.0},
            ],
        )

        coverage = comparison["baseline_interval_coverage"][0]
        self.assertAlmostEqual(coverage["covered_duration_seconds"], 1.0)
        self.assertAlmostEqual(coverage["covered_fraction"], 1.0)
        self.assertEqual(coverage["uncovered_intervals"], [])

    def test_disappeared_baseline_interval_has_zero_coverage(self):
        comparison = compare_region_intervals(
            [{"start_seconds": 2.0, "end_seconds": 3.0}],
            [],
        )

        coverage = comparison["baseline_interval_coverage"][0]
        self.assertEqual(coverage["covered_duration_seconds"], 0.0)
        self.assertEqual(coverage["covered_fraction"], 0.0)
        self.assertEqual(
            coverage["uncovered_intervals"],
            [{"start_seconds": 2.0, "end_seconds": 3.0}],
        )


if __name__ == "__main__":
    unittest.main()