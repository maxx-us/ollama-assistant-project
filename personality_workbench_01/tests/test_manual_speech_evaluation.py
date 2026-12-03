import csv
import tempfile
import unittest
from pathlib import Path

from evaluate_manual_speech import (
    interval_durations,
    load_manual_reference,
    replace_manual_intervals,
)


class ManualSpeechEvaluationTests(unittest.TestCase):
    def test_duration_metrics_handle_fragmented_detection_and_extra_region(self):
        metrics = interval_durations(
            [(1.0, 3.0)],
            [(1.0, 1.5), (1.7, 2.5), (4.0, 4.5)],
        )

        self.assertAlmostEqual(metrics["manual_speech_duration_seconds"], 2.0)
        self.assertAlmostEqual(metrics["detected_speech_duration_seconds"], 1.8)
        self.assertAlmostEqual(metrics["overlap_duration_seconds"], 1.3)
        self.assertAlmostEqual(metrics["missed_speech_duration_seconds"], 0.7)
        self.assertAlmostEqual(metrics["detected_outside_manual_duration_seconds"], 0.5)
        self.assertAlmostEqual(metrics["duration_recall"], 0.65)
        self.assertAlmostEqual(metrics["duration_precision"], 1.3 / 1.8)

    def test_overlapping_intervals_are_merged_before_duration_scoring(self):
        metrics = interval_durations(
            [(0.0, 2.0)],
            [(0.0, 1.2), (0.8, 2.0)],
        )

        self.assertAlmostEqual(metrics["detected_speech_duration_seconds"], 2.0)
        self.assertAlmostEqual(metrics["overlap_duration_seconds"], 2.0)
        self.assertEqual(metrics["missed_speech_duration_seconds"], 0.0)
        self.assertEqual(metrics["detected_outside_manual_duration_seconds"], 0.0)

    def test_empty_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "reference.csv"
            reference.write_text(
                "recording,start_seconds,end_seconds,notes\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "annotate by listening first"):
                load_manual_reference(reference, "Test.wav")

    def test_reference_filters_by_recording_basename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "reference.csv"
            with reference.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["recording", "start_seconds", "end_seconds", "notes"],
                )
                writer.writeheader()
                writer.writerow({
                    "recording": "/somewhere/Test.wav",
                    "start_seconds": 1,
                    "end_seconds": 2,
                    "notes": "manual boundary estimate",
                })
                writer.writerow({
                    "recording": "Other.wav",
                    "start_seconds": 3,
                    "end_seconds": 4,
                    "notes": "not selected",
                })

            self.assertEqual(load_manual_reference(reference, "Test.wav"), [(1.0, 2.0)])

    def test_replace_updates_recording_rows_and_preserves_other_recordings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "reference.csv"
            reference.write_text(
                "recording,start_seconds,end_seconds,notes\n"
                "Test.wav,0.000,1.000,existing annotation\n"
                "Other.wav,3,4,another recording\n",
                encoding="utf-8",
            )

            replace_manual_intervals(
                reference,
                "Test.wav",
                [(2.4, 2.9), (3.125, 3.5)],
                "manual listening",
            )

            self.assertEqual(
                load_manual_reference(reference, "Test.wav"),
                [(2.4, 2.9), (3.125, 3.5)],
            )
            text = reference.read_text(encoding="utf-8")
            self.assertIn("Test.wav,2.400,2.900,manual listening", text)
            self.assertIn("Test.wav,3.125,3.500,manual listening", text)
            self.assertIn("Other.wav,3,4,another recording", text)

    def test_repeated_replacement_does_not_accumulate_old_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "reference.csv"
            reference.write_text(
                "recording,start_seconds,end_seconds,notes\n"
                "Test.wav,0.000,1.000,old row\n",
                encoding="utf-8",
            )

            replace_manual_intervals(reference, "Test.wav", [(2.4, 2.9)], "first set")
            replace_manual_intervals(reference, "Test.wav", [(3.0, 3.5)], "second set")

            self.assertEqual(load_manual_reference(reference, "Test.wav"), [(3.0, 3.5)])

    def test_invalid_cli_interval_does_not_append_any_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "reference.csv"
            initial = "recording,start_seconds,end_seconds,notes\n"
            reference.write_text(initial, encoding="utf-8")

            with self.assertRaises(ValueError):
                replace_manual_intervals(reference, "Test.wav", [(2.0, 1.0)], "invalid")

            self.assertEqual(reference.read_text(encoding="utf-8"), initial)

    def test_replace_handles_existing_csv_without_final_newline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "reference.csv"
            reference.write_text(
                "recording,start_seconds,end_seconds,notes\n"
                "Test.wav,0.000,1.000,existing annotation",
                encoding="utf-8",
            )

            replace_manual_intervals(
                reference,
                "Test.wav",
                [(2.4, 2.9)],
                "manual listening",
            )

            self.assertEqual(
                load_manual_reference(reference, "Test.wav"),
                [(2.4, 2.9)],
            )


if __name__ == "__main__":
    unittest.main()