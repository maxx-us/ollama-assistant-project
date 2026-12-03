#!/usr/bin/env python3
"""Compare segmentation intervals with independently annotated speech intervals."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


Interval = tuple[float, float]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted(intervals)
    merged: list[list[float]] = []
    for start, end in ordered:
        if start < 0 or end <= start:
            raise ValueError(f"Invalid speech interval: {start}, {end}")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def interval_durations(reference: list[Interval], detected: list[Interval]) -> dict[str, float]:
    """Compute duration overlap, missed reference, and detections outside reference."""
    reference = merge_intervals(reference)
    detected = merge_intervals(detected)
    reference_duration = sum(end - start for start, end in reference)
    detected_duration = sum(end - start for start, end in detected)

    overlap_duration = 0.0
    reference_index = 0
    detected_index = 0
    while reference_index < len(reference) and detected_index < len(detected):
        reference_start, reference_end = reference[reference_index]
        detected_start, detected_end = detected[detected_index]
        overlap_duration += max(
            0.0,
            min(reference_end, detected_end) - max(reference_start, detected_start),
        )
        if reference_end <= detected_end:
            reference_index += 1
        else:
            detected_index += 1

    missed_duration = max(0.0, reference_duration - overlap_duration)
    extra_duration = max(0.0, detected_duration - overlap_duration)
    return {
        "manual_speech_duration_seconds": reference_duration,
        "detected_speech_duration_seconds": detected_duration,
        "overlap_duration_seconds": overlap_duration,
        "missed_speech_duration_seconds": missed_duration,
        "detected_outside_manual_duration_seconds": extra_duration,
        "duration_recall": overlap_duration / reference_duration if reference_duration else 0.0,
        "duration_precision": overlap_duration / detected_duration if detected_duration else 0.0,
    }


def load_manual_reference(path: Path, recording_name: str) -> list[Interval]:
    intervals = []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"recording", "start_seconds", "end_seconds"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Reference CSV must include columns: {sorted(required)}")
        for row in reader:
            if Path(row["recording"]).name != recording_name:
                continue
            try:
                intervals.append((float(row["start_seconds"]), float(row["end_seconds"])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid annotation row: {row}") from exc
    if not intervals:
        raise ValueError(
            f"No manual intervals for {recording_name}; annotate by listening first."
        )
    return merge_intervals(intervals)


def replace_manual_intervals(
    path: Path,
    recording_name: str,
    intervals: list[Interval],
    notes: str,
) -> None:
    """Replace this recording's intervals and preserve rows for other recordings."""
    for start, end in intervals:
        if start < 0 or end <= start:
            raise ValueError(f"Invalid speech interval: {start}, {end}")

    path.parent.mkdir(parents=True, exist_ok=True)
    default_fields = ["recording", "start_seconds", "end_seconds", "notes"]
    fieldnames = default_fields
    other_rows = []
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or not set(default_fields[:3]).issubset(reader.fieldnames):
                raise ValueError("Reference CSV must include recording, start_seconds, end_seconds")
            fieldnames = list(reader.fieldnames)
            if "notes" not in fieldnames:
                fieldnames.append("notes")
            other_rows = [
                row for row in reader
                if Path(row.get("recording", "")).name != recording_name
            ]

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as target:
            temporary_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(other_rows)
            for start, end in intervals:
                writer.writerow({
                    "recording": recording_name,
                    "start_seconds": f"{start:.3f}",
                    "end_seconds": f"{end:.3f}",
                    "notes": notes,
                })
        os.replace(temporary_path, path)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate segmentation against independently annotated speech intervals"
    )
    parser.add_argument("--reference", default="manual_speech_reference_Test.csv")
    parser.add_argument("--results", default="noise_condition_results.csv")
    parser.add_argument("--recording", default="Test.wav")
    parser.add_argument("--output", default="manual_speech_evaluation.csv")
    parser.add_argument(
        "--add-interval",
        action="append",
        nargs=2,
        type=float,
        metavar=("START_SECONDS", "END_SECONDS"),
        help="Replace this recording's intervals with manually listened decimal-second intervals; repeat for multiple intervals",
    )
    parser.add_argument(
        "--notes",
        default="manually marked by listening",
        help="Notes saved with intervals supplied using --add-interval",
    )
    args = parser.parse_args()

    reference_path = Path(args.reference).expanduser().resolve()
    results_path = Path(args.results).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if args.add_interval:
        try:
            replace_manual_intervals(
                reference_path,
                args.recording,
                [tuple(interval) for interval in args.add_interval],
                args.notes,
            )
        except ValueError as exc:
            parser.error(str(exc))
    try:
        reference = load_manual_reference(reference_path, args.recording)
    except ValueError as exc:
        parser.error(str(exc))

    output_fields = [
        "recording",
        "added_noise_rms_requested",
        "speech_region_count",
        "detected_region_intervals",
        "manual_speech_duration_seconds",
        "detected_speech_duration_seconds",
        "overlap_duration_seconds",
        "missed_speech_duration_seconds",
        "detected_outside_manual_duration_seconds",
        "duration_recall",
        "duration_precision",
    ]
    with results_path.open(newline="", encoding="utf-8") as input_file:
        rows = [
            row for row in csv.DictReader(input_file)
            if Path(row["source_wav"]).name == args.recording
        ]
    if not rows:
        parser.error(f"No experiment rows found for {args.recording}")

    evaluated_rows = []
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=output_fields)
        writer.writeheader()
        for row in rows:
            detected_data = json.loads(row["detected_region_intervals"])
            detected = [
                (float(item["start_seconds"]), float(item["end_seconds"]))
                for item in detected_data
            ]
            metrics = interval_durations(reference, detected)
            evaluated = {
                "recording": args.recording,
                "added_noise_rms_requested": row["added_noise_rms_requested"],
                "speech_region_count": row["speech_region_count"],
                "detected_region_intervals": row["detected_region_intervals"],
                **metrics,
            }
            writer.writerow(evaluated)
            evaluated_rows.append(evaluated)

    print(f"Merged manual reference intervals: {len(reference)}")
    print(f"Manual speech duration: {sum(end - start for start, end in reference):.3f}s")
    print("\nSegmentation overlap by added-noise condition:")
    print("noise RMS | regions | overlap | missed | detected outside | recall | precision")
    for row in evaluated_rows:
        print(
            f"{float(row['added_noise_rms_requested']):.3f}     | "
            f"{int(row['speech_region_count']):>7} | "
            f"{float(row['overlap_duration_seconds']):.3f}s  | "
            f"{float(row['missed_speech_duration_seconds']):.3f}s | "
            f"{float(row['detected_outside_manual_duration_seconds']):.3f}s           | "
            f"{float(row['duration_recall']):.1%} | "
            f"{float(row['duration_precision']):.1%}"
        )
    print(f"Evaluation written: {output_path}")
    print("This evaluates speech-duration overlap only, not phoneme or word correctness.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())