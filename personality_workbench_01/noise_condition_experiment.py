#!/usr/bin/env python3
"""Measure segmentation under controlled noise without changing source WAVs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from allosaurus_analysis import (
    calculate_detection_threshold,
    detect_speech_and_pauses,
    estimate_noise_floor,
    frame_rms,
    load_mono_16k,
)


def analyze_noise_variant(
    source_audio: np.ndarray,
    sample_rate: int,
    added_noise_rms: float,
    rng: np.random.Generator,
    calibration_seconds: float,
    margin_db: float,
) -> dict[str, float | int | str]:
    """Analyze an in-memory noisy copy and return segmentation-only metrics."""
    if added_noise_rms < 0:
        raise ValueError("added_noise_rms must be zero or greater")

    noise = rng.normal(0.0, added_noise_rms, size=source_audio.shape)
    mixed = source_audio.astype(np.float64, copy=True) + noise
    clipped = np.clip(mixed, -1.0, 1.0)
    source_clipped_fraction = float(np.mean(np.abs(source_audio) > 1.0))
    variant_clipped_fraction = float(np.mean(np.abs(mixed) > 1.0))
    newly_clipped_fraction = float(np.mean(
        (np.abs(source_audio) <= 1.0) & (np.abs(mixed) > 1.0)
    ))

    rms, times = frame_rms(clipped, sample_rate)
    noise_floor, noise_spread, calibration_used = estimate_noise_floor(
        rms, times, calibration_seconds
    )
    threshold = calculate_detection_threshold(noise_floor, noise_spread, margin_db)
    regions, segments, _ = detect_speech_and_pauses(
        rms, times, noise_floor, noise_spread, margin_db
    )
    detected_duration = sum(
        end - start
        for region_segments in segments
        for start, end in region_segments
    )

    return {
        "added_noise_rms_requested": added_noise_rms,
        "added_noise_rms_measured": float(np.sqrt(np.mean(noise ** 2))),
        "calibration_seconds_used": calibration_used,
        "noise_floor_rms": noise_floor,
        "noise_spread_rms": noise_spread,
        "detection_threshold_rms": threshold,
        "speech_region_count": len(regions),
        "detected_region_intervals": json.dumps(
            [
                {"start_seconds": start, "end_seconds": end}
                for start, end in regions
            ],
            separators=(",", ":"),
        ),
        "speech_segment_count": sum(len(region) for region in segments),
        "detected_duration_seconds": detected_duration,
        "source_clipped_sample_fraction": source_clipped_fraction,
        "variant_clipped_sample_fraction": variant_clipped_fraction,
        "newly_clipped_sample_fraction": newly_clipped_fraction,
    }


def compare_region_intervals(
    baseline: list[dict[str, float]],
    current: list[dict[str, float]],
) -> dict[str, list[dict[str, object]] | list[int]]:
    """Describe interval changes relative to baseline without assigning truth labels."""
    overlaps_by_current = []
    current_by_baseline: list[list[int]] = [[] for _ in baseline]
    intervals_by_baseline: list[list[tuple[float, float]]] = [[] for _ in baseline]

    for current_index, current_region in enumerate(current, 1):
        overlaps = []
        for baseline_index, baseline_region in enumerate(baseline, 1):
            overlap_start = max(
                current_region["start_seconds"], baseline_region["start_seconds"]
            )
            overlap_end = min(
                current_region["end_seconds"], baseline_region["end_seconds"]
            )
            if overlap_end > overlap_start:
                overlaps.append(baseline_index)
                current_by_baseline[baseline_index - 1].append(current_index)
                intervals_by_baseline[baseline_index - 1].append(
                    (overlap_start, overlap_end)
                )
        overlaps_by_current.append({
            "current_region": current_index,
            "overlaps_baseline_regions": overlaps,
        })

    baseline_coverage = []
    for baseline_index, (baseline_region, overlaps) in enumerate(
        zip(baseline, intervals_by_baseline), 1
    ):
        baseline_start = baseline_region["start_seconds"]
        baseline_end = baseline_region["end_seconds"]
        baseline_duration = max(0.0, baseline_end - baseline_start)
        merged_overlaps: list[list[float]] = []
        for overlap_start, overlap_end in sorted(overlaps):
            if merged_overlaps and overlap_start <= merged_overlaps[-1][1]:
                merged_overlaps[-1][1] = max(merged_overlaps[-1][1], overlap_end)
            else:
                merged_overlaps.append([overlap_start, overlap_end])

        covered_duration = sum(end - start for start, end in merged_overlaps)
        uncovered = []
        cursor = baseline_start
        for overlap_start, overlap_end in merged_overlaps:
            if overlap_start > cursor:
                uncovered.append({
                    "start_seconds": cursor,
                    "end_seconds": overlap_start,
                })
            cursor = max(cursor, overlap_end)
        if cursor < baseline_end:
            uncovered.append({
                "start_seconds": cursor,
                "end_seconds": baseline_end,
            })

        baseline_coverage.append({
            "baseline_region": baseline_index,
            "baseline_duration_seconds": baseline_duration,
            "current_regions": current_by_baseline[baseline_index - 1],
            "covered_duration_seconds": covered_duration,
            "covered_fraction": (
                covered_duration / baseline_duration if baseline_duration else 0.0
            ),
            "uncovered_intervals": uncovered,
        })

    return {
        "current_region_matches": overlaps_by_current,
        "baseline_interval_coverage": baseline_coverage,
        "baseline_regions_split": [
            {"baseline_region": index, "current_regions": current_indices}
            for index, current_indices in enumerate(current_by_baseline, 1)
            if len(current_indices) > 1
        ],
        "baseline_regions_disappeared": [
            index for index, current_indices in enumerate(current_by_baseline, 1)
            if not current_indices
        ],
        "current_regions_merged": [
            {"current_region": index, "baseline_regions": match["overlaps_baseline_regions"]}
            for index, match in enumerate(overlaps_by_current, 1)
            if len(match["overlaps_baseline_regions"]) > 1
        ],
        "current_regions_outside_baseline": [
            match["current_region"] for match in overlaps_by_current
            if not match["overlaps_baseline_regions"]
        ],
    }


def parse_noise_levels(value: str) -> list[float]:
    try:
        levels = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("noise levels must be comma-separated numbers") from exc
    if not levels or any(level < 0 for level in levels):
        raise argparse.ArgumentTypeError("provide one or more non-negative noise RMS levels")
    return levels


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare segmentation measurements under controlled added noise"
    )
    parser.add_argument("wavs", nargs="+", help="Source WAV files; files are never modified")
    parser.add_argument("--noise-rms", type=parse_noise_levels, default=parse_noise_levels("0,0.001,0.003,0.006,0.012,0.03"),
                        help="Comma-separated Gaussian noise RMS levels in normalized audio units")
    parser.add_argument("--calibration-seconds", type=float, default=0.5,
                        help="Initial calibration-window duration")
    parser.add_argument("--margin-db", type=float, default=12.0,
                        help="Existing speech threshold margin")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Seed for reproducible noise")
    parser.add_argument("--output", default="noise_condition_results.csv",
                        help="Segmentation-only CSV output path")
    args = parser.parse_args()
    if args.calibration_seconds <= 0:
        parser.error("--calibration-seconds must be greater than zero")

    output_path = Path(args.output).expanduser().resolve()
    fields = [
        "source_wav",
        "duration_seconds",
        "added_noise_rms_requested",
        "added_noise_rms_measured",
        "calibration_seconds_used",
        "noise_floor_rms",
        "noise_spread_rms",
        "detection_threshold_rms",
        "speech_region_count",
        "detected_region_intervals",
        "baseline_detected_region_intervals",
        "baseline_interval_comparison",
        "speech_segment_count",
        "detected_duration_seconds",
        "source_clipped_sample_fraction",
        "variant_clipped_sample_fraction",
        "newly_clipped_sample_fraction",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for source_index, wav_argument in enumerate(args.wavs):
            wav_path = Path(wav_argument).expanduser().resolve()
            if not wav_path.is_file():
                parser.error(f"WAV file not found: {wav_path}")
            audio, sample_rate = load_mono_16k(wav_path)
            source_seed = args.seed + source_index
            baseline_metrics = analyze_noise_variant(
                audio,
                sample_rate,
                0.0,
                np.random.default_rng(source_seed),
                args.calibration_seconds,
                args.margin_db,
            )
            baseline_intervals = json.loads(baseline_metrics["detected_region_intervals"])
            for noise_level in args.noise_rms:
                metrics = analyze_noise_variant(
                    audio,
                    sample_rate,
                    noise_level,
                    np.random.default_rng(source_seed),
                    args.calibration_seconds,
                    args.margin_db,
                )
                current_intervals = json.loads(metrics["detected_region_intervals"])
                writer.writerow({
                    "source_wav": str(wav_path),
                    "duration_seconds": len(audio) / sample_rate,
                    "baseline_detected_region_intervals": json.dumps(
                        baseline_intervals, separators=(",", ":")
                    ),
                    "baseline_interval_comparison": json.dumps(
                        compare_region_intervals(baseline_intervals, current_intervals),
                        separators=(",", ":"),
                    ),
                    **metrics,
                })

    print(f"Source WAVs were read only; no phoneme inference was run.")
    print("CSV contains calibration, threshold, and speech segmentation measurements only.")
    print(f"Noise-condition results: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())