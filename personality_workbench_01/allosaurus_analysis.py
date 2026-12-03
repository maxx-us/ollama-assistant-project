#!/usr/bin/env python3
"""Detect speech pauses in a WAV file and align Allosaurus phoneme timestamps."""

import argparse
import html
import os
import subprocess
import sys
import tempfile
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np


TARGET_RATE = 16_000
FRAME_MS = 20
HOP_MS = 10
SHORT_PAUSE_MIN = 0.20
SHORT_PAUSE_MAX = 0.40
BOUNDARY_TOLERANCE_SECONDS = 0.15
SYLLABLE_PAUSE_SPLIT_SECONDS = 0.20
SYLLABLE_CANDIDATE_LINK_GAP = 0.12
INCOMPLETE_NEARBY_SECONDS = 0.25
IPA_VOWELS = set("i y ɨ ʉ ɯ u ɪ ʏ ʊ e ø ɘ ɵ ɤ o ə ɛ œ ɜ ɞ ʌ ɔ æ ɐ a ɶ ɑ ɒ ɚ ɝ ɿ ʅ".split())
SYLLABIC_MARKS = {"\u0329", "\u030d"}

Phone = tuple[float, float, str]
ClassifiedPhone = tuple[Phone, str]


@dataclass
class SyllableCandidate:
    run: int
    onset: list[ClassifiedPhone]
    nuclei: list[ClassifiedPhone]
    coda: list[ClassifiedPhone]
    ambiguous_phones: list[ClassifiedPhone]
    statuses: list[str]


def load_mono_16k(path: Path) -> tuple[np.ndarray, int]:
    """Load PCM WAV, convert to mono float32, and resample to 16 kHz."""
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)

    if sample_width == 1:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        samples = (samples - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        bytes_view = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values = (bytes_view[:, 0].astype(np.int32)
                  | (bytes_view[:, 1].astype(np.int32) << 8)
                  | (bytes_view[:, 2].astype(np.int32) << 16))
        values = (values ^ 0x800000) - 0x800000
        samples = values.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM WAV sample width: {sample_width} bytes")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    audio = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)

    if sample_rate != TARGET_RATE:
        output_length = round(len(audio) * TARGET_RATE / sample_rate)
        old_times = np.arange(len(audio), dtype=np.float64) / sample_rate
        new_times = np.arange(output_length, dtype=np.float64) / TARGET_RATE
        audio = np.interp(new_times, old_times, audio).astype(np.float32)

    return np.asarray(audio, dtype=np.float32), TARGET_RATE


def frame_rms(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Calculate RMS levels for 20 ms frames with 10 ms hops."""
    frame_size = int(sample_rate * FRAME_MS / 1000)
    hop_size = int(sample_rate * HOP_MS / 1000)

    if len(audio) < frame_size:
        frame_size = len(audio)

    starts = np.arange(0, max(1, len(audio) - frame_size + 1), hop_size)
    rms = np.array([
        np.sqrt(np.mean(np.square(audio[start:start + frame_size], dtype=np.float64)))
        for start in starts
    ], dtype=np.float64)
    times = starts.astype(np.float64) / sample_rate
    return rms, times


def estimate_noise_floor(
    rms: np.ndarray,
    times: np.ndarray,
    calibration_seconds: float,
) -> tuple[float, float, float]:
    """Estimate the floor robustly using only frames in the initial quiet window."""
    if calibration_seconds <= 0:
        raise ValueError("calibration_seconds must be greater than zero")
    if len(rms) != len(times):
        raise ValueError("rms and times must have the same number of frames")
    if not len(rms):
        return 1e-8, 1e-8, 0.0

    available_seconds = float(times[-1] + FRAME_MS / 1000)
    used_seconds = min(calibration_seconds, available_seconds)
    calibration = rms[times < used_seconds]
    calibration = calibration[np.isfinite(calibration)]
    if not calibration.size:
        return 1e-8, 1e-8, used_seconds

    noise_floor = float(np.median(calibration))
    median_deviation = float(np.median(np.abs(calibration - noise_floor)))
    noise_spread = 1.4826 * median_deviation
    return max(noise_floor, 1e-8), max(noise_spread, 1e-8), used_seconds


def calculate_detection_threshold(
    noise_floor: float,
    noise_spread: float,
    extra_margin_db: float,
) -> float:
    """Return the energy threshold used by speech detection."""
    margin_linear = 10 ** (extra_margin_db / 20)
    return max(
        noise_floor * margin_linear + noise_spread * 2.0,
        noise_floor + 0.0005,
    )


def detect_speech_and_pauses(
    rms: np.ndarray,
    times: np.ndarray,
    noise_floor: float,
    noise_std: float,
    extra_margin_db: float,
) -> tuple[
    list[tuple[float, float]],
    list[list[tuple[float, float]]],
    list[tuple[float, float, str]],
]:
    """Return long-silence regions, their speech segments, and internal pauses."""
    threshold = calculate_detection_threshold(noise_floor, noise_std, extra_margin_db)
    voiced = rms > threshold

    # Remove isolated one-frame spikes and bridge tiny drops only if needed.
    # Short 10 ms speech gaps are kept as pauses candidates where detected below.
    speech_ranges: list[tuple[float, float]] = []
    starts = np.flatnonzero(voiced & ~np.pad(voiced[:-1], (1, 0), constant_values=False))
    ends = np.flatnonzero(voiced & ~np.pad(voiced[1:], (0, 1), constant_values=False))

    for start_idx, end_idx in zip(starts, ends):
        start = float(times[start_idx])
        end = float(times[end_idx] + HOP_MS / 1000)
        if end - start >= 0.05:
            speech_ranges.append((start, end))

    regions: list[tuple[float, float]] = []
    segments_by_region: list[list[tuple[float, float]]] = []
    pauses: list[tuple[float, float, str]] = []
    for segment in speech_ranges:
        start, end = segment
        if not segments_by_region:
            regions.append(segment)
            segments_by_region.append([segment])
            continue

        previous_end = segments_by_region[-1][-1][1]
        gap = start - previous_end
        if gap > SHORT_PAUSE_MAX:
            regions.append(segment)
            segments_by_region.append([segment])
        else:
            regions[-1] = (regions[-1][0], end)
            segments_by_region[-1].append(segment)

        if SHORT_PAUSE_MIN <= gap <= SHORT_PAUSE_MAX:
            pauses.append((previous_end, start, classify_pause(gap)))

    return regions, segments_by_region, pauses


def segment_phonemes(
    phonemes: list[tuple[float, float, str]],
    segments_by_region: list[list[tuple[float, float]]],
) -> tuple[
    list[list[list[tuple[float, float, str]]]],
    list[list[tuple[tuple[float, float, str], str, int | None, float]]],
    list[tuple[float, float, str]],
]:
    """Classify complete phone intervals against segments and region gaps."""
    grouped = [[[] for _ in region] for region in segments_by_region]
    uncertain_by_region: list[list[tuple[tuple[float, float, str], str, int | None, float]]] = [
        [] for _ in segments_by_region
    ]
    uncertain_outside: list[tuple[float, float, str]] = []

    for phoneme in phonemes:
        start, duration, _ = phoneme
        end = start + duration
        assigned = False
        for region_index, segments in enumerate(segments_by_region):
            overlaps = []
            for segment_index, (segment_start, segment_end) in enumerate(segments):
                overlap = max(0.0, min(end, segment_end) - max(start, segment_start))
                if overlap > 0:
                    overlaps.append((segment_index, segment_start, segment_end, overlap))

            if overlaps:
                if (len(overlaps) == 1
                        and overlaps[0][1] <= start
                        and end <= overlaps[0][2]):
                    segment_index = overlaps[0][0]
                    grouped[region_index][segment_index].append(phoneme)
                else:
                    segment_index, _, _, overlap = max(overlaps, key=lambda item: item[3])
                    uncertain_by_region[region_index].append(
                        (phoneme, "partial_overlap", segment_index, overlap)
                    )
                assigned = True
                break

            region_start = segments[0][0]
            region_end = segments[-1][1]
            if region_start <= start and end <= region_end:
                for segment_index, (left, right) in enumerate(zip(segments, segments[1:])):
                    gap_start, gap_end = left[1], right[0]
                    if gap_start <= start and end <= gap_end:
                        distance = min(start - gap_start, gap_end - end)
                        label = (
                            "boundary_phoneme"
                            if distance <= BOUNDARY_TOLERANCE_SECONDS
                            else "uncertain_between_segments"
                        )
                        uncertain_by_region[region_index].append(
                            (phoneme, label, None, 0.0)
                        )
                        assigned = True
                        break
                if assigned:
                    break

        if not assigned:
            uncertain_outside.append(phoneme)

    return grouped, uncertain_by_region, uncertain_outside


def classify_pause(duration: float) -> str:
    if SHORT_PAUSE_MIN <= duration <= SHORT_PAUSE_MAX:
        return "pause between words (0.2-0.4 s)"
    if duration > SHORT_PAUSE_MAX:
        return "long silence >0.4 s"
    return "short gap"


def find_unrecognized_speech_segments(
    segments_by_region: list[list[tuple[float, float]]],
    grouped: list[list[list[Phone]]],
    uncertain_by_region: list[list[tuple[Phone, str, int | None, float]]],
) -> list[tuple[int, int, tuple[float, float]]]:
    """Return waveform speech segments with no overlapping phone prediction."""
    unrecognized = []
    for region_index, segments in enumerate(segments_by_region):
        for segment_index, segment in enumerate(segments):
            has_partial_phone = any(
                status == "partial_overlap" and target_segment == segment_index
                for _, status, target_segment, _ in uncertain_by_region[region_index]
            )
            if not grouped[region_index][segment_index] and not has_partial_phone:
                unrecognized.append((region_index, segment_index, segment))
    return unrecognized


def find_silence_intervals(
    duration: float,
    segments_by_region: list[list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    """Return the timeline complement of all detected speech segments."""
    segments = sorted(
        (segment for region in segments_by_region for segment in region),
        key=lambda segment: segment[0],
    )
    silence = []
    cursor = 0.0
    for start, end in segments:
        start = max(0.0, min(duration, start))
        end = max(start, min(duration, end))
        if start > cursor:
            silence.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        silence.append((cursor, duration))
    return silence


def run_allosaurus(wav_path: Path, python_path: str) -> list[tuple[float, float, str]]:
    """Run Allosaurus timestamp mode and parse: start duration phoneme."""
    command = [
        python_path,
        "-m",
        "allosaurus.run",
        "--timestamp=True",
        "-i",
        str(wav_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise RuntimeError("Allosaurus failed to process the WAV file")

    phonemes = []
    for line in result.stdout.splitlines():
        fields = line.strip().split()
        if len(fields) >= 3:
            try:
                start = float(fields[0])
                duration = float(fields[1])
                phoneme = " ".join(fields[2:])
                phonemes.append((start, duration, phoneme))
            except ValueError:
                continue
    return phonemes


def reconstruct_allosaurus_output(
    phonemes: list[tuple[float, float, str]],
    lexicon_path: str | Path | None,
):
    """Pass Allosaurus timestamp tuples to the word reconstruction module."""
    if lexicon_path is None or str(lexicon_path).strip() == "":
        return None

    lexicon_file = Path(lexicon_path).expanduser().resolve()
    if not lexicon_file.is_file():
        raise FileNotFoundError(f"Lexicon not found: {lexicon_file}")

    reconstruction_dir = (
        Path(__file__).resolve().parents[1]
        / "allosaurus-test"
        / "word_reconstruction_v1"
    )
    reconstruction_dir_text = str(reconstruction_dir)
    if reconstruction_dir_text not in sys.path:
        sys.path.insert(0, reconstruction_dir_text)

    from word_reconstruction import (
        load_simple_lexicon,
        reconstruct_allosaurus_candidates,
    )

    with lexicon_file.open("r", encoding="utf-8") as lexicon_file_handle:
        lexicon = load_simple_lexicon(lexicon_file_handle)

    return reconstruct_allosaurus_candidates(phonemes, lexicon)


def classify_phone(symbol: str) -> str:
    """Classify an IPA-like token without inferring lexical identity."""
    normalized = unicodedata.normalize("NFD", symbol)
    letters = [
        character for character in normalized
        if unicodedata.category(character).startswith("L")
        and unicodedata.category(character) != "Lm"
    ]
    if not letters:
        return "unknown"
    vowel_letters = [character for character in letters if character in IPA_VOWELS]
    if len(vowel_letters) == len(letters):
        return "vowel"
    if vowel_letters:
        return "unknown"
    return "consonant"


def propose_syllable_candidates(
    phonemes: list[Phone],
    phone_status: dict[Phone, str] | None = None,
    speech_without_phones: list[tuple[float, float]] | None = None,
) -> tuple[list[SyllableCandidate], list[tuple[int, list[ClassifiedPhone]]]]:
    """Build tentative multi-nucleus candidates, retaining unassigned phones."""
    phone_status = phone_status or {}
    speech_without_phones = speech_without_phones or []
    ordered = sorted(phonemes, key=lambda phone: phone[0])
    chunks: list[list[Phone]] = []
    current: list[Phone] = []
    for phone in ordered:
        if current:
            previous_end = current[-1][0] + current[-1][1]
            if phone[0] - previous_end >= SYLLABLE_PAUSE_SPLIT_SECONDS:
                chunks.append(current)
                current = []
        current.append(phone)
    if current:
        chunks.append(current)

    candidates: list[SyllableCandidate] = []
    no_nucleus_runs: list[tuple[int, list[ClassifiedPhone]]] = []
    for chunk_index, chunk in enumerate(chunks, 1):
        classified = [
            (phone, classify_phone(phone[2]), phone_status.get(phone, "phoneme_detected"))
            for phone in chunk
        ]
        nuclei = [
            index for index, (phone, phone_class, _) in enumerate(classified)
            if phone_class == "vowel" or any(mark in phone[2] for mark in SYLLABIC_MARKS)
        ]
        if not nuclei:
            no_nucleus_runs.append(
                (chunk_index, [(phone, phone_class) for phone, phone_class, _ in classified])
            )
            continue

        nucleus_groups: list[list[int]] = []
        group_anchors: list[float] = []
        for nucleus_position, nucleus_index in enumerate(nuclei):
            previous_nucleus = nuclei[nucleus_position - 1] if nucleus_position else -1
            onset_source = classified[previous_nucleus + 1:nucleus_index]
            onset_anchor = (
                onset_source[0][0][0]
                if onset_source else classified[nucleus_index][0][0]
            )
            if nucleus_groups:
                intervening_phones = classified[nucleus_groups[-1][-1] + 1:nucleus_index]
                if (not intervening_phones
                        and onset_anchor - group_anchors[-1] <= SYLLABLE_CANDIDATE_LINK_GAP):
                    nucleus_groups[-1].append(nucleus_index)
                    continue
            nucleus_groups.append([nucleus_index])
            group_anchors.append(onset_anchor)

        for group_index, nucleus_group in enumerate(nucleus_groups):
            first_nucleus = nucleus_group[0]
            last_nucleus = nucleus_group[-1]
            previous_group_end = nucleus_groups[group_index - 1][-1] if group_index else -1
            next_group_start = (
                nucleus_groups[group_index + 1][0]
                if group_index + 1 < len(nucleus_groups)
                else len(classified)
            )
            prefix = classified[previous_group_end + 1:first_nucleus]
            internal = [
                item
                for left_nucleus, right_nucleus in zip(nucleus_group, nucleus_group[1:])
                for item in classified[left_nucleus + 1:right_nucleus]
            ]
            suffix = classified[last_nucleus + 1:next_group_start]

            onset_source = prefix if group_index == 0 else []
            coda_source = suffix if group_index == len(nucleus_groups) - 1 else []
            ambiguous_source = internal + (prefix if group_index > 0 else [])
            statuses = set()
            if ambiguous_source:
                statuses.add("uncertain")

            onset = []
            coda = []
            ambiguous = []
            for phone, phone_class, status in onset_source:
                if phone_class == "consonant" and status == "phoneme_detected":
                    onset.append((phone, phone_class))
                else:
                    ambiguous.append((phone, phone_class))
                    statuses.add("uncertain")
            for phone, phone_class, status in coda_source:
                if phone_class == "consonant" and status == "phoneme_detected":
                    coda.append((phone, phone_class))
                else:
                    ambiguous.append((phone, phone_class))
                    statuses.add("uncertain")
            for phone, phone_class, status in ambiguous_source:
                ambiguous.append((phone, phone_class))
                if status != "phoneme_detected" or phone_class == "unknown":
                    statuses.add("uncertain")
            ambiguous.sort(key=lambda item: item[0][0])

            nuclei_phones = []
            for nucleus_index in nucleus_group:
                phone, phone_class, status = classified[nucleus_index]
                nuclei_phones.append((phone, phone_class))
                if status != "phoneme_detected":
                    statuses.add("uncertain")
            if len(nucleus_group) > 1:
                statuses.add("uncertain")

            candidate_phones = onset + nuclei_phones + coda + ambiguous
            candidate_start = min(phone[0] for phone, _ in candidate_phones)
            candidate_end = max(phone[0] + phone[1] for phone, _ in candidate_phones)
            has_uncertain_phone_evidence = any(
                phone_status.get(phone, "phoneme_detected") != "phoneme_detected"
                or phone_class == "unknown"
                for phone, phone_class in candidate_phones
            )
            if has_uncertain_phone_evidence and any(
                max(0.0, max(candidate_start, speech_start) - min(candidate_end, speech_end))
                <= INCOMPLETE_NEARBY_SECONDS
                for speech_start, speech_end in speech_without_phones
            ):
                statuses.add("incomplete")
            if not statuses:
                statuses.add("provisional")

            candidates.append(SyllableCandidate(
                chunk_index,
                onset,
                nuclei_phones,
                coda,
                ambiguous,
                sorted(statuses),
            ))

    return candidates, no_nucleus_runs


def format_seconds(value: float) -> str:
    return f"{value:.3f}s"


def padded_playback_interval(
    phone_start: float,
    phone_duration: float,
    padding_seconds: float,
    audio_duration: float,
) -> tuple[float, float]:
    """Clamp a phone interval plus padding to the original audio duration."""
    padding = max(0.0, padding_seconds)
    start = max(0.0, phone_start - padding)
    end = min(audio_duration, phone_start + phone_duration + padding)
    return start, max(start, end)


def write_timeline_svg(
    audio: np.ndarray,
    sample_rate: int,
    segments_by_region: list[list[tuple[float, float]]],
    phonemes: list[tuple[float, float, str]],
    grouped: list[list[list[tuple[float, float, str]]]],
    unrecognized_segments: list[tuple[int, int, tuple[float, float]]],
    uncertain_by_region: list[list[tuple[tuple[float, float, str], str, int | None, float]]],
    uncertain_outside: list[tuple[float, float, str]],
    output_path: Path,
) -> None:
    """Write a self-contained SVG with waveform, speech gaps, segments, and phones."""
    width = 1440
    left = 260
    right = 28
    plot_width = width - left - right
    duration = len(audio) / sample_rate
    if duration <= 0:
        raise ValueError("Cannot plot an empty recording")
    x_scale = plot_width / duration
    waveform_top = 76
    waveform_height = 142
    segment_top = 270
    segment_row_height = 30
    segment_count = sum(len(region) for region in segments_by_region)
    phone_top = segment_top + segment_count * segment_row_height + 64
    phone_row_height = 25
    overview_height = phone_top + len(phonemes) * phone_row_height + 70
    overview_bottom = overview_height - 48
    center_y = waveform_top + waveform_height / 2
    amplitude = max(float(np.max(np.abs(audio))), 1e-6)
    amplitude_scale = waveform_height * 0.44 / amplitude

    colors = {
        "phoneme_detected": "#087f8c",
        "boundary_phoneme": "#d97706",
        "partial_overlap": "#c2410c",
        "uncertain_between_segments": "#a16207",
        "uncertain_outside": "#64748b",
    }
    phone_status = {phone: "phoneme_detected" for phone in phonemes}
    unrecognized_keys = {
        (region_index, segment_index)
        for region_index, segment_index, _ in unrecognized_segments
    }
    phone_overlap: dict[tuple[float, float, str], float] = {}
    for region_uncertainties in uncertain_by_region:
        for phone, status, _, overlap in region_uncertainties:
            phone_status[phone] = status
            if status == "partial_overlap":
                phone_overlap[phone] = overlap
    for phone in uncertain_outside:
        phone_status[phone] = "uncertain_outside"

    region_phones = [
        [phone for phone in phonemes if phone[0] + phone[1] > start and phone[0] < end]
        for start, end in (
            (region[0][0], region[-1][1]) for region in segments_by_region if region
        )
    ]
    zoom_panel_heights = [150 + len(phones) * 22 for phones in region_phones]
    zoom_top = overview_height + 42
    height = zoom_top + sum(zoom_panel_heights) + max(0, len(zoom_panel_heights) - 1) * 18 + 24

    def x_at(time: float) -> float:
        return left + max(0.0, min(duration, time)) * x_scale

    def phone_play_attributes(phone: Phone, index: int) -> str:
        start, phone_duration, symbol = phone
        label = (
            f"Play predicted phoneme {symbol}, interval starts at {start:.3f} seconds "
            f"and lasts {phone_duration:.3f} seconds"
        )
        return (
            'class="phoneme-interval" role="button" tabindex="0" '
            f'data-phone-start="{start:.6f}" '
            f'data-phone-duration="{phone_duration:.6f}" '
            f'aria-label="{html.escape(label, quote=True)}" data-phone-index="{index}"'
        )

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#17212b}'
        '.muted{fill:#667085}.grid{stroke:#d9e0e5;stroke-width:1}'
        '.axis{stroke:#45515c;stroke-width:1.2}</style>',
        '<text x="24" y="32" font-size="21" font-weight="700">Audio analysis timeline</text>',
        f'<text x="24" y="54" font-size="12" class="muted">'
        f'{html.escape(output_path.name)} · Allosaurus intervals are estimates, not exact boundaries</text>',
    ]

    silence_intervals = find_silence_intervals(duration, segments_by_region)
    for silence_start, silence_end in silence_intervals:
        elements.append(
            f'<rect x="{x_at(silence_start):.2f}" y="{waveform_top}" '
            f'width="{max(1.0, (silence_end - silence_start) * x_scale):.2f}" '
            f'height="{overview_bottom - waveform_top}" fill="#d8dee5" opacity="0.48"/>'
        )

    for index in range(6):
        y = waveform_top + index * waveform_height / 5
        elements.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" '
                        f'y2="{y:.2f}" class="grid"/>')
    elements.append(f'<line x1="{left}" y1="{center_y:.2f}" x2="{width-right}" '
                    f'y2="{center_y:.2f}" class="axis"/>')

    bin_size = max(1, int(np.ceil(len(audio) / plot_width)))
    waveform_path = []
    for start in range(0, len(audio), bin_size):
        chunk = audio[start:start + bin_size]
        x = x_at(start / sample_rate)
        y1 = center_y - float(np.max(chunk)) * amplitude_scale
        y2 = center_y - float(np.min(chunk)) * amplitude_scale
        waveform_path.append(f"M{x:.2f},{y1:.2f}V{y2:.2f}")
    elements.append(f'<path d="{"".join(waveform_path)}" fill="none" '
                    'stroke="#155e75" stroke-width="0.8"/>')
    elements.append('<text x="24" y="151" font-size="14" font-weight="600">Waveform</text>')
    elements.append('<text x="24" y="166" font-size="11" class="muted">amplitude</text>')

    segment_index = 0
    for region_index, region in enumerate(segments_by_region, 1):
        for local_index, (start, end) in enumerate(region, 1):
            y = segment_top + segment_index * segment_row_height
            unrecognized = (region_index - 1, local_index - 1) in unrecognized_keys
            segment_fill = "#f97316" if unrecognized else "#65a30d"
            segment_stroke = "#c2410c" if unrecognized else "#3f6212"
            elements.append(f'<text x="24" y="{y + 16}" font-size="12" font-weight="600">'
                            f'R{region_index}.S{local_index}</text>')
            elements.append(f'<line x1="{left}" y1="{y + 12}" x2="{width-right}" '
                            f'y2="{y + 12}" stroke="#e8edf0"/>')
            elements.append(f'<rect x="{x_at(start):.2f}" y="{y}" '
                            f'width="{max(1.0, (end-start)*x_scale):.2f}" height="24" '
                            f'rx="2" fill="{segment_fill}" stroke="{segment_stroke}"/>')
            segment_index += 1
    elements.append('<text x="24" y="250" font-size="14" font-weight="600">'
                    'Speech segments</text>')

    elements.append(f'<text x="24" y="{phone_top - 18}" font-size="14" '
                    'font-weight="600">Allosaurus phonemes</text>')
    for index, (start, phone_duration, symbol) in enumerate(phonemes):
        y = phone_top + index * phone_row_height
        end = start + phone_duration
        status = phone_status.get((start, phone_duration, symbol), "phoneme_detected")
        color = colors[status]
        overlap_text = (
            f' · {phone_overlap[(start, phone_duration, symbol)] * 1000:.0f}ms overlap'
            if (start, phone_duration, symbol) in phone_overlap else ""
        )
        elements.append(f'<text x="24" y="{y + 13}" font-size="11">'
                        f'{html.escape(symbol)} · {status}{overlap_text}</text>')
        elements.append(f'<line x1="{left}" y1="{y + 19}" x2="{width-right}" '
                        f'y2="{y + 19}" stroke="#f0f2f4"/>')
        elements.append(f'<rect {phone_play_attributes((start, phone_duration, symbol), index + 1)} '
                f'x="{x_at(start):.2f}" y="{y + 3}" '
                        f'width="{max(3.0, phone_duration*x_scale):.2f}" height="13" '
                        f'rx="2" fill="{color}"/>')

    tick_step = 0.5 if duration <= 10 else max(1, int(np.ceil(duration / 20)))
    tick = 0.0
    while tick <= duration:
        x = x_at(tick)
        elements.append(f'<line x1="{x:.2f}" y1="{waveform_top}" x2="{x:.2f}" '
                        f'y2="{overview_bottom}" stroke="#9aa5ae" stroke-width="0.7" '
                        'opacity="0.35"/>')
        elements.append(f'<line x1="{x:.2f}" y1="{overview_bottom}" x2="{x:.2f}" '
                        f'y2="{overview_bottom + 5}" class="axis"/>')
        elements.append(f'<text x="{x:.2f}" y="{overview_bottom + 21}" text-anchor="middle" '
                        f'font-size="11">{tick:.1f}s</text>')
        tick += tick_step

    legend_y = overview_height - 12
    legend_items = [
        ("#65a30d", "speech_detected"),
        ("#f97316", "unrecognized_speech"),
        (colors["phoneme_detected"], "phoneme_detected"),
        (colors["boundary_phoneme"], "boundary_phoneme"),
        (colors["partial_overlap"], "partial_overlap"),
        ("#d8dee5", "silence_detected"),
    ]
    cursor_x = left
    for color, label in legend_items:
        elements.append(f'<rect x="{cursor_x}" y="{legend_y - 10}" width="12" '
                        f'height="10" fill="{color}"/>')
        elements.append(f'<text x="{cursor_x + 17}" y="{legend_y}" font-size="10">'
                        f'{label}</text>')
        cursor_x += 17 + len(label) * 6.2 + 20

    elements.append(f'<text x="24" y="{zoom_top - 16}" font-size="17" '
                    'font-weight="700">Zoomed speech regions</text>')
    panel_y = zoom_top
    for region_index, (region, phones, panel_height) in enumerate(
        zip(segments_by_region, region_phones, zoom_panel_heights), 1
    ):
        if not region:
            continue
        region_start, region_end = region[0][0], region[-1][1]
        padding = min(0.12, max(0.04, (region_end - region_start) * 0.08))
        zoom_start = max(0.0, region_start - padding)
        zoom_end = min(duration, region_end + padding)
        zoom_width = max(zoom_end - zoom_start, 1e-6)

        def zoom_x(time: float) -> float:
            bounded = max(zoom_start, min(zoom_end, time))
            return left + (bounded - zoom_start) / zoom_width * plot_width

        elements.append(f'<rect x="12" y="{panel_y}" width="{width-24}" '
                        f'height="{panel_height}" rx="3" fill="#fbfcfd" '
                        'stroke="#b8c2cc"/>')
        elements.append(f'<text x="24" y="{panel_y + 22}" font-size="14" '
                        f'font-weight="700">Region {region_index} zoom · '
                        f'{region_start:.3f}s–{region_end:.3f}s</text>')
        elements.append(f'<text x="{width-right}" y="{panel_y + 22}" '
                'text-anchor="end" font-size="10" class="muted">'
                'Phone intervals are model predictions, not verified sounds</text>')

        for silence_start, silence_end in silence_intervals:
            clipped_start = max(zoom_start, silence_start)
            clipped_end = min(zoom_end, silence_end)
            if clipped_start < clipped_end:
                elements.append(f'<rect x="{zoom_x(clipped_start):.2f}" '
                                f'y="{panel_y + 30}" '
                                f'width="{max(1.0, (clipped_end-clipped_start)/zoom_width*plot_width):.2f}" '
                                f'height="{panel_height - 48}" fill="#d8dee5" opacity="0.55"/>')

        wave_top = panel_y + 34
        wave_height = 50
        wave_center = wave_top + wave_height / 2
        sample_start = max(0, int(zoom_start * sample_rate))
        sample_end = min(len(audio), int(np.ceil(zoom_end * sample_rate)))
        zoom_audio = audio[sample_start:sample_end]
        zoom_amplitude = max(float(np.max(np.abs(zoom_audio))), 1e-6)
        zoom_amplitude_scale = wave_height * 0.44 / zoom_amplitude
        zoom_bin = max(1, int(np.ceil(len(zoom_audio) / plot_width)))
        zoom_path = []
        for offset in range(0, len(zoom_audio), zoom_bin):
            chunk = zoom_audio[offset:offset + zoom_bin]
            time = (sample_start + offset) / sample_rate
            y1 = wave_center - float(np.max(chunk)) * zoom_amplitude_scale
            y2 = wave_center - float(np.min(chunk)) * zoom_amplitude_scale
            zoom_path.append(f'M{zoom_x(time):.2f},{y1:.2f}V{y2:.2f}')
        elements.append(f'<path d="{"".join(zoom_path)}" fill="none" '
                        'stroke="#155e75" stroke-width="1.1"/>')
        elements.append(f'<text x="24" y="{wave_center + 4:.2f}" font-size="11">Waveform</text>')

        speech_y = panel_y + 91
        elements.append(f'<text x="24" y="{speech_y + 13}" font-size="11">Speech</text>')
        for segment_index, (start, end) in enumerate(region):
            is_unrecognized = (region_index - 1, segment_index) in unrecognized_keys
            fill = "#f97316" if is_unrecognized else "#65a30d"
            elements.append(f'<rect x="{zoom_x(start):.2f}" y="{speech_y}" '
                            f'width="{max(1.0, (end-start)/zoom_width*plot_width):.2f}" '
                            f'height="18" rx="2" fill="{fill}"/>')

        phone_rows_top = panel_y + 119
        for phone_index, phone in enumerate(phones, 1):
            start, phone_duration, symbol = phone
            end = start + phone_duration
            y = phone_rows_top + (phone_index - 1) * 22
            status = phone_status.get(phone, "phoneme_detected")
            color = colors[status]
            label = f'P{phone_index} {symbol} · {status} · {start:.3f}s + {phone_duration:.3f}s'
            elements.append(f'<text x="24" y="{y + 13}" font-size="10">'
                            f'{html.escape(label)}</text>')
            elements.append(f'<line x1="{left}" y1="{y + 18}" x2="{width-right}" '
                            f'y2="{y + 18}" stroke="#e8edf0"/>')
            bar_start = max(zoom_start, start)
            bar_end = min(zoom_end, end)
            if bar_start < bar_end:
                elements.append(f'<rect {phone_play_attributes(phone, phone_index)} '
                                f'x="{zoom_x(bar_start):.2f}" y="{y + 3}" '
                                f'width="{max(2.0, (bar_end-bar_start)/zoom_width*plot_width):.2f}" '
                                f'height="12" rx="2" fill="{color}"/>')

        zoom_axis_y = panel_y + panel_height - 18
        for tick_index in range(5):
            tick_time = zoom_start + zoom_width * tick_index / 4
            tick_x = zoom_x(tick_time)
            elements.append(f'<line x1="{tick_x:.2f}" y1="{panel_y + 30}" '
                            f'x2="{tick_x:.2f}" y2="{zoom_axis_y}" '
                            'stroke="#87939f" stroke-width="0.65" opacity="0.35"/>')
            elements.append(f'<text x="{tick_x:.2f}" y="{zoom_axis_y + 13}" '
                            'text-anchor="middle" font-size="10">'
                            f'{tick_time:.3f}s</text>')
        panel_y += panel_height + 18

    elements.append("</svg>")
    output_path.write_text("\n".join(elements), encoding="utf-8")


def write_timeline_player(
        svg_path: Path,
        wav_path: Path,
        output_path: Path,
        padding_seconds: float,
) -> None:
        """Write an HTML companion that plays original-WAV phone intervals on selection."""
        relative_audio = os.path.relpath(wav_path.resolve(), output_path.parent.resolve())
        audio_uri = quote(relative_audio.replace(os.sep, "/"), safe="/")
        svg_markup = svg_path.read_text(encoding="utf-8")
        page = f'''<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Phoneme interval player</title>
    <style>
        :root {{ color-scheme: light; font-family: system-ui, sans-serif; color: #17212b; background: #f3f6f7; }}
        body {{ margin: 0; }}
        header {{ display: flex; align-items: center; flex-wrap: wrap; gap: 16px; padding: 14px 20px; background: #fff; border-bottom: 1px solid #d5dde2; }}
        h1 {{ margin: 0; font-size: 18px; }}
        .controls {{ display: flex; align-items: center; flex-wrap: wrap; gap: 12px; }}
        label {{ font-size: 13px; }}
        input {{ width: 76px; padding: 5px; }}
        input[type=file] {{ width: 230px; padding: 0; font-size: 12px; }}
        audio {{ height: 34px; }}
        #status {{ margin: 0; font-size: 13px; color: #45515c; }}
        #timeline {{ overflow: auto; padding: 14px; }}
        #timeline svg {{ display: block; width: 100%; height: auto; min-width: 900px; background: #fff; }}
        .phoneme-interval {{ cursor: pointer; outline: none; }}
        .phoneme-interval:hover, .phoneme-interval:focus, .phoneme-interval.playing {{ stroke: #111827; stroke-width: 2; }}
    </style>
</head>
<body>
    <header>
        <h1>Phoneme interval player</h1>
        <div class="controls">
            <audio id="audio" controls preload="metadata" src="{html.escape(audio_uri, quote=True)}"></audio>
            <label>Padding (seconds)
                <input id="padding" type="number" min="0" max="1" step="0.025" value="{padding_seconds:.3f}">
            </label>
            <label>Original WAV
                <input id="wav-file" type="file" accept=".wav,audio/wav">
            </label>
            <p id="status" aria-live="polite">Select a phone interval to audition that portion of the original WAV.</p>
        </div>
    </header>
    <main id="timeline">{svg_markup}</main>
    <script>
        const audio = document.getElementById('audio');
        const paddingInput = document.getElementById('padding');
        const wavPicker = document.getElementById('wav-file');
        const status = document.getElementById('status');
        let stopAt = null;
        let activeInterval = null;
        let audioObjectUrl = null;

        wavPicker.addEventListener('change', () => {{
            const file = wavPicker.files[0];
            if (!file) return;
            if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
            audioObjectUrl = URL.createObjectURL(file);
            audio.src = audioObjectUrl;
            audio.load();
            status.textContent = `Loaded original WAV: ${{file.name}}`;
        }});
        audio.addEventListener('error', () => {{
            status.textContent = 'Original WAV could not be loaded. Choose the WAV file above.';
        }});

        async function playInterval(target) {{
            const start = Number(target.dataset.phoneStart);
            const phoneDuration = Number(target.dataset.phoneDuration);
            const padding = Math.max(0, Number(paddingInput.value) || 0);
            if (audio.readyState < 1) {{
                status.textContent = 'Loading original WAV…';
                await new Promise((resolve, reject) => {{
                    audio.addEventListener('loadedmetadata', resolve, {{ once: true }});
                    audio.addEventListener('error', reject, {{ once: true }});
                }}).catch(() => {{ status.textContent = 'Could not load the original WAV.'; }});
                if (audio.readyState < 1) return;
            }}
            const playbackStart = Math.max(0, start - padding);
            stopAt = Math.min(audio.duration, start + phoneDuration + padding);
            audio.pause();
            audio.currentTime = playbackStart;
            if (activeInterval) activeInterval.classList.remove('playing');
            activeInterval = target;
            activeInterval.classList.add('playing');
            status.textContent = `Predicted ${{target.getAttribute('aria-label')}}; playing ${{playbackStart.toFixed(3)}}–${{stopAt.toFixed(3)}}s with padding.`;
            try {{
                await audio.play();
            }} catch (error) {{
                status.textContent = 'Playback was blocked. Use the audio controls or open this player in a browser.';
            }}
        }}

        document.querySelectorAll('.phoneme-interval').forEach((target) => {{
            target.addEventListener('click', () => playInterval(target));
            target.addEventListener('keydown', (event) => {{
                if (event.key === 'Enter' || event.key === ' ') {{
                    event.preventDefault();
                    playInterval(target);
                }}
            }});
        }});
        audio.addEventListener('timeupdate', () => {{
            if (stopAt !== null && audio.currentTime >= stopAt) {{
                audio.pause();
                audio.currentTime = stopAt;
                stopAt = null;
                status.textContent = 'Interval playback finished.';
                if (activeInterval) activeInterval.classList.remove('playing');
            }}
        }});
    </script>
</body>
</html>
'''
        output_path.write_text(page, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Waveform pause and Allosaurus phoneme analysis")
    parser.add_argument("wav", nargs="?", default="~/Downloads/Test.wav", help="Input WAV path")
    parser.add_argument("--margin-db", type=float, default=12.0,
                        help="Speech must be this many dB above the estimated noise floor")
    parser.add_argument("--noise-calibration-seconds", type=float, default=0.5,
                        help="Initial quiet duration used to estimate the noise floor")
    parser.add_argument("--allosaurus-python", default="~/Projects/assistant/allosaurus-test/.venv/bin/python",
                        help="Python executable in the Allosaurus environment")
    parser.add_argument("--timeline", help="SVG output path (default: beside the WAV file)")
    parser.add_argument("--player-html", help="Interactive HTML output path (default: beside the SVG)")
    parser.add_argument("--playback-padding", type=float, default=0.125,
                        help="Seconds of original audio to include before and after each phone")
    parser.add_argument("--lexicon", help="Tab-separated pronunciation lexicon for word reconstruction")
    args = parser.parse_args()

    wav_path = Path(args.wav).expanduser().resolve()
    allosaurus_python = str(Path(args.allosaurus_python).expanduser())
    timeline_path = (
        Path(args.timeline).expanduser().resolve()
        if args.timeline
        else wav_path.with_name(f"{wav_path.stem}_timeline.svg")
    )
    player_path = (
        Path(args.player_html).expanduser().resolve()
        if args.player_html
        else timeline_path.with_suffix(".html")
    )
    if args.playback_padding < 0:
        parser.error("--playback-padding must be zero or greater")
    if args.noise_calibration_seconds <= 0:
        parser.error("--noise-calibration-seconds must be greater than zero")

    if not wav_path.is_file():
        parser.error(f"WAV file not found: {wav_path}")

    audio, sample_rate = load_mono_16k(wav_path)
    rms, times = frame_rms(audio, sample_rate)
    noise_floor, noise_std, calibration_used_seconds = estimate_noise_floor(
        rms, times, args.noise_calibration_seconds
    )
    speech_regions, segments_by_region, pauses = detect_speech_and_pauses(
        rms, times, noise_floor, noise_std, args.margin_db
    )

    print(f"Input: {wav_path}")
    print(f"Converted: mono, {TARGET_RATE // 1000} kHz")
    print(f"Duration: {format_seconds(len(audio) / sample_rate)}")
    print(f"Noise calibration: initial {calibration_used_seconds:.3f}s "
          "(assumed quiet)")
    print(f"Estimated noise floor RMS: {noise_floor:.6f}")
    detection_threshold = calculate_detection_threshold(
        noise_floor, noise_std, args.margin_db
    )
    print(f"Speech detection threshold RMS: {detection_threshold:.6f}")
    print(f"Speech margin: {args.margin_db:.1f} dB")

    print("\nDetected speech regions:")
    if speech_regions:
        for index, (start, end) in enumerate(speech_regions, 1):
            print(f"  Region {index}: {format_seconds(start)} - {format_seconds(end)}")
    else:
        print("  (none detected)")

    with tempfile.TemporaryDirectory(prefix="allosaurus-") as temp_dir:
        temp_wav = Path(temp_dir) / "converted.wav"
        pcm16 = np.round(np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(temp_wav), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(TARGET_RATE)
            wav.writeframes(pcm16.astype("<i2", copy=False).tobytes())
        phonemes = run_allosaurus(temp_wav, allosaurus_python)

    print("\nAllosaurus phoneme predictions (not verified speech truth):")
    print("  Predicted timestamps and durations are estimates, not exact acoustic boundaries.")
    if phonemes:
        for start, duration, phoneme in phonemes:
            print(f"  {format_seconds(start)} + {format_seconds(duration)}  {phoneme}")
    else:
        print("  (no phonemes returned)")

    print("\nWord reconstruction:")
    if not args.lexicon:
        reconstruction = None
    else:
        reconstruction = reconstruct_allosaurus_output(phonemes, args.lexicon)
    if not args.lexicon:
        print("  Not available: no pronunciation lexicon supplied.")
        if phonemes:
            print("  Allosaurus phone tuples:")
            for start, duration, phone in phonemes:
                print(f"    {format_seconds(start)} + {format_seconds(duration)}  {phone}")
        else:
            print("  Allosaurus returned no phone tuples.")
        print("  Add --lexicon /path/to/lexicon.tsv to generate word hypotheses.")
    elif reconstruction is not None:
        print("  Word reconstruction hypotheses:")
        if reconstruction.candidates:
            for candidate in reconstruction.candidates:
                print(f"  {candidate.language}/{candidate.word}: score={candidate.score:.4f}, "
                      f"edits={candidate.edit_distance}, "
                      f"approx={format_seconds(candidate.start)}-{format_seconds(candidate.end)}, "
                      f"{candidate.evidence}")
        else:
            print("  (no word candidates returned)")
        if reconstruction.unassigned_phones:
            print("  Unassigned: " + " ".join(phone[2] for phone in reconstruction.unassigned_phones))

    groups, uncertain_by_region, uncertain_outside = segment_phonemes(
        phonemes, segments_by_region
    )
    phone_status = {phone: "phoneme_detected" for phone in phonemes}
    for region_uncertainties in uncertain_by_region:
        for phone, status, _, _ in region_uncertainties:
            phone_status[phone] = status
    for phone in uncertain_outside:
        phone_status[phone] = "uncertain_outside"

    unrecognized_segments = find_unrecognized_speech_segments(
        segments_by_region, groups, uncertain_by_region
    )
    speech_without_phones = [segment for _, _, segment in unrecognized_segments]
    unrecognized_keys = {
        (region_index, segment_index)
        for region_index, segment_index, _ in unrecognized_segments
    }

    syllables, no_nucleus_runs = propose_syllable_candidates(
        phonemes, phone_status, speech_without_phones
    )
    print("\nSyllable candidates (heuristic; not word guesses):")
    print("  Ambiguous consonants are retained without forcing onset/coda assignment.")
    if syllables:
        for index, candidate in enumerate(syllables, 1):
            all_parts = (
                candidate.onset + candidate.nuclei + candidate.coda
                + candidate.ambiguous_phones
            )
            candidate_start = min(phone[0][0] for phone in all_parts)
            candidate_end = max(phone[0][0] + phone[0][1] for phone in all_parts)

            def show_part(part: list[ClassifiedPhone]) -> str:
                return " ".join(
                    f"{phone[2]} ({kind}; {phone_status.get(phone, 'phoneme_detected')})"
                    for phone, kind in part
                ) or "-"

            print(f"  Candidate {index} (run {candidate.run}, status: "
                  f"{', '.join(candidate.statuses)}; approx "
                  f"{format_seconds(candidate_start)}-{format_seconds(candidate_end)}):")
            print(f"    onset: {show_part(candidate.onset)}")
            nuclei_text = []
            for nucleus_phone, nucleus_class in candidate.nuclei:
                nucleus_kind = (
                    "syllabic consonant"
                    if any(mark in nucleus_phone[2] for mark in SYLLABIC_MARKS)
                    else nucleus_class
                )
                nuclei_text.append(
                    f"{nucleus_phone[2]} ({nucleus_kind}; "
                    f"{phone_status.get(nucleus_phone, 'phoneme_detected')})"
                )
            print(f"    possible nuclei: {'; '.join(nuclei_text)}")
            print(f"    coda: {show_part(candidate.coda)}")
            print(f"    ambiguous phones: {show_part(candidate.ambiguous_phones)}")
    else:
        print("  (no vowel or syllabic-consonant nuclei detected)")

    if no_nucleus_runs:
        print("  Consonant/unknown-only runs (not syllable candidates):")
        for run_index, run in no_nucleus_runs:
            details = " ".join(
                f"{phone[2]} ({kind}; {phone_status.get(phone, 'phoneme_detected')})"
                for phone, kind in run
            )
            print(f"    Run {run_index}: {details}")

    print("\nSpeech regions with assigned phonemes:")
    if speech_regions:
        for index, ((start, end), segments, region_groups) in enumerate(
            zip(speech_regions, segments_by_region, groups), 1
        ):
            print(f"  Region {index}: {format_seconds(start)} - {format_seconds(end)}")
            for segment_index, ((segment_start, segment_end), group) in enumerate(
                zip(segments, region_groups)
            ):
                segment_label = (
                    "unrecognized_speech"
                    if (index - 1, segment_index) in unrecognized_keys
                    else "speech_detected"
                )
                print(f"    {segment_label}: Segment {segment_index + 1}, "
                      f"{format_seconds(segment_start)} - {format_seconds(segment_end)} "
                      f"({segment_end - segment_start:.3f}s)")
                if group:
                    for phone_start, duration, phoneme in group:
                        print(f"      phoneme_detected: {format_seconds(phone_start)} + "
                              f"{format_seconds(duration)}  {phoneme}")
                partials = [
                    (phone, overlap)
                    for phone, status, target_segment, overlap in uncertain_by_region[index - 1]
                    if status == "partial_overlap" and target_segment == segment_index
                ]
                for (phone_start, duration, phoneme), overlap in partials:
                    print(f"      partial_overlap: phoneme_detected "
                          f"{format_seconds(phone_start)} + {format_seconds(duration)}  "
                          f"{phoneme}; overlaps by {overlap:.3f}s")

                if segment_index < len(segments) - 1:
                    pause_start, pause_end = segment_end, segments[segment_index + 1][0]
                    pause_kind = classify_pause(pause_end - pause_start)
                    print(f"      {pause_kind}: {format_seconds(pause_start)} - "
                          f"{format_seconds(pause_end)} ({pause_end - pause_start:.3f} s)")

            for phoneme, status, target_segment, overlap in uncertain_by_region[index - 1]:
                if status == "partial_overlap":
                    continue
                phone_start, duration, symbol = phoneme
                print(f"    {status}: phoneme_detected: "
                      f"{format_seconds(phone_start)} + {format_seconds(duration)}  {symbol}")
    else:
        print("  (no speech regions detected)")

    print("\nUnrecognized speech (speech detected, no phoneme prediction):")
    if unrecognized_segments:
        for region_index, segment_index, (start, end) in unrecognized_segments:
            print(f"  Region {region_index + 1}, Segment {segment_index + 1}: "
                  f"{format_seconds(start)} - {format_seconds(end)} "
                  f"({end - start:.3f}s)")
    else:
        print("  (none)")

    print("\nPhonemes outside detected speech regions:")
    if uncertain_outside:
        for start, duration, phoneme in uncertain_outside:
            print(f"  uncertain: phoneme_detected without speech_detected; "
                  f"{format_seconds(start)} + {format_seconds(duration)}  {phoneme}")
    else:
        print("  (none)")

    write_timeline_svg(
        audio,
        sample_rate,
        segments_by_region,
        phonemes,
        groups,
        unrecognized_segments,
        uncertain_by_region,
        uncertain_outside,
        timeline_path,
    )
    write_timeline_player(timeline_path, wav_path, player_path, args.playback_padding)
    print(f"\nTimeline saved: {timeline_path}")
    print(f"Interactive player saved: {player_path} (padding: {args.playback_padding:.3f}s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



# launch: python allosaurus_analysis.py ~/Downloads/Test.wav