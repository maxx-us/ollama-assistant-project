"""First-pass phoneme-to-word candidate reconstruction.

This module is deliberately independent of allosaurus_analysis.py.
It consumes the existing phone tuples: (start_seconds, duration_seconds, symbol).

It does not claim that a candidate is the correct word. Scores are similarity
scores, not calibrated probabilities. A caller supplies a pronunciation lexicon.
"""
from __future__ import annotations

from dataclasses import dataclass
import unicodedata
from typing import Iterable, Mapping, Sequence

Phone = tuple[float, float, str]


@dataclass(frozen=True)
class WordPronunciation:
    language: str
    word: str
    phones: tuple[str, ...]


@dataclass(frozen=True)
class WordCandidate:
    language: str
    word: str
    score: float
    edit_distance: int
    observed_phones: tuple[str, ...]
    expected_phones: tuple[str, ...]
    start: float
    end: float
    evidence: str


@dataclass(frozen=True)
class ReconstructionResult:
    candidates: tuple[WordCandidate, ...]
    unassigned_phones: tuple[Phone, ...]
    note: str = (
        "Candidates are hypotheses based on the supplied pronunciation lexicon; "
        "scores are similarity scores, not probabilities."
    )


def _normalise_phone(phone: str) -> str:
    """Canonical Unicode only; do not strip IPA marks that may distinguish sounds."""
    return unicodedata.normalize("NFC", phone.strip())


def _edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Levenshtein distance over phone tokens, not characters."""
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,       # insertion
                previous[j] + 1,       # deletion
                previous[j - 1] + (a != b),
            ))
        previous = current
    return previous[-1]


def phones_from_syllable_candidates(
    syllables: Iterable[object],
    unresolved_runs: Iterable[tuple[int, list[tuple[Phone, str]]]] = (),
) -> list[Phone]:
    """Recover the original time-ordered phones from existing syllable outputs.

    The current SyllableCandidate stores phones in onset/nucleus/coda/ambiguous
    buckets. Sorting by timestamp restores their chronological order. Unresolved
    consonant-only runs are included too.
    """
    phones: list[Phone] = []
    for syllable in syllables:
        for field in ("onset", "nuclei", "coda", "ambiguous_phones"):
            for item in getattr(syllable, field, ()):
                phone = item[0]
                phones.append(phone)
    for _run_id, run in unresolved_runs:
        for phone, _phone_class in run:
            phones.append(phone)

    # De-duplicate exact phone tuples while preserving one copy.
    unique = list(dict.fromkeys(phones))
    return sorted(unique, key=lambda p: (p[0], p[1]))


def reconstruct_word_candidates(
    phonemes: Sequence[Phone],
    lexicon: Sequence[WordPronunciation],
    *,
    max_edit_distance: int = 2,
    top_k: int = 5,
    max_extra_phones: int = 2,
    min_score: float = 0.0,
) -> ReconstructionResult:
    """Find word hypotheses matching contiguous spans of the observed phone stream.

    Each lexicon pronunciation is compared against windows whose lengths differ
    by at most max_extra_phones. This first version intentionally does not insert
    guessed word boundaries or combine several words into a sentence.
    """
    if max_edit_distance < 0:
        raise ValueError("max_edit_distance must be >= 0")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if max_extra_phones < 0:
        raise ValueError("max_extra_phones must be >= 0")

    ordered = sorted(phonemes, key=lambda p: p[0])
    observed = [_normalise_phone(p[2]) for p in ordered]
    found: dict[tuple[str, str, int, int], WordCandidate] = {}

    for entry in lexicon:
        expected = tuple(_normalise_phone(p) for p in entry.phones)
        if not expected:
            continue
        low = max(1, len(expected) - max_extra_phones)
        high = min(len(observed), len(expected) + max_extra_phones)
        for length in range(low, high + 1):
            for start_index in range(0, len(observed) - length + 1):
                end_index = start_index + length
                span = observed[start_index:end_index]
                distance = _edit_distance(span, expected)
                if distance > max_edit_distance:
                    continue
                score = max(0.0, 1.0 - distance / max(len(span), len(expected), 1))
                if score < min_score:
                    continue
                start_time = ordered[start_index][0]
                end_time = max(p[0] + p[1] for p in ordered[start_index:end_index])
                candidate = WordCandidate(
                    language=entry.language,
                    word=entry.word,
                    score=round(score, 4),
                    edit_distance=distance,
                    observed_phones=tuple(span),
                    expected_phones=expected,
                    start=start_time,
                    end=end_time,
                    evidence="exact phone match" if distance == 0 else f"{distance} phone edit(s)",
                )
                key = (entry.language, entry.word, start_index, end_index)
                old = found.get(key)
                if old is None or candidate.score > old.score:
                    found[key] = candidate

    ranked = sorted(
        found.values(),
        key=lambda c: (-c.score, c.edit_distance, c.start, c.language, c.word),
    )
    # Keep top_k per distinct word/language, preventing repeated near-identical windows.
    selected: list[WordCandidate] = []
    seen: set[tuple[str, str]] = set()
    for candidate in ranked:
        identity = (candidate.language, candidate.word)
        if identity in seen:
            continue
        seen.add(identity)
        selected.append(candidate)
        if len(selected) >= top_k:
            break

    used_intervals = [(c.start, c.end) for c in selected]
    # The first version does not claim a global segmentation. Phones not covered
    # by any returned candidate remain explicitly unassigned.
    unassigned = tuple(
        phone for phone in ordered
        if not any(start <= phone[0] and phone[0] + phone[1] <= end
                   for start, end in used_intervals)
    )
    return ReconstructionResult(tuple(selected), unassigned)


def load_simple_lexicon(lines: Iterable[str]) -> list[WordPronunciation]:
    """Load UTF-8 TSV rows: language<TAB>word<TAB>phone phone phone."""
    entries: list[WordPronunciation] = []
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"line {line_number}: expected 3 tab-separated fields")
        language, word, phones_text = parts
        phones = tuple(_normalise_phone(p) for p in phones_text.split() if p)
        if not language or not word or not phones:
            raise ValueError(f"line {line_number}: language, word and phones are required")
        entries.append(WordPronunciation(language, word, phones))
    return entries
