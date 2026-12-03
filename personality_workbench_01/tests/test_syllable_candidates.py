from collections import Counter
import tempfile
from pathlib import Path
import unittest

import numpy as np

from allosaurus_analysis import (
    classify_phone,
    estimate_noise_floor,
    find_silence_intervals,
    find_unrecognized_speech_segments,
    padded_playback_interval,
    propose_syllable_candidates,
    reconstruct_allosaurus_output,
    segment_phonemes,
)


class SyllableCandidateTests(unittest.TestCase):
    def test_noise_floor_uses_only_initial_calibration_window(self):
        rms = np.array([0.010, 0.012, 0.014, 0.100, 0.0001])
        times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])

        noise_floor, noise_spread, used_seconds = estimate_noise_floor(rms, times, 0.25)

        self.assertAlmostEqual(noise_floor, 0.012)
        self.assertGreater(noise_spread, 0.0)
        self.assertAlmostEqual(used_seconds, 0.25)

    def test_short_recording_reports_actual_calibration_duration(self):
        rms = np.array([0.01, 0.02])
        times = np.array([0.0, 0.01])

        _, _, used_seconds = estimate_noise_floor(rms, times, 0.5)

        self.assertAlmostEqual(used_seconds, 0.03)

    def test_phone_classes_cover_vowels_consonants_and_mixed_tokens(self):
        self.assertEqual(classify_phone("iː"), "vowel")
        self.assertEqual(classify_phone("b̞"), "consonant")
        self.assertEqual(classify_phone("ij"), "unknown")

    def test_candidates_use_vowel_nuclei_and_split_at_pauses(self):
        phones = [
            (0.00, 0.04, "p"),
            (0.05, 0.05, "a"),
            (0.11, 0.04, "t"),
            (0.17, 0.08, "i"),
            (0.50, 0.04, "m"),
            (0.55, 0.10, "u"),
            (0.67, 0.05, "n"),
        ]

        candidates, unresolved = propose_syllable_candidates(phones)

        self.assertEqual(len(candidates), 3)
        self.assertEqual([candidate.run for candidate in candidates], [1, 1, 2])
        self.assertEqual([phone[0][2] for phone in candidates[0].nuclei], ["a"])
        self.assertEqual(candidates[0].onset[0][0][2], "p")
        self.assertEqual([phone[0][2] for phone in candidates[1].nuclei], ["i"])
        self.assertEqual(candidates[1].ambiguous_phones[0][0][2], "t")
        self.assertIn("uncertain", candidates[1].statuses)
        self.assertEqual(candidates[2].coda[0][0][2], "n")
        self.assertEqual(candidates[2].statuses, ["provisional"])
        self.assertEqual(unresolved, [])

    def test_consonant_only_run_is_not_invented_as_a_syllable(self):
        candidates, unresolved = propose_syllable_candidates([
            (0.0, 0.04, "m"),
            (0.05, 0.04, "n"),
        ])

        self.assertEqual(candidates, [])
        self.assertEqual(len(unresolved), 1)
        self.assertEqual([phone[0][2] for phone in unresolved[0][1]], ["m", "n"])

    def test_uncertain_edge_consonants_are_not_confirmed_onset_or_coda(self):
        boundary_phone = (0.0, 0.04, "k")
        vowel = (0.05, 0.10, "a")
        partial_phone = (0.14, 0.04, "t")
        candidates, _ = propose_syllable_candidates(
            [boundary_phone, vowel, partial_phone],
            {
                boundary_phone: "boundary_phoneme",
                partial_phone: "partial_overlap",
            },
        )

        self.assertEqual(candidates[0].onset, [])
        self.assertEqual(candidates[0].coda, [])
        self.assertEqual(
            [phone[0][2] for phone in candidates[0].ambiguous_phones], ["k", "t"]
        )
        self.assertIn("uncertain", candidates[0].statuses)

    def test_inter_nucleus_consonant_is_retained_once_as_ambiguous(self):
        candidates, _ = propose_syllable_candidates([
            (0.00, 0.05, "a"),
            (0.20, 0.04, "t"),
            (0.40, 0.05, "i"),
        ])

        retained = [
            phone[0][2]
            for candidate in candidates
            for phone in candidate.ambiguous_phones
        ]
        self.assertEqual(len(candidates), 2)
        self.assertEqual(retained, ["t"])

    def test_candidate_assignment_preserves_every_phone_exactly_once(self):
        phones = [
            (0.00, 0.03, "p"),
            (0.04, 0.04, "a"),
            (0.10, 0.03, "t"),
            (0.15, 0.03, "k"),
            (0.20, 0.04, "i"),
            (0.25, 0.03, "m"),
            (0.30, 0.04, "u"),
            (0.60, 0.03, "n"),
            (1.00, 0.03, "ij"),
        ]
        phone_status = {phone: "boundary_phoneme" for phone in (phones[2], phones[7])}

        candidates, unresolved = propose_syllable_candidates(phones, phone_status)

        assigned = [
            phone
            for candidate in candidates
            for part in (
                candidate.onset,
                candidate.nuclei,
                candidate.coda,
                candidate.ambiguous_phones,
            )
            for phone, _ in part
        ]
        assigned.extend(
            phone
            for _, run in unresolved
            for phone, _ in run
        )
        self.assertEqual(Counter(assigned), Counter(phones))
        self.assertEqual(len(assigned), len(phones))

    def test_close_vowels_with_an_intervening_consonant_stay_separate(self):
        consonant = (3.57, 0.045, "l")
        candidates, _ = propose_syllable_candidates([
            (3.45, 0.045, "a"),
            consonant,
            (3.63, 0.045, "ɨ"),
        ], {consonant: "partial_overlap"})

        self.assertEqual(len(candidates), 2)
        self.assertEqual([phone[0][2] for phone in candidates[0].nuclei], ["a"])
        self.assertEqual([phone[0][2] for phone in candidates[1].nuclei], ["ɨ"])
        self.assertEqual([phone[0][2] for phone in candidates[1].ambiguous_phones], ["l"])
        self.assertIn("uncertain", candidates[1].statuses)
        self.assertEqual(consonant, candidates[1].ambiguous_phones[0][0])
        self.assertEqual(candidates[1].ambiguous_phones[0][0][0], 3.57)

    def test_candidate_runs_follow_phone_gaps_at_different_speeds(self):
        base = [
            (0.00, 0.04, "a"),
            (0.05, 0.04, "t"),
            (0.10, 0.04, "i"),
            (0.35, 0.04, "m"),
            (0.40, 0.04, "u"),
        ]
        fast = [(start * 0.5, duration * 0.5, phone)
                for start, duration, phone in base]
        slow = [(start * 1.5, duration * 1.5, phone)
                for start, duration, phone in base]

        fast_candidates, _ = propose_syllable_candidates(fast)
        slow_candidates, _ = propose_syllable_candidates(slow)

        self.assertEqual([candidate.run for candidate in fast_candidates], [1, 1, 1])
        self.assertEqual([candidate.run for candidate in slow_candidates], [1, 1, 2])

    def test_vowel_only_candidate_is_not_incomplete_from_proximity_alone(self):
        candidates, _ = propose_syllable_candidates(
            [(1.0, 0.05, "a")],
            speech_without_phones=[(1.10, 1.20)],
        )

        self.assertNotIn("incomplete", candidates[0].statuses)

    def test_uncertain_phone_nearby_uncovered_speech_marks_incomplete(self):
        boundary_phone = (0.95, 0.04, "k")
        candidates, _ = propose_syllable_candidates(
            [boundary_phone, (1.0, 0.05, "a")],
            phone_status={boundary_phone: "boundary_phoneme"},
            speech_without_phones=[(1.10, 1.20)],
        )

        self.assertIn("incomplete", candidates[0].statuses)

    def test_boundary_phone_and_partial_overlap_are_distinguished(self):
        segment_regions = [[(4.43, 4.63), (4.81, 4.97)]]
        phones = [
            (4.68, 0.045, "k"),
            (4.95, 0.045, "n"),
        ]

        grouped, uncertain, outside = segment_phonemes(phones, segment_regions)

        self.assertEqual(grouped, [[[], []]])
        self.assertEqual(uncertain[0][0][1], "boundary_phoneme")
        self.assertEqual(uncertain[0][1][1], "partial_overlap")
        self.assertAlmostEqual(uncertain[0][1][3], 0.02)
        self.assertEqual(outside, [])

    def test_speech_without_phone_prediction_is_explicitly_unrecognized(self):
        segments = [[(3.02, 3.24), (3.43, 3.87), (4.0, 4.2)]]
        grouped = [[[], [(3.45, 0.045, "a")], []]]
        uncertain = [[
            ((4.10, 0.04, "t"), "partial_overlap", 2, 0.02),
        ]]

        unrecognized = find_unrecognized_speech_segments(segments, grouped, uncertain)

        self.assertEqual(unrecognized, [(0, 0, (3.02, 3.24))])

    def test_silence_intervals_cover_leading_internal_and_trailing_audio(self):
        silence = find_silence_intervals(
            5.0,
            [[(1.0, 2.0)], [(3.0, 4.0)]],
        )

        self.assertEqual(silence, [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)])

    def test_playback_interval_adds_padding_and_clips_to_audio(self):
        self.assertEqual(
            padded_playback_interval(4.68, 0.045, 0.125, 6.0),
            (4.555, 4.85),
        )
        self.assertEqual(
            padded_playback_interval(0.05, 0.04, 0.125, 1.0),
            (0.0, 0.215),
        )
        self.assertEqual(
            padded_playback_interval(0.90, 0.05, 0.125, 1.0),
            (0.775, 1.0),
        )

    def test_allosaurus_output_is_passed_to_word_reconstruction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lexicon_path = Path(temp_dir) / "lexicon.tsv"
            lexicon_path.write_text("en\thello\th ə l oʊ\n", encoding="utf-8")
            result = reconstruct_allosaurus_output([
                (0.10, 0.04, "h"),
                (0.15, 0.04, "ə"),
                (0.20, 0.04, "l"),
                (0.25, 0.08, "oʊ"),
            ], lexicon_path)

        self.assertIsNotNone(result)
        self.assertEqual(result.candidates[0].word, "hello")

    def test_allosaurus_output_does_not_reconstruct_without_lexicon(self):
        result = reconstruct_allosaurus_output([(0.0, 0.04, "h")], None)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()