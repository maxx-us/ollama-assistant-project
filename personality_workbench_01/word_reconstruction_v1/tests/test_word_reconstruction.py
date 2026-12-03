import unittest

from word_reconstruction import (
    WordPronunciation,
    load_simple_lexicon,
    phones_from_syllable_candidates,
    reconstruct_word_candidates,
)


class WordReconstructionTests(unittest.TestCase):
    def test_exact_phone_match_returns_candidate_and_timestamps(self):
        phones = [(0.10, 0.04, "p"), (0.15, 0.08, "r"), (0.24, 0.10, "i")]
        lexicon = [WordPronunciation("uk", "при", ("p", "r", "i"))]
        result = reconstruct_word_candidates(phones, lexicon)
        self.assertEqual(result.candidates[0].word, "при")
        self.assertEqual(result.candidates[0].score, 1.0)
        self.assertAlmostEqual(result.candidates[0].start, 0.10)
        self.assertAlmostEqual(result.candidates[0].end, 0.34)

    def test_one_phone_error_is_ranked_below_exact_match(self):
        phones = [(0.0, .04, "p"), (.05, .04, "r"), (.10, .05, "ɪ")]
        lexicon = [
            WordPronunciation("en", "pry", ("p", "r", "aɪ")),
            WordPronunciation("en", "pre", ("p", "r", "ɪ")),
        ]
        result = reconstruct_word_candidates(phones, lexicon, max_edit_distance=1)
        self.assertEqual(result.candidates[0].word, "pre")
        self.assertGreater(result.candidates[0].score, result.candidates[1].score)

    def test_no_candidate_does_not_invent_a_word(self):
        phones = [(0.0, .04, "x"), (.05, .04, "q")]
        result = reconstruct_word_candidates(
            phones, [WordPronunciation("en", "hello", ("h", "ə", "l", "oʊ"))]
        )
        self.assertEqual(result.candidates, ())
        self.assertEqual(result.unassigned_phones, tuple(phones))

    def test_max_distance_and_top_k_are_validated(self):
        with self.assertRaises(ValueError):
            reconstruct_word_candidates([], [], max_edit_distance=-1)
        with self.assertRaises(ValueError):
            reconstruct_word_candidates([], [], top_k=0)

    def test_lexicon_tsv_parser(self):
        entries = load_simple_lexicon([
            "# comment",
            "uk\tпривіт\tp r ɪ v i t",
        ])
        self.assertEqual(entries[0].language, "uk")
        self.assertEqual(entries[0].word, "привіт")
        self.assertEqual(entries[0].phones, ("p", "r", "ɪ", "v", "i", "t"))

    def test_syllable_output_is_flattened_in_time_order(self):
        class Syllable:
            onset = [((0.2, .03, "t"), "consonant")]
            nuclei = [((0.3, .04, "a"), "vowel")]
            coda = []
            ambiguous_phones = [((0.1, .03, "s"), "consonant")]

        result = phones_from_syllable_candidates([Syllable()])
        self.assertEqual([p[2] for p in result], ["s", "t", "a"])


if __name__ == "__main__":
    unittest.main()
