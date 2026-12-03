import unittest
from unittest.mock import patch

from emotion_system import apply_manual_mood, default_state


class ManualMoodTests(unittest.TestCase):
    def test_signed_value_adds_to_mood_using_short_alias(self):
        state = default_state()
        changed, message = apply_manual_mood(state, "-sad", "+20")
        self.assertTrue(changed, message)
        self.assertEqual(state["mood"]["sadness"], 40)

    def test_unsigned_value_sets_mood_using_short_alias(self):
        state = default_state()
        changed, message = apply_manual_mood(state, "-happy", "50")
        self.assertTrue(changed, message)
        self.assertEqual(state["mood"]["happiness"], 50)

    def test_signed_negative_value_subtracts_and_clamps(self):
        state = default_state()
        changed, message = apply_manual_mood(state, "sadness", "-50")
        self.assertTrue(changed, message)
        self.assertEqual(state["mood"]["sadness"], 0)

    def test_unsigned_values_are_absolute_and_clamped(self):
        state = default_state()
        changed, message = apply_manual_mood(state, "happiness", "150")
        self.assertTrue(changed, message)
        self.assertEqual(state["mood"]["happiness"], 100)

    def test_other_known_emotion_dimensions_can_be_added(self):
        state = default_state()
        changed, message = apply_manual_mood(state, "-angry", "+15")
        self.assertTrue(changed, message)
        self.assertEqual(state["mood"]["anger"], 35)
        self.assertEqual(state["mood_baseline"]["anger"], 20)

    def test_unknown_dimension_and_invalid_amount_are_rejected(self):
        state = default_state()
        changed, message = apply_manual_mood(state, "-confused", "+20")
        self.assertFalse(changed)
        changed, message = apply_manual_mood(state, "-sad", "twenty")
        self.assertFalse(changed)
        self.assertEqual(state["mood"]["sadness"], 20)

    def test_manual_adjustment_resets_decay_clock(self):
        state = default_state()
        old_clock = state["last_mood_decay"]
        with patch("emotion_system._now", return_value="2099-01-01T00:00:00+00:00"):
            changed, message = apply_manual_mood(state, "-sad", "+20")
        self.assertTrue(changed, message)
        self.assertNotEqual(state["last_mood_decay"], old_clock)


if __name__ == "__main__":
    unittest.main()
