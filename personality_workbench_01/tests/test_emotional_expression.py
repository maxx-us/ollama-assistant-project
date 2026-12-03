import unittest

from emotion_system import build_emotional_expression_block, default_state
from main import make_system_message


class EmotionalExpressionTests(unittest.TestCase):
    def test_strong_sadness_produces_specific_response_guidance(self):
        state = default_state()
        state["mood"]["sadness"] = 70
        block = build_emotional_expression_block(state)
        self.assertIn("sadness: 70/100 (strong)", block)
        self.assertIn("do not default to greetings like 'I'm doing great!'", block)
        self.assertIn("less exuberant", block)

    def test_mood_context_is_always_in_system_prompt_even_without_user_message(self):
        state = default_state()
        state["mood"]["sadness"] = 70
        prompt = make_system_message("Test personality", state)
        self.assertIn("CURRENT MOOD — RESPONSE EXPRESSION", prompt)
        self.assertIn("sadness: 70/100", prompt)

    def test_manual_mood_refresh_prompt_contains_new_mood(self):
        state = default_state()
        state["mood"]["happiness"] = 85
        prompt = make_system_message("Test personality", state)
        self.assertIn("happiness: 85/100 (very strong)", prompt)

    def test_neutral_mood_does_not_invent_an_emotional_tendency(self):
        state = default_state()
        block = build_emotional_expression_block(state)
        self.assertIn("No general mood dimension is currently elevated", block)
        self.assertNotIn("sadness:", block)

    def test_conflicting_emotions_are_both_preserved(self):
        state = default_state()
        state["mood"]["sadness"] = 70
        state["mood"]["happiness"] = 80
        block = build_emotional_expression_block(state)
        self.assertIn("sadness: 70/100", block)
        self.assertIn("happiness: 80/100", block)
        self.assertIn("Different emotions can coexist", block)

    def test_subject_influence_remains_per_turn(self):
        state = default_state()
        state["subjects"]["linux"] = {
            "valence": 20, "intensity": 10, "experiences": 1,
            "emotions": {}, "notes": [],
        }
        without_turn = make_system_message("Test", state)
        with_turn = make_system_message("Test", state, "I like linux")
        self.assertNotIn("established attitude", without_turn)
        self.assertIn("established attitude", with_turn)


if __name__ == "__main__":
    unittest.main()
