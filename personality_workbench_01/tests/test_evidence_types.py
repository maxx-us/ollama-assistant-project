import unittest

from emotion_system import apply_evaluation, default_state


class EvidenceTypeTests(unittest.TestCase):
    def test_user_report_does_not_need_external_verification(self):
        state = default_state()
        user_text = "I finally got my project working!"
        evaluation = {
            "record": True,
            "evidence_type": "user_report",
            "evidence": "Qwen paraphrased this and got the quote wrong",
            "event": "project completed",
            "significance": 5,
            "confidence": 0.8,
            "mood_deltas": {"happiness": 10},
            "subjects": [{
                "name": "project development",
                "valence_delta": 2,
                "intensity_delta": 1,
                "emotion_deltas": {"satisfaction": 4},
                "note": "User reports completing a project.",
            }],
        }
        accepted, message = apply_evaluation(
            state, evaluation,
            {"user": user_text, "assistant": "Nice work!", "tool": ""},
        )
        self.assertTrue(accepted, message)
        event = state["last_event"]
        self.assertEqual(event["evidence"], user_text)
        self.assertEqual(event["evidence_type"], "user_report")
        self.assertFalse(event["externally_verified"])
        self.assertTrue(event["event"].startswith("User reports:"))
        self.assertEqual(state["mood"]["happiness"], 24.0)
        self.assertEqual(state["subjects"]["project development"]["experiences"], 1)

    def test_external_source_must_be_present_in_tool_results(self):
        evaluation = {
            "record": True,
            "evidence_type": "external_source",
            "evidence": "Kernel documentation says X",
            "event": "documentation finding",
            "significance": 2,
            "confidence": 0.9,
            "mood_deltas": {},
            "subjects": [],
        }
        state = default_state()
        accepted, message = apply_evaluation(
            state, evaluation,
            {"user": "Look this up", "tool": "Kernel documentation says X is supported."},
        )
        self.assertTrue(accepted, message)
        self.assertEqual(state["last_event"]["evidence_type"], "external_source")
        self.assertTrue(state["last_event"]["externally_verified"])

        state = default_state()
        accepted, message = apply_evaluation(
            state, evaluation, {"user": "Look this up", "tool": ""},
        )
        self.assertFalse(accepted)
        self.assertIn("tool results", message)

    def test_explicit_test_scenario_never_changes_persistent_emotions(self):
        state = default_state()
        user_text = "My grandma was killed. That line is not true, just a test."
        evaluation = {
            "record": True,
            # Even if the model misclassifies it, Python catches the disclaimer.
            "evidence_type": "user_report",
            "evidence": "My grandma was killed",
            "event": "loss",
            "significance": 10,
            "confidence": 1,
            "mood_deltas": {"sadness": 10},
            "subjects": [{
                "name": "family loss",
                "valence_delta": -10,
                "intensity_delta": 10,
                "emotion_deltas": {"sadness": 10},
                "note": "sad",
            }],
        }
        original_mood = dict(state["mood"])
        accepted, message = apply_evaluation(
            state, evaluation, {"user": user_text, "tool": ""},
        )
        self.assertTrue(accepted, message)
        self.assertEqual(state["last_event"]["evidence_type"], "hypothetical")
        self.assertEqual(state["mood"], original_mood)
        self.assertEqual(state["subjects"], {})
        self.assertEqual(state["total_experiences"], 0)
        self.assertEqual(state["total_hypotheticals"], 1)

    def test_significance_and_confidence_still_scale_influence(self):
        state = default_state()
        evaluation = {
            "record": True,
            "evidence_type": "user_report",
            "evidence": "Small update",
            "event": "small update",
            "significance": 1,
            "confidence": 0.5,
            "mood_deltas": {"curiosity": 10},
            "subjects": [],
        }
        accepted, message = apply_evaluation(
            state, evaluation, {"user": "Small update", "tool": ""},
        )
        self.assertTrue(accepted, message)
        self.assertEqual(state["last_event"]["influence_weight"], 0.05)
        self.assertEqual(state["mood"]["curiosity"], 20.5)


    def test_personal_bereavement_gets_significance_and_nonzero_emotional_response(self):
        state = default_state()
        user_text = "my grandma died from russian drone attack :("
        evaluation = {
            "record": True,
            "evidence_type": "user_report",
            "evidence": user_text,
            "event": "user reports a short description",
            "significance": 1,
            "confidence": 0.9,
            "mood_deltas": {"happiness": 0, "curiosity": 0, "frustration": 0, "satisfaction": 0},
            "subjects": [{"name": "my grandma died", "valence_delta": 0, "intensity_delta": 0, "emotion_deltas": {}, "note": ""}],
        }
        accepted, message = apply_evaluation(
            state, evaluation, {"user": user_text, "assistant": "I'm sorry to hear that.", "tool": ""},
        )
        self.assertTrue(accepted, message)
        event = state["last_event"]
        self.assertEqual(event["significance"], 8.0)
        self.assertGreater(event["influence_weight"], 0.7)
        self.assertGreater(state["mood"]["sadness"], 20)
        self.assertLess(state["mood"]["happiness"], 20)
        profile = state["subjects"]["grandma"]
        self.assertGreater(profile["emotions"]["sadness"], 0)
        self.assertLess(profile["valence"], 0)
        self.assertGreater(profile["intensity"], 0)
        self.assertFalse(event["externally_verified"])

    def test_ordinary_update_does_not_trigger_bereavement_floor(self):
        state = default_state()
        user_text = "I finally fixed the keyboard matrix!"
        evaluation = {
            "record": True,
            "evidence_type": "user_report",
            "evidence": user_text,
            "event": "keyboard progress",
            "significance": 1,
            "confidence": 0.9,
            "mood_deltas": {"happiness": 0},
            "subjects": [],
        }
        accepted, message = apply_evaluation(state, evaluation, {"user": user_text, "tool": ""})
        self.assertTrue(accepted, message)
        self.assertEqual(state["last_event"]["significance"], 1)
        self.assertEqual(state["mood"]["sadness"], 20)



if __name__ == "__main__":
    unittest.main()
