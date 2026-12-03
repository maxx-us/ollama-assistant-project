Personality Workbench 0.6.8 — Emotion-aware severe-event handling

This patch builds on 0.6.7 and addresses a failure where Qwen3 recorded a personal bereavement as significance 1/10 with every emotional delta at zero.

Changes
- Added sadness to the general mood dimensions, including safe defaults for existing v2 save files.
- Strengthened evaluator instructions to distinguish the significance of an event from the size/type of its emotional influence.
- Added a conservative Python safeguard for direct user reports of a close person's or pet's death. Unless the user explicitly marks the scenario as hypothetical/test-only, it raises significance to at least 8/10 and ensures a proportionate sadness response in general mood and the relevant subject profile.
- The safeguard does not claim the event is externally verified. Evidence remains labelled user_report / user.
- Ordinary updates are not forced to have an emotional response.
- Existing significance × confidence weighting is preserved.

The safeguard is intentionally narrow: it recognizes common first-person bereavement wording (e.g. “my grandma died”, “I lost my friend”, “my dog passed away”). It is not a general classifier for every form of trauma or serious injury.

Tests
Run:
  .venv/bin/python -m py_compile main.py emotion_system.py reflection.py tests/test_evidence_types.py
  .venv/bin/python -m unittest discover -s tests -v

No live Qwen model test is claimed by this patch. The tests exercise the Python-side evaluation and safeguards.
