Personality Workbench 0.6.3 — Emotional Influence Update

Install
1. Back up your current main.py and emotion_system.py.
2. Extract these updated files into personality_workbench_01/, replacing the old copies.
3. Keep data/emotions.json. Do not delete or reset it.
4. Run:
   .venv/bin/python -m py_compile main.py emotion_system.py
   .venv/bin/python main.py

What changed
- Each user turn gets a private, topic-specific emotional influence block.
- Existing subject profiles influence replies in natural language.
- The assistant prompt no longer exposes the emotion storage schema, numeric scores,
  scales, or evaluator instructions during normal conversation.
- A matching subject's recent note and strongest emotional tendencies can subtly
  influence the response.
- If no subject profile matches, the assistant is told not to invent one.
- The detailed numeric state remains available to the evaluator and :emotions / :emotion.

The existing data/emotions.json is preserved.
