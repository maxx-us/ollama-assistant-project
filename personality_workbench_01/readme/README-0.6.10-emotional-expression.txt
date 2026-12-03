Personality Workbench 0.6.10 — Emotional Expression

WHAT CHANGED

The response-generation system prompt now always receives a persistent
emotional-expression block derived from the saved general mood. Previously,
mood information was primarily included in the evaluator prompt, while the
normal response prompt received only a small per-turn influence note. This
meant the model could update mood values without reliably using them when
speaking.

The new block:
- Is included at startup, after :reload, after :reset, and after :mood.
- Translates elevated mood dimensions into restrained natural-language
  response tendencies.
- Gives strong sadness explicit guidance against defaulting to bubbly,
  cheerful greetings, while preserving warmth and context-appropriate humour.
- Allows conflicting emotions to coexist instead of selecting one winner.
- Keeps mood implicit; the assistant should not announce scores or force an
  emotion into every reply.
- Leaves subject-specific influence per-turn and separate from general mood.
- Does not change emotion evaluation, evidence handling, manual mood syntax,
  subject profiles, or stored emotion data.

FILES IN THIS PATCH
- main.py
- emotion_system.py
- tests/test_emotional_expression.py
- README-0.6.10-emotional-expression.txt

INSTALLATION

From the existing project directory, back up the two changed source files,
then extract the ZIP over the project:

  cd ~/Projects/assistant/personality_workbench_01
  backup="backup-before-0.6.10-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$backup"
  cp main.py emotion_system.py "$backup"/
  unzip -o ~/Downloads/personality_workbench_0.6.10_emotional_expression.zip

Run checks:

  .venv/bin/python -m py_compile main.py emotion_system.py reflection.py
  .venv/bin/python -m unittest discover -s tests -v

Then launch:

  .venv/bin/python main.py

The ZIP does not include or overwrite data/emotions.json, prompts/personality.md,
logs, .venv, SearXNG configuration, or reflection.py. Existing test files are
not overwritten; the new test file is added.

VERIFICATION

Python compilation passed. All 19 automated tests passed, including tests
that verify mood context is present in the response prompt at startup and
that strong sadness produces specific response-style guidance. The patch has
not been tested against a live Qwen3 1.7B session yet.
