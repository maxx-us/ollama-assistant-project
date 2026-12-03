Personality Workbench 0.6 — emotional-state explanation update

This update changes only the instructions sent to Qwen3. It does not change
emotion scoring, evidence validation, thresholds, persistence, mood decay,
or the JSON data format.

What changed:
- The base instructions now explain that the companion has a persistent
  simulated emotional system in a functional sense.
- The injected emotion context now explicitly says that these values can
  influence responses and that the system should not flatly deny having an
  emotional system when asked.
- It must still be honest that the implementation does not establish
  subjective feelings or consciousness.
- When asked about its emotions, it should report actual stored values and
  must not invent a subject profile that has not been established.

Install:
1. Back up your current main.py and emotion_system.py.
2. Replace both files with the versions in this archive.
3. Keep your existing data/emotions.json, prompts/personality.md, logs/,
   and SearXNG directory. Do not overwrite or delete them.
4. Run:
   .venv/bin/python -m py_compile main.py emotion_system.py
   .venv/bin/python main.py

No existing emotional data is reset by this update.
