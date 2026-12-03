Personality Workbench 0.6.5 — Experience Ledger and Visible Emotional State

WHAT CHANGED
- Every grounded conversational exchange can be saved as an experience, even when significance is below 6/10.
- Recording an experience is now separate from changing emotional values.
- A low-impact or neutral event can create/increment a subject profile while leaving all influence bars at zero.
- The evaluator can use exact evidence from the user message, assistant reply, or a tool result. Assistant replies count as evidence of an expressed stance, not proof of human lived experience or objective facts.
- Emotional influence is scaled by significance and evaluator confidence. Low significance is no longer a hard rejection.
- Subject valence now ranges from -50 to +50; subject intensity ranges from 0 to 50. Individual subject emotion dimensions remain 0 to 100. General mood remains 0 to 100.
- The terminal now displays each recorded experience, significance, evidence, current subject bars, signed influence bars, and general mood bars.
- :emotions shows the experience count and visual bars. :emotion <subject> shows a readable profile and notes.
- :reflect now uses the expanded subject ranges and displays profiles it updates.
- The evaluator gets a larger output budget and one compact-JSON retry if its first response is incomplete.
- History is retained up to 1,000 experience records; subject notes up to 200 each; up to 500 subject profiles.

DATA MIGRATION
- Existing schema-v1 emotions.json is migrated automatically to schema v2 on startup.
- Existing subject valence and intensity are multiplied by five to preserve their relative positions on the expanded scales.
- Mood, emotion dimensions, notes, experience counts, history, and reflection_index are preserved.
- Make a backup of data/emotions.json before the first launch of this update.
- The update archive intentionally does NOT contain data/emotions.json, prompts/personality.md, logs, SearXNG settings, or .venv.

INSTALL
1. Stop the workbench.
2. Back up main.py, emotion_system.py, reflection.py, and data/emotions.json.
3. Extract the update ZIP into personality_workbench_01/, allowing it to replace main.py, emotion_system.py, and reflection.py.
4. Keep your existing prompts/personality.md, logs/, data/emotions.json, .venv/, and SearXNG folder.
5. Check syntax:
   .venv/bin/python -m py_compile main.py emotion_system.py reflection.py
6. Start:
   .venv/bin/python main.py

NOTES
- A recorded experience does not have to change an emotion.
- Zero is the neutral point on signed influence bars. A centered marker means no change.
- The model proposes changes; Python validates evidence, bounds values, stores the event, and applies the weighted deltas.
- This is a persistent simulated emotional architecture, not proof of subjective experience or consciousness.


Version 0.6.6 — JSONC emotion evaluation
- The emotion evaluator now accepts JSONC comments and trailing commas.
- A narrow parser repair handles a stray quote immediately after a numeric field, such as confidence: 0.9".
- The evaluator still needs the core fields used by the Python emotion system; extra fields are ignored.
- Existing emotion state data is not modified by this update.
