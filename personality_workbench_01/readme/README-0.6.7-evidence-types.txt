Personality Workbench 0.6.7 — Evidence-aware Emotion Ledger

WHAT CHANGED
- Direct user reports are valid emotional evidence without external verification.
- User reports are stored as reports, not as externally confirmed facts. Each record includes evidence_type=user_report and externally_verified=false.
- If Qwen paraphrases or corrupts the evidence quote, Python safely falls back to the exact original user message. It does not discard an otherwise valid direct report.
- External-source evidence is accepted only when its quoted evidence appears in a tool result from the same turn. It is stored as evidence_type=external_source and evidence_source=tool.
- Hypothetical, fictional, roleplayed, and explicitly test-only scenarios are classified separately. Explicit disclaimers in the user's message override a mistaken model classification.
- Hypothetical scenarios are kept in the event history with zero influence, do not increment real experience counts, and do not change general mood or persistent subject profiles.
- Existing significance × confidence weighting is preserved for real user reports and tool-supported external-source events.
- The JSONC evaluator and existing emotion-state schema remain compatible. Existing data/emotions.json is not included or replaced.

EVIDENCE RULES
1. user_report: direct user-provided information. Valid without web search or outside proof. This proves what the user reported, not necessarily the underlying event.
2. external_source: only use when a tool result from the current turn directly supports the quoted evidence. No source result means no external-source classification.
3. hypothetical: fictional/test scenario. Logged separately so it can be evaluated without contaminating persistent emotional state.

INSTALL
1. Exit Personality Workbench.
2. Back up main.py and emotion_system.py (and keep your existing data/emotions.json backup).
3. Extract this update ZIP into personality_workbench_01/, allowing main.py and emotion_system.py to be replaced.
4. Keep prompts/personality.md, data/emotions.json, logs/, .venv/, and SearXNG unchanged.
5. Check syntax:
   .venv/bin/python -m py_compile main.py emotion_system.py reflection.py
6. Run the included tests:
   .venv/bin/python -m unittest discover -s tests -v
7. Start:
   .venv/bin/python main.py

NOTES
- The update does not modify or migrate existing emotion data.
- Existing significance and confidence values continue to determine influence weight: (significance / 10) × confidence.
- This remains a functional simulated emotional architecture, not proof of subjective experience or consciousness.
