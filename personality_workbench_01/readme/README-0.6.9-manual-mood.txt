Personality Workbench 0.6.9 — Manual Mood Controls

NEW COMMAND
  :mood
      Display the current general mood dimensions.

  :mood -sad +20
      Add 20 points to sadness.

  :mood -happy 50
      Set happiness to 50.

  :mood -sad -5
      Subtract 5 points from sadness.

Syntax:
  :mood <dimension> <amount>

The leading '-' on the dimension is optional and is accepted for the
requested shorthand. Supported aliases include sad/sadness and
happy/happiness. Any known emotion dimension can be addressed by name,
e.g. :mood curiosity +10 or :mood -angry +15. A dimension not yet
present in general mood is initialized at 20/100 when first used.

A signed amount (+N or -N) changes the current value. An unsigned
amount (N) sets the value directly. Values are clamped to 0..100.

Manual changes are saved immediately and the current system prompt is
refreshed so the assistant receives the updated mood on the next turn.
The 72-hour mood decay clock restarts at the time of the manual change;
the baseline is not changed. Subject profiles and experience history
are not modified by manual mood commands.

FILES IN THIS PATCH
  main.py
  emotion_system.py
  README-0.6.9-manual-mood.txt
  tests/test_manual_mood.py
  tests/test_evidence_types.py

No emotion data, personality prompt, logs, virtual environment, SearXNG
configuration, or reflection.py is included in this patch.
