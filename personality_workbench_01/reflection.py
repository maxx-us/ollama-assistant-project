"""Reflect on saved Personality Workbench transcripts without replaying them as live events."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from emotion_system import EMOTION_NAMES, _normalise, _number, _now

MAX_CHUNK_CHARS = 6500
MAX_PAIRS_PER_CHUNK = 4
MAX_NOTES_PER_SUBJECT = 100


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(
        r"(?m)^## (You|Qwen3|Tool result|Emotional state at save time)\s*$",
        text,
    )
    result: list[tuple[str, str]] = []
    for index in range(1, len(parts), 2):
        role = parts[index]
        content = parts[index + 1].strip() if index + 1 < len(parts) else ""
        if role == "Emotional state at save time":
            break
        if role in {"You", "Qwen3"} and content:
            result.append((role, content))
    return result


def transcript_pairs(text: str) -> list[tuple[str, str]]:
    """Extract user/assistant exchanges from the workbench's Markdown saves."""
    pairs: list[tuple[str, str]] = []
    pending_user = ""
    for role, content in _sections(text):
        if role == "You":
            pending_user = content
        elif role == "Qwen3" and pending_user:
            pairs.append((pending_user, content))
            pending_user = ""
    return pairs


def make_chunks(pairs: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    chunks: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    size = 0
    for user_text, assistant_text in pairs:
        # Bound unusually long turns while preserving their beginnings and endings.
        user_text = user_text if len(user_text) <= 1800 else user_text[:1400] + "\n[...truncated...]\n" + user_text[-300:]
        assistant_text = assistant_text if len(assistant_text) <= 2200 else assistant_text[:1700] + "\n[...truncated...]\n" + assistant_text[-300:]
        pair = (user_text, assistant_text)
        pair_size = len(user_text) + len(assistant_text)
        if current and (len(current) >= MAX_PAIRS_PER_CHUNK or size + pair_size > MAX_CHUNK_CHARS):
            chunks.append(current)
            current, size = [], 0
        current.append(pair)
        size += pair_size
    if current:
        chunks.append(current)
    return chunks


def build_reflection_prompt(existing_state: dict[str, Any]) -> str:
    subjects = existing_state.get("subjects", {})
    compact = {}
    for name, profile in list(subjects.items())[:8]:
        compact[name] = {
            "valence": profile.get("valence", 0),
            "intensity": profile.get("intensity", 0),
            "experiences": profile.get("experiences", 0),
            "notes": [
                (n.get("text", "") if isinstance(n, dict) else str(n))[:180]
                for n in profile.get("notes", [])[-2:]
            ],
        }
    return """You are reviewing the companion's OWN previous saved conversations to help it develop a consistent, nuanced understanding of topics.

Return ONLY compact valid JSON. Do not use markdown.

What to look for:
- Identify topics where the assistant actually expressed a preference, interest, concern, criticism, curiosity, or reasoned view.
- Treat its previous replies as evidence of what it HAS EXPRESSED, not proof of real-world facts and not proof of human lived experience.
- Look for patterns across the supplied exchanges. Notice recurring preferences, reasons, tensions, uncertainty, and contradictions.
- Do not turn generic politeness, filler, unsupported claims, or one-off generic praise into a strong opinion.
- Do not copy the user's opinion and attribute it to the assistant.
- Keep the subject as the topic (for example, "programming"), never "I", "you", "the assistant", or "the model".
- If evidence is thin, leave the topic out. A small, tentative note is better than invented certainty.
- Preserve contradictions. Do not force a neat conclusion if the assistant has expressed mixed views.
- Notes should add understanding: what the assistant seems to value, dislike, find interesting, or why. Avoid merely restating the conversation.
- A saved reply can establish an expressed stance, but do not describe it as something the assistant physically did or personally lived through.
- Use exact short quotes from assistant replies in the evidence field. The quote must appear verbatim in one supplied assistant reply.
- Only propose a subject when there is useful new understanding not already captured by its existing notes.

Style example (style only; do not copy its opinion):
Weak: "Programming is fascinating and combines logic with creativity."
Better: "I've noticed I tend to value the problem-solving and building side of programming more than discussing it in the abstract. The difficult parts seem worthwhile when they lead to something working."
The better example is specific, reflective, and gives a reason. Do not claim repeated patterns unless the supplied conversations support them.

Existing subject memory (for avoiding repetition and refining, not blindly agreeing):
""" + json.dumps(compact, ensure_ascii=False) + """

Required JSON shape:
{
  "subjects": [
    {
      "name": "programming",
      "confidence": 0.0,
      "evidence": "exact quote from an assistant reply",
      "note": "A concise, nuanced reflection that adds understanding",
      "valence_delta": 0.0,
      "intensity_delta": 0.0,
      "emotion_deltas": {"curiosity": 0}
    }
  ]
}

Limits: at most 3 subjects; confidence 0..1; valence_delta -5..5; intensity_delta -5..5; each emotion delta -5..5. Subject valence is -50..+50 and intensity is 0..50. Use an empty subjects list if there is no meaningful new understanding."""


def parse_reflection(raw: str) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def apply_reflection(
    state: dict[str, Any],
    reflection: dict[str, Any] | None,
    assistant_sources: list[str],
    transcript_name: str,
) -> tuple[int, list[str]]:
    """Append only novel, quote-grounded reflections. Existing memory is never replaced."""
    if not isinstance(reflection, dict) or not isinstance(reflection.get("subjects", []), list):
        return 0, ["invalid reflection JSON"]

    added = 0
    changes: list[str] = []
    subjects = state.setdefault("subjects", {})
    for item in reflection.get("subjects", [])[:3]:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        evidence = item.get("evidence")
        note = item.get("note")
        confidence = _number(item.get("confidence"), 0, 1)
        if not isinstance(name, str) or not isinstance(evidence, str) or not isinstance(note, str):
            continue
        name = " ".join(name.strip().lower().split())
        evidence = evidence.strip()
        note = " ".join(note.strip().split())
        if not name or len(name) > 60 or not re.fullmatch(r"[a-z0-9][a-z0-9 _-]*", name):
            continue
        if confidence < 0.65 or len(note) < 20 or len(note) > 400:
            continue
        quote = _normalise(evidence)
        if len(quote) < 12 or not any(quote in _normalise(source) for source in assistant_sources):
            continue

        profile = subjects.setdefault(name, {
            "valence": 0.0,
            "intensity": 0.0,
            "experiences": 0,
            "emotions": {emotion: 0.0 for emotion in EMOTION_NAMES},
            "notes": [],
            "created_at": _now(),
            "updated_at": _now(),
        })
        notes = profile.setdefault("notes", [])
        duplicate = any(
            isinstance(existing, dict)
            and _normalise(str(existing.get("evidence", ""))) == quote
            for existing in notes
        )
        if duplicate:
            continue

        # Reflections refine an existing view gently; they never overwrite it.
        confidence_weight = min(1.0, max(0.0, confidence))
        old_valence = _number(profile.get("valence"), -50, 50)
        valence_delta = _number(item.get("valence_delta"), -5, 5) * confidence_weight
        profile["valence"] = round(max(-50.0, min(50.0, old_valence + valence_delta)), 2)
        old_intensity = _number(profile.get("intensity"), 0, 50)
        intensity_delta = _number(item.get("intensity_delta"), -5, 5) * confidence_weight
        profile["intensity"] = round(max(0.0, min(50.0, old_intensity + intensity_delta)), 2)

        emotion_deltas = item.get("emotion_deltas", {})
        if isinstance(emotion_deltas, dict):
            emotions = profile.setdefault("emotions", {})
            for emotion, raw_delta in emotion_deltas.items():
                if not isinstance(emotion, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", emotion):
                    continue
                if emotion not in emotions and len(emotions) >= 30:
                    continue
                old_value = _number(emotions.get(emotion, 0), 0, 100)
                delta = _number(raw_delta, -5, 5) * confidence_weight
                emotions[emotion] = round(max(0.0, min(100.0, old_value + delta)), 2)

        notes.append({
            "text": note,
            "created_at": _now(),
            "evidence": evidence[:500],
            "source": "saved_transcript_reflection",
            "transcript": transcript_name,
            "confidence": round(confidence, 2),
        })
        if len(notes) > MAX_NOTES_PER_SUBJECT:
            del notes[:-MAX_NOTES_PER_SUBJECT]
        profile["experiences"] = int(profile.get("experiences", 0)) + 1
        profile["updated_at"] = _now()
        added += 1
        changes.append(name)

    return added, changes


def unprocessed_transcripts(log_dir: Path, state: dict[str, Any]) -> list[tuple[Path, str, str]]:
    processed = state.setdefault("reflection_index", {})
    found: list[tuple[Path, str, str]] = []
    for path in sorted(log_dir.glob("session-*.md")):
        try:
            content = path.read_text(encoding="utf-8")
        except OSError:
            continue
        digest = _digest(content)
        if digest not in processed:
            found.append((path, content, digest))
    return found


def mark_transcript_processed(state: dict[str, Any], digest: str, filename: str) -> None:
    index = state.setdefault("reflection_index", {})
    index[digest] = {"filename": filename, "processed_at": _now()}
    # Keep this index bounded; old hashes are only used to avoid repeated imports.
    if len(index) > 500:
        oldest = sorted(index.items(), key=lambda pair: pair[1].get("processed_at", ""))
        for key, _ in oldest[:len(index) - 500]:
            index.pop(key, None)
