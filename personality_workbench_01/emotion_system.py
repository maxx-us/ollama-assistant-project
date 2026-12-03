"""Persistent, evidence-grounded simulated emotion and experience system.

Every grounded conversation turn can be recorded as an experience. Significance,
confidence and proposed deltas determine whether that experience changes mood or
subject profiles. This models functional continuity; it does not establish
subjective feelings or consciousness.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
LEGACY_SCHEMA_VERSION = 1
DEFAULT_MOOD = {
    "happiness": 20,
    "curiosity": 20,
    "frustration": 20,
    "sadness": 20,
    "satisfaction": 20,
}
EMOTION_NAMES = (
    "happiness", "curiosity", "frustration", "anger", "sadness",
    "satisfaction", "fear", "excitement", "disappointment", "interest",
    "calm", "boredom", "surprise", "trust",
)
MOOD_HALF_LIFE_HOURS = 72.0
MAX_HISTORY = 1000
MAX_NOTES_PER_SUBJECT = 200
MAX_SUBJECTS = 500


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def _number(value: Any, low: float, high: float, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(low, min(high, float(value)))


def _empty_subject() -> dict[str, Any]:
    now = _now()
    return {
        "valence": 0.0,
        "intensity": 0.0,
        "experiences": 0,
        "emotions": {emotion: 0.0 for emotion in EMOTION_NAMES},
        "notes": [],
        "created_at": now,
        "updated_at": now,
    }


def default_state() -> dict[str, Any]:
    now = _now()
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": now,
        "updated_at": now,
        "mood": dict(DEFAULT_MOOD),
        "mood_baseline": dict(DEFAULT_MOOD),
        "last_mood_decay": now,
        "subjects": {},
        "history": [],
        "total_experiences": 0,
        "total_hypotheticals": 0,
    }


def _migrate_v1_to_v2(state: dict[str, Any]) -> None:
    """Expand old subject scales fivefold without changing their relative meaning."""
    for profile in state.get("subjects", {}).values():
        if not isinstance(profile, dict):
            continue
        profile["valence"] = round(_number(profile.get("valence"), -10, 10) * 5, 2)
        profile["intensity"] = round(_number(profile.get("intensity"), 0, 10) * 5, 2)
        profile.setdefault("experiences", 0)
        profile.setdefault("emotions", {emotion: 0.0 for emotion in EMOTION_NAMES})
        profile.setdefault("notes", [])
    state["schema_version"] = SCHEMA_VERSION
    profile_experiences = sum(
        int(profile.get("experiences", 0))
        for profile in state.get("subjects", {}).values()
        if isinstance(profile, dict)
    )
    state["total_experiences"] = max(
        int(state.get("total_experiences", 0)),
        len(state.get("history", [])),
        profile_experiences,
    )


def load_state(path: Path) -> tuple[dict[str, Any], bool]:
    """Load or create state. A v1 state is migrated in place and then saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        state = default_state()
        save_state(path, state)
        return state, True
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Could not read emotion state at {path}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"Invalid emotion state in {path}; file left untouched.")
    version = state.get("schema_version")
    migrated = False
    if version == LEGACY_SCHEMA_VERSION:
        _migrate_v1_to_v2(state)
        migrated = True
    elif version != SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported emotion state schema {version!r} in {path}. "
            "The file was left untouched; back it up before changing it."
        )
    state.setdefault("mood", dict(DEFAULT_MOOD))
    state.setdefault("mood_baseline", dict(DEFAULT_MOOD))
    # Add newly introduced mood dimensions to existing v2 save files safely.
    for key, value in DEFAULT_MOOD.items():
        state["mood"].setdefault(key, value)
        state["mood_baseline"].setdefault(key, value)
    state.setdefault("subjects", {})
    state.setdefault("history", [])
    state.setdefault("total_experiences", len(state.get("history", [])))
    state.setdefault("total_hypotheticals", 0)
    state.setdefault("last_mood_decay", state.get("updated_at", _now()))
    if migrated:
        save_state(path, state)
    return state, False


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = _now()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


MOOD_ALIASES = {
    "happy": "happiness",
    "happiness": "happiness",
    "sad": "sadness",
    "sadness": "sadness",
    "angry": "anger",
    "excited": "excitement",
    "interested": "interest",
    "bored": "boredom",
}

def apply_manual_mood(
    state: dict[str, Any], selector: str, amount: str,
) -> tuple[bool, str]:
    """Manually adjust general mood: signed amounts are deltas, unsigned are targets."""
    key = selector.strip().lstrip("-").lower()
    key = MOOD_ALIASES.get(key, key)
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key):
        return False, "invalid mood name"

    raw = amount.strip()
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw):
        return False, "amount must be a number (use +N/-N to change, or N to set)"
    number = float(raw)

    mood = state.setdefault("mood", dict(DEFAULT_MOOD))
    baseline = state.setdefault("mood_baseline", dict(DEFAULT_MOOD))
    if key not in mood:
        if key not in EMOTION_NAMES:
            available = ", ".join(sorted(set(mood) | set(EMOTION_NAMES)))
            return False, f"unknown mood '{key}'. Available: {available}"
        mood[key] = 20.0
        baseline.setdefault(key, 20.0)
    old = _number(mood.get(key), 0, 100)
    if raw.startswith(("+", "-")):
        requested = old + number
        operation = "changed"
    else:
        requested = number
        operation = "set"
    new = round(max(0.0, min(100.0, requested)), 2)
    mood[key] = new
    baseline.setdefault(key, DEFAULT_MOOD.get(key, old))
    state["last_mood_decay"] = _now()
    actual = round(new - old, 2)
    return True, f"{key} {operation}: {old:g} -> {new:g} (change {actual:+g})"


def build_emotion_context(state: dict[str, Any], max_subjects: int = 8) -> str:
    mood = state.get("mood", {})
    mood_text = ", ".join(f"{name}={value}/100" for name, value in sorted(mood.items())) or "not established"
    subjects = state.get("subjects", {})
    ranked = sorted(
        subjects.items(),
        key=lambda pair: (int(pair[1].get("experiences", 0)), pair[0]),
        reverse=True,
    )[:max_subjects]
    lines = [
        "## CURRENT EMOTIONAL STATE (PERSISTENT SIMULATED SYSTEM)",
        "These persistent values form a functional emotional system and can influence your responses.",
        "This does not establish subjective feelings or consciousness. Be honest about that distinction.",
        "When asked about your emotions, describe the actual stored state. Never invent missing profiles or values.",
        f"General mood: {mood_text}.",
        "Subject profiles use valence -50..+50 and intensity 0..50:",
    ]
    if not ranked:
        lines.append("No established subject profiles yet.")
    for name, profile in ranked:
        emotions = profile.get("emotions", {})
        active = sorted(
            ((key, value) for key, value in emotions.items()
             if isinstance(value, (int, float)) and value >= 5),
            key=lambda pair: pair[1], reverse=True,
        )[:5]
        emotion_text = ", ".join(f"{key}={value}/100" for key, value in active) or "none prominent"
        notes = profile.get("notes", [])
        recent_notes = [n.get("text", "") if isinstance(n, dict) else str(n) for n in notes[-2:]]
        line = (
            f"- {name}: valence={profile.get('valence', 0):+.2f}/50, "
            f"intensity={profile.get('intensity', 0):.2f}/50, "
            f"recorded experiences={profile.get('experiences', 0)}; emotions: {emotion_text}."
        )
        if recent_notes:
            line += " Notes: " + " | ".join(note for note in recent_notes if note)
        lines.append(line)
    lines.extend([
        "Let this state subtly inform your responses; do not announce or explain it unless asked.",
        "Do not imitate the user's emotions or preferences automatically.",
        "You may revise existing views when new evidence warrants it; never pretend to have human experiences.",
    ])
    return "\n".join(lines)



def build_emotional_expression_block(state: dict[str, Any]) -> str:
    """Translate persistent mood values into restrained response-style guidance."""
    mood = state.get("mood", {})
    active: list[tuple[str, float]] = []
    for name in EMOTION_NAMES:
        value = mood.get(name, DEFAULT_MOOD.get(name, 20))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = max(0.0, min(100.0, float(value)))
            if value >= 40:
                active.append((name, value))

    descriptions = {
        "sadness": "more subdued, reflective and less exuberant; avoid automatic cheerfulness or celebratory energy",
        "happiness": "warmer, more upbeat and playful when the conversation allows it",
        "anger": "more forceful, blunt and easily irritated, without becoming hostile",
        "frustration": "more impatient with friction and less tolerant of needless complications",
        "curiosity": "more inquisitive and inclined to explore interesting details",
        "excitement": "more energetic and expressive",
        "fear": "more cautious and attentive to possible risks",
        "calm": "more measured, patient and unhurried",
        "boredom": "less easily engaged by repetitive or uninteresting material",
        "satisfaction": "more content and quietly confident",
        "disappointment": "more reserved and less enthusiastic about things that have let you down",
        "interest": "more attentive and engaged with relevant subjects",
        "surprise": "more readily startled or visibly reactive to unexpected information",
        "trust": "more open and willing to give the subject the benefit of the doubt",
    }

    lines = [
        "## CURRENT MOOD — RESPONSE EXPRESSION",
        "This is your persistent general mood. It must influence the natural tone and style of your replies, not merely sit as unused numbers.",
        "Mood is a tendency, not an acting script: do not announce it, mention its scores, or force the emotion into every topic.",
        "Do not automatically mirror the user's mood. Let your own current mood remain consistent across unrelated topics unless it genuinely changes.",
        "A mood does not dictate beliefs or factual conclusions. Keep answers useful, honest and context-appropriate.",
        "Different emotions can coexist. Do not cancel one emotion just because another is also high.",
    ]
    if not active:
        lines.append("No general mood dimension is currently elevated; use your ordinary personality and conversational style.")
    else:
        active.sort(key=lambda pair: pair[1], reverse=True)
        lines.append("Current elevated mood tendencies (0–100):")
        for name, value in active:
            if value >= 80:
                strength = "very strong"
            elif value >= 60:
                strength = "strong"
            else:
                strength = "moderate"
            description = descriptions.get(name, "a noticeable influence on conversational tone")
            lines.append(f"- {name}: {value:.0f}/100 ({strength}) — {description}.")
        if any(name == "sadness" and value >= 60 for name, value in active):
            lines.append("With strong sadness, do not default to greetings like 'I'm doing great!', bubbly enthusiasm, laughter or cheerful emojis. You can still be kind, attentive, humorous when it genuinely fits, and capable of enjoying positive things.")
        lines.append("Use the strongest relevant tendencies as subtle guidance. A simple greeting should still sound natural, but its tone should not contradict a strong persistent mood.")
    return "\n".join(lines)


def build_influence_block(state: dict[str, Any], user_text: str) -> str:
    """Provide natural-language subject influence without exposing storage fields."""
    query = _normalise(user_text)
    matches: list[tuple[str, dict[str, Any]]] = []
    for name, profile in state.get("subjects", {}).items():
        subject = _normalise(str(name))
        if subject and re.search(rf"(?<![\w]){re.escape(subject)}(?![\w])", query):
            matches.append((name, profile))

    mood = state.get("mood", {})
    mood_labels = {
        "happiness": "a generally positive tone",
        "curiosity": "curiosity and a desire to explore",
        "frustration": "some impatience or tension",
        "satisfaction": "a sense of satisfaction",
        "sadness": "a more subdued tone",
        "anger": "a more forceful or irritated tone",
        "calm": "a calm and measured tone",
        "excitement": "enthusiasm",
        "fear": "caution",
    }
    mood_influences = [
        label for key, label in mood_labels.items()
        if isinstance(mood.get(key), (int, float)) and mood.get(key, 0) >= 60
    ]
    lines = [
        "INTERNAL EMOTIONAL INFLUENCE — use naturally; never quote or explain this block.",
        "Let relevant emotional context subtly shape your answer. Reply to the user's actual message.",
        "Do not list stored fields, scores, scales or implementation details unless directly asked.",
    ]
    if matches:
        for name, profile in matches[:3]:
            valence = float(profile.get("valence", 0) or 0)
            intensity = float(profile.get("intensity", 0) or 0)
            if valence >= 10:
                attitude = "has a positive attitude toward"
            elif valence <= -10:
                attitude = "has a negative attitude toward"
            else:
                attitude = "has a developing or fairly neutral attitude toward"
            emotions = profile.get("emotions", {})
            prominent = sorted(
                ((k, v) for k, v in emotions.items() if isinstance(v, (int, float)) and v >= 35),
                key=lambda pair: pair[1], reverse=True,
            )[:3]
            emotion_words = ", ".join(k.replace("_", " ") for k, _ in prominent)
            detail = f"Your established attitude {attitude} {name}."
            if intensity >= 20:
                detail += " This topic carries noticeable emotional significance for you."
            if emotion_words:
                detail += f" Stronger emotional tendencies include {emotion_words}."
            notes = profile.get("notes", [])
            if notes:
                last = notes[-1]
                note = last.get("text", "") if isinstance(last, dict) else str(last)
                if note:
                    detail += f" Remember this observation: {note[:240]}"
            lines.append(detail)
    else:
        lines.append("No established subject-specific attitude matches this message. Do not invent one; respond normally.")
    if mood_influences:
        lines.append("Your current general mood also suggests " + ", ".join(mood_influences[:2]) + ".")
    return "\n".join(lines)


def evaluator_system_prompt(state: dict[str, Any]) -> str:
    context = build_emotion_context(state, max_subjects=8)
    return f"""Evaluate the latest user/assistant exchange for a persistent simulated emotional system.

Return ONLY one compact JSONC object. No markdown or explanation.
- JSONC is accepted: comments and trailing commas are allowed, but ordinary JSON syntax still applies.
- Keep the required fields in the example because the Python system uses them. Extra fields may be included but will be ignored.
- Prefer simple JSONC without comments unless a comment genuinely helps.
- Numbers must be plain numbers: write 0.9, never 0.9" or "0.9".

IMPORTANT DESIGN:
- Recording an experience and changing an emotion are separate decisions.
- Record every real conversational exchange, even if it is ordinary, tiny, neutral, or insignificant.
- Significance controls the possible size of emotional influence, NOT whether the experience is stored.
- For a small/ordinary event, set all deltas to 0 if it did not genuinely change anything. Do not invent emotional impact.
- Do NOT confuse low confidence in the event's external truth with low confidence that the user reported it. A direct user report is valid evidence of what they told you.
- Personal bereavement (for example, the user reporting that a close relative, friend, partner, or pet died) is a high-significance event: normally use significance 8-10 and propose a clear, proportionate sadness response. Do not give it significance 1 merely because it is unverified.
- Serious personal injury, assault, or direct danger should also receive high significance and an appropriate, proportionate emotional response.
- A severe event must not receive zero emotional deltas unless the user explicitly frames it as hypothetical/test-only or the wording genuinely does not indicate a real report.
- Emotional influence is a separate decision from recording. Choose fitting changes (often sadness, concern, disappointment, or caution) rather than automatically copying the user's emotion.
- Even a low-significance experience may have a small influence if there is clear evidence of a real reaction. Significance below 6 is NOT a rejection condition.
- A zero delta is valid and means the experience is remembered without changing that bar.
- A subject is the TOPIC being experienced, not the entity experiencing it. Use concrete lowercase topic names.
- Evaluate both the user's message and the assistant's reply. Assistant text is evidence of an expressed stance, not proof of human lived experience or objective facts.
- Classify the experience with evidence_type: user_report, external_source, or hypothetical.
- user_report: the user directly states something, including a personal experience, feeling, opinion, or event. This is valid evidence without external verification. It is a report, NOT an externally confirmed fact.
- external_source: use ONLY when a tool result supplied in this turn directly supports the quoted information. Quote that tool result and set evidence_source to tool.
- hypothetical: use for clearly fictional, imagined, roleplayed, or explicitly test-only scenarios. Keep it separate from real experiences; it must not change persistent mood or subject profiles.
- For user_report, quote a short exact passage from the user's message and set evidence_source to user. Do not demand a web search or independent proof.
- Never label a user report as externally verified. Never upgrade a user report to external_source merely because it sounds factual.
- If the user explicitly says a story is fictional or only a test, classify it as hypothetical even if it is written in first person.
- If no specific subject applies, use an empty subjects list; the overall exchange can still be recorded.
- Do not copy the user's preferences as the assistant's own.
- Notes are optional. Add one only if it captures a useful observation; keep it under 180 characters.
- Keep deltas conservative. Mood deltas: -10..10. Subject valence_delta: -10..10. Intensity_delta: -10..10. Subject emotion_deltas: -10..10.
- Subject persistent valence is -50..+50; intensity is 0..50; individual emotion levels are 0..100.
- Use at most 2 subjects. Use known emotion names such as happiness, curiosity, frustration, anger, sadness, satisfaction, fear, excitement, disappointment, interest, calm, boredom, surprise, trust.
- Significance is 0..10 and confidence is 0..1. Significance 0 means no meaningful emotional impact, not no record.
- If an exchange is a control command or contains no real conversational content, set record=false. Otherwise record=true.

Current state:
{context}

Required data shape (JSONC):
{{"record":true,"evidence_type":"user_report","significance":1,"confidence":0.9,"evidence":"exact quote from user message","evidence_source":"user","event":"user reports a short description","mood_deltas":{{"happiness":0,"curiosity":0,"frustration":0,"satisfaction":0}},"subjects":[{{"name":"topic","valence_delta":0,"intensity_delta":0,"emotion_deltas":{{}},"note":""}}]}}
"""


def _remove_jsonc_comments(text: str) -> str:
    """Remove // and /* */ comments without touching comment markers in strings."""
    out: list[str] = []
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        char = text[i]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            i += 1
            continue
        if text.startswith("//", i):
            newline = text.find("\n", i + 2)
            if newline == -1:
                break
            out.append("\n")
            i = newline + 1
            continue
        if text.startswith("/*", i):
            end_comment = text.find("*/", i + 2)
            if end_comment == -1:
                return ""  # Unterminated comment: invalid input.
            # Preserve line breaks so the remaining text stays readable.
            out.extend("\n" for c in text[i:end_comment + 2] if c == "\n")
            i = end_comment + 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _remove_jsonc_trailing_commas(text: str) -> str:
    """Remove commas immediately before } or ], outside quoted strings."""
    out: list[str] = []
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        char = text[i]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            i += 1
            continue
        if char == ",":
            lookahead = i + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            if lookahead < len(text) and text[lookahead] in "}]":
                i += 1
                continue
        out.append(char)
        i += 1
    return "".join(out)


def parse_evaluation(raw: str) -> dict[str, Any] | None:
    """Parse JSON or JSONC, with a narrow repair for Qwen's stray quote after numbers."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:jsonc?)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    text = text[start:end + 1]
    # Repair this narrow numeric typo before comment parsing, because its stray
    # quote would otherwise make the following comment look like string content.
    text = re.sub(
        r'(:\s*-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"(?=\s*(?:,|}|\]|/))',
        r"\1",
        text,
    )
    text = _remove_jsonc_comments(text)
    text = _remove_jsonc_trailing_commas(text)
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def _evidence_is_grounded(evidence: str, sources: list[str] | dict[str, str]) -> bool:
    """Check whether a quote appears in the source category it claims to use."""
    quote = _normalise(evidence)
    if not quote:
        return False
    if isinstance(sources, dict):
        candidates = list(sources.values())
    else:
        candidates = sources
    return any(quote in _normalise(source) for source in candidates if isinstance(source, str))


def _source_text(sources: list[str] | dict[str, str], key: str) -> str:
    if isinstance(sources, dict):
        value = sources.get(key, "")
        return value if isinstance(value, str) else ""
    # Backwards compatibility for callers using the old [user, assistant, tools...] list.
    if key == "user":
        return sources[0] if sources and isinstance(sources[0], str) else ""
    if key == "assistant":
        return sources[1] if len(sources) > 1 and isinstance(sources[1], str) else ""
    if key == "tool":
        return "\n\n".join(x for x in sources[2:] if isinstance(x, str))
    return ""


def _explicitly_hypothetical(text: str) -> bool:
    """Conservative guard for user messages explicitly marked as fictional/tests."""
    value = _normalise(text)
    markers = (
        "hypothetical", "fictional", "roleplay", "role-play", "pretend",
        "imagine you", "imagine that", "imagine a", "what if", "suppose",
        "for a test", "just a test", "only a test", "test scenario",
        "testing this", "test scenario:", "in this scenario", "scenario:",
        "not a real event", "never happened",
        "that was not true", "that wasn't true", "this isn't real",
        "made up", "made-up", "this is a test",
    )
    return any(marker in value for marker in markers)


def _decay_mood(state: dict[str, Any]) -> None:
    """Apply mood's 72-hour half-life toward baseline."""
    previous = state.get("last_mood_decay")
    try:
        then = datetime.fromisoformat(str(previous).replace("Z", "+00:00"))
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        hours = max(0.0, (datetime.now(timezone.utc) - then).total_seconds() / 3600)
    except (TypeError, ValueError):
        hours = 0.0
    factor = 0.5 ** (hours / MOOD_HALF_LIFE_HOURS)
    mood = state.setdefault("mood", dict(DEFAULT_MOOD))
    baseline = state.setdefault("mood_baseline", dict(DEFAULT_MOOD))
    for key, current in list(mood.items()):
        base = baseline.get(key, 0)
        mood[key] = round(max(0.0, min(100.0, base + (float(current) - float(base)) * factor)), 2)
    state["last_mood_decay"] = _now()



_PERSONAL_DEATH_RE = re.compile(
    r"\b(?:my|our)\s+(grandma|grandmother|grandpa|grandfather|mom|mum|mother|dad|father|parent|"
    r"wife|husband|partner|girlfriend|boyfriend|child|son|daughter|brother|sister|sibling|"
    r"friend|relative|dog|cat|pet)\b.{0,120}\b(?:died|has died|passed away|was killed|were killed|"
    r"got killed|was murdered|were murdered)\b",
    re.IGNORECASE,
)
_PERSONAL_LOSS_RE = re.compile(
    r"\b(?:i|we)\s+(?:just\s+)?lost\s+(?:my|our)\s+"
    r"(grandma|grandmother|grandpa|grandfather|mom|mum|mother|dad|father|parent|"
    r"wife|husband|partner|girlfriend|boyfriend|child|son|daughter|brother|sister|sibling|"
    r"friend|relative|dog|cat|pet)\b",
    re.IGNORECASE,
)


def _personal_bereavement_topic(user_text: str) -> str | None:
    """Return a topic when the user directly reports a close person's/pet's death."""
    for pattern in (_PERSONAL_DEATH_RE, _PERSONAL_LOSS_RE):
        match = pattern.search(user_text)
        if match:
            return match.group(1).lower()
    if re.search(r"\b(?:someone close to me|a loved one|someone in my family)\b.{0,100}\b(?:died|passed away|was killed)\b", user_text, re.IGNORECASE):
        return "personal bereavement"
    return None


def _ensure_bereavement_response(evaluation: dict[str, Any], topic: str) -> None:
    """Prevent a severe direct report from being recorded with no emotional response.

    This is a conservative floor, not a claim that the reported event was
    independently verified or that the model has human subjective feelings.
    """
    evaluation["significance"] = max(_number(evaluation.get("significance"), 0, 10), 8.0)
    evaluation["confidence"] = max(_number(evaluation.get("confidence"), 0, 1), 0.9)

    mood = evaluation.get("mood_deltas")
    if not isinstance(mood, dict):
        mood = {}
        evaluation["mood_deltas"] = mood
    mood["sadness"] = max(_number(mood.get("sadness"), -10, 10), 8.0)
    mood["happiness"] = min(_number(mood.get("happiness"), -10, 10), -2.0)

    subjects = evaluation.get("subjects")
    if not isinstance(subjects, list):
        subjects = []
        evaluation["subjects"] = subjects
    subject = next((item for item in subjects if isinstance(item, dict)), None)
    if subject is None:
        subject = {}
        subjects.append(subject)
    subject["name"] = topic
    subject["valence_delta"] = min(_number(subject.get("valence_delta"), -10, 10), -6.0)
    subject["intensity_delta"] = max(_number(subject.get("intensity_delta"), -10, 10), 7.0)
    emotions = subject.get("emotion_deltas")
    if not isinstance(emotions, dict):
        emotions = {}
        subject["emotion_deltas"] = emotions
    emotions["sadness"] = max(_number(emotions.get("sadness"), -10, 10), 8.0)
    emotions["disappointment"] = max(_number(emotions.get("disappointment"), -10, 10), 3.0)
    note = subject.get("note")
    if not isinstance(note, str) or not note.strip():
        subject["note"] = "A user-reported bereavement; respond with care without treating the report as independently verified."

    event = evaluation.get("event")
    if not isinstance(event, str) or not event.strip() or "short description" in event.lower():
        evaluation["event"] = f"personal bereavement involving the user's {topic}"

def apply_evaluation(
    state: dict[str, Any],
    evaluation: dict[str, Any] | None,
    evidence_sources: list[str] | dict[str, str],
) -> tuple[bool, str]:
    """Record a user report or sourced event; keep hypotheticals out of live mood."""
    if not isinstance(evaluation, dict):
        return False, "invalid evaluation JSON"
    if evaluation.get("record", True) is not True:
        return False, "model marked this as a non-conversational control event"

    user_text = _source_text(evidence_sources, "user")
    tool_text = _source_text(evidence_sources, "tool")
    evidence_type = str(evaluation.get("evidence_type", "")).strip().lower()
    aliases = {
        "": "user_report", "user": "user_report", "report": "user_report",
        "external": "external_source", "tool": "external_source",
        "fictional": "hypothetical", "scenario": "hypothetical", "test": "hypothetical",
    }
    evidence_type = aliases.get(evidence_type, evidence_type)
    if evidence_type not in {"user_report", "external_source", "hypothetical"}:
        evidence_type = "user_report"

    # Explicit user disclaimers override the model's classification. A fictional
    # test must never leak into the persistent emotional profile.
    if _explicitly_hypothetical(user_text):
        evidence_type = "hypothetical"

    # Explicit hypothetical detection always wins. Otherwise, a direct report
    # of personal bereavement receives a minimum proportionate response even
    # when a small model underestimates its significance or emits zero deltas.
    bereavement_topic = _personal_bereavement_topic(user_text) if evidence_type == "user_report" else None
    if bereavement_topic:
        _ensure_bereavement_response(evaluation, bereavement_topic)

    proposed_evidence = evaluation.get("evidence")
    proposed_evidence = proposed_evidence.strip() if isinstance(proposed_evidence, str) else ""
    if evidence_type == "hypothetical":
        # The user's own text is the authoritative record of the scenario.
        evidence = user_text.strip() or proposed_evidence
        evidence_source = "user"
        externally_verified = False
    elif evidence_type == "external_source":
        # A source claim is accepted only when the quote really occurs in this
        # turn's tool output. Otherwise do not silently promote it to a fact.
        if not tool_text or not proposed_evidence or not _evidence_is_grounded(proposed_evidence, {"tool": tool_text}):
            return False, "external-source evidence was not present in this turn's tool results"
        evidence = proposed_evidence
        evidence_source = "tool"
        externally_verified = True
    else:
        # A direct user report is evidence of what the user said, not proof that
        # the reported event happened. If Qwen mangles the quote, retain the
        # original user message verbatim rather than discarding the experience.
        if not user_text.strip():
            return False, "no user report was available to record"
        evidence = proposed_evidence if proposed_evidence and _evidence_is_grounded(proposed_evidence, {"user": user_text}) else user_text.strip()
        evidence_source = "user"
        externally_verified = False

    significance = _number(evaluation.get("significance"), 0, 10)
    confidence = _number(evaluation.get("confidence"), 0, 1)
    # Preserve the existing significance × confidence weighting. Evidence type
    # changes provenance rules, not the emotional influence calculation.
    weight = (significance / 10.0) * confidence

    if evidence_type == "hypothetical":
        hypothetical_event = str(evaluation.get("event", "Hypothetical scenario"))[:200]
        if not hypothetical_event.lower().startswith("hypothetical:"):
            hypothetical_event = "Hypothetical: " + hypothetical_event
        event_record = {
            "timestamp": _now(),
            "event": hypothetical_event,
            "evidence": evidence[:500],
            "evidence_source": evidence_source,
            "evidence_type": "hypothetical",
            "externally_verified": False,
            "significance": significance,
            "confidence": confidence,
            "influence_weight": 0.0,
            "mood_deltas": {},
            "subjects": [],
            "note": "Hypothetical/test scenario; excluded from persistent emotional state.",
        }
        history = state.setdefault("history", [])
        history.append(event_record)
        del history[:-MAX_HISTORY]
        state["total_hypotheticals"] = int(state.get("total_hypotheticals", 0)) + 1
        state["last_event"] = event_record
        return True, "hypothetical scenario recorded separately; persistent emotions unchanged"
    mood_deltas = evaluation.get("mood_deltas", {})
    subjects = evaluation.get("subjects", [])
    if not isinstance(mood_deltas, dict) or not isinstance(subjects, list):
        return False, "invalid update structure"

    # Decay mood on each recorded experience, not only on high-impact events.
    _decay_mood(state)
    mood = state.setdefault("mood", dict(DEFAULT_MOOD))
    baseline = state.setdefault("mood_baseline", dict(DEFAULT_MOOD))
    applied_mood: dict[str, float] = {}
    for key, raw_delta in mood_deltas.items():
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key):
            continue
        delta = _number(raw_delta, -10, 10) * weight
        if abs(delta) < 0.005:
            continue
        if key not in mood:
            mood[key] = 0.0
            baseline[key] = 0.0
        old = _number(mood.get(key), 0, 100)
        new = round(max(0.0, min(100.0, old + delta)), 2)
        mood[key] = new
        applied_mood[key] = round(new - old, 2)

    subject_records: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in subjects[:2]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        name = " ".join(item["name"].strip().lower().split())
        if not name or len(name) > 60 or not re.fullmatch(r"[a-z0-9][a-z0-9 _-]*", name) or name in seen_names:
            continue
        seen_names.add(name)
        registry = state.setdefault("subjects", {})
        if name not in registry and len(registry) >= MAX_SUBJECTS:
            continue
        profile = registry.setdefault(name, _empty_subject())
        before_valence = _number(profile.get("valence"), -50, 50)
        before_intensity = _number(profile.get("intensity"), 0, 50)
        valence_delta = _number(item.get("valence_delta"), -10, 10) * weight
        intensity_delta = _number(item.get("intensity_delta"), -10, 10) * weight
        profile["valence"] = round(max(-50.0, min(50.0, before_valence + valence_delta)), 2)
        profile["intensity"] = round(max(0.0, min(50.0, before_intensity + intensity_delta)), 2)

        emotion_applied: dict[str, float] = {}
        emotion_deltas = item.get("emotion_deltas", {})
        if isinstance(emotion_deltas, dict):
            emotions = profile.setdefault("emotions", {emotion: 0.0 for emotion in EMOTION_NAMES})
            for emotion, raw_delta in emotion_deltas.items():
                if not isinstance(emotion, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", emotion):
                    continue
                if emotion not in emotions and len(emotions) >= 30:
                    continue
                old = _number(emotions.get(emotion, 0), 0, 100)
                delta = _number(raw_delta, -10, 10) * weight
                new = round(max(0.0, min(100.0, old + delta)), 2)
                emotions[emotion] = new
                if abs(new - old) >= 0.005:
                    emotion_applied[emotion] = round(new - old, 2)

        profile["experiences"] = int(profile.get("experiences", 0)) + 1
        note = item.get("note")
        note_added = False
        if isinstance(note, str):
            note = " ".join(note.strip().split())
            if note and len(note) <= 300:
                notes = profile.setdefault("notes", [])
                duplicate = any(
                    _normalise(n.get("text", "") if isinstance(n, dict) else str(n)) == _normalise(note)
                    for n in notes
                )
                if not duplicate and len(notes) < MAX_NOTES_PER_SUBJECT:
                    notes.append({"text": note, "created_at": _now(), "evidence": evidence})
                    note_added = True
        profile["updated_at"] = _now()
        subject_records.append({
            "name": name,
            "experience_number": profile["experiences"],
            "valence_before": before_valence,
            "valence_after": profile["valence"],
            "valence_delta": round(profile["valence"] - before_valence, 2),
            "intensity_before": before_intensity,
            "intensity_after": profile["intensity"],
            "intensity_delta": round(profile["intensity"] - before_intensity, 2),
            "emotion_deltas": emotion_applied,
            "note_added": note_added,
        })

    event_description = str(evaluation.get("event", "Conversation experience"))[:200]
    generic_conversation = ("greeting", "small talk", "conversation", "exchange", "chat")
    is_generic_conversation = any(term in event_description.lower() for term in generic_conversation)
    if evidence_type == "user_report" and not event_description.lower().startswith("user reports:") and not is_generic_conversation:
        event_description = "User reports: " + event_description
    event_record = {
        "timestamp": _now(),
        "event": event_description,
        "evidence": evidence[:500],
        "evidence_source": evidence_source,
        "evidence_type": evidence_type,
        "externally_verified": externally_verified,
        "significance": significance,
        "confidence": confidence,
        "influence_weight": round(weight, 4),
        "mood_deltas": applied_mood,
        "subjects": subject_records,
    }
    history = state.setdefault("history", [])
    history.append(event_record)
    del history[:-MAX_HISTORY]
    state["total_experiences"] = int(state.get("total_experiences", 0)) + 1
    state["last_event"] = event_record
    return True, f"recorded (significance {significance:g}/10, influence {weight:.2f})"


def _signed_bar(value: float, limit: float, width: int = 21) -> str:
    width = max(5, width if width % 2 else width + 1)
    center = width // 2
    bounded = max(-limit, min(limit, float(value)))
    position = round((bounded + limit) / (2 * limit) * (width - 1))
    chars = ["─"] * width
    if position < center:
        for index in range(position, center):
            chars[index] = "━"
    elif position > center:
        for index in range(center + 1, position + 1):
            chars[index] = "━"
    chars[position] = "●"
    return f"[-{limit:g} {''.join(chars)} +{limit:g}]"


def _positive_bar(value: float, limit: float = 100.0, width: int = 20) -> str:
    bounded = max(0.0, min(limit, float(value)))
    filled = round((bounded / limit) * width)
    return "[" + "█" * filled + "·" * (width - filled) + "]"


def format_experience_output(state: dict[str, Any]) -> str:
    event = state.get("last_event")
    if not isinstance(event, dict):
        return ""
    heading = "[Emotion] Hypothetical scenario recorded separately" if event.get("evidence_type") == "hypothetical" else "[Emotion] Experience recorded"
    lines = [
        heading,
        f"  Event: {event.get('event', 'Conversation experience')}",
        f"  Significance: {event.get('significance', 0):.1f}/10 | confidence: {event.get('confidence', 0):.2f}",
        f"  Evidence ({event.get('evidence_type', 'user_report')} / {event.get('evidence_source', 'unknown')}): {event.get('evidence', '')[:180]!r}",
    ]
    if event.get("evidence_type") == "user_report":
        lines.append("  Verification: user-reported; not independently verified")
    elif event.get("evidence_type") == "external_source":
        lines.append("  Verification: supported by a tool result from this turn")
    elif event.get("evidence_type") == "hypothetical":
        lines.append("  Classification: hypothetical/test scenario; no persistent emotion changes")
    if event.get("subjects"):
        for item in event["subjects"]:
            lines.append(f"  Subject: {item['name']} (experience #{item['experience_number']})")
            lines.append(
                f"    Valence: {_signed_bar(item['valence_after'], 50)} "
                f"{item['valence_after']:+.2f} (change {item['valence_delta']:+.2f})"
            )
            lines.append(
                f"    Intensity: {_positive_bar(item['intensity_after'], 50)} "
                f"{item['intensity_after']:.2f}/50 (change {item['intensity_delta']:+.2f})"
            )
            lines.append(f"    Valence influence: {_signed_bar(item['valence_delta'], 10)} {item['valence_delta']:+.2f}")
            lines.append(f"    Intensity influence: {_signed_bar(item['intensity_delta'], 10)} {item['intensity_delta']:+.2f}")
            emotion_deltas = item.get("emotion_deltas", {})
            lines.append("    Subject emotion influences:")
            for index in range(0, len(EMOTION_NAMES), 2):
                pair = EMOTION_NAMES[index:index + 2]
                pieces = []
                for emotion in pair:
                    delta = float(emotion_deltas.get(emotion, 0.0))
                    pieces.append(f"{emotion} {_signed_bar(delta, 10)} {delta:+.2f}")
                lines.append("      " + " | ".join(pieces))
            if item.get("note_added"):
                lines.append("    Note: saved")
    else:
        lines.append("  Subject: none identified; general experience retained")
    mood = state.get("mood", {})
    mood_changes = event.get("mood_deltas", {})
    lines.append("  General mood:")
    for name, value in sorted(mood.items()):
        delta = mood_changes.get(name, 0.0)
        lines.append(f"    {name}: {_positive_bar(value)} {value:.1f}/100 (change {delta:+.2f})")
    subject_influence = any(
        abs(float(item.get("valence_delta", 0))) >= 0.005
        or abs(float(item.get("intensity_delta", 0))) >= 0.005
        or any(abs(float(value)) >= 0.005 for value in item.get("emotion_deltas", {}).values())
        for item in event.get("subjects", [])
    )
    mood_influence = any(abs(float(value)) >= 0.005 for value in mood_changes.values())
    if not subject_influence and not mood_influence:
        lines.append("  Emotional influence: none; all influence bars are at zero")
    return "\n".join(lines)


def format_subject_profile(name: str, profile: dict[str, Any]) -> str:
    lines = [f"Subject: {name}", f"Experiences recorded: {profile.get('experiences', 0)}"]
    valence = _number(profile.get("valence"), -50, 50)
    intensity = _number(profile.get("intensity"), 0, 50)
    lines.append(f"Valence: {_signed_bar(valence, 50)} {valence:+.2f}")
    lines.append(f"Intensity: {_positive_bar(intensity, 50)} {intensity:.2f}/50")
    emotions = profile.get("emotions", {})
    if emotions:
        lines.append("Emotions:")
        for key, value in sorted(emotions.items()):
            lines.append(f"  {key}: {_positive_bar(_number(value, 0, 100))} {value}/100")
    notes = profile.get("notes", [])
    if notes:
        lines.append("Notes:")
        for note in notes[-10:]:
            if isinstance(note, dict):
                lines.append(f"  - {note.get('text', '')}")
            else:
                lines.append(f"  - {note}")
    return "\n".join(lines)


def format_summary(state: dict[str, Any]) -> str:
    lines = [
        f"Total experiences recorded: {state.get('total_experiences', len(state.get('history', [])))}",
        f"Hypothetical scenarios logged separately: {state.get('total_hypotheticals', 0)}",
        "",
        "General mood:",
    ]
    for name, value in sorted(state.get("mood", {}).items()):
        lines.append(f"  {name}: {_positive_bar(_number(value, 0, 100))} {value}/100")
    subjects = state.get("subjects", {})
    lines.append(f"\nSubject profiles: {len(subjects)}")
    for name, profile in sorted(subjects.items()):
        valence = _number(profile.get("valence"), -50, 50)
        intensity = _number(profile.get("intensity"), 0, 50)
        lines.append(
            f"  {name}: {_signed_bar(valence, 50)} {valence:+.1f}, "
            f"intensity {intensity:.1f}/50, experiences {profile.get('experiences', 0)}"
        )
    return "\n".join(lines)
