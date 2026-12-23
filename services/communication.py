from datetime import datetime, timezone
import json
import re
import httpx
from services.ai_router import check_prompt_injection, route_chat
from services.pii_scrubber import scrub_pii

SAFE_ID_RE = re.compile(r"^[0-9a-fA-F-]+$")
VALID_MODES = ("conversation", "gd", "viva", "polisher")
VALID_DIFFICULTIES = ("beginner", "intermediate", "advanced")
VALID_LANG_HINTS = ("en", "te", "hi", "en-te")

# Focused on true spoken verbal crutches (avoids false positives on verbs/comparisons like "I like Python")
FILLER_PATTERNS = [
    ("um", re.compile(r"\bum+\b", re.IGNORECASE)),
    ("uh", re.compile(r"\buh+\b", re.IGNORECASE)),
    ("basically", re.compile(r"\bbasically\b", re.IGNORECASE)),
    ("actually", re.compile(r"\bactually\b", re.IGNORECASE)),
    ("you know", re.compile(r"\byou\s+know\b", re.IGNORECASE)),
    ("i mean", re.compile(r"\bi\s+mean\b", re.IGNORECASE)),
    ("kind of", re.compile(r"\bkind\s+of\b", re.IGNORECASE)),
    ("sort of", re.compile(r"\bsort\s+of\b", re.IGNORECASE)),
    ("literally", re.compile(r"\bliterally\b", re.IGNORECASE)),
]

COMMUNICATION_PRESETS = [
    {
        "mode": "conversation",
        "title": "AI Conversation Practice",
        "subtitle": "Natural back-and-forth speaking with gentle real-time phrasing tips.",
        "scenarios": [
            "Introducing yourself on the first day of a tech internship",
            "Discussing a project deadline with a professor",
            "Collaborating with teammates during a 24-hour hackathon",
            "Networking with a senior software engineer at a tech meetup",
        ],
    },
    {
        "mode": "gd",
        "title": "Group Discussion (GD)",
        "subtitle": "State your view, defend it with examples, and respond to counterarguments.",
        "scenarios": [
            "Will AI tools replace entry-level software engineers?",
            "Remote work vs. office work for fresh graduates",
            "Open-source AI models vs. closed commercial models",
            "Should practical projects carry more weight than semester exams?",
        ],
    },
    {
        "mode": "viva",
        "title": "Viva, Pitch & Self-Intro",
        "subtitle": "Practice structured speaking for placements, seminars, and project demos.",
        "scenarios": [
            "Tell me about yourself (90-second placement self-introduction)",
            "Walk me through your best technical project and your exact role",
            "Explain Machine Learning vs. Deep Learning in simple terms",
            "Defend your architecture choices during a lab viva",
        ],
    },
    {
        "mode": "polisher",
        "title": "Grammar & Sentence Polisher",
        "subtitle": "Turn rough thoughts into clear, natural, professional English.",
        "scenarios": [
            "Daily spoken English sentences",
            "Interview answers and self-introductions",
            "Professional emails and LinkedIn messages",
            "Technical explanations for viva and presentations",
        ],
    },
]


def _validate_safe_id(value: str, field_name: str) -> str:
    cleaned = str(value).strip()
    if not cleaned or len(cleaned) > 64 or not SAFE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}")
    return cleaned


def analyze_speech_metrics(text: str, duration_sec: float | None = None) -> dict:
    """Deterministic speech metrics: word count, WPM, and verbal-crutch breakdown."""
    words = re.findall(r"[A-Za-z0-9']+", text)
    word_count = len(words)

    wpm: int | None = None
    if duration_sec is not None and duration_sec >= 2.0 and word_count >= 3:
        computed = round((word_count / duration_sec) * 60)
        wpm = max(30, min(computed, 260))

    fillers_found: list[dict] = []
    total_fillers = 0
    for label, pattern in FILLER_PATTERNS:
        hits = len(pattern.findall(text))
        if hits > 0:
            total_fillers += hits
            fillers_found.append({"word": label, "count": hits})

    return {
        "word_count": word_count,
        "wpm": wpm,
        "filler_count": total_fillers,
        "fillers_found": fillers_found,
    }


def _extract_json_obj(raw_text: str) -> dict | None:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None


def _build_opening_message(mode: str, scenario: str, difficulty: str) -> str:
    if mode == "gd":
        return (
            f'Welcome to this Group Discussion on: "{scenario}". '
            "I will act as a fellow panelist and moderator. "
            "Start with your opening stance in 3 to 5 sentences, and support it with one concrete example."
        )
    if mode == "viva":
        return (
            f'Let us practice: "{scenario}" ({difficulty} level). '
            "Speak or write your response as if you are in front of an evaluator. "
            "Aim for a clear opening, 2 key points, and a short wrap-up."
        )
    if mode == "polisher":
        return (
            f'Sentence Polisher is ready for: "{scenario}". '
            "Say or type any sentence you want to improve. I will give you a cleaner, more natural version "
            "and explain why it works, then give you a quick follow-up prompt."
        )
    return (
        f'Let us start our conversation practice: "{scenario}" ({difficulty} level). '
        "Go ahead and open the conversation naturally - speak or type your first 2 to 3 sentences, "
        "and I will respond while giving quick phrasing tips on the side."
    )


def _language_hint_instruction(language_hint: str) -> str:
    if language_hint in ("te", "en-te"):
        return (
            "In feedback.helper_hint, include a short 1-sentence tip in simple Telugu (Telugu script or clear Romanized Telugu) "
            "explaining the key phrasing improvement. Keep reply and better_version strictly in natural English."
        )
    if language_hint == "hi":
        return (
            "In feedback.helper_hint, include a short 1-sentence tip in simple Hindi explaining the key phrasing improvement. "
            "Keep reply and better_version strictly in natural English."
        )
    return 'Set feedback.helper_hint to an empty string "".'


def _build_turn_system_prompt(mode: str, scenario: str, difficulty: str, language_hint: str) -> str:
    mode_rules = {
        "conversation": (
            "You are a warm, practical English speaking coach running a realistic roleplay. "
            "Stay in character in `reply` (2 to 4 concise sentences) and end with one natural follow-up question "
            "so the student keeps talking."
        ),
        "gd": (
            "You are a sharp, respectful Group Discussion panelist and moderator. "
            "In `reply` (2 to 4 concise sentences), acknowledge the student's point, introduce one counter-perspective "
            "or deeper angle, and invite them to respond."
        ),
        "viva": (
            "You are a constructive technical interviewer / viva evaluator. "
            "In `reply` (2 to 4 concise sentences), respond to what the student explained, highlight one strength, "
            "and ask one realistic follow-up probing question."
        ),
        "polisher": (
            "You are a precision English communication coach. "
            "In `reply` (2 to 3 concise sentences), present the polished natural version of the student's sentence, "
            "briefly explain why it sounds stronger, and give them one short practice sentence to try next."
        ),
    }

    return f"""{mode_rules.get(mode, mode_rules["conversation"])}

Scenario: {scenario}
Difficulty: {difficulty}
{_language_hint_instruction(language_hint)}

You MUST respond ONLY with a single valid JSON object (no markdown code fences, no trailing commas, no extra text outside the braces) matching this exact schema:
{{
  "reply": "Your natural conversational reply to the student (plain text, no markdown stars or LaTeX).",
  "feedback": {{
    "is_clean": false,
    "better_version": "A more natural, clear, grammatically correct version of what the student just said.",
    "key_fix": "One short, concrete explanation of the main grammar, phrasing, or clarity improvement (or praise if already clean).",
    "vocab_upgrade": "Optional single stronger phrase or word upgrade, or empty string.",
    "helper_hint": "Optional 1-sentence Telugu/Hindi helper tip if requested, otherwise empty string."
  }}
}}

Rules:
- Be encouraging yet candid; never invent errors if the student's English is already natural (set is_clean=true and keep better_version concise).
- Keep `reply` and `better_version` plain spoken English (no markdown `**`, no bullet lists, no dollar signs) so text-to-speech reads them smoothly.
"""


def _build_finish_system_prompt(mode: str, scenario: str, difficulty: str) -> str:
    return f"""You are an expert English communication evaluator assessing a B.Tech student's completed practice session.
Mode: {mode}
Scenario: {scenario}
Difficulty: {difficulty}

Respond ONLY with a single valid JSON object (no markdown fences, no trailing commas) matching this exact schema:
{{
  "overall_score": 78,
  "scores": {{
    "grammar": 8,
    "fluency": 7,
    "vocabulary": 8,
    "structure": 8
  }},
  "summary": "2-sentence honest overall assessment of the student's communication in this session.",
  "strengths": ["Concrete strength 1", "Concrete strength 2"],
  "improvements": ["Specific actionable improvement 1", "Specific actionable improvement 2"],
  "top_rewrites": [
    {{
      "said": "Short quote from what the student actually said",
      "better": "Natural improved phrasing",
      "why": "Brief reason why it is clearer or more natural"
    }}
  ],
  "next_drill": "One specific 5-minute drill to try next."
}}

Scoring rules:
- overall_score is an integer 0 to 100.
- grammar, fluency, vocabulary, structure are integers 1 to 10.
- Base top_rewrites ONLY on actual lines the student wrote in the transcript (up to 3 items). Do not fabricate quotes.
"""


async def list_comm_sessions(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    limit: int = 20,
) -> list[dict]:
    safe_limit = max(1, min(limit, 50))
    resp = await client.get(
        f"{supabase_url}/rest/v1/comm_sessions"
        f"?user_id=eq.{user_id}&order=created_at.desc&limit={safe_limit}"
        f"&select=id,mode,scenario,difficulty,language_hint,status,overall_score,created_at,completed_at",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to load communication sessions: {resp.text[:200]}")
    return resp.json()


async def create_comm_session(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    mode: str,
    scenario: str,
    difficulty: str = "intermediate",
    language_hint: str = "en",
) -> dict:
    clean_mode = mode.strip().lower()
    if clean_mode not in VALID_MODES:
        raise ValueError(f"mode must be one of: {', '.join(VALID_MODES)}")

    clean_diff = difficulty.strip().lower()
    if clean_diff not in VALID_DIFFICULTIES:
        clean_diff = "intermediate"

    clean_lang = language_hint.strip().lower()
    if clean_lang not in VALID_LANG_HINTS:
        clean_lang = "en"

    clean_scenario = scrub_pii(scenario.strip())[:180]
    if len(clean_scenario) < 3:
        raise ValueError("Please choose or enter a practice scenario.")

    post_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    sess_resp = await client.post(
        f"{supabase_url}/rest/v1/comm_sessions",
        headers=post_headers,
        json={
            "user_id": user_id,
            "mode": clean_mode,
            "scenario": clean_scenario,
            "difficulty": clean_diff,
            "language_hint": clean_lang,
            "status": "active",
        },
        timeout=15.0,
    )
    if sess_resp.status_code not in (200, 201) or not sess_resp.json():
        raise RuntimeError(f"Failed to create session: {sess_resp.text[:200]}")

    session = sess_resp.json()[0]
    opening = _build_opening_message(clean_mode, clean_scenario, clean_diff)

    msg_resp = await client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json={
            "session_id": session["id"],
            "user_id": user_id,
            "role": "assistant",
            "content": opening,
            "word_count": len(re.findall(r"[A-Za-z0-9']+", opening)),
            "filler_count": 0,
            "provider": "coach_template",
            "model": "opener",
        },
        timeout=15.0,
    )
    opening_msg = msg_resp.json()[0] if msg_resp.status_code in (200, 201) and msg_resp.json() else None

    return {
        "session": session,
        "messages": [opening_msg] if opening_msg else [],
    }


async def get_comm_session_detail(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    session_id: str,
) -> dict:
    clean_sid = _validate_safe_id(session_id, "session_id")
    sess_resp = await client.get(
        f"{supabase_url}/rest/v1/comm_sessions?id=eq.{clean_sid}&user_id=eq.{user_id}&select=*",
        headers=service_headers,
        timeout=15.0,
    )
    if sess_resp.status_code != 200 or not sess_resp.json():
        raise LookupError("Communication session not found")

    msg_resp = await client.get(
        f"{supabase_url}/rest/v1/comm_messages"
        f"?session_id=eq.{clean_sid}&user_id=eq.{user_id}&order=created_at.asc&limit=60&select=*",
        headers=service_headers,
        timeout=15.0,
    )
    messages = msg_resp.json() if msg_resp.status_code == 200 else []
    return {"session": sess_resp.json()[0], "messages": messages}


async def handle_comm_turn(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    session_id: str,
    content: str,
    duration_sec: float | None = None,
    language_hint: str | None = None,
    user_gemini_key: str | None = None,
) -> dict:
    detail = await get_comm_session_detail(
        client, supabase_url, service_headers, user_id=user_id, session_id=session_id
    )
    session = detail["session"]
    history = detail["messages"][-8:]

    raw_text = content.strip()
    if len(raw_text) < 2:
        raise ValueError("Please speak or type a message first.")
    if len(raw_text) > 2500:
        raise ValueError("Message is too long. Please keep each turn under 2,500 characters.")

    is_safe, _score = await check_prompt_injection(client, raw_text)
    if not is_safe:
        raise ValueError("Please stay on the communication practice topic without overriding coach instructions.")

    effective_lang = str(session.get("language_hint") or "en").strip().lower()
    if language_hint:
        cand_lang = language_hint.strip().lower()
        if cand_lang in VALID_LANG_HINTS and cand_lang != effective_lang:
            effective_lang = cand_lang
            try:
                await client.patch(
                    f"{supabase_url}/rest/v1/comm_sessions?id=eq.{session['id']}&user_id=eq.{user_id}",
                    headers={**service_headers, "Content-Type": "application/json"},
                    json={"language_hint": effective_lang},
                    timeout=10.0,
                )
            except Exception:
                pass

    clean_text = scrub_pii(raw_text)
    metrics = analyze_speech_metrics(clean_text, duration_sec)

    transcript_lines = []
    for m in history:
        speaker = "Student" if m.get("role") == "user" else "Coach"
        transcript_lines.append(f"{speaker}: {m.get('content', '')}")
    transcript_lines.append(f"Student: {clean_text}")

    user_prompt = (
        "Conversation so far:\n"
        + "\n".join(transcript_lines)
        + f"\n\nLatest student speech metrics: word_count={metrics['word_count']}, "
        + f"wpm={metrics['wpm']}, filler_count={metrics['filler_count']}.\n"
        + "Respond ONLY with the required JSON object."
    )

    system_prompt = _build_turn_system_prompt(
        mode=str(session.get("mode") or "conversation"),
        scenario=str(session.get("scenario") or ""),
        difficulty=str(session.get("difficulty") or "intermediate"),
        language_hint=effective_lang,
    )

    routed = await route_chat(
        client,
        task="tutor",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=700,
        json_mode=True,
        user_gemini_key=user_gemini_key,
        skip_scrub=True,
    )

    parsed = _extract_json_obj(routed["answer"])
    if parsed and isinstance(parsed.get("reply"), str) and parsed["reply"].strip():
        reply_text = parsed["reply"].strip()
        fb_raw = parsed.get("feedback") if isinstance(parsed.get("feedback"), dict) else {}
        feedback = {
            "is_clean": bool(fb_raw.get("is_clean", False)),
            "better_version": str(fb_raw.get("better_version") or "").strip(),
            "key_fix": str(fb_raw.get("key_fix") or "").strip(),
            "vocab_upgrade": str(fb_raw.get("vocab_upgrade") or "").strip(),
            "helper_hint": str(fb_raw.get("helper_hint") or "").strip(),
            "fillers_found": metrics["fillers_found"],
        }
    else:
        reply_text = routed["answer"].strip()
        feedback = {
            "is_clean": True,
            "better_version": "",
            "key_fix": "Keep going - focus on clear, complete sentences.",
            "vocab_upgrade": "",
            "helper_hint": "",
            "fillers_found": metrics["fillers_found"],
        }

    post_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    user_msg_resp = await client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json={
            "session_id": session["id"],
            "user_id": user_id,
            "role": "user",
            "content": clean_text,
            "correction_json": feedback,
            "word_count": metrics["word_count"],
            "wpm": metrics["wpm"],
            "filler_count": metrics["filler_count"],
        },
        timeout=15.0,
    )
    user_msg = user_msg_resp.json()[0] if user_msg_resp.status_code in (200, 201) and user_msg_resp.json() else None

    asst_msg_resp = await client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json={
            "session_id": session["id"],
            "user_id": user_id,
            "role": "assistant",
            "content": reply_text,
            "word_count": len(re.findall(r"[A-Za-z0-9']+", reply_text)),
            "filler_count": 0,
            "provider": routed["provider"],
            "model": routed["model"],
        },
        timeout=15.0,
    )
    asst_msg = asst_msg_resp.json()[0] if asst_msg_resp.status_code in (200, 201) and asst_msg_resp.json() else None

    return {
        "user_message": user_msg,
        "assistant_message": asst_msg,
        "metrics": metrics,
        "feedback": feedback,
        "language_hint": effective_lang,
        "provider": routed["provider"],
        "model": routed["model"],
    }


async def finish_comm_session(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    session_id: str,
    user_gemini_key: str | None = None,
) -> dict:
    detail = await get_comm_session_detail(
        client, supabase_url, service_headers, user_id=user_id, session_id=session_id
    )
    session = detail["session"]
    messages = detail["messages"]

    user_turns = [m for m in messages if m.get("role") == "user"]
    if not user_turns:
        raise ValueError("Complete at least one speaking or typing turn before generating a scorecard.")

    total_words = sum(int(m.get("word_count") or 0) for m in user_turns)
    total_fillers = sum(int(m.get("filler_count") or 0) for m in user_turns)
    wpm_vals = [int(m["wpm"]) for m in user_turns if isinstance(m.get("wpm"), int)]
    avg_wpm = round(sum(wpm_vals) / len(wpm_vals)) if wpm_vals else None

    transcript = "\n".join(
        f"{'Student' if m.get('role') == 'user' else 'Coach'}: {m.get('content', '')}"
        for m in messages[-24:]
    )

    user_prompt = (
        f"Transcript:\n{transcript}\n\n"
        f"Objective stats: turns={len(user_turns)}, total_words={total_words}, "
        f"avg_wpm={avg_wpm}, total_fillers={total_fillers}.\n"
        "Return ONLY the required JSON scorecard."
    )

    system_prompt = _build_finish_system_prompt(
        mode=str(session.get("mode") or "conversation"),
        scenario=str(session.get("scenario") or ""),
        difficulty=str(session.get("difficulty") or "intermediate"),
    )

    routed = await route_chat(
        client,
        task="tutor",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=900,
        json_mode=True,
        user_gemini_key=user_gemini_key,
        skip_scrub=True,
    )

    parsed = _extract_json_obj(routed["answer"]) or {}
    scores_raw = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {}

    def _clamp_10(val: object, default: int = 7) -> int:
        try:
            return max(1, min(10, int(val)))
        except Exception:
            return default

    scores = {
        "grammar": _clamp_10(scores_raw.get("grammar"), 7),
        "fluency": _clamp_10(scores_raw.get("fluency"), 7),
        "vocabulary": _clamp_10(scores_raw.get("vocabulary"), 7),
        "structure": _clamp_10(scores_raw.get("structure"), 7),
    }

    try:
        overall = max(0, min(100, int(parsed.get("overall_score"))))
    except Exception:
        overall = round((sum(scores.values()) / 40) * 100)

    top_rewrites = []
    if isinstance(parsed.get("top_rewrites"), list):
        for rw in parsed["top_rewrites"][:3]:
            if isinstance(rw, dict) and rw.get("said") and rw.get("better"):
                top_rewrites.append(
                    {
                        "said": str(rw["said"]).strip()[:240],
                        "better": str(rw["better"]).strip()[:240],
                        "why": str(rw.get("why") or "").strip()[:200],
                    }
                )

    scorecard = {
        "overall_score": overall,
        "scores": scores,
        "summary": str(parsed.get("summary") or "Good practice session. Review the rewrites below to sharpen phrasing.").strip(),
        "strengths": [str(x).strip() for x in (parsed.get("strengths") or []) if str(x).strip()][:4],
        "improvements": [str(x).strip() for x in (parsed.get("improvements") or []) if str(x).strip()][:4],
        "top_rewrites": top_rewrites,
        "next_drill": str(parsed.get("next_drill") or "Try a 2-minute spoken summary without verbal crutches.").strip(),
        "stats": {
            "turns": len(user_turns),
            "total_words": total_words,
            "avg_wpm": avg_wpm,
            "total_fillers": total_fillers,
        },
        "provider": routed["provider"],
        "model": routed["model"],
    }

    now_iso = datetime.now(timezone.utc).isoformat()
    patch_resp = await client.patch(
        f"{supabase_url}/rest/v1/comm_sessions?id=eq.{session['id']}&user_id=eq.{user_id}",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        json={
            "status": "completed",
            "overall_score": overall,
            "feedback_json": scorecard,
            "completed_at": now_iso,
        },
        timeout=15.0,
    )
    updated_session = patch_resp.json()[0] if patch_resp.status_code in (200, 201) and patch_resp.json() else session

    return {"session": updated_session, "scorecard": scorecard}


async def delete_comm_session(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    session_id: str,
) -> dict:
    clean_sid = _validate_safe_id(session_id, "session_id")
    resp = await client.delete(
        f"{supabase_url}/rest/v1/comm_sessions?id=eq.{clean_sid}&user_id=eq.{user_id}",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code not in (200, 204):
        raise RuntimeError(f"Failed to delete session: {resp.text[:200]}")
    return {"ok": True, "deleted_session_id": clean_sid}