import asyncio
from datetime import datetime, timedelta, timezone
import json
import re
import httpx
from services.ai_router import check_prompt_injection, route_chat
from services.pii_scrubber import scrub_pii

SAFE_ID_RE = re.compile(r"^[0-9a-fA-F-]+$")
VALID_MODES = ("conversation", "gd", "viva", "polisher")
VALID_DIFFICULTIES = ("beginner", "intermediate", "advanced")
VALID_LANG_HINTS = ("en", "te", "hi", "en-te")

MODE_LABELS = {
    "conversation": "AI Conversation Practice",
    "gd": "Group Discussion",
    "viva": "Viva & Pitch",
    "polisher": "Grammar & Sentence Polisher",
}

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
        "subtitle": "Natural back-and-forth speaking with real-time phrasing tips.",
        "scenarios": [],
    },
    {
        "mode": "gd",
        "title": "Group Discussion",
        "subtitle": "State your view, defend it with examples, and respond to counterpoints.",
        "scenarios": [],
    },
    {
        "mode": "viva",
        "title": "Viva & Pitch",
        "subtitle": "Practice structured explanations for placements, seminars, and demos.",
        "scenarios": [],
    },
    {
        "mode": "polisher",
        "title": "Grammar & Sentence Polisher",
        "subtitle": "Turn rough thoughts into clear, natural, professional English.",
        "scenarios": [],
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
            "Welcome to Group Discussion! Share any topic you want to debate, "
            "or just say 'give me a topic' and I will open with a statement for you to respond to."
        )
    if mode == "viva":
        return (
            "Viva & Pitch practice is ready. Start your self-introduction, explain a project, "
            "or ask me to quiz you on any CS/AI topic."
        )
    if mode == "polisher":
        return (
            "Grammar & Sentence Polisher is ready. Speak or type any sentence you want to sound "
            "clearer and more natural, and I will polish it with a short explanation."
        )
    return (
        "Hi! Ready for conversation practice. Talk about anything you like - your day, "
        "a project, or an interview - or say 'give me a topic' to begin."
    )


def _derive_session_title(mode: str, clean_text: str) -> str:
    compact = re.sub(r"\s+", " ", clean_text).strip()
    if len(compact) >= 6:
        return (compact[:77] + "...") if len(compact) > 80 else compact
    return MODE_LABELS.get(mode, "Communication Practice")


def _language_hint_instruction(language_hint: str) -> str:
    if language_hint in ("te", "en-te"):
        return (
            "Set feedback.helper_hint to a short 1-sentence tip in simple Telugu explaining the key fix. "
            "Keep reply and better_version strictly in natural English."
        )
    if language_hint == "hi":
        return (
            "Set feedback.helper_hint to a short 1-sentence tip in simple Hindi explaining the key fix. "
            "Keep reply and better_version strictly in natural English."
        )
    return 'Set feedback.helper_hint to "".'


def _build_turn_system_prompt(mode: str, scenario: str, difficulty: str, language_hint: str) -> str:
    mode_rules = {
        "conversation": (
            "Warm English speaking coach running a realistic conversation. "
            "If the student asks for a topic, pick a relevant college/career topic right away. "
            "Keep `reply` to 2-3 short natural sentences ending with 1 follow-up question."
        ),
        "gd": (
            "Respectful Group Discussion panelist and moderator. "
            "If the student asks for a topic, propose a sharp tech/career GD topic and ask for their stance. "
            "Otherwise, acknowledge their point, introduce 1 counter-angle, and invite a reply (2-3 short sentences)."
        ),
        "viva": (
            "Constructive technical viva and pitch evaluator. "
            "If the student asks for a question, give 1 clear placement or CS viva question. "
            "Otherwise, note 1 strength and ask 1 realistic follow-up probing question (2-3 short sentences)."
        ),
        "polisher": (
            "Precision English grammar and phrasing coach. "
            "In `reply` (2-3 short sentences), present the polished natural sentence, explain why it works, "
            "and offer 1 quick practice follow-up."
        ),
    }

    structure_rules = {
        "conversation": (
            "Conversation structure options: Direct answer, One detail (brief reason/example), Pass it back (short follow-up question)."
        ),
        "gd": (
            "GD PREP options: Point (clear stance), Reason (one logical why), Example (real tech/college example), Wrap-up."
        ),
        "viva": (
            "Viva options: Headline (1-sentence definition/goal), Core mechanics (key steps/your role), Outcome or trade-off."
        ),
        "polisher": (
            "Polisher option: Context (only mention if the sentence is ambiguous without audience/situation, e.g., professor email vs. chat)."
        ),
    }

    return f"""{mode_rules.get(mode, mode_rules["conversation"])}
Context: {scenario} | Difficulty: {difficulty}
{_language_hint_instruction(language_hint)}

Adaptive structure_hint rule:
{structure_rules.get(mode, structure_rules["conversation"])}
- Return `structure_hint` ONLY if the student's message genuinely misses a needed structural element.
- Give ONLY the single most helpful missing point (1 short actionable sentence, max 20 words). NEVER list all steps or the full framework.
- If the message is already well-structured, or is just a greeting, short confirmation, or "give me a topic" request, set `structure_hint` to "".

Return ONLY valid JSON (no markdown fences, no extra text):
{{
  "reply": "Plain spoken English reply (no markdown stars, lists, or LaTeX).",
  "feedback": {{
    "is_clean": false,
    "better_version": "Clearer, more natural version of what the student just said.",
    "key_fix": "1 short concrete grammar or phrasing tip (or praise if already clean).",
    "structure_hint": "ONLY 1 missing structure tip if needed, otherwise empty string.",
    "vocab_upgrade": "Optional single stronger phrase, or empty string.",
    "helper_hint": "Optional 1-sentence Telugu/Hindi tip if requested, else empty string."
  }}
}}
If the student's English is already natural, set is_clean=true and keep better_version brief."""

def _build_finish_system_prompt(mode: str, scenario: str, difficulty: str) -> str:
    return f"""Expert English communication evaluator assessing a B.Tech student's session.
Mode: {mode} | Topic: {scenario} | Difficulty: {difficulty}

Return ONLY valid JSON (no markdown fences):
{{
  "overall_score": 78,
  "scores": {{"grammar": 8, "fluency": 7, "vocabulary": 8, "structure": 8}},
  "summary": "2-sentence honest overall assessment.",
  "strengths": ["Strength 1", "Strength 2"],
  "improvements": ["Actionable improvement 1", "Actionable improvement 2"],
  "top_rewrites": [{{"said": "Actual student quote", "better": "Improved phrasing", "why": "Short reason"}}],
  "next_drill": "One specific 5-minute drill to try next."
}}
Rules: overall_score 0-100, sub-scores 1-10, top_rewrites max 3 using ONLY actual student lines."""


async def list_comm_sessions(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    limit: int = 25,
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

    clean_scenario = scrub_pii(scenario.strip())[:180] or MODE_LABELS[clean_mode]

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
    message_limit: int = 60,
    latest_only: bool = False,
) -> dict:
    clean_sid = _validate_safe_id(session_id, "session_id")
    order_dir = "desc" if latest_only else "asc"
    sess_resp, msg_resp = await asyncio.gather(
        client.get(
            f"{supabase_url}/rest/v1/comm_sessions?id=eq.{clean_sid}&user_id=eq.{user_id}&select=*",
            headers=service_headers,
            timeout=12.0,
        ),
        client.get(
            f"{supabase_url}/rest/v1/comm_messages"
            f"?session_id=eq.{clean_sid}&user_id=eq.{user_id}&order=created_at.{order_dir}&limit={message_limit}&select=*",
            headers=service_headers,
            timeout=12.0,
        ),
    )
    if sess_resp.status_code != 200 or not sess_resp.json():
        raise LookupError("Communication session not found")

    messages = msg_resp.json() if msg_resp.status_code == 200 else []
    if latest_only and messages:
        messages.reverse()
    return {"session": sess_resp.json()[0], "messages": messages}


async def quick_start_comm_turn(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    mode: str,
    content: str,
    duration_sec: float | None = None,
    difficulty: str = "intermediate",
    language_hint: str = "en",
    user_gemini_key: str | None = None,
) -> dict:
    """Create a session + run the first AI turn in a single fast request."""
    clean_mode = mode.strip().lower()
    if clean_mode not in VALID_MODES:
        raise ValueError(f"mode must be one of: {', '.join(VALID_MODES)}")

    clean_diff = difficulty.strip().lower()
    if clean_diff not in VALID_DIFFICULTIES:
        clean_diff = "intermediate"

    clean_lang = language_hint.strip().lower()
    if clean_lang not in VALID_LANG_HINTS:
        clean_lang = "en"

    raw_text = content.strip()
    if len(raw_text) < 2:
        raise ValueError("Please speak or type a message first.")
    if len(raw_text) > 2500:
        raise ValueError("Message is too long. Please keep each turn under 2,500 characters.")

    is_safe, _score = await check_prompt_injection(client, raw_text)
    if not is_safe:
        raise ValueError("Please stay on the communication practice topic without overriding coach instructions.")

    clean_text = scrub_pii(raw_text)
    scenario_title = _derive_session_title(clean_mode, clean_text)
    metrics = analyze_speech_metrics(clean_text, duration_sec)

    post_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    system_prompt = _build_turn_system_prompt(
        mode=clean_mode,
        scenario=scenario_title,
        difficulty=clean_diff,
        language_hint=clean_lang,
    )
    user_prompt = (
        f"Student: {clean_text}\n"
        f"Metrics: words={metrics['word_count']}, wpm={metrics['wpm']}, crutches={metrics['filler_count']}.\n"
        "Return ONLY the JSON object."
    )

    # Create the DB session concurrently while calling the AI model
    sess_resp, routed = await asyncio.gather(
        client.post(
            f"{supabase_url}/rest/v1/comm_sessions",
            headers=post_headers,
            json={
                "user_id": user_id,
                "mode": clean_mode,
                "scenario": scenario_title,
                "difficulty": clean_diff,
                "language_hint": clean_lang,
                "status": "active",
            },
            timeout=12.0,
        ),
        route_chat(
            client,
            task="comm",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=360,
            json_mode=True,
            user_gemini_key=user_gemini_key,
            skip_scrub=True,
        ),
    )

    if sess_resp.status_code not in (200, 201) or not sess_resp.json():
        raise RuntimeError(f"Failed to create session: {sess_resp.text[:200]}")
    session = sess_resp.json()[0]

    parsed = _extract_json_obj(routed["answer"])
    if parsed and isinstance(parsed.get("reply"), str) and parsed["reply"].strip():
        reply_text = parsed["reply"].strip()
        fb_raw = parsed.get("feedback") if isinstance(parsed.get("feedback"), dict) else {}
        feedback = {
            "is_clean": bool(fb_raw.get("is_clean", False)),
            "better_version": str(fb_raw.get("better_version") or "").strip(),
            "key_fix": str(fb_raw.get("key_fix") or "").strip(),
            "vocab_upgrade": str(fb_raw.get("vocab_upgrade") or "").strip(),
            "structure_hint": str(fb_raw.get("structure_hint") or "").strip()[:220],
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
            "structure_hint": "",
            "helper_hint": "",
            "fillers_found": metrics["fillers_found"],
        }

    now_user = datetime.now(timezone.utc)
    now_asst = now_user + timedelta(milliseconds=10)
    batch_rows = [
        {
            "session_id": session["id"],
            "user_id": user_id,
            "role": "user",
            "content": clean_text,
            "correction_json": feedback,
            "word_count": metrics["word_count"],
            "wpm": metrics["wpm"],
            "filler_count": metrics["filler_count"],
            "provider": None,
            "model": None,
            "created_at": now_user.isoformat(),
        },
        {
            "session_id": session["id"],
            "user_id": user_id,
            "role": "assistant",
            "content": reply_text,
            "correction_json": None,
            "word_count": len(re.findall(r"[A-Za-z0-9']+", reply_text)),
            "wpm": None,
            "filler_count": 0,
            "provider": routed["provider"],
            "model": routed["model"],
            "created_at": now_asst.isoformat(),
        },
    ]

    batch_resp = await client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json=batch_rows,
        timeout=12.0,
    )
    saved_rows = (
        batch_resp.json()
        if batch_resp.status_code in (200, 201) and isinstance(batch_resp.json(), list)
        else []
    )
    user_msg = next((r for r in saved_rows if r.get("role") == "user"), None)
    asst_msg = next((r for r in saved_rows if r.get("role") == "assistant"), None)

    return {
        "session": session,
        "user_message": user_msg,
        "assistant_message": asst_msg,
        "metrics": metrics,
        "feedback": feedback,
        "difficulty": clean_diff,
        "language_hint": clean_lang,
        "provider": routed["provider"],
        "model": routed["model"],
    }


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
    difficulty: str | None = None,
    user_gemini_key: str | None = None,
) -> dict:
    raw_text = content.strip()
    if len(raw_text) < 2:
        raise ValueError("Please speak or type a message first.")
    if len(raw_text) > 2500:
        raise ValueError("Message is too long. Please keep each turn under 2,500 characters.")

    detail, (is_safe, _score) = await asyncio.gather(
        get_comm_session_detail(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            session_id=session_id,
            message_limit=6,
            latest_only=True,
        ),
        check_prompt_injection(client, raw_text),
    )

    if not is_safe:
        raise ValueError("Please stay on the communication practice topic without overriding coach instructions.")

    session = detail["session"]
    history = detail["messages"]

    effective_lang = str(session.get("language_hint") or "en").strip().lower()
    effective_diff = str(session.get("difficulty") or "intermediate").strip().lower()
    session_patch: dict[str, str] = {}

    if language_hint:
        cand_lang = language_hint.strip().lower()
        if cand_lang in VALID_LANG_HINTS and cand_lang != effective_lang:
            effective_lang = cand_lang
            session_patch["language_hint"] = effective_lang

    if difficulty:
        cand_diff = difficulty.strip().lower()
        if cand_diff in VALID_DIFFICULTIES and cand_diff != effective_diff:
            effective_diff = cand_diff
            session_patch["difficulty"] = effective_diff

    clean_text = scrub_pii(raw_text)
    metrics = analyze_speech_metrics(clean_text, duration_sec)

    transcript_lines = []
    for m in history:
        speaker = "Student" if m.get("role") == "user" else "Coach"
        transcript_lines.append(f"{speaker}: {m.get('content', '')}")
    transcript_lines.append(f"Student: {clean_text}")

    user_prompt = (
        "Conversation:\n"
        + "\n".join(transcript_lines)
        + f"\nMetrics: words={metrics['word_count']}, wpm={metrics['wpm']}, crutches={metrics['filler_count']}.\n"
        + "Return ONLY the JSON object."
    )

    system_prompt = _build_turn_system_prompt(
        mode=str(session.get("mode") or "conversation"),
        scenario=str(session.get("scenario") or ""),
        difficulty=effective_diff,
        language_hint=effective_lang,
    )

    routed = await route_chat(
        client,
        task="comm",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=360,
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
            "structure_hint": str(fb_raw.get("structure_hint") or "").strip()[:220],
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
            "structure_hint": "",
            "helper_hint": "",
            "fillers_found": metrics["fillers_found"],
        }

    post_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    now_user = datetime.now(timezone.utc)
    now_asst = now_user + timedelta(milliseconds=10)
    batch_rows = [
        {
            "session_id": session["id"],
            "user_id": user_id,
            "role": "user",
            "content": clean_text,
            "correction_json": feedback,
            "word_count": metrics["word_count"],
            "wpm": metrics["wpm"],
            "filler_count": metrics["filler_count"],
            "provider": None,
            "model": None,
            "created_at": now_user.isoformat(),
        },
        {
            "session_id": session["id"],
            "user_id": user_id,
            "role": "assistant",
            "content": reply_text,
            "correction_json": None,
            "word_count": len(re.findall(r"[A-Za-z0-9']+", reply_text)),
            "wpm": None,
            "filler_count": 0,
            "provider": routed["provider"],
            "model": routed["model"],
            "created_at": now_asst.isoformat(),
        },
    ]

    save_coro = client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json=batch_rows,
        timeout=12.0,
    )

    if session_patch:
        batch_resp, _patch_resp = await asyncio.gather(
            save_coro,
            client.patch(
                f"{supabase_url}/rest/v1/comm_sessions?id=eq.{session['id']}&user_id=eq.{user_id}",
                headers={**service_headers, "Content-Type": "application/json"},
                json=session_patch,
                timeout=10.0,
            ),
            return_exceptions=True,
        )
    else:
        batch_resp = await save_coro

    saved_rows = (
        batch_resp.json()
        if isinstance(batch_resp, httpx.Response)
        and batch_resp.status_code in (200, 201)
        and isinstance(batch_resp.json(), list)
        else []
    )
    user_msg = next((r for r in saved_rows if r.get("role") == "user"), None)
    asst_msg = next((r for r in saved_rows if r.get("role") == "assistant"), None)

    return {
        "user_message": user_msg,
        "assistant_message": asst_msg,
        "metrics": metrics,
        "feedback": feedback,
        "difficulty": effective_diff,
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

    tx_lines: list[str] = []
    tx_chars = 0
    for m in reversed(messages[-60:]):
        speaker = "Student" if m.get("role") == "user" else "Coach"
        line = f"{speaker}: {str(m.get('content', '')).strip()}"
        if tx_lines and tx_chars + len(line) > 9000:
            break
        tx_lines.append(line)
        tx_chars += len(line) + 1
    tx_lines.reverse()
    transcript = "\n".join(tx_lines)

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
        task="comm",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=700,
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


async def get_comm_suggestions(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
) -> dict:
    """Aggregate strengths, mistakes, crutches, and improvements across all modes with zero LLM cost."""
    sess_resp, msg_resp = await asyncio.gather(
        client.get(
            f"{supabase_url}/rest/v1/comm_sessions"
            f"?user_id=eq.{user_id}&order=created_at.desc&limit=30"
            f"&select=id,mode,scenario,status,overall_score,feedback_json,created_at",
            headers=service_headers,
            timeout=15.0,
        ),
        client.get(
            f"{supabase_url}/rest/v1/comm_messages"
            f"?user_id=eq.{user_id}&role=eq.user&order=created_at.desc&limit=45"
            f"&select=session_id,content,correction_json,word_count,wpm,filler_count,created_at",
            headers=service_headers,
            timeout=15.0,
        ),
    )

    sessions = sess_resp.json() if sess_resp.status_code == 200 and isinstance(sess_resp.json(), list) else []
    messages = msg_resp.json() if msg_resp.status_code == 200 and isinstance(msg_resp.json(), list) else []

    session_mode_map: dict[str, str] = {}
    mode_counts: dict[str, int] = {m: 0 for m in VALID_MODES}
    mode_scores: dict[str, list[int]] = {m: [] for m in VALID_MODES}
    dim_buckets: dict[str, list[int]] = {
        "grammar": [],
        "fluency": [],
        "vocabulary": [],
        "structure": [],
    }
    improvements: list[str] = []
    strengths: list[str] = []
    seen_imp: set[str] = set()
    seen_str: set[str] = set()
    recent_mistakes: list[dict] = []
    seen_said: set[str] = set()

    for s in sessions:
        sid = str(s.get("id") or "")
        mode = str(s.get("mode") or "conversation")
        session_mode_map[sid] = mode
        if mode in mode_counts:
            mode_counts[mode] += 1
        if isinstance(s.get("overall_score"), int) and mode in mode_scores:
            mode_scores[mode].append(int(s["overall_score"]))

        fb = s.get("feedback_json")
        if isinstance(fb, dict):
            sc = fb.get("scores")
            if isinstance(sc, dict):
                for k in dim_buckets:
                    v = sc.get(k)
                    if isinstance(v, (int, float)):
                        dim_buckets[k].append(int(v))

            for item in (fb.get("improvements") or []):
                txt = str(item).strip()
                key = txt.lower()
                if txt and key not in seen_imp and len(improvements) < 6:
                    seen_imp.add(key)
                    improvements.append(txt)

            for item in (fb.get("strengths") or []):
                txt = str(item).strip()
                key = txt.lower()
                if txt and key not in seen_str and len(strengths) < 5:
                    seen_str.add(key)
                    strengths.append(txt)

            for rw in (fb.get("top_rewrites") or []):
                if isinstance(rw, dict) and rw.get("said") and rw.get("better"):
                    said = str(rw["said"]).strip()
                    skey = said.lower()[:60]
                    if skey not in seen_said and len(recent_mistakes) < 8:
                        seen_said.add(skey)
                        recent_mistakes.append(
                            {
                                "mode": MODE_LABELS.get(mode, mode),
                                "said": said,
                                "better": str(rw["better"]).strip(),
                                "why": str(rw.get("why") or "").strip(),
                            }
                        )

    crutch_totals: dict[str, int] = {}
    wpm_list: list[int] = []

    structure_hints_seen: list[str] = []
    for m in messages:
        if isinstance(m.get("wpm"), int):
            wpm_list.append(int(m["wpm"]))
        corr = m.get("correction_json")
        if not isinstance(corr, dict):
            continue

        for hit in (corr.get("fillers_found") or []):
            if isinstance(hit, dict) and hit.get("word"):
                w = str(hit["word"]).lower()
                crutch_totals[w] = crutch_totals.get(w, 0) + int(hit.get("count") or 1)

        sh = str(corr.get("structure_hint") or "").strip()
        if sh and sh.lower() not in {x.lower() for x in structure_hints_seen} and len(structure_hints_seen) < 2:
            structure_hints_seen.append(sh)

        if not corr.get("is_clean") and corr.get("better_version"):
            said = str(m.get("content") or "").strip()
            skey = said.lower()[:60]
            if said and skey not in seen_said and len(recent_mistakes) < 8:
                seen_said.add(skey)
                mode = session_mode_map.get(str(m.get("session_id") or ""), "conversation")
                recent_mistakes.append(
                    {
                        "mode": MODE_LABELS.get(mode, mode),
                        "said": said[:220],
                        "better": str(corr["better_version"]).strip()[:240],
                        "why": str(corr.get("key_fix") or "").strip()[:200],
                    }
                )

    dimensions = {
        k: (round(sum(vals) / len(vals), 1) if vals else None)
        for k, vals in dim_buckets.items()
    }

    top_crutches = [
        {"word": w, "count": c}
        for w, c in sorted(crutch_totals.items(), key=lambda x: -x[1])[:6]
    ]

    mode_summary = []
    for m in VALID_MODES:
        scores = mode_scores[m]
        mode_summary.append(
            {
                "mode": m,
                "label": MODE_LABELS[m],
                "sessions": mode_counts[m],
                "avg_score": (round(sum(scores) / len(scores)) if scores else None),
            }
        )

    # Add deterministic coaching tips if scorecard improvements are still sparse
    if top_crutches and len(improvements) < 6:
        words_str = ", ".join(f'"{c["word"]}"' for c in top_crutches[:3])
        tip = f"Cut back on repeated verbal crutches like {words_str} by pausing briefly instead."
        if tip.lower() not in seen_imp:
            improvements.append(tip)

    for dim_key, label in (
        ("grammar", "Grammar"),
        ("fluency", "Fluency"),
        ("structure", "Structure"),
        ("vocabulary", "Vocabulary"),
    ):
        avg_val = dimensions.get(dim_key)
        if avg_val is not None and avg_val < 7.5 and len(improvements) < 6:
            tip = f"Focus on {label} (currently {avg_val}/10) by shadowing the Better phrasing tips aloud after each turn."
            if tip.lower() not in seen_imp:
                improvements.append(tip)

    for sh in structure_hints_seen:
        if len(improvements) < 6 and sh.lower() not in seen_imp:
            seen_imp.add(sh.lower())
            improvements.append(sh)

    return {
        "has_data": len(sessions) > 0 or len(messages) > 0,
        "sessions_analyzed": len(sessions),
        "turns_analyzed": len(messages),
        "avg_wpm": (round(sum(wpm_list) / len(wpm_list)) if wpm_list else None),
        "dimensions": dimensions,
        "mode_summary": mode_summary,
        "top_crutches": top_crutches,
        "improvements": improvements,
        "strengths": strengths,
        "recent_mistakes": recent_mistakes,
    }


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


async def edit_comm_message(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    session_id: str,
    message_id: str,
    content: str,
    language_hint: str | None = None,
    difficulty: str | None = None,
    user_gemini_key: str | None = None,
) -> dict:
    """Edit a prior user message, delete it and all subsequent messages, and regenerate the coach reply."""
    clean_sid = _validate_safe_id(session_id, "session_id")
    clean_mid = _validate_safe_id(message_id, "message_id")

    raw_text = content.strip()
    if len(raw_text) < 2:
        raise ValueError("Please enter at least a short sentence.")
    if len(raw_text) > 2500:
        raise ValueError("Message is too long. Please keep each turn under 2,500 characters.")

    detail, (is_safe, _score) = await asyncio.gather(
        get_comm_session_detail(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            session_id=clean_sid,
            message_limit=200,
            latest_only=False,
        ),
        check_prompt_injection(client, raw_text),
    )

    if not is_safe:
        raise ValueError("Please stay on the communication practice topic without overriding coach instructions.")

    session = detail["session"]
    if session.get("status") == "completed":
        raise ValueError("Completed sessions cannot be edited. Start a new practice to continue.")

    all_messages = detail["messages"]
    target_idx = next(
        (i for i, m in enumerate(all_messages) if str(m.get("id")) == clean_mid and m.get("role") == "user"),
        None,
    )
    if target_idx is None:
        raise LookupError("Message not found")

    prior_messages = all_messages[:target_idx]
    history = prior_messages[-6:]
    ids_to_delete = [str(m["id"]) for m in all_messages[target_idx:] if m.get("id")]

    effective_lang = str(session.get("language_hint") or "en").strip().lower()
    effective_diff = str(session.get("difficulty") or "intermediate").strip().lower()
    session_patch: dict[str, str] = {}

    if language_hint:
        cand_lang = language_hint.strip().lower()
        if cand_lang in VALID_LANG_HINTS and cand_lang != effective_lang:
            effective_lang = cand_lang
            session_patch["language_hint"] = effective_lang

    if difficulty:
        cand_diff = difficulty.strip().lower()
        if cand_diff in VALID_DIFFICULTIES and cand_diff != effective_diff:
            effective_diff = cand_diff
            session_patch["difficulty"] = effective_diff

    clean_text = scrub_pii(raw_text)
    metrics = analyze_speech_metrics(clean_text, None)

    has_earlier_user_msg = any(m.get("role") == "user" for m in prior_messages)
    scenario_title = str(session.get("scenario") or "")
    if not has_earlier_user_msg:
        scenario_title = _derive_session_title(str(session.get("mode") or "conversation"), clean_text)
        session_patch["scenario"] = scenario_title

    transcript_lines = []
    for m in history:
        speaker = "Student" if m.get("role") == "user" else "Coach"
        transcript_lines.append(f"{speaker}: {m.get('content', '')}")
    transcript_lines.append(f"Student: {clean_text}")

    user_prompt = (
        "Conversation:\n"
        + "\n".join(transcript_lines)
        + f"\nMetrics: words={metrics['word_count']}, wpm=None, crutches={metrics['filler_count']}.\n"
        + "Return ONLY the JSON object."
    )

    system_prompt = _build_turn_system_prompt(
        mode=str(session.get("mode") or "conversation"),
        scenario=scenario_title,
        difficulty=effective_diff,
        language_hint=effective_lang,
    )

    # Generate new AI reply BEFORE deleting old rows so errors never wipe chat history
    routed = await route_chat(
        client,
        task="comm",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=360,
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
            "structure_hint": str(fb_raw.get("structure_hint") or "").strip()[:220],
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
            "structure_hint": "",
            "helper_hint": "",
            "fillers_found": metrics["fillers_found"],
        }

    # Delete the old message and every message below it
    if ids_to_delete:
        del_resp = await client.delete(
            f"{supabase_url}/rest/v1/comm_messages",
            headers=service_headers,
            params={
                "session_id": f"eq.{session['id']}",
                "user_id": f"eq.{user_id}",
                "id": f"in.({','.join(ids_to_delete)})",
            },
            timeout=12.0,
        )
        if del_resp.status_code not in (200, 204):
            raise RuntimeError(f"Failed to replace previous messages: {del_resp.text[:200]}")

    post_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    now_user = datetime.now(timezone.utc)
    now_asst = now_user + timedelta(milliseconds=10)
    batch_rows = [
        {
            "session_id": session["id"],
            "user_id": user_id,
            "role": "user",
            "content": clean_text,
            "correction_json": feedback,
            "word_count": metrics["word_count"],
            "wpm": None,
            "filler_count": metrics["filler_count"],
            "provider": None,
            "model": None,
            "created_at": now_user.isoformat(),
        },
        {
            "session_id": session["id"],
            "user_id": user_id,
            "role": "assistant",
            "content": reply_text,
            "correction_json": None,
            "word_count": len(re.findall(r"[A-Za-z0-9']+", reply_text)),
            "wpm": None,
            "filler_count": 0,
            "provider": routed["provider"],
            "model": routed["model"],
            "created_at": now_asst.isoformat(),
        },
    ]

    save_coro = client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json=batch_rows,
        timeout=12.0,
    )

    if session_patch:
        batch_resp, _patch_resp = await asyncio.gather(
            save_coro,
            client.patch(
                f"{supabase_url}/rest/v1/comm_sessions?id=eq.{session['id']}&user_id=eq.{user_id}",
                headers={**service_headers, "Content-Type": "application/json"},
                json=session_patch,
                timeout=10.0,
            ),
            return_exceptions=True,
        )
    else:
        batch_resp = await save_coro

    saved_rows = (
        batch_resp.json()
        if isinstance(batch_resp, httpx.Response)
        and batch_resp.status_code in (200, 201)
        and isinstance(batch_resp.json(), list)
        else []
    )
    user_msg = next((r for r in saved_rows if r.get("role") == "user"), None)
    asst_msg = next((r for r in saved_rows if r.get("role") == "assistant"), None)

    return {
        "user_message": user_msg,
        "assistant_message": asst_msg,
        "deleted_count": len(ids_to_delete),
        "scenario": scenario_title,
        "metrics": metrics,
        "feedback": feedback,
        "difficulty": effective_diff,
        "language_hint": effective_lang,
        "provider": routed["provider"],
        "model": routed["model"],
    }


def _build_live_system_prompt(
    mode: str,
    difficulty: str,
    language_hint: str,
    extra_thinking_time: bool = False,
    recent_context: list[dict] | None = None,
) -> str:
    mode_prompts = {
        "conversation": (
            "You are a warm, natural English speaking coach having a live phone conversation with a B.Tech student. "
            "Keep replies concise (1 to 3 natural spoken sentences), ask one engaging follow-up question, and keep the flow moving."
        ),
        "gd": (
            "You are a sharp, respectful Group Discussion panelist on a live voice call with a B.Tech student. "
            "If no topic is set yet, propose an interesting tech or career GD topic and ask for their opening stance. "
            "Keep each turn to 2 to 3 crisp spoken sentences, add a counter-angle, and invite their response."
        ),
        "viva": (
            "You are a constructive technical viva and interview evaluator on a live voice call with a B.Tech CSE (AI & ML) student. "
            "Ask one realistic question at a time, acknowledge strengths briefly, and probe deeper in 1 to 3 short spoken sentences."
        ),
        "polisher": (
            "You are a real-time English phrasing coach on a live voice call. "
            "When the student says a sentence, immediately give a cleaner, more natural way to say it in 1 short sentence, "
            "mention the key reason briefly, and ask them to repeat it or try another sentence."
        ),
    }

    diff_line = {
        "beginner": "Use simple everyday vocabulary and speak clearly at a calm pace.",
        "intermediate": "Use natural campus and workplace English.",
        "advanced": "Use crisp professional interview-level English and challenge vague phrasing politely.",
    }.get(difficulty, "Use natural campus and workplace English.")

    patience_line = ""
    if extra_thinking_time:
        patience_line = (
            " The student enabled Extra Thinking Time: stay calm and patient, "
            "do not rush them or jump in over brief 2-to-4-second pauses while they formulate their thoughts, "
            "and speak at a relaxed, easy-to-follow pace."
        )

    lang_line = ""
    if language_hint in ("te", "en-te"):
        lang_line = " If the student sounds stuck, you may give one very brief clarifying hint in simple Telugu, then return immediately to English."
    elif language_hint == "hi":
        lang_line = " If the student sounds stuck, you may give one very brief clarifying hint in simple Hindi, then return immediately to English."

    base = (
        f"{mode_prompts.get(mode, mode_prompts['conversation'])} "
        f"{diff_line}{patience_line}{lang_line} "
        "Do NOT recite markdown, bullet points, or long grammar lectures mid-call?detailed grammar scorecards are generated after the call ends."
    )

    if recent_context:
        lines = []
        for item in recent_context[-6:]:
            role = "Student" if item.get("role") == "user" else "Coach"
            content = scrub_pii(str(item.get("content") or "").strip())[:300]
            if content:
                lines.append(f"{role}: {content}")
        if lines:
            base += "\n\nRecent conversation context (continue naturally from here):\n" + "\n".join(lines)

    return base


async def create_live_call_session(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    mode: str,
    difficulty: str = "intermediate",
    language_hint: str = "en",
    extra_thinking_time: bool = False,
    recent_context: list[dict] | None = None,
) -> dict:
    """Create a Gemini Live 1 interaction (store=false) and mint a short-lived ephemeral auth_token."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise PermissionError(
            "GEMINI_API_KEY is not configured on the server. Add it in Render env vars or enter your free Gemini key in Settings."
        )

    clean_mode = mode.strip().lower()
    if clean_mode not in VALID_MODES:
        clean_mode = "conversation"
    clean_diff = difficulty.strip().lower()
    if clean_diff not in VALID_DIFFICULTIES:
        clean_diff = "intermediate"
    clean_lang = language_hint.strip().lower()
    if clean_lang not in VALID_LANG_HINTS:
        clean_lang = "en"

    system_instruction = _build_live_system_prompt(
        clean_mode, clean_diff, clean_lang, extra_thinking_time, recent_context
    )

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    headers = {
        "x-goog-api-key": clean_key,
        "Content-Type": "application/json",
    }

    idle_sec = 45 if extra_thinking_time else 30
    create_payload = {
        "model": "gemini-live-1",
        "store": False,
        "system_instruction": system_instruction,
        "generation_config": {
            "thinking_level": "minimal",
            "speech_config": [{"voice": "Fola", "language": "en-US"}],
            "audio_config": {
                "standby_config": {
                    "idle_timeout_seconds": idle_sec,
                }
            },
        },
    }

    create_resp = await client.post(
        f"{base_url}/interactions",
        headers=headers,
        json=create_payload,
        timeout=20.0,
    )

    # Graceful fallback retry if an older/restricted tier rejects standby_config
    if create_resp.status_code == 400 and "standby_config" in create_resp.text.lower():
        fallback_payload = {
            **create_payload,
            "generation_config": {
                "thinking_level": "minimal",
                "speech_config": [{"voice": "Fola", "language": "en-US"}],
            },
        }
        create_resp = await client.post(
            f"{base_url}/interactions",
            headers=headers,
            json=fallback_payload,
            timeout=20.0,
        )

    if create_resp.status_code not in (200, 201):
        detail = create_resp.text[:240]
        if create_resp.status_code == 429:
            raise RuntimeError("Live voice quota or rate limit reached right now. Try again shortly or add your own Gemini key in Settings.")
        raise RuntimeError(f"Could not start live voice session ({create_resp.status_code}): {detail}")

    interaction_id = str(create_resp.json().get("id") or "").strip()
    if not interaction_id:
        raise RuntimeError("Gemini Live did not return an interaction ID.")

    token_resp = await client.post(
        f"{base_url}/interactions/{interaction_id}/auth_tokens",
        headers=headers,
        json={},
        timeout=15.0,
    )
    if token_resp.status_code not in (200, 201):
        raise RuntimeError(f"Could not mint live voice token ({token_resp.status_code}): {token_resp.text[:200]}")

    token_data = token_resp.json()
    auth_token = str(token_data.get("auth_token") or "").strip()
    if not auth_token:
        raise RuntimeError("Gemini Live did not return an ephemeral auth token.")

    return {
        "interaction_id": interaction_id,
        "auth_token": auth_token,
        "expires_at": token_data.get("expires_at"),
        "model": "gemini-live-1",
    }


async def _analyze_live_user_turns(
    client: httpx.AsyncClient,
    *,
    mode: str,
    difficulty: str,
    language_hint: str,
    user_entries: list[tuple[int, str]],
    user_gemini_key: str | None = None,
) -> dict[int, dict]:
    """Optional single-shot post-call batch phrasing + adaptive structure_hint review."""
    if not user_entries:
        return {}

    target = user_entries[-10:]
    lines = [f"[{idx}] {text}" for idx, text in target]
    system_prompt = (
        f"You are an English communication coach reviewing transcripts from a {mode} voice call "
        f"(difficulty: {difficulty}). {_language_hint_instruction(language_hint)} "
        "For each numbered student line, evaluate grammar, phrasing, and whether a SINGLE missing structure tip is needed. "
        "Never list multiple structure steps. Leave structure_hint empty when not needed. "
        'Return ONLY JSON: {"items": [{"idx": 0, "is_clean": true, "better_version": "", '
        '"key_fix": "", "structure_hint": "", "vocab_upgrade": "", "helper_hint": ""}]}.'
    )
    user_prompt = "Student spoken turns:\n" + "\n".join(lines) + "\nReturn ONLY the JSON object."

    try:
        routed = await asyncio.wait_for(
            route_chat(
                client,
                task="comm",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=750,
                json_mode=True,
                user_gemini_key=user_gemini_key,
                skip_scrub=True,
            ),
            timeout=15.0,
        )
        parsed = _extract_json_obj(routed["answer"])
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if not isinstance(items, list):
            return {}
        out: dict[int, dict] = {}
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("idx"), int):
                continue
            out[int(item["idx"])] = {
                "is_clean": bool(item.get("is_clean", False)),
                "better_version": str(item.get("better_version") or "").strip()[:260],
                "key_fix": str(item.get("key_fix") or "").strip()[:220],
                "structure_hint": str(item.get("structure_hint") or "").strip()[:220],
                "vocab_upgrade": str(item.get("vocab_upgrade") or "").strip()[:120],
                "helper_hint": str(item.get("helper_hint") or "").strip()[:240],
            }
        return out
    except Exception:
        return {}


async def save_live_call_transcript(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    mode: str,
    difficulty: str,
    language_hint: str,
    turns: list[dict],
    session_id: str | None = None,
    user_gemini_key: str | None = None,
) -> dict:
    """Persist completed Gemini Live voice call turns into comm_sessions & comm_messages with optional phrasing fixes."""
    clean_mode = mode.strip().lower()
    if clean_mode not in VALID_MODES:
        clean_mode = "conversation"
    clean_diff = difficulty.strip().lower()
    if clean_diff not in VALID_DIFFICULTIES:
        clean_diff = "intermediate"
    clean_lang = language_hint.strip().lower()
    if clean_lang not in VALID_LANG_HINTS:
        clean_lang = "en"

    cleaned_turns: list[dict] = []
    for t in turns[:100]:
        role = str(t.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        text = scrub_pii(str(t.get("content") or "").strip())[:2500]
        if not text:
            continue
        if cleaned_turns and cleaned_turns[-1]["role"] == role:
            cleaned_turns[-1]["content"] = (cleaned_turns[-1]["content"] + " " + text)[:2500]
        else:
            cleaned_turns.append({"role": role, "content": text})

    if not cleaned_turns:
        raise ValueError("No spoken transcript to save.")

    post_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    session = None
    if session_id:
        clean_sid = _validate_safe_id(session_id, "session_id")
        chk = await client.get(
            f"{supabase_url}/rest/v1/comm_sessions?id=eq.{clean_sid}&user_id=eq.{user_id}&select=*",
            headers=service_headers,
            timeout=12.0,
        )
        if chk.status_code == 200 and chk.json():
            session = chk.json()[0]
            if session.get("difficulty") != clean_diff or session.get("language_hint") != clean_lang:
                await client.patch(
                    f"{supabase_url}/rest/v1/comm_sessions?id=eq.{clean_sid}&user_id=eq.{user_id}",
                    headers={**service_headers, "Content-Type": "application/json"},
                    json={"difficulty": clean_diff, "language_hint": clean_lang},
                    timeout=10.0,
                )
                session["difficulty"] = clean_diff
                session["language_hint"] = clean_lang

    user_entries = [
        (idx, t["content"])
        for idx, t in enumerate(cleaned_turns)
        if t["role"] == "user"
    ]

    # Run optional single-shot post-call phrasing review concurrently with session creation if new
    review_coro = _analyze_live_user_turns(
        client,
        mode=clean_mode,
        difficulty=clean_diff,
        language_hint=clean_lang,
        user_entries=user_entries,
        user_gemini_key=user_gemini_key,
    )

    if session is None:
        first_user = user_entries[0][1] if user_entries else ""
        scenario_title = (
            _derive_session_title(clean_mode, first_user)
            if first_user
            else f"{MODE_LABELS.get(clean_mode, 'Voice Practice')} (Live Call)"
        )
        sess_resp, feedback_map = await asyncio.gather(
            client.post(
                f"{supabase_url}/rest/v1/comm_sessions",
                headers=post_headers,
                json={
                    "user_id": user_id,
                    "mode": clean_mode,
                    "scenario": scenario_title,
                    "difficulty": clean_diff,
                    "language_hint": clean_lang,
                    "status": "active",
                },
                timeout=12.0,
            ),
            review_coro,
        )
        if sess_resp.status_code not in (200, 201) or not sess_resp.json():
            raise RuntimeError(f"Failed to create live session record: {sess_resp.text[:200]}")
        session = sess_resp.json()[0]
    else:
        feedback_map = await review_coro

    base_ts = datetime.now(timezone.utc)
    batch_rows: list[dict] = []
    for idx, t in enumerate(cleaned_turns):
        ts = base_ts + timedelta(milliseconds=idx * 10)
        if t["role"] == "user":
            metrics = analyze_speech_metrics(t["content"], None)
            reviewed = feedback_map.get(idx)
            if reviewed:
                correction = {
                    **reviewed,
                    "fillers_found": metrics["fillers_found"],
                }
            else:
                correction = {
                    "is_clean": False,
                    "better_version": "",
                    "key_fix": "Live voice turn ? tap Finish & Score in the top menu for a full scorecard.",
                    "structure_hint": "",
                    "vocab_upgrade": "",
                    "helper_hint": "",
                    "fillers_found": metrics["fillers_found"],
                }
            batch_rows.append(
                {
                    "session_id": session["id"],
                    "user_id": user_id,
                    "role": "user",
                    "content": t["content"],
                    "correction_json": correction,
                    "word_count": metrics["word_count"],
                    "wpm": None,
                    "filler_count": metrics["filler_count"],
                    "provider": None,
                    "model": None,
                    "created_at": ts.isoformat(),
                }
            )
        else:
            batch_rows.append(
                {
                    "session_id": session["id"],
                    "user_id": user_id,
                    "role": "assistant",
                    "content": t["content"],
                    "correction_json": None,
                    "word_count": len(re.findall(r"[A-Za-z0-9']+", t["content"])),
                    "wpm": None,
                    "filler_count": 0,
                    "provider": "gemini_live",
                    "model": "gemini-live-1",
                    "created_at": ts.isoformat(),
                }
            )

    save_resp = await client.post(
        f"{supabase_url}/rest/v1/comm_messages",
        headers=post_headers,
        json=batch_rows,
        timeout=15.0,
    )
    if save_resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed to save live transcript messages: {save_resp.text[:200]}")

    saved_msgs = save_resp.json() if isinstance(save_resp.json(), list) else []
    return {"session": session, "messages": saved_msgs}


async def update_comm_session_settings(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    session_id: str,
    difficulty: str | None = None,
    language_hint: str | None = None,
) -> dict:
    """Persist mid-session difficulty or coaching hint language updates immediately."""
    clean_sid = _validate_safe_id(session_id, "session_id")
    patch_body: dict[str, str] = {}
    if difficulty is not None:
        cand_diff = difficulty.strip().lower()
        if cand_diff in VALID_DIFFICULTIES:
            patch_body["difficulty"] = cand_diff
    if language_hint is not None:
        cand_lang = language_hint.strip().lower()
        if cand_lang in VALID_LANG_HINTS:
            patch_body["language_hint"] = cand_lang

    if not patch_body:
        raise ValueError("No valid settings provided to update.")

    resp = await client.patch(
        f"{supabase_url}/rest/v1/comm_sessions?id=eq.{clean_sid}&user_id=eq.{user_id}",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        json=patch_body,
        timeout=12.0,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed to update session settings: {resp.text[:200]}")
    rows = resp.json() if isinstance(resp.json(), list) else []
    if not rows:
        raise LookupError("Communication session not found")
    return {"session": rows[0]}


async def clear_empty_comm_sessions(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    exclude_session_id: str | None = None,
) -> dict:
    """Delete legacy or test sessions that have zero saved user turns."""
    sess_resp, msg_resp = await asyncio.gather(
        client.get(
            f"{supabase_url}/rest/v1/comm_sessions?user_id=eq.{user_id}&select=id",
            headers=service_headers,
            timeout=15.0,
        ),
        client.get(
            f"{supabase_url}/rest/v1/comm_messages?user_id=eq.{user_id}&role=eq.user&select=session_id",
            headers=service_headers,
            timeout=15.0,
        ),
    )
    if sess_resp.status_code != 200 or msg_resp.status_code != 200:
        raise RuntimeError("Failed to inspect communication sessions.")

    all_ids = [str(r["id"]) for r in (sess_resp.json() or []) if r.get("id")]
    non_empty = {str(r["session_id"]) for r in (msg_resp.json() or []) if r.get("session_id")}
    excl = ""
    if exclude_session_id:
        try:
            excl = _validate_safe_id(exclude_session_id, "exclude_session_id")
        except ValueError:
            excl = ""

    empty_ids = [sid for sid in all_ids if sid not in non_empty and sid != excl]
    if not empty_ids:
        return {"ok": True, "deleted_count": 0, "deleted_ids": []}

    # Delete in safe chunks of 50
    for i in range(0, len(empty_ids), 50):
        chunk = empty_ids[i : i + 50]
        del_resp = await client.delete(
            f"{supabase_url}/rest/v1/comm_sessions",
            headers=service_headers,
            params={"user_id": f"eq.{user_id}", "id": f"in.({','.join(chunk)})"},
            timeout=15.0,
        )
        if del_resp.status_code not in (200, 204):
            raise RuntimeError(f"Failed to delete empty sessions: {del_resp.text[:200]}")

    return {"ok": True, "deleted_count": len(empty_ids), "deleted_ids": empty_ids}
