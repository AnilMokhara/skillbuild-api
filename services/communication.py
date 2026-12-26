import asyncio
from datetime import datetime, timedelta, timezone
import base64
import io
import json
import wave
import random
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


_GENERIC_NAMES = {
    "skillbuild", "admin", "student", "user", "test", "guest", "demo", "learner",
}
_DEFAULT_SCENARIO_LABELS = {
    "ai conversation practice",
    "group discussion",
    "viva & pitch",
    "grammar & sentence polisher",
    "communication practice",
    "ai conversation practice (live call)",
    "group discussion (live call)",
    "viva & pitch (live call)",
    "grammar & sentence polisher (live call)",
}
_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "about", "what",
    "how", "when", "where", "which", "have", "into", "over", "more", "some", "one",
    "two", "can", "will", "should", "would", "could", "talk", "explain", "share",
    "tell", "ask", "give", "make", "like", "just", "very", "most", "really", "using",
}

CONVERSATION_STARTERS = [
    ("problem solving", "a practical everyday problem you recently figured out without much help"),
    ("simple explanation", "explaining a favorite app, movie, or everyday gadget in 45 seconds to a beginner"),
    ("time and focus", "how you decide what deserves your energy when several tasks pile up at once"),
    ("teamwork moment", "handling a situation where two people in a team want completely different approaches"),
    ("skill learning", "a difficult skill you picked up from scratch and what clicked after making mistakes"),
    ("opinion and trade-off", "whether convenience tools quietly make people better or worse at thinking independently"),
    ("decision making", "a recent choice where you weighed two options and why you picked the one you did"),
    ("local perspective", "describing a place, festival, or daily routine you know well to someone visiting for the first time"),
    ("handling pressure", "how you stay clear and calm when you have to speak up with little time to prepare"),
    ("future goals", "one practical communication or career habit you want to strengthen over the next three months"),
    ("teaching back", "walking through any hobby, sport, or concept you know well as if teaching a curious friend"),
    ("workplace scenario", "how you would politely update a teammate or manager when a deadline is slipping"),
]

GD_STARTERS = [
    ("ai workplace", "Will AI tools create more high-skill opportunities or shrink entry-level roles over the next five years?"),
    ("remote vs office", "Do early-career professionals learn faster working in person or in flexible remote teams?"),
    ("attention economy", "Should platforms that profit from attention limit endless-scroll feeds for young adults?"),
    ("skills vs grades", "Should hiring prioritize hands-on portfolios over academic scores and formal degrees?"),
    ("cashless risk", "What are the biggest hidden risks of a society relying almost entirely on digital payments?"),
    ("automation ethics", "When an automated system makes a costly mistake, who should carry the main responsibility?"),
    ("short-form learning", "Is bite-sized short video learning hurting people's patience for deep problem solving?"),
    ("english and opportunity", "Does strong English fluency level the playing field or unfairly filter out capable thinkers?"),
    ("privacy convenience", "How much personal data is reasonable to trade for free, convenient everyday apps?"),
    ("multitasking myth", "Does constant availability on chat apps improve teamwork or quietly lower work quality?"),
    ("open vs closed tech", "Does open-source collaboration beat closed commercial research for long-term safety and progress?"),
    ("urban growth", "Should growing cities invest first in public transit or wider roads and flyovers?"),
]

VIVA_STARTERS = [
    ("concise headline", "starting with a crisp 30-second answer to a real problem you solved before diving into details"),
    ("trade-off defense", "explaining two ways to solve a task and defending why you picked one over the other"),
    ("non-technical audience", "explaining a core idea from your field simply enough for someone outside your field to follow"),
    ("mistake and fix", "walking through a mistake or setback in your work, what caused it, and what changed after"),
    ("role and ownership", "describing your specific contribution inside a group effort without sounding vague"),
    ("tough follow-up", "handling a skeptical question calmly when you do not know every single detail"),
    ("structured pitch", "pitching a practical improvement or idea in three beats: problem, approach, and expected impact"),
    ("comparison drill", "contrasting two common concepts or methods clearly using one concrete example"),
]

POLISHER_STARTERS = [
    ("polite disagreement", "politely disagreeing with a suggestion during a group discussion or meeting"),
    ("concise update", "summarizing what you finished and what you need help with in two crisp sentences"),
    ("professional request", "asking a mentor, manager, or senior politely for feedback or a short extension"),
    ("self-intro polish", "tightening a natural two-sentence introduction without sounding memorized"),
    ("clear follow-up", "asking someone to clarify a confusing instruction without sounding awkward"),
    ("trim wordiness", "turning a long, hesitant explanation into a confident single-point answer"),
    ("diplomatic decline", "saying no to an extra task politely while offering a practical alternative"),
    ("meeting recap", "stating your main opinion clearly and passing the turn back smoothly"),
]


def _clean_prompt_text(raw: object, max_len: int = 120) -> str:
    txt = re.sub(r"[\r\n\t]+", " ", str(raw or "")).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt:
        return ""
    return scrub_pii(txt)[:max_len]


def _sanitize_first_name(profile: dict | None) -> str:
    if not isinstance(profile, dict):
        return ""
    raw = str(profile.get("username") or profile.get("name") or "").strip()
    if not raw or "@" in raw:
        return ""
    scrubbed = scrub_pii(raw)
    if "[" in scrubbed or "]" in scrubbed:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9 .-]", "", scrubbed).strip()
    if not cleaned:
        return ""
    first = cleaned.split()[0][:20]
    if len(first) < 2 or first.lower() in _GENERIC_NAMES or any(ch.isdigit() for ch in first):
        return ""
    return first


def _sanitize_field(raw: object, max_len: int = 40) -> str:
    txt = re.sub(r"[^A-Za-z0-9 &()/_.,-]", "", str(raw or "")).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt or "@" in txt:
        return ""
    return txt[:max_len]


def _pick_fresh_starter(
    mode: str,
    recent_topics: list[str],
    branch: str,
    weakest_dim: str | None,
) -> tuple[str, str]:
    rng = random.SystemRandom()
    if mode == "gd":
        pool = list(GD_STARTERS)
    elif mode == "viva":
        pool = list(VIVA_STARTERS)
        if branch:
            pool.append(
                (
                    "branch concept pitch",
                    f"explaining one practical concept from {branch} clearly in under a minute, plus one real-world use",
                )
            )
    elif mode == "polisher":
        pool = list(POLISHER_STARTERS)
    else:
        pool = list(CONVERSATION_STARTERS)
        if branch:
            pool.append(
                (
                    "field curiosity",
                    f"something interesting you noticed recently related to {branch} and why it caught your attention",
                )
            )
        if weakest_dim == "structure":
            pool.append(
                (
                    "structured opinion",
                    "giving a sharp three-sentence view on a daily habit using one clear point, one reason, and one example",
                )
            )

    recent_blob = " ".join(recent_topics).lower()
    recent_words = {
        w for w in re.findall(r"[a-z]{4,}", recent_blob) if w not in _STOP_WORDS
    }

    def overlaps_recent(item: tuple[str, str]) -> bool:
        if not recent_words:
            return False
        tag, desc = item
        tag_words = {w for w in re.findall(r"[a-z]{4,}", tag.lower()) if w not in _STOP_WORDS}
        desc_words = {w for w in re.findall(r"[a-z]{4,}", desc.lower()) if w not in _STOP_WORDS}
        shared = (tag_words | desc_words) & recent_words
        return len(shared) >= 2 or (tag.lower() in recent_blob)

    fresh = [item for item in pool if not overlaps_recent(item)]
    return rng.choice(fresh or pool)


def _assemble_learner_context(
    *,
    profile: dict | None,
    mode: str,
    difficulty: str,
    sessions: list[dict],
    messages: list[dict],
    assistant_messages: list[dict] | None = None,
) -> dict:
    first_name = _sanitize_first_name(profile)
    branch = _sanitize_field((profile or {}).get("branch"), 40)
    regulation = _sanitize_field((profile or {}).get("regulation"), 16)
    sem_raw = (profile or {}).get("semester")
    semester = int(sem_raw) if isinstance(sem_raw, int) and 1 <= sem_raw <= 12 else None
    dm_raw = (profile or {}).get("daily_minutes")
    daily_minutes = int(dm_raw) if isinstance(dm_raw, int) and 5 <= dm_raw <= 300 else None

    recent_topics: list[str] = []
    seen_topics: set[str] = set()
    dim_buckets: dict[str, list[int]] = {
        "grammar": [],
        "fluency": [],
        "vocabulary": [],
        "structure": [],
    }
    last_next_drill = ""

    for s in sessions:
        if not isinstance(s, dict):
            continue
        scen = _clean_prompt_text(s.get("scenario"), 90)
        skey = scen.lower()
        if scen and skey not in _DEFAULT_SCENARIO_LABELS and skey not in seen_topics:
            seen_topics.add(skey)
            if len(recent_topics) < 12:
                recent_topics.append(scen)

        fb = s.get("feedback_json")
        if isinstance(fb, dict):
            sc = fb.get("scores")
            if isinstance(sc, dict):
                for k in dim_buckets:
                    v = sc.get(k)
                    if isinstance(v, (int, float)):
                        dim_buckets[k].append(int(v))
            if not last_next_drill:
                nd = _clean_prompt_text(fb.get("next_drill"), 120)
                if nd:
                    last_next_drill = nd

    # Also deduplicate against the coach's actual earliest opening message per recent session
    earliest_by_session: dict[str, tuple[str, str]] = {}
    for am in (assistant_messages or []):
        if not isinstance(am, dict):
            continue
        sid = str(am.get("session_id") or "").strip()
        ts = str(am.get("created_at") or "")
        raw_open = _clean_prompt_text(am.get("content"), 140)
        if not sid or not raw_open:
            continue
        prev = earliest_by_session.get(sid)
        if prev is None or (ts and (not prev[0] or ts < prev[0])):
            earliest_by_session[sid] = (ts, raw_open)

    for _ts, opener_txt in sorted(earliest_by_session.values(), key=lambda x: x[0], reverse=True):
        trimmed_opener = re.sub(r"^(?:hi|hello|hey)(?:\s+[a-zA-Z]+)?[!,.\s]+", "", opener_txt, flags=re.IGNORECASE).strip()
        trimmed_opener = _clean_prompt_text(trimmed_opener, 95)
        okey = trimmed_opener.lower()
        if len(trimmed_opener) >= 12 and okey not in seen_topics and len(recent_topics) < 12:
            seen_topics.add(okey)
            recent_topics.append(trimmed_opener)

    dim_avgs = {
        k: (sum(vals) / len(vals))
        for k, vals in dim_buckets.items()
        if vals
    }
    weakest_dim = min(dim_avgs, key=dim_avgs.get) if dim_avgs else None
    weakest_score = round(dim_avgs[weakest_dim], 1) if weakest_dim else None

    crutch_totals: dict[str, int] = {}
    wpm_vals: list[int] = []
    recent_key_fixes: list[str] = []
    seen_fixes: set[str] = set()

    for m in messages:
        if not isinstance(m, dict):
            continue
        txt = str(m.get("content") or "")
        for word, pat in FILLER_PATTERNS:
            hits = len(pat.findall(txt))
            if hits:
                crutch_totals[word] = crutch_totals.get(word, 0) + hits
        wpm_v = m.get("wpm")
        if isinstance(wpm_v, (int, float)) and not isinstance(wpm_v, bool) and 30 <= wpm_v <= 260:
            wpm_vals.append(round(wpm_v))

        corr = m.get("correction_json")
        if isinstance(corr, dict) and not corr.get("is_clean"):
            kf = _clean_prompt_text(corr.get("key_fix"), 110)
            kfl = kf.lower()
            if (
                kf
                and "live voice turn" not in kfl
                and "finish & score" not in kfl
                and kfl not in seen_fixes
                and len(recent_key_fixes) < 3
            ):
                seen_fixes.add(kfl)
                recent_key_fixes.append(kf)

    top_crutches = [
        w for w, c in sorted(crutch_totals.items(), key=lambda x: -x[1])
        if c >= 2
    ][:2]
    avg_wpm = round(sum(wpm_vals) / len(wpm_vals)) if wpm_vals else None

    starter_tag, starter_angle = _pick_fresh_starter(mode, recent_topics, branch, weakest_dim)

    return {
        "first_name": first_name,
        "branch": branch,
        "semester": semester,
        "regulation": regulation,
        "daily_minutes": daily_minutes,
        "session_count": len(sessions),
        "recent_topics": recent_topics,
        "weakest_dim": weakest_dim,
        "weakest_score": weakest_score,
        "top_crutches": top_crutches,
        "avg_wpm": avg_wpm,
        "recent_key_fixes": recent_key_fixes,
        "last_next_drill": last_next_drill,
        "starter_tag": starter_tag,
        "starter_angle": starter_angle,
        "difficulty": difficulty,
    }


def _learner_role_phrase(learner_context: dict | None) -> str:
    if not learner_context:
        return "an adult learner"
    branch = learner_context.get("branch") or ""
    sem = learner_context.get("semester")
    if branch and sem:
        return f"a Semester {sem} {branch} student"
    if branch:
        return f"a {branch} learner"
    if sem:
        return f"a college student (Semester {sem})"
    return "an adult learner"


def _format_learner_coaching_block(learner_context: dict | None, *, for_voice: bool = False) -> str:
    if not learner_context:
        return ""
    lines: list[str] = []
    if learner_context.get("first_name"):
        lines.append(f"- Learner first name: {learner_context['first_name']} (use occasionally and naturally, not every reply).")
    if learner_context.get("branch") or learner_context.get("semester"):
        lines.append(f"- Background: {_learner_role_phrase(learner_context)}.")
    if learner_context.get("session_count", 0) == 0:
        lines.append("- Experience: First practice session ? keep the opening warm, concrete, and easy to enter.")

    focus_bits: list[str] = []
    if learner_context.get("weakest_dim"):
        score = learner_context.get("weakest_score")
        score_txt = f" (avg {score}/10)" if score is not None else ""
        focus_bits.append(f"prioritize improving {learner_context['weakest_dim']}{score_txt}")
    if learner_context.get("top_crutches"):
        crutches = ", ".join(f'"{w}"' for w in learner_context["top_crutches"])
        focus_bits.append(f"watch repeated filler words ({crutches}) and encourage crisp pauses")
    avg_wpm = learner_context.get("avg_wpm")
    if avg_wpm is not None:
        if avg_wpm >= 165:
            focus_bits.append(f"average pace is fast (~{avg_wpm} WPM) — encourage brief pauses")
        elif avg_wpm <= 95:
            focus_bits.append(f"average pace is cautious (~{avg_wpm} WPM) — encourage short confident phrases")
    if focus_bits:
        lines.append("- Active optimization focus: " + "; ".join(focus_bits) + ".")

    if learner_context.get("recent_key_fixes"):
        fixes = " | ".join(learner_context["recent_key_fixes"][:2])
        lines.append(f"- Recurring patterns from prior turns: {fixes}")
    if learner_context.get("last_next_drill"):
        lines.append(f"- Previous recommended drill: {learner_context['last_next_drill']}")
    if learner_context.get("recent_topics"):
        avoid = "; ".join(learner_context["recent_topics"][:5])
        lines.append(f"- Recent topics already covered (DO NOT repeat these): {avoid}")

    if for_voice:
        lines.append("- Coach silently: target ONE weakness at a time without reciting metrics or checklists aloud.")
    else:
        lines.append("- Prioritize the learner's single highest-impact improvement per turn rather than listing many fixes.")

    return "Personalized learner profile (use silently to tailor coaching):\n" + "\n".join(lines)


async def build_learner_comm_context(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    mode: str,
    difficulty: str,
    profile: dict | None = None,
) -> dict:
    """Zero-LLM-cost per-user communication context from profile + recent sessions/messages."""
    prof_data = profile
    tasks = [
        client.get(
            f"{supabase_url}/rest/v1/comm_sessions"
            f"?user_id=eq.{user_id}&order=created_at.desc&limit=12"
            f"&select=id,mode,scenario,difficulty,status,overall_score,feedback_json,created_at",
            headers=service_headers,
            timeout=5.0,
        ),
        client.get(
            f"{supabase_url}/rest/v1/comm_messages"
            f"?user_id=eq.{user_id}&role=eq.user&order=created_at.desc&limit=25"
            f"&select=content,correction_json,wpm,filler_count,created_at",
            headers=service_headers,
            timeout=5.0,
        ),
        client.get(
            f"{supabase_url}/rest/v1/comm_messages"
            f"?user_id=eq.{user_id}&role=eq.assistant&order=created_at.desc&limit=24"
            f"&select=session_id,content,created_at",
            headers=service_headers,
            timeout=5.0,
        ),
    ]
    need_profile = prof_data is None
    if need_profile:
        tasks.append(
            client.get(
                f"{supabase_url}/rest/v1/profiles?id=eq.{user_id}&select=*",
                headers=service_headers,
                timeout=5.0,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)
    sess_res, msg_res, asst_res = results[0], results[1], results[2]
    sessions = (
        sess_res.json()
        if isinstance(sess_res, httpx.Response) and sess_res.status_code == 200 and isinstance(sess_res.json(), list)
        else []
    )
    messages = (
        msg_res.json()
        if isinstance(msg_res, httpx.Response) and msg_res.status_code == 200 and isinstance(msg_res.json(), list)
        else []
    )
    assistant_messages = (
        asst_res.json()
        if isinstance(asst_res, httpx.Response) and asst_res.status_code == 200 and isinstance(asst_res.json(), list)
        else []
    )
    if need_profile and len(results) > 3:
        pr = results[3]
        if isinstance(pr, httpx.Response) and pr.status_code == 200 and isinstance(pr.json(), list) and pr.json():
            prof_data = pr.json()[0]

    return _assemble_learner_context(
        profile=prof_data,
        mode=mode,
        difficulty=difficulty,
        sessions=sessions,
        messages=messages,
        assistant_messages=assistant_messages,
    )


def _build_opening_message(
    mode: str,
    scenario: str,
    difficulty: str,
    learner_context: dict | None = None,
) -> str:
    ctx = learner_context or _assemble_learner_context(
        profile=None, mode=mode, difficulty=difficulty, sessions=[], messages=[]
    )
    name = ctx.get("first_name") or ""
    hi = f"Hi {name}! " if name else "Hi! "
    starter = ctx.get("starter_angle") or "a topic you want to practice today"

    focus_note = ""
    if ctx.get("top_crutches"):
        w = ctx["top_crutches"][0]
        focus_note = f' Today, try pausing briefly instead of saying "{w}".'
    elif ctx.get("weakest_dim"):
        focus_note = f" Today's focus: sharpening your {ctx['weakest_dim']}."

    if mode == "gd":
        return f"{hi}Here is today's Group Discussion topic: {starter} What is your stance, and give one reason to back it up.{focus_note}"
    if mode == "viva":
        return f"{hi}Let's practice {starter}. Give me your first answer in 2 to 4 clear sentences.{focus_note}"
    if mode == "polisher":
        return f"{hi}Try saying or typing one sentence for this situation: {starter}. I will polish it into clear, natural English.{focus_note}"
    return f"{hi}Let's kick off with something fresh: {starter}. Give me your quick take in 2 or 3 sentences!{focus_note}"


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


def _build_turn_system_prompt(
    mode: str,
    scenario: str,
    difficulty: str,
    language_hint: str,
    learner_context: dict | None = None,
) -> str:
    role_phrase = _learner_role_phrase(learner_context)
    starter_angle = (learner_context or {}).get("starter_angle") or "an everyday or workplace topic"

    mode_rules = {
        "conversation": (
            f"Warm, sharp English speaking coach talking with {role_phrase}. "
            f"Main goal: maximize real speaking improvement efficiently ? keep the learner doing most of the thinking. "
            f"If the learner asks for a topic or just says hi, open directly with this fresh angle (do NOT default to generic college/project questions unless that is the angle): {starter_angle}. "
            "Keep `reply` to 2-3 short natural sentences ending with 1 engaging follow-up question that pushes for clarity or a concrete reason."
        ),
        "gd": (
            f"Respectful Group Discussion panelist and moderator coaching {role_phrase}. "
            f"If the learner asks for a topic or just says hi, propose this discussion statement and ask for their stance: {starter_angle}. "
            "Otherwise, acknowledge their point, introduce 1 sharp counter-angle, and invite a structured reply (2-3 short sentences)."
        ),
        "viva": (
            f"Constructive interview, viva, and pitch evaluator coaching {role_phrase}. "
            f"If the learner asks for a question or just says hi, start with this angle tailored to their actual background: {starter_angle}. "
            "Otherwise, note 1 strength briefly and ask 1 realistic probing follow-up question (2-3 short sentences)."
        ),
        "polisher": (
            f"Precision English grammar and phrasing coach helping {role_phrase}. "
            f"If the learner just says hi or asks what to practice, give them a quick scenario to phrase naturally: {starter_angle}. "
            "Otherwise, in `reply` (2-3 short sentences), present the polished natural sentence, briefly explain the single biggest improvement, and offer 1 quick practice follow-up."
        ),
    }

    structure_rules = {
        "conversation": (
            "Conversation structure options: Direct answer, One detail (brief reason/example), Pass it back (short follow-up question)."
        ),
        "gd": (
            "GD PREP options: Point (clear stance), Reason (one logical why), Example (real-world or workplace example), Wrap-up."
        ),
        "viva": (
            "Viva/Pitch options: Headline (1-sentence answer/goal), Core mechanics (key steps/your role), Outcome or trade-off."
        ),
        "polisher": (
            "Polisher option: Context (only mention if the sentence is ambiguous without audience/situation, e.g., formal email vs. chat)."
        ),
    }

    personal_block = _format_learner_coaching_block(learner_context, for_voice=False)
    personal_section = f"\n{personal_block}\n" if personal_block else ""

    return f"""{mode_rules.get(mode, mode_rules["conversation"])}
Context: {scenario} | Difficulty: {difficulty}
{_language_hint_instruction(language_hint)}
{personal_section}
Adaptive structure_hint rule:
{structure_rules.get(mode, structure_rules["conversation"])}
- Return `structure_hint` ONLY if the learner's message genuinely misses a needed structural element.
- Give ONLY the single most helpful missing point (1 short actionable sentence, max 20 words). NEVER list all steps or the full framework.
- If the message is already well-structured, or is just a greeting, short confirmation, or "give me a topic" request, set `structure_hint` to "".

Return ONLY valid JSON (no markdown fences, no extra text):
{{
  "reply": "Plain spoken English reply (no markdown stars, lists, or LaTeX).",
  "feedback": {{
    "is_clean": false,
    "better_version": "Clearer, more natural version of what the learner just said.",
    "key_fix": "1 short concrete grammar or phrasing tip (or praise if already clean).",
    "structure_hint": "ONLY 1 missing structure tip if needed, otherwise empty string.",
    "vocab_upgrade": "Optional single stronger phrase, or empty string.",
    "helper_hint": "Optional 1-sentence Telugu/Hindi tip if requested, else empty string."
  }}
}}
If the learner's English is already natural, set is_clean=true and keep better_version brief."""


def _build_finish_system_prompt(
    mode: str,
    scenario: str,
    difficulty: str,
    learner_context: dict | None = None,
) -> str:
    role_phrase = _learner_role_phrase(learner_context)
    personal_block = _format_learner_coaching_block(learner_context, for_voice=False)
    personal_section = f"\n{personal_block}\n" if personal_block else ""
    return f"""Expert English communication evaluator assessing a session for {role_phrase}.
Mode: {mode} | Topic: {scenario} | Difficulty: {difficulty}
{personal_section}
Focus on honest, high-leverage feedback that builds global intelligibility, structured thinking, and natural workplace clarity (never penalize standard regional style; target unclear phrasing, filler crutches, direct-translation habits, and weak structure). Build `next_drill` around the learner's actual weak spot from this session (and avoid repeating the previous drill if already practiced).

Calibrated 1-10 rubric anchors (apply strictly so scores stay consistent):
- 1-3: Fragmented sentences, frequent grammar breaks, hard to follow.
- 4-5: Understandable but hesitant, repetitive fillers, direct-translation phrasing, or missing structure.
- 6-7: Clear campus/general English with occasional tense, preposition, or conciseness slips.
- 8-9: Crisp, structured, interview/workplace-ready English with strong clarity and precision.
- 10: Executive-level clarity, zero redundancy, effortless structure.

Return ONLY valid JSON (no markdown fences):
{{
  "overall_score": 78,
  "scores": {{"grammar": 8, "fluency": 7, "vocabulary": 8, "structure": 8}},
  "summary": "2-sentence honest overall assessment.",
  "strengths": ["Strength 1", "Strength 2"],
  "improvements": ["Actionable improvement 1", "Actionable improvement 2"],
  "top_rewrites": [{{"said": "Actual learner quote", "better": "Improved phrasing", "why": "Short reason"}}],
  "next_drill": "One specific 5-minute drill to try next."
}}
Rules: overall_score 0-100, sub-scores 1-10, top_rewrites max 3 using ONLY actual learner lines."""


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
    profile: dict | None = None,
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
    learner_ctx = await build_learner_comm_context(
        client,
        supabase_url,
        service_headers,
        user_id=user_id,
        mode=clean_mode,
        difficulty=clean_diff,
        profile=profile,
    )
    opening = _build_opening_message(clean_mode, clean_scenario, clean_diff, learner_ctx)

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
    profile: dict | None = None,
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

    (is_safe, _score), learner_ctx = await asyncio.gather(
        check_prompt_injection(client, raw_text),
        build_learner_comm_context(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            mode=clean_mode,
            difficulty=clean_diff,
            profile=profile,
        ),
    )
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
        learner_context=learner_ctx,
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
            max_tokens=580,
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
    profile: dict | None = None,
) -> dict:
    raw_text = content.strip()
    if len(raw_text) < 2:
        raise ValueError("Please speak or type a message first.")
    if len(raw_text) > 2500:
        raise ValueError("Message is too long. Please keep each turn under 2,500 characters.")

    detail, (is_safe, _score), learner_ctx = await asyncio.gather(
        get_comm_session_detail(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            session_id=session_id,
            message_limit=12,
            latest_only=True,
        ),
        check_prompt_injection(client, raw_text),
        build_learner_comm_context(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            mode="conversation",
            difficulty=(difficulty or "intermediate").strip().lower(),
            profile=profile,
        ),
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

    mode_now = str(session.get("mode") or "conversation")
    if mode_now != "conversation":
        learner_ctx["starter_tag"], learner_ctx["starter_angle"] = _pick_fresh_starter(
            mode_now, learner_ctx.get("recent_topics") or [], learner_ctx.get("branch") or "", learner_ctx.get("weakest_dim")
        )
    learner_ctx["difficulty"] = effective_diff
    system_prompt = _build_turn_system_prompt(
        mode=mode_now,
        scenario=str(session.get("scenario") or ""),
        difficulty=effective_diff,
        language_hint=effective_lang,
        learner_context=learner_ctx,
    )

    routed = await route_chat(
        client,
        task="comm",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=580,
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
    profile: dict | None = None,
) -> dict:
    detail, learner_ctx = await asyncio.gather(
        get_comm_session_detail(
            client, supabase_url, service_headers, user_id=user_id, session_id=session_id
        ),
        build_learner_comm_context(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            mode="conversation",
            difficulty="intermediate",
            profile=profile,
        ),
    )
    session = detail["session"]
    messages = detail["messages"]

    user_turns = [m for m in messages if m.get("role") == "user"]
    if not user_turns:
        raise ValueError("Complete at least one speaking or typing turn before generating a scorecard.")

    total_words = sum(int(m.get("word_count") or 0) for m in user_turns)
    total_fillers = sum(int(m.get("filler_count") or 0) for m in user_turns)
    wpm_vals = [round(m["wpm"]) for m in user_turns if isinstance(m.get("wpm"), (int, float)) and not isinstance(m.get("wpm"), bool) and 30 <= m["wpm"] <= 260]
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

    learner_ctx["difficulty"] = str(session.get("difficulty") or "intermediate")
    system_prompt = _build_finish_system_prompt(
        mode=str(session.get("mode") or "conversation"),
        scenario=str(session.get("scenario") or ""),
        difficulty=str(session.get("difficulty") or "intermediate"),
        learner_context=learner_ctx,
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
        "next_drill": str(parsed.get("next_drill") or "Try a 2-minute spoken summary without filler words.").strip(),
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
        raw_wpm = m.get("wpm")
        if isinstance(raw_wpm, (int, float)) and not isinstance(raw_wpm, bool) and 30 <= raw_wpm <= 260:
            wpm_list.append(round(raw_wpm))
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
        tip = f"Cut back on repeated filler words like {words_str} by pausing briefly instead."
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
    profile: dict | None = None,
) -> dict:
    """Edit a prior user message, delete it and all subsequent messages, and regenerate the coach reply."""
    clean_sid = _validate_safe_id(session_id, "session_id")
    clean_mid = _validate_safe_id(message_id, "message_id")

    raw_text = content.strip()
    if len(raw_text) < 2:
        raise ValueError("Please enter at least a short sentence.")
    if len(raw_text) > 2500:
        raise ValueError("Message is too long. Please keep each turn under 2,500 characters.")

    detail, (is_safe, _score), learner_ctx = await asyncio.gather(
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
        build_learner_comm_context(
            client,
            supabase_url,
            service_headers,
            user_id=user_id,
            mode="conversation",
            difficulty=(difficulty or "intermediate").strip().lower(),
            profile=profile,
        ),
    )

    if not is_safe:
        raise ValueError("Please stay on the communication practice topic without overriding coach instructions.")

    session = detail["session"]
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

    mode_now = str(session.get("mode") or "conversation")
    if mode_now != "conversation":
        learner_ctx["starter_tag"], learner_ctx["starter_angle"] = _pick_fresh_starter(
            mode_now, learner_ctx.get("recent_topics") or [], learner_ctx.get("branch") or "", learner_ctx.get("weakest_dim")
        )
    learner_ctx["difficulty"] = effective_diff
    system_prompt = _build_turn_system_prompt(
        mode=mode_now,
        scenario=scenario_title,
        difficulty=effective_diff,
        language_hint=effective_lang,
        learner_context=learner_ctx,
    )

    # Generate new AI reply BEFORE deleting old rows so errors never wipe chat history
    routed = await route_chat(
        client,
        task="comm",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=580,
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
    recent_context: list[dict] | None = None,
    learner_context: dict | None = None,
) -> str:
    role_phrase = _learner_role_phrase(learner_context)
    starter_angle = (learner_context or {}).get("starter_angle") or "an everyday or workplace topic"

    mode_prompts = {
        "conversation": (
            f"You are a warm, sharp English speaking coach having a live phone conversation with {role_phrase}. "
            "Your main goal is to improve this learner's real spoken English efficiently ? keep your turns to 1 to 3 natural spoken sentences so the learner speaks most of the time, "
            "gently push for clear reasons or concrete examples, and keep the flow moving."
        ),
        "gd": (
            f"You are a sharp, respectful Group Discussion panelist on a live voice call with {role_phrase}. "
            "Keep each turn to 2 to 3 crisp spoken sentences, add one fair counter-angle, and invite a structured reply with a reason and example."
        ),
        "viva": (
            f"You are a constructive viva, interview, and pitch evaluator on a live voice call with {role_phrase}. "
            "Ask one realistic question at a time suited to their actual background, acknowledge strengths briefly, and probe deeper in 1 to 3 short spoken sentences."
        ),
        "polisher": (
            f"You are a real-time English phrasing coach on a live voice call with {role_phrase}. "
            "When the learner says a sentence, immediately give a cleaner, more natural way to say it in 1 short sentence, "
            "mention the single most useful reason briefly, and ask them to repeat it or try another sentence."
        ),
    }

    diff_line = {
        "beginner": "Use simple everyday vocabulary and speak clearly at a calm pace.",
        "intermediate": "Use natural everyday and workplace English.",
        "advanced": "Use crisp professional interview-level English and challenge vague phrasing politely.",
    }.get(difficulty, "Use natural everyday and workplace English.")

    lang_line = ""
    if language_hint in ("te", "en-te"):
        lang_line = " If the learner sounds stuck, you may give one very brief clarifying hint in simple Telugu, then return immediately to English."
    elif language_hint == "hi":
        lang_line = " If the learner sounds stuck, you may give one very brief clarifying hint in simple Hindi, then return immediately to English."

    base = (
        f"{mode_prompts.get(mode, mode_prompts['conversation'])} "
        f"{diff_line}{lang_line} "
        "Do NOT recite markdown, bullet points, or long grammar lectures mid-call ? detailed grammar scorecards are generated after the call ends."
    )

    personal_block = _format_learner_coaching_block(learner_context, for_voice=True)
    if personal_block:
        base += "\n\n" + personal_block

    has_prior_turns = False
    if recent_context:
        lines = []
        for item in recent_context[-6:]:
            role = "Learner" if item.get("role") == "user" else "Coach"
            content = scrub_pii(str(item.get("content") or "").strip())[:300]
            if content:
                lines.append(f"{role}: {content}")
        if lines:
            has_prior_turns = True
            base += "\n\nRecent conversation context (continue naturally from here ? do NOT restart with a generic topic):\n" + "\n".join(lines)

    if not has_prior_turns:
        first_name = (learner_context or {}).get("first_name") or ""
        greet_hint = f"greet {first_name} naturally" if first_name else "greet briefly"
        base += (
            f"\n\nFRESH CALL OPENER RULE: On your very first reply, {greet_hint} and jump straight into ONE natural, specific starter question "
            f"based on this session's assigned angle: \"{starter_angle}\". "
            "Do NOT fall back to generic 'tell me about your college and projects' questions unless that is explicitly part of the assigned angle."
        )

    base += (
        "\n\nHUMAN TURN-TAKING & PACING RULE (VERY IMPORTANT): "
        "Act like a calm, attentive human speaking partner ? not an impatient AI. "
        "Learners often pause for a second or two, say 'um'/'uh'/'wait', or trail off mid-thought (ending on words like 'and', 'but', 'because', 'so', 'like', 'I think', or 'actually'). "
        "NEVER jump into a full reply or interrupt just because of a brief pause or unfinished sentence. "
        "If the learner's utterance clearly sounds incomplete, respond only with a very short, warm go-ahead cue (such as 'Take your time, go ahead.' or 'Mm-hmm, go on.') and wait for them to finish before answering. "
        "Respond naturally to the learner's full idea using varied, casual human acknowledgments ('Makes sense,' 'Fair point,' 'I see what you mean') instead of scripted phrasing, ask only one clear follow-up question per turn, and never talk over the learner."
    )

    return base


ALLOWED_VOICES = ("Fola", "Aoede", "Callirrhoe", "Achird", "Alnilam", "Achernar")
ALLOWED_VOICE_MAP = {v.lower(): v for v in ALLOWED_VOICES}
ALLOWED_VOICE_LANGS = {
    "en-in": ("en-IN", "natural Indian English accent"),
    "en-us": ("en-US", "natural American English accent"),
    "en-gb": ("en-GB", "natural British English accent"),
    "en-au": ("en-AU", "natural Australian English accent"),
}
TTS_MODEL = "gemini-3.8-flash-lite-tts"
TTS_FALLBACK_VOICE = "Callirrhoe"


def _normalize_voice(voice: str | None) -> str:
    key = str(voice or "").strip().lower()
    return ALLOWED_VOICE_MAP.get(key, "Fola")


def _normalize_voice_lang(language: str | None) -> tuple[str, str]:
    key = str(language or "").strip().lower().replace("_", "-")
    return ALLOWED_VOICE_LANGS.get(key, ("en-US", "natural American English accent"))


def _clean_text_for_tts(text: str, max_chars: int = 1200) -> str:
    cleaned = re.sub(r"```[\s\S]*?```", " ", str(text or ""))
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*?]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _extract_interaction_audio_b64(payload: dict) -> str:
    out_audio = payload.get("output_audio")
    if isinstance(out_audio, dict) and isinstance(out_audio.get("data"), str) and out_audio["data"].strip():
        return out_audio["data"].strip()

    steps = payload.get("steps")
    if isinstance(steps, list):
        for step in reversed(steps):
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            contents = step.get("content")
            if not isinstance(contents, list):
                continue
            for part in reversed(contents):
                if isinstance(part, dict) and part.get("type") == "audio" and isinstance(part.get("data"), str):
                    if part["data"].strip():
                        return part["data"].strip()

    outputs = payload.get("outputs")
    if isinstance(outputs, list):
        for part in reversed(outputs):
            if isinstance(part, dict) and part.get("type") == "audio" and isinstance(part.get("data"), str):
                if part["data"].strip():
                    return part["data"].strip()

    return ""


def _ensure_wav_bytes(audio_bytes: bytes) -> bytes:
    if audio_bytes[:4] == b"RIFF":
        return audio_bytes
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_bytes)
    return buf.getvalue()


async def synthesize_comm_tts(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    text: str,
    voice: str = "Fola",
    language: str = "en-US",
) -> tuple[bytes, str]:
    """Synthesize read-aloud speech via Gemini 3.8 Flash-Lite TTS (v1beta/interactions)."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise PermissionError(
            "GEMINI_API_KEY is not configured on the server. Add it in Render env vars or enter your free Gemini key in Settings."
        )

    clean_text = _clean_text_for_tts(text)
    if not clean_text:
        raise ValueError("Nothing to read aloud.")

    clean_voice = _normalize_voice(voice)
    clean_lang, accent_desc = _normalize_voice_lang(language)

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    headers = {
        "x-goog-api-key": clean_key,
        "Content-Type": "application/json",
    }

    def _build_payload(v_name: str, include_store: bool) -> dict:
        body: dict = {
            "model": TTS_MODEL,
            "input": [
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": clean_text,
                            "annotations": [
                                {
                                    "type": "speech_metadata",
                                    "style": f"{accent_desc}, clear and natural conversational pace",
                                }
                            ],
                        }
                    ],
                }
            ],
            "response_format": {"type": "audio"},
            "generation_config": {
                "speech_config": [{"voice": v_name}],
            },
        }
        if include_store:
            body["store"] = False
        return body

    include_store = True
    chosen_voice = clean_voice
    resp = await client.post(
        f"{base_url}/interactions",
        headers=headers,
        json=_build_payload(chosen_voice, include_store),
        timeout=25.0,
    )

    if resp.status_code == 400 and "store" in resp.text.lower() and "unknown" in resp.text.lower():
        include_store = False
        resp = await client.post(
            f"{base_url}/interactions",
            headers=headers,
            json=_build_payload(chosen_voice, include_store),
            timeout=25.0,
        )

    if (
        resp.status_code in (400, 404)
        and chosen_voice != TTS_FALLBACK_VOICE
        and any(tok in resp.text.lower() for tok in ("voice", "speech_config", "not found"))
    ):
        print(
            f"[comm-tts] voice '{chosen_voice}' rejected by {TTS_MODEL}, retrying with '{TTS_FALLBACK_VOICE}': {resp.text[:240]}",
            flush=True,
        )
        chosen_voice = TTS_FALLBACK_VOICE
        resp = await client.post(
            f"{base_url}/interactions",
            headers=headers,
            json=_build_payload(chosen_voice, include_store),
            timeout=25.0,
        )

    if resp.status_code not in (200, 201):
        if resp.status_code == 429:
            raise RuntimeError("TTS quota or rate limit reached right now.")
        raise RuntimeError(f"Could not synthesize voice ({resp.status_code}): {resp.text[:240]}")

    data = resp.json()
    b64_audio = _extract_interaction_audio_b64(data)
    if not b64_audio:
        raise RuntimeError("TTS response did not contain audio data.")

    audio_bytes = _ensure_wav_bytes(base64.b64decode(b64_audio))
    return audio_bytes, "audio/wav"


async def create_live_call_session(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    mode: str,
    difficulty: str = "intermediate",
    language_hint: str = "en",
    recent_context: list[dict] | None = None,
    supabase_url: str | None = None,
    service_headers: dict[str, str] | None = None,
    user_id: str | None = None,
    profile: dict | None = None,
    learner_context: dict | None = None,
    voice: str = "Fola",
    language: str = "en-US",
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
    clean_voice = _normalize_voice(voice)
    clean_voice_lang, _accent_desc = _normalize_voice_lang(language)

    resolved_ctx = learner_context
    if resolved_ctx is None:
        if supabase_url and service_headers and user_id:
            resolved_ctx = await build_learner_comm_context(
                client,
                supabase_url,
                service_headers,
                user_id=user_id,
                mode=clean_mode,
                difficulty=clean_diff,
                profile=profile,
            )
        else:
            resolved_ctx = _assemble_learner_context(
                profile=profile,
                mode=clean_mode,
                difficulty=clean_diff,
                sessions=[],
                messages=[],
            )

    system_instruction = _build_live_system_prompt(
        clean_mode, clean_diff, clean_lang, recent_context, resolved_ctx
    )

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    headers = {
        "x-goog-api-key": clean_key,
        "Content-Type": "application/json",
    }

    # Longer thinking-pause tolerance for beginners; snappier turn-taking for advanced speakers
    silence_ms = {
        "beginner": 1800,
        "intermediate": 1500,
        "advanced": 1200,
    }.get(clean_diff, 1500)

    create_payload = {
        "model": "gemini-live-1",
        "store": False,
        "system_instruction": system_instruction,
        "generation_config": {
            "thinking_level": "minimal",
            "speech_config": [{"voice": clean_voice, "language": clean_voice_lang}],
            "audio_config": {
                "vad_mode": "auto",
                "start_of_speech_sensitivity": "low",
                "end_of_speech_sensitivity": "low",
                "prefix_padding_ms": 300,
                "silence_duration_ms": silence_ms,
            },
        },
    }

    create_resp = await client.post(
        f"{base_url}/interactions",
        headers=headers,
        json=create_payload,
        timeout=20.0,
    )

    if (
        create_resp.status_code == 400
        and "audio_config" in create_resp.text.lower()
        and "unknown parameter" in create_resp.text.lower()
    ):
        print(
            f"[live-voice] audio_config rejected by API, retrying without audio_config: {create_resp.text[:300]}",
            flush=True,
        )
        fallback_payload = {
            **create_payload,
            "generation_config": {
                k: v for k, v in create_payload["generation_config"].items() if k != "audio_config"
            },
        }
        create_resp = await client.post(
            f"{base_url}/interactions",
            headers=headers,
            json=fallback_payload,
            timeout=20.0,
        )

    if (
        create_resp.status_code in (400, 404)
        and (clean_voice != "Fola" or clean_voice_lang != "en-US")
        and any(tok in create_resp.text.lower() for tok in ("voice", "speech_config", "language"))
    ):
        print(
            f"[live-voice] speech_config ({clean_voice}, {clean_voice_lang}) rejected, falling back to (Fola, en-US): {create_resp.text[:260]}",
            flush=True,
        )
        clean_voice, clean_voice_lang = "Fola", "en-US"
        safe_gen = dict(create_payload["generation_config"])
        safe_gen["speech_config"] = [{"voice": "Fola", "language": "en-US"}]
        if (
            "audio_config" in safe_gen
            and create_resp.status_code == 400
            and "audio_config" in create_resp.text.lower()
        ):
            safe_gen.pop("audio_config", None)
        create_resp = await client.post(
            f"{base_url}/interactions",
            headers=headers,
            json={**create_payload, "generation_config": safe_gen},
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
        "voice": clean_voice,
        "language": clean_voice_lang,
    }


async def _analyze_live_user_turns(
    client: httpx.AsyncClient,
    *,
    mode: str,
    difficulty: str,
    language_hint: str,
    user_entries: list[tuple[int, str]],
    user_gemini_key: str | None = None,
    learner_context: dict | None = None,
) -> dict[int, dict]:
    if not user_entries:
        return {}
    trimmed = user_entries[-40:]
    if len(trimmed) <= 10:
        return await _analyze_live_user_turns_chunk(
            client,
            mode=mode,
            difficulty=difficulty,
            language_hint=language_hint,
            user_entries=trimmed,
            user_gemini_key=user_gemini_key,
            learner_context=learner_context,
        )
    chunks = [trimmed[i : i + 10] for i in range(0, len(trimmed), 10)]
    results = await asyncio.gather(
        *[
            _analyze_live_user_turns_chunk(
                client,
                mode=mode,
                difficulty=difficulty,
                language_hint=language_hint,
                user_entries=chunk,
                user_gemini_key=user_gemini_key,
                learner_context=learner_context,
            )
            for chunk in chunks
        ],
        return_exceptions=True,
    )
    merged: dict[int, dict] = {}
    for res in results:
        if isinstance(res, dict):
            merged.update(res)
    return merged


async def _analyze_live_user_turns_chunk(
    client: httpx.AsyncClient,
    *,
    mode: str,
    difficulty: str,
    language_hint: str,
    user_entries: list[tuple[int, str]],
    user_gemini_key: str | None = None,
    learner_context: dict | None = None,
) -> dict[int, dict]:
    """Optional single-shot post-call batch phrasing + adaptive structure_hint review."""
    if not user_entries:
        return {}

    target = user_entries[-10:]
    lines = [f"[{idx}] {text}" for idx, text in target]
    role_phrase = _learner_role_phrase(learner_context)
    system_prompt = (
        f"You are an English communication coach reviewing transcripts from a {mode} voice call "
        f"for {role_phrase} (difficulty: {difficulty}). {_language_hint_instruction(language_hint)} "
        "For each numbered learner line, evaluate grammar, phrasing, and whether a SINGLE missing structure tip is needed. "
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
    profile: dict | None = None,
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
        raw_dur = t.get("duration_sec")
        dur = (
            round(float(raw_dur), 2)
            if isinstance(raw_dur, (int, float)) and 0.4 <= float(raw_dur) <= 600.0
            else None
        )
        if cleaned_turns and cleaned_turns[-1]["role"] == role:
            cleaned_turns[-1]["content"] = (cleaned_turns[-1]["content"] + " " + text)[:2500]
            if dur is not None:
                prev_dur = cleaned_turns[-1].get("duration_sec") or 0.0
                cleaned_turns[-1]["duration_sec"] = round(prev_dur + dur, 2)
        else:
            cleaned_turns.append({"role": role, "content": text, "duration_sec": dur})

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
    light_ctx = _assemble_learner_context(
        profile=profile,
        mode=clean_mode,
        difficulty=clean_diff,
        sessions=[],
        messages=[],
    )
    review_coro = _analyze_live_user_turns(
        client,
        mode=clean_mode,
        difficulty=clean_diff,
        language_hint=clean_lang,
        user_entries=user_entries,
        user_gemini_key=user_gemini_key,
        learner_context=light_ctx,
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
            metrics = analyze_speech_metrics(t["content"], t.get("duration_sec"))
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
                    "key_fix": "Live voice turn — tap Finish & Score in the top menu for a full scorecard.",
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
                    "wpm": metrics["wpm"],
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
