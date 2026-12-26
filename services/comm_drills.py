from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import re

import httpx

from services.communication import analyze_speech_metrics

VALID_LEVELS = ("beginner", "intermediate", "advanced")
VALID_ACCENTS = ("en-IN", "en-US", "en-GB", "en-AU")
VALID_MISTAKE_CATEGORIES = (
    "grammar",
    "fluency",
    "vocabulary",
    "structure",
    "pronunciation",
    "phrasing",
)
VALID_MISTAKE_STATUSES = ("learning", "review", "mastered")
VALID_MISTAKE_RATINGS = ("again", "good", "easy")
VALID_DRILL_TYPES = (
    "jam_60s",
    "fluency_432",
    "shadow_audio",
    "listen_summarize",
    "mistake_review",
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_uuid(value: str, label: str = "id") -> str:
    clean = str(value or "").strip()
    if not _UUID_RE.match(clean):
        raise ValueError(f"Invalid {label}.")
    return clean


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _mistake_key(said_text: str, better_text: str) -> str:
    payload = f"{_norm_text(said_text)}|{_norm_text(better_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _classify_mistake_category(key_fix: str, structure_hint: str, vocab_upgrade: str) -> str:
    low = (key_fix or "").lower()
    if any(
        tok in low
        for tok in (
            "tense",
            "verb",
            "article",
            "preposition",
            "plural",
            "singular",
            "subject",
            "grammar",
            "agreement",
            "a/an",
            "was/were",
            "is/are",
        )
    ):
        return "grammar"
    if any(tok in low for tok in ("pronunc", "stress", "syllable", "intonation")):
        return "pronunciation"
    if any(tok in low for tok in ("filler", "pace", "pause", "repeat", "hesitat", "fluency")):
        return "fluency"
    if any(tok in low for tok in ("vocab", "word choice", "idiom", "collocation", "synonym")):
        return "vocabulary"
    if any(tok in low for tok in ("structure", "run-on", "order", "opening", "conclusion", "star")):
        return "structure"
    if vocab_upgrade and not structure_hint:
        return "vocabulary"
    if structure_hint and not vocab_upgrade:
        return "structure"
    return "phrasing"


def _parse_iso_dt(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _score_fluency_drill(
    drill_type: str,
    metrics: dict,
    duration_sec: float | None,
    target_sec: float | None,
) -> tuple[int, dict]:
    """Deterministic pace/coverage/filler feedback for timed fluency drills."""
    wc = int(metrics.get("word_count") or 0)
    wpm = metrics.get("wpm")
    fillers = int(metrics.get("filler_count") or 0)
    fillers_found = metrics.get("fillers_found") or []
    tips: list[str] = []

    if wc < 5:
        return 15, {
            "scoring": "heuristic",
            "headline": "Too short to score fluency",
            "tips": ["Try speaking continuously in full sentences until the timer finishes."],
            "fillers_found": fillers_found,
        }

    expected_dur = target_sec
    if expected_dur is None:
        expected_dur = 60.0 if drill_type == "jam_60s" else 120.0
    expected_dur = max(15.0, min(float(expected_dur), 600.0))

    # 1. Coverage score (up to 35 pts)
    dur_used = duration_sec if (duration_sec is not None and duration_sec > 0) else 0.0
    if dur_used > 0:
        coverage_ratio = min(dur_used / expected_dur, 1.0)
    else:
        coverage_ratio = min(wc / max(expected_dur * 1.8, 25.0), 1.0)
    coverage_pts = round(coverage_ratio * 35)
    if coverage_ratio < 0.7:
        tips.append("Aim to stay talking closer to the full timer without stopping early.")

    # 2. Pace score (up to 35 pts; natural clear English ~105-155 words/min)
    if isinstance(wpm, int):
        if 105 <= wpm <= 155:
            pace_pts = 35
        elif 85 <= wpm < 105 or 155 < wpm <= 175:
            pace_pts = 27
        else:
            pace_pts = 18
        if wpm < 100:
            tips.append("Slow and careful pace ? repeat the same topic once faster to boost flow.")
        elif wpm > 155:
            tips.append("A bit fast ? add brief half-second pauses between ideas for clarity.")
    else:
        pace_pts = 24
        tips.append("Keep speaking for at least a few seconds so speaking speed can be measured.")

    # 3. Filler-control score (up to 30 pts)
    filler_ratio = fillers / max(wc, 1)
    if fillers == 0:
        filler_pts = 30
    elif filler_ratio <= 0.03:
        filler_pts = 24
    elif filler_ratio <= 0.06:
        filler_pts = 16
    else:
        filler_pts = 8
    if fillers > 0:
        top = ", ".join(f"{x['word']} ({x['count']})" for x in fillers_found[:3])
        tips.append(f"Swap filler words ({top}) for a clean silent pause.")

    total = max(0, min(100, coverage_pts + pace_pts + filler_pts))
    if not tips:
        tips.append("Strong steady flow ? try a slightly harder topic or tighter time limit next.")

    headline = (
        "Smooth, confident delivery"
        if total >= 82
        else "Solid flow ? keep building rhythm"
        if total >= 65
        else "Good rep ? repeat once to tighten flow"
    )
    return total, {
        "scoring": "heuristic",
        "headline": headline,
        "coverage_pts": coverage_pts,
        "pace_pts": pace_pts,
        "filler_pts": filler_pts,
        "tips": tips[:3],
        "fillers_found": fillers_found,
    }


async def get_comm_prefs(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    resp = await client.get(
        f"{supabase_url}/rest/v1/profiles"
        f"?id=eq.{clean_uid}&select=comm_goal,comm_level,comm_voice,comm_accent",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Could not load communication prefs: {resp.text[:200]}")
    rows = resp.json() if resp.text.strip() else []
    row = rows[0] if isinstance(rows, list) and rows else None
    if not row:
        return {
            "found": False,
            "comm_goal": None,
            "comm_level": None,
            "comm_voice": None,
            "comm_accent": None,
        }
    return {
        "found": True,
        "comm_goal": row.get("comm_goal"),
        "comm_level": row.get("comm_level"),
        "comm_voice": row.get("comm_voice"),
        "comm_accent": row.get("comm_accent"),
    }


async def update_comm_prefs(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    updates: dict,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    patch: dict = {}

    if "comm_goal" in updates:
        raw_goal = updates.get("comm_goal")
        if raw_goal is None or str(raw_goal).strip() == "":
            patch["comm_goal"] = None
        else:
            patch["comm_goal"] = " ".join(str(raw_goal).split())[:120]

    if "comm_level" in updates:
        raw_level = updates.get("comm_level")
        if raw_level is None or str(raw_level).strip() == "":
            patch["comm_level"] = None
        else:
            lvl = str(raw_level).strip().lower()
            if lvl not in VALID_LEVELS:
                raise ValueError(f"comm_level must be one of {VALID_LEVELS}.")
            patch["comm_level"] = lvl

    if "comm_voice" in updates:
        raw_voice = updates.get("comm_voice")
        if raw_voice is None or str(raw_voice).strip() == "":
            patch["comm_voice"] = None
        else:
            v = str(raw_voice).strip()
            if not _VOICE_ID_RE.match(v):
                raise ValueError("Invalid comm_voice format.")
            patch["comm_voice"] = v

    if "comm_accent" in updates:
        raw_accent = updates.get("comm_accent")
        if raw_accent is None or str(raw_accent).strip() == "":
            patch["comm_accent"] = None
        else:
            acc = str(raw_accent).strip()
            if acc not in VALID_ACCENTS:
                raise ValueError(f"comm_accent must be one of {VALID_ACCENTS}.")
            patch["comm_accent"] = acc

    if not patch:
        return await get_comm_prefs(client, supabase_url, service_headers, user_id=clean_uid)

    headers = {**service_headers, "Prefer": "return=representation"}
    resp = await client.patch(
        f"{supabase_url}/rest/v1/profiles?id=eq.{clean_uid}",
        headers=headers,
        json=patch,
        timeout=15.0,
    )
    if resp.status_code not in (200, 204):
        raise RuntimeError(f"Could not save communication prefs: {resp.text[:200]}")
    rows = resp.json() if resp.text.strip() else []
    row = rows[0] if isinstance(rows, list) and rows else None
    if not row:
        return {"found": False, **patch}
    return {
        "found": True,
        "comm_goal": row.get("comm_goal"),
        "comm_level": row.get("comm_level"),
        "comm_voice": row.get("comm_voice"),
        "comm_accent": row.get("comm_accent"),
    }


async def sync_mistake_cards(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    limit: int = 120,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    safe_limit = max(10, min(int(limit), 200))

    resp = await client.get(
        f"{supabase_url}/rest/v1/comm_messages"
        f"?user_id=eq.{clean_uid}&role=eq.user&order=created_at.desc&limit={safe_limit}"
        f"&select=id,session_id,content,correction_json,created_at",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Could not load messages for mistake deck: {resp.text[:200]}")
    messages = resp.json() if resp.text.strip() else []

    candidates: list[dict] = []
    seen_keys: set[str] = set()
    now_iso = datetime.now(timezone.utc).isoformat()

    for m in messages:
        corr = m.get("correction_json")
        if not isinstance(corr, dict) or corr.get("is_clean") is True:
            continue
        said = " ".join(str(m.get("content") or "").split())[:500]
        better = " ".join(str(corr.get("better_version") or "").split())[:500]
        if not said or not better:
            continue
        if len(said.split()) < 2:
            continue
        if _norm_text(said) == _norm_text(better):
            continue

        key_fix = " ".join(str(corr.get("key_fix") or "").split())[:280]
        structure_hint = " ".join(str(corr.get("structure_hint") or "").split())[:240]
        vocab_upgrade = " ".join(str(corr.get("vocab_upgrade") or "").split())[:240]
        helper_hint = " ".join(str(corr.get("helper_hint") or "").split())[:240]
        if not helper_hint:
            helper_hint = structure_hint or vocab_upgrade

        nkey = _mistake_key(said, better)
        if nkey in seen_keys:
            continue
        seen_keys.add(nkey)

        msg_id = m.get("id")
        sess_id = m.get("session_id")
        candidates.append(
            {
                "user_id": clean_uid,
                "source_session_id": sess_id if (isinstance(sess_id, str) and _UUID_RE.match(sess_id)) else None,
                "source_message_id": msg_id if (isinstance(msg_id, str) and _UUID_RE.match(msg_id)) else None,
                "said_text": said,
                "better_text": better,
                "category": _classify_mistake_category(key_fix, structure_hint, vocab_upgrade),
                "key_fix": key_fix,
                "helper_hint": helper_hint,
                "normalized_key": nkey,
                "interval_days": 1,
                "review_count": 0,
                "lapses": 0,
                "status": "learning",
                "due_at": now_iso,
            }
        )
        if len(candidates) >= 60:
            break

    added = 0
    if candidates:
        upsert_headers = {
            **service_headers,
            "Prefer": "resolution=ignore-duplicates,return=representation",
        }
        up_resp = await client.post(
            f"{supabase_url}/rest/v1/comm_mistake_cards?on_conflict=user_id,normalized_key",
            headers=upsert_headers,
            json=candidates,
            timeout=15.0,
        )
        if up_resp.status_code not in (200, 201):
            raise RuntimeError(f"Could not sync mistake cards: {up_resp.text[:220]}")
        inserted = up_resp.json() if up_resp.text.strip() else []
        added = len(inserted) if isinstance(inserted, list) else 0

    deck = await list_mistake_cards(
        client,
        supabase_url,
        service_headers,
        user_id=clean_uid,
        status_filter="due",
        limit=25,
    )
    return {
        "added": added,
        "scanned_messages": len(messages),
        **deck,
    }


async def list_mistake_cards(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    status_filter: str = "due",
    limit: int = 30,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    mode = str(status_filter or "due").strip().lower()
    if mode not in ("due", "all", *VALID_MISTAKE_STATUSES):
        mode = "due"
    safe_limit = max(1, min(int(limit), 100))

    resp = await client.get(
        f"{supabase_url}/rest/v1/comm_mistake_cards"
        f"?user_id=eq.{clean_uid}&order=due_at.asc&limit=200"
        f"&select=id,source_session_id,said_text,better_text,category,key_fix,helper_hint,"
        f"interval_days,review_count,lapses,status,due_at,last_reviewed_at,created_at",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Could not load mistake cards: {resp.text[:200]}")
    all_cards = resp.json() if resp.text.strip() else []

    now = datetime.now(timezone.utc)
    due_count = 0
    mastered_count = 0
    filtered: list[dict] = []

    for card in all_cards:
        st = str(card.get("status") or "learning")
        due_dt = _parse_iso_dt(card.get("due_at"))
        is_due = st != "mastered" and (due_dt is None or due_dt <= now)
        if st == "mastered":
            mastered_count += 1
        if is_due:
            due_count += 1

        if mode == "due":
            if is_due:
                filtered.append(card)
        elif mode == "all":
            filtered.append(card)
        elif st == mode:
            filtered.append(card)

    return {
        "cards": filtered[:safe_limit],
        "counts": {
            "total": len(all_cards),
            "due": due_count,
            "mastered": mastered_count,
            "active": len(all_cards) - mastered_count,
        },
        "filter": mode,
    }


async def review_mistake_card(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    card_id: str,
    rating: str,
    spoken_text: str | None = None,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    clean_cid = _validate_uuid(card_id, "card_id")
    clean_rating = str(rating or "").strip().lower()
    if clean_rating not in VALID_MISTAKE_RATINGS:
        raise ValueError(f"rating must be one of {VALID_MISTAKE_RATINGS}.")

    get_resp = await client.get(
        f"{supabase_url}/rest/v1/comm_mistake_cards"
        f"?id=eq.{clean_cid}&user_id=eq.{clean_uid}&limit=1"
        f"&select=id,said_text,better_text,interval_days,review_count,lapses,status",
        headers=service_headers,
        timeout=15.0,
    )
    if get_resp.status_code != 200:
        raise RuntimeError(f"Could not fetch mistake card: {get_resp.text[:200]}")
    rows = get_resp.json() if get_resp.text.strip() else []
    if not rows:
        raise FileNotFoundError("Mistake card not found.")

    card = rows[0]
    cur_interval = int(card.get("interval_days") or 0)
    cur_reviews = int(card.get("review_count") or 0)
    cur_lapses = int(card.get("lapses") or 0)
    now = datetime.now(timezone.utc)

    if clean_rating == "again":
        new_interval = 0
        new_lapses = cur_lapses + 1
        new_status = "learning"
        due_at = now + timedelta(minutes=10)
    elif clean_rating == "good":
        new_lapses = cur_lapses
        if cur_interval <= 0:
            new_interval = 1
        elif cur_interval < 3:
            new_interval = 3
        elif cur_interval < 7:
            new_interval = 7
        else:
            new_interval = 14
        new_status = "mastered" if (new_interval >= 14 and cur_reviews + 1 >= 3) else "review"
        due_at = now + timedelta(days=new_interval)
    else:  # easy
        new_lapses = cur_lapses
        if cur_interval < 3:
            new_interval = 7
            new_status = "review"
        else:
            new_interval = 14
            new_status = "mastered"
        due_at = now + timedelta(days=new_interval)

    patch = {
        "interval_days": new_interval,
        "review_count": cur_reviews + 1,
        "lapses": new_lapses,
        "status": new_status,
        "due_at": due_at.isoformat(),
        "last_reviewed_at": now.isoformat(),
    }
    headers = {**service_headers, "Prefer": "return=representation"}
    upd_resp = await client.patch(
        f"{supabase_url}/rest/v1/comm_mistake_cards?id=eq.{clean_cid}&user_id=eq.{clean_uid}",
        headers=headers,
        json=patch,
        timeout=15.0,
    )
    if upd_resp.status_code not in (200, 204):
        raise RuntimeError(f"Could not update mistake card: {upd_resp.text[:200]}")
    updated_rows = upd_resp.json() if upd_resp.text.strip() else []
    updated_card = updated_rows[0] if updated_rows else {**card, **patch}

    # Best-effort activity log in comm_drill_attempts
    try:
        clean_spoken = " ".join(str(spoken_text or "").split())[:500]
        score_map = {"again": 35, "good": 80, "easy": 95}
        await client.post(
            f"{supabase_url}/rest/v1/comm_drill_attempts",
            headers=service_headers,
            json={
                "user_id": clean_uid,
                "drill_type": "mistake_review",
                "prompt_text": str(card.get("better_text") or "")[:300],
                "transcript": clean_spoken,
                "word_count": len(re.findall(r"[A-Za-z0-9']+", clean_spoken)),
                "score": score_map[clean_rating],
                "feedback_json": {"card_id": clean_cid, "rating": clean_rating},
            },
            timeout=10.0,
        )
    except Exception:
        pass

    return {"card": updated_card}


async def delete_mistake_card(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    card_id: str,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    clean_cid = _validate_uuid(card_id, "card_id")
    resp = await client.delete(
        f"{supabase_url}/rest/v1/comm_mistake_cards?id=eq.{clean_cid}&user_id=eq.{clean_uid}",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code not in (200, 204):
        raise RuntimeError(f"Could not delete mistake card: {resp.text[:200]}")
    return {"deleted": True, "id": clean_cid}


async def record_drill_attempt(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    drill_type: str,
    prompt_text: str = "",
    transcript: str = "",
    duration_sec: float | None = None,
    target_sec: float | None = None,
    accent_code: str | None = None,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    clean_type = str(drill_type or "").strip().lower()
    if clean_type not in VALID_DRILL_TYPES:
        raise ValueError(f"drill_type must be one of {VALID_DRILL_TYPES}.")

    clean_accent = None
    if accent_code is not None and str(accent_code).strip() != "":
        acc = str(accent_code).strip()
        if acc not in VALID_ACCENTS:
            raise ValueError(f"accent_code must be one of {VALID_ACCENTS}.")
        clean_accent = acc

    clean_prompt = " ".join(str(prompt_text or "").split())[:600]
    clean_transcript = " ".join(str(transcript or "").split())[:4000]

    safe_dur: float | None = None
    if duration_sec is not None:
        safe_dur = round(max(0.0, min(float(duration_sec), 1800.0)), 2)

    metrics = analyze_speech_metrics(clean_transcript, safe_dur)

    score: int | None = None
    feedback: dict = {
        "scoring": "heuristic",
        "fillers_found": metrics.get("fillers_found") or [],
    }
    if clean_type in ("jam_60s", "fluency_432"):
        score, feedback = _score_fluency_drill(clean_type, metrics, safe_dur, target_sec)

    row = {
        "user_id": clean_uid,
        "drill_type": clean_type,
        "accent_code": clean_accent,
        "prompt_text": clean_prompt,
        "transcript": clean_transcript,
        "duration_sec": safe_dur,
        "word_count": int(metrics["word_count"]),
        "wpm": metrics["wpm"],
        "filler_count": int(metrics["filler_count"]),
        "score": score,
        "feedback_json": feedback,
    }
    headers = {**service_headers, "Prefer": "return=representation"}
    resp = await client.post(
        f"{supabase_url}/rest/v1/comm_drill_attempts",
        headers=headers,
        json=row,
        timeout=15.0,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Could not save drill attempt: {resp.text[:220]}")
    saved = resp.json() if resp.text.strip() else []
    attempt = saved[0] if isinstance(saved, list) and saved else row
    return {"attempt": attempt}


async def list_drill_attempts(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    drill_type: str | None = None,
    limit: int = 20,
) -> dict:
    clean_uid = _validate_uuid(user_id, "user_id")
    safe_limit = max(1, min(int(limit), 60))
    type_clause = ""
    if drill_type and str(drill_type).strip():
        dt = str(drill_type).strip().lower()
        if dt not in VALID_DRILL_TYPES:
            raise ValueError(f"drill_type must be one of {VALID_DRILL_TYPES}.")
        type_clause = f"&drill_type=eq.{dt}"

    resp = await client.get(
        f"{supabase_url}/rest/v1/comm_drill_attempts"
        f"?user_id=eq.{clean_uid}{type_clause}&order=created_at.desc&limit={safe_limit}"
        f"&select=id,drill_type,accent_code,prompt_text,transcript,duration_sec,"
        f"word_count,wpm,filler_count,score,feedback_json,created_at",
        headers=service_headers,
        timeout=15.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Could not load drill attempts: {resp.text[:200]}")
    rows = resp.json() if resp.text.strip() else []
    return {"attempts": rows if isinstance(rows, list) else []}
