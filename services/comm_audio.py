from __future__ import annotations

import base64
import json
import os
import re

import httpx

from services.communication import analyze_speech_metrics

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
VALID_ACCENTS = ("en-IN", "en-US", "en-GB", "en-AU")
ALLOWED_MIME_PREFIXES = (
    "audio/webm",
    "audio/mp4",
    "audio/m4a",
    "audio/ogg",
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/aac",
)
MAX_AUDIO_BYTES = 6 * 1024 * 1024  # ~6 MB cap (~30-60s compressed audio)


def _normalize_mime(raw: str | None) -> str:
    clean = (raw or "audio/webm").split(";")[0].strip().lower()
    if clean == "audio/x-wav":
        return "audio/wav"
    if clean == "audio/m4a":
        return "audio/mp4"
    if clean not in ALLOWED_MIME_PREFIXES:
        return "audio/webm"
    return clean


def _extract_json(raw_text: str) -> dict | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


async def evaluate_shadow_audio(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    user_id: str,
    audio_b64: str,
    mime_type: str = "audio/webm",
    target_text: str = "",
    accent_code: str | None = "en-IN",
    duration_sec: float | None = None,
    user_gemini_key: str | None = None,
) -> dict:
    clean_uid = str(user_id or "").strip()
    if not _UUID_RE.match(clean_uid):
        raise ValueError("Invalid user_id.")

    clean_b64 = (audio_b64 or "").strip()
    if "," in clean_b64 and clean_b64.startswith("data:"):
        clean_b64 = clean_b64.split(",", 1)[1].strip()
    if not clean_b64:
        raise ValueError("No audio data received.")

    try:
        raw_bytes = base64.b64decode(clean_b64, validate=True)
    except Exception:
        raise ValueError("Invalid base64 audio payload.")

    if len(raw_bytes) < 512:
        raise ValueError("Recording is too short. Speak for at least 3 seconds.")
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio file is too large. Keep recordings under 30 seconds.")

    clean_mime = _normalize_mime(mime_type)
    clean_target = " ".join(str(target_text or "").split())[:600]
    clean_accent = str(accent_code or "en-IN").strip()
    if clean_accent not in VALID_ACCENTS:
        clean_accent = "en-IN"

    api_key = (user_gemini_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured on the server. Add it in Render env vars or enter your free Gemini key in Settings."
        )

    model = os.getenv("GEMINI_AUDIO_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    prompt = (
        "You are a STRICT, exacting English pronunciation examiner (IELTS Band 8-9 / accent-clarity standard).\n"
        f"Target accent/clarity reference: {clean_accent}.\n"
    )
    if clean_target:
        prompt += f'Target sentence to match verbatim: "{clean_target}"\n'
    prompt += (
        "Do NOT inflate scores to be polite. Most learners should score between 45 and 80 unless articulation, stress, and endings are genuinely crisp.\n"
        "Grade strictly on:\n"
        "1. Word Accuracy & Endings (-ed, -s, -t, -d, final consonants, skipped/substituted/misread words): subtract 5-15 points per clear error.\n"
        "2. Phonemes & Vowel/Consonant Clarity (v/w, th/t/d, r/l, short vs long vowels, consonant clusters).\n"
        "3. Word Stress & Syllable Timing (penalize flat or misplaced syllable stress).\n"
        "4. Intonation, Pausing & Fluency (penalize unnatural hesitations, rushed endings, or monotone delivery).\n"
        "Return ONLY a JSON object with this exact schema:\n"
        "{\n"
        '  "transcript": "exact words you actually heard (do NOT auto-correct to the target)",\n'
        '  "pronunciation_score": 0-100 integer (strict overall weighted score),\n'
        '  "accuracy_score": 0-100 integer (phonemes, endings, exact match to target),\n'
        '  "stress_score": 0-100 integer (word stress & syllable clarity),\n'
        '  "fluency_score": 0-100 integer (pacing, pausing, intonation),\n'
        '  "clarity_summary": "1 blunt, constructive sentence naming the biggest issue to fix",\n'
        '  "mispronounced_words": [{"word": "string", "heard": "exact sound/word heard", "tip": "exact mouth/tongue/stress fix"}],\n'
        '  "stress_tips": ["up to 3 strict word-stress corrections, e.g. DE-vel-op -> de-VEL-op"],\n'
        '  "intonation_tip": "1 direct sentence on pausing, rhythm, or pitch drop/rise"\n'
        "}\n"
        "If audio is silent or unintelligible, return 0 for all scores and empty lists."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": clean_mime,
                            "data": clean_b64,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    resp = await client.post(url, json=body, timeout=45.0)
    if resp.status_code != 200:
        raise RuntimeError(f"Audio evaluation failed ({resp.status_code}): {resp.text[:240]}")

    payload = resp.json()
    raw_text = ""
    candidates = payload.get("candidates") or []
    if candidates:
        parts = ((candidates[0].get("content") or {}).get("parts") or [])
        raw_text = "".join(str(p.get("text") or "") for p in parts)

    parsed = _extract_json(raw_text)
    if not parsed:
        raise RuntimeError("Could not parse pronunciation feedback from Gemini.")

    transcript = " ".join(str(parsed.get("transcript") or "").split())[:2000]
    raw_score = parsed.get("pronunciation_score")
    score = int(max(0, min(100, round(float(raw_score))))) if isinstance(raw_score, (int, float)) else 0
    clarity_summary = " ".join(str(parsed.get("clarity_summary") or "").split())[:280]
    intonation_tip = " ".join(str(parsed.get("intonation_tip") or "").split())[:280]

    mispronounced: list[dict] = []
    for item in (parsed.get("mispronounced_words") or [])[:6]:
        if not isinstance(item, dict):
            continue
        w = " ".join(str(item.get("word") or "").split())[:60]
        if not w:
            continue
        mispronounced.append(
            {
                "word": w,
                "heard": " ".join(str(item.get("heard") or "").split())[:60],
                "tip": " ".join(str(item.get("tip") or "").split())[:180],
            }
        )

    stress_tips = [
        " ".join(str(s).split())[:160]
        for s in (parsed.get("stress_tips") or [])[:3]
        if str(s).strip()
    ]

    safe_dur: float | None = None
    if isinstance(duration_sec, (int, float)) and 0 < duration_sec <= 600:
        safe_dur = round(float(duration_sec), 2)

    metrics = analyze_speech_metrics(transcript, safe_dur)
    feedback_json = {
        "scoring": "gemini_audio",
        "clarity_summary": clarity_summary,
        "mispronounced_words": mispronounced,
        "stress_tips": stress_tips,
        "intonation_tip": intonation_tip,
        "fillers_found": metrics.get("fillers_found") or [],
    }

    row = {
        "user_id": clean_uid,
        "drill_type": "shadow_audio",
        "accent_code": clean_accent,
        "prompt_text": clean_target,
        "transcript": transcript,
        "duration_sec": safe_dur,
        "word_count": int(metrics["word_count"]),
        "wpm": metrics["wpm"],
        "filler_count": int(metrics["filler_count"]),
        "score": score,
        "feedback_json": feedback_json,
    }
    try:
        await client.post(
            f"{supabase_url}/rest/v1/comm_drill_attempts",
            headers={**service_headers, "Prefer": "return=minimal"},
            json=row,
            timeout=12.0,
        )
    except Exception:
        pass

    def _clamp_score(val: object, fallback: int) -> int:
        if isinstance(val, (int, float)):
            return int(max(0, min(100, round(float(val)))))
        return fallback

    accuracy_score = _clamp_score(parsed.get("accuracy_score"), score)
    stress_score = _clamp_score(parsed.get("stress_score"), score)
    fluency_score = _clamp_score(parsed.get("fluency_score"), score)

    return {
        "score": score,
        "accuracy_score": accuracy_score,
        "stress_score": stress_score,
        "fluency_score": fluency_score,
        "transcript": transcript,
        "word_count": int(metrics["word_count"]),
        "wpm": metrics["wpm"],
        "filler_count": int(metrics["filler_count"]),
        "clarity_summary": clarity_summary,
        "mispronounced_words": mispronounced,
        "stress_tips": stress_tips,
        "intonation_tip": intonation_tip,
        "fillers_found": metrics.get("fillers_found") or [],
    }
