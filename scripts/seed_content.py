import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
import httpx

API_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(API_DIR))

from services.ai_router import route_chat

OPEN_REFERENCES = {
    "23CS03": [
        "CMU 15-445/645 Intro to Database Systems (open lecture notes)",
        "Stanford CS145 Database Systems open courseware",
        "JNTUK R23 B.Tech CSE (AI & ML) DBMS Syllabus",
    ],
    "23AM01": [
        "Stanford CS229 Machine Learning open notes",
        "MIT 6.036 / 6.390 Introduction to Machine Learning open materials",
        "JNTUK R23 B.Tech CSE (AI & ML) Machine Learning Syllabus",
    ],
}


def load_env(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_syllabus_excerpt(path_str: str) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.exists():
        print(f"[WARN] Syllabus file not found: {p}")
        return ""
    if p.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
            return text[:10000]
        except Exception as exc:
            print(f"[WARN] Could not read PDF ({exc}); continuing without syllabus excerpt.")
            return ""
    return p.read_text(encoding="utf-8", errors="ignore")[:10000]


def parse_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]

    # Escape stray invalid backslashes (e.g., \sqrt, \sum) before JSON parsing
    cleaned = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cleaned)
    data = json.loads(cleaned, strict=False)

    if not isinstance(data.get("definition"), str) or len(data["definition"].strip()) < 20:
        raise ValueError("Invalid or too-short definition")
    key_points = data.get("key_points")
    if not isinstance(key_points, list) or len(key_points) < 3:
        raise ValueError("key_points must be a list of at least 3 items")
    data["key_points"] = [str(p).strip() for p in key_points if str(p).strip()][:6]

    priority = str(data.get("exam_priority", "High")).strip().title()
    if priority not in ("High", "Medium", "Low"):
        priority = "High"
    data["exam_priority"] = priority

    valid_quizzes = []
    for q in data.get("quizzes", []):
        if not isinstance(q, dict):
            continue
        opts = q.get("options")
        if not isinstance(opts, list) or len(opts) != 4:
            continue
        try:
            idx = int(q["correct_index"])
        except Exception:
            continue
        if idx not in (0, 1, 2, 3):
            continue
        valid_quizzes.append(
            {
                "question": str(q["question"]).strip(),
                "options": [str(o).strip() for o in opts],
                "correct_index": idx,
                "explanation": str(q.get("explanation", "")).strip(),
            }
        )
    if not valid_quizzes:
        raise ValueError("No valid 4-option MCQs returned")
    data["quizzes"] = valid_quizzes[:3]
    return data


async def generate_with_retry(
    client: httpx.AsyncClient,
    system_prompt: str,
    user_prompt: str,
    retries: int = 2,
) -> tuple[dict, dict]:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            routed = await route_chat(
                client,
                task="bulk",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=4096,
                json_mode=True,
                skip_scrub=True,
            )
            pack = parse_json_payload(routed["answer"])
            return routed, pack
        except Exception as exc:
            last_exc = exc
            if attempt <= retries:
                print(f"  [RETRY {attempt}/{retries}] Parse/gen issue: {str(exc)[:90]}")
                await asyncio.sleep(1.5)
    raise RuntimeError(str(last_exc))


async def seed(args: argparse.Namespace) -> None:
    load_env(API_DIR / ".env")
    sb_url = os.environ["SUPABASE_URL"].rstrip("/")
    sb_secret = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or ""
    if not sb_secret:
        raise RuntimeError("Missing SUPABASE_SECRET_KEY in api/.env")

    headers = {
        "apikey": sb_secret,
        "Authorization": f"Bearer {sb_secret}",
        "Content-Type": "application/json",
    }
    syllabus_excerpt = load_syllabus_excerpt(args.syllabus_file)
    row_status = "approved" if args.auto_approve else "draft"

    async with httpx.AsyncClient(timeout=60.0) as client:
        subjects = (await client.get(f"{sb_url}/rest/v1/subjects?select=*", headers=headers)).json()
        units = (await client.get(f"{sb_url}/rest/v1/units?select=*", headers=headers)).json()
        topics = (await client.get(f"{sb_url}/rest/v1/topics?select=*", headers=headers)).json()
        existing_notes = (
            await client.get(f"{sb_url}/rest/v1/topic_notes?select=topic_id", headers=headers)
        ).json()
        existing_quizzes = (
            await client.get(f"{sb_url}/rest/v1/topic_quizzes?select=topic_id", headers=headers)
        ).json()

        subj_by_id = {str(s["id"]): s for s in subjects}
        unit_by_id = {str(u["id"]): u for u in units}
        noted_ids = {str(n["topic_id"]) for n in existing_notes}
        quizzed_ids = {str(q["topic_id"]) for q in existing_quizzes}

        processed = 0
        failed = 0
        skipped = 0

        for topic in topics:
            topic_id = str(topic["id"])
            if topic_id in noted_ids and topic_id in quizzed_ids and not args.force:
                skipped += 1
                continue

            unit = unit_by_id.get(str(topic.get("unit_id")), {})
            subj = subj_by_id.get(str(unit.get("subject_id")), {})
            subj_code = str(subj.get("code", ""))
            if args.subject_code and subj_code.upper() != args.subject_code.upper():
                continue

            topic_name = str(topic.get("name") or topic.get("title") or topic_id)
            unit_title = str(unit.get("title") or unit.get("name") or "Unit")
            subj_name = str(subj.get("name") or subj.get("title") or subj_code)
            refs = OPEN_REFERENCES.get(
                subj_code, ["Open university CS/AI lecture notes", "JNTUK R23 Syllabus"]
            )

            print(f"[GEN] {subj_code} | {unit_title} | {topic_name}")

            system_prompt = (
                "You are an expert B.Tech CSE (AI & ML) JNTUK R23 professor creating concise, "
                "technically accurate university exam notes and MCQs. Return STRICT valid RFC 8259 JSON only. "
                "CRITICAL JSON RULES: Write all math in plain ASCII text (e.g., sqrt(x), sum, x^2, d(p,q)) "
                "and NEVER use LaTeX backslashes like \\sqrt, \\frac, or \\sum. "
                "Keep worked_example concise (3-5 lines) using \\n for line breaks, with no raw newlines or unescaped quotes."
            )
            user_prompt = f"""Create study notes and 3 conceptual MCQs for:
Subject: {subj_name} ({subj_code})
Unit: {unit_title}
Topic: {topic_name}
Reference frameworks: {", ".join(refs)}
Syllabus excerpt (if provided):
{syllabus_excerpt or "None provided"}

Return STRICT JSON matching this exact schema:
{{
  "definition": "2-3 sentence exam-ready definition.",
  "key_points": ["bullet 1", "bullet 2", "bullet 3", "bullet 4", "bullet 5"],
  "worked_example": "Concise step-by-step numerical, SQL, or conceptual worked example in plain text.",
  "exam_priority": "High",
  "quizzes": [
    {{
      "question": "Clear university-level MCQ question?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "explanation": "1-2 sentence explanation of why the correct option is right."
    }}
  ]
}}"""

            try:
                routed, pack = await generate_with_retry(client, system_prompt, user_prompt, retries=2)
            except Exception as exc:
                failed += 1
                print(f"  [FAIL] Generation/parse error after retries: {exc}")
                continue

            if topic_id not in noted_ids or args.force:
                note_payload = {
                    "topic_id": topic_id,
                    "definition": pack["definition"],
                    "key_points": pack["key_points"],
                    "worked_example": pack.get("worked_example"),
                    "exam_priority": pack["exam_priority"],
                    "status": row_status,
                    "source_refs": refs,
                }
                note_resp = await client.post(
                    f"{sb_url}/rest/v1/topic_notes?on_conflict=topic_id",
                    headers={**headers, "Prefer": "resolution=merge-duplicates"},
                    json=note_payload,
                )
                if note_resp.status_code not in (200, 201):
                    failed += 1
                    print(f"  [FAIL] Notes DB write ({note_resp.status_code}): {note_resp.text[:200]}")
                    continue

            if topic_id not in quizzed_ids or args.force:
                if args.force:
                    await client.delete(
                        f"{sb_url}/rest/v1/topic_quizzes?topic_id=eq.{topic_id}",
                        headers=headers,
                    )
                quiz_rows = [
                    {
                        "topic_id": topic_id,
                        "question": q["question"],
                        "options": q["options"],
                        "correct_index": q["correct_index"],
                        "explanation": q["explanation"],
                        "status": row_status,
                    }
                    for q in pack["quizzes"]
                ]
                quiz_resp = await client.post(
                    f"{sb_url}/rest/v1/topic_quizzes",
                    headers=headers,
                    json=quiz_rows,
                )
                if quiz_resp.status_code not in (200, 201):
                    failed += 1
                    print(f"  [FAIL] Quiz DB write ({quiz_resp.status_code}): {quiz_resp.text[:200]}")
                    continue

            processed += 1
            print(
                f"  [OK] Saved ({row_status}) via {routed['provider']}/{routed['model']} "
                f"| {len(pack['key_points'])} points, {len(pack['quizzes'])} MCQs"
            )

            if args.limit and processed >= args.limit:
                break
            await asyncio.sleep(args.sleep)

        print(f"\nDone. Seeded {processed} topic(s), skipped {skipped} already-complete, {failed} failure(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-seed R23 topic_notes & topic_quizzes")
    parser.add_argument("--subject-code", default="", help="Optional filter e.g. 23CS03 or 23AM01")
    parser.add_argument("--syllabus-file", default="", help="Optional local .txt/.md/.pdf syllabus")
    parser.add_argument("--limit", type=int, default=0, help="Max topics to generate (0 = all)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing notes & quizzes")
    parser.add_argument("--auto-approve", action="store_true", help="Mark rows approved immediately")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds between calls")
    asyncio.run(seed(parser.parse_args()))


if __name__ == "__main__":
    main()
