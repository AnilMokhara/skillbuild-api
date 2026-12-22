from datetime import datetime, timezone
import json
import re
import httpx
from services.ai_router import route_chat

SAFE_ID_RE = re.compile(r"^[0-9a-fA-F-]+$")
R23_TOKEN_RE = re.compile(r"\bR23\b", re.IGNORECASE)
VALID_PRIORITIES = ("High", "Medium", "Low")

MANAGER_SYSTEM_PROMPT = """You are the automated Quality & Syllabus Manager for SkillBuild, a Computer Science & B.Tech study platform.
Review the provided topic note and MCQs strictly for:
1. Factual accuracy and conceptual clarity for CS/B.Tech students.
2. Clean syllabus-neutral wording (remove university/regulation-specific tags like "R23" or "JNTUK" if present).
3. MCQ integrity: every quiz must have exactly 4 distinct non-empty options, a valid correct_index (0, 1, 2, or 3) that truly matches the correct answer, and a concise accurate explanation.

Respond ONLY with valid JSON matching this exact schema:
{
  "decision": "approve" | "edit_and_approve" | "escalate",
  "change_summary": "Concise 1-sentence summary of what you verified or fixed.",
  "issues": ["List of specific issues found, or empty list"],
  "updated_note": {
    "definition": "string",
    "key_points": ["string", "string"],
    "worked_example": "string or null",
    "exam_priority": "High" | "Medium" | "Low"
  },
  "updated_quizzes": [
    {
      "id": "existing quiz id",
      "question": "string",
      "options": ["opt A", "opt B", "opt C", "opt D"],
      "correct_index": 0,
      "explanation": "string"
    }
  ]
}

Rules:
- Use "approve" if the existing note and quizzes are already accurate and clean.
- Use "edit_and_approve" if you fixed minor wording, R23 tags, explanations, or quiz errors, and return the complete cleaned updated_note and updated_quizzes.
- Use "escalate" ONLY if the topic note is completely missing, off-topic, or has severe contradictions you cannot safely fix.
"""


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


def _validate_topic_content(note: dict | None, quizzes: list[dict]) -> list[str]:
    errors: list[str] = []
    if not note:
        errors.append("Missing topic note")
    else:
        definition = str(note.get("definition") or "").strip()
        key_points = note.get("key_points")
        worked = str(note.get("worked_example") or "")
        if len(definition) < 20:
            errors.append("Note definition is empty or too short")
        if not isinstance(key_points, list) or len([p for p in key_points if str(p).strip()]) < 2:
            errors.append("Note must include at least 2 key points")
        if R23_TOKEN_RE.search(definition) or R23_TOKEN_RE.search(worked) or any(
            R23_TOKEN_RE.search(str(p)) for p in (key_points or [])
        ):
            errors.append("Note contains leftover R23 regulation label")

    if not quizzes:
        errors.append("Topic has no quizzes")
    else:
        for idx, q in enumerate(quizzes, start=1):
            question = str(q.get("question") or "").strip()
            options = q.get("options")
            correct_index = q.get("correct_index")
            explanation = str(q.get("explanation") or "").strip()
            if len(question) < 8:
                errors.append(f"Quiz #{idx} question is empty or too short")
            if not isinstance(options, list) or len(options) != 4 or any(not str(o).strip() for o in options):
                errors.append(f"Quiz #{idx} must have 4 non-empty options")
            if not isinstance(correct_index, int) or correct_index not in (0, 1, 2, 3):
                errors.append(f"Quiz #{idx} has invalid correct_index")
            if len(explanation) < 5:
                errors.append(f"Quiz #{idx} explanation is missing")
            joined = " ".join([question, explanation, *(str(o) for o in (options or []))])
            if R23_TOKEN_RE.search(joined):
                errors.append(f"Quiz #{idx} contains leftover R23 regulation label")
    return errors


async def _insert_review_log(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    row: dict,
) -> dict | None:
    try:
        resp = await client.post(
            f"{supabase_url}/rest/v1/ai_review_logs",
            headers={
                **service_headers,
                "Content-Type": "application/json",
                "Prefer": "return=representation",
            },
            json=row,
            timeout=12.0,
        )
        if resp.status_code in (200, 201):
            data = resp.json()
            return data[0] if isinstance(data, list) and data else row
    except Exception:
        pass
    return None


async def list_ai_review_logs(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    limit: int = 30,
) -> list[dict]:
    safe_limit = max(1, min(limit, 100))
    try:
        resp = await client.get(
            f"{supabase_url}/rest/v1/ai_review_logs"
            f"?order=created_at.desc&limit={safe_limit}"
            f"&select=id,topic_id,topic_name,subject_code,action,reviewer_model,change_summary,issues,rolled_back,created_at",
            headers=service_headers,
            timeout=12.0,
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return []


async def run_ai_manager_review(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    reviewer_user_id: str | None = None,
    max_topics: int = 8,
    topic_id: str | None = None,
) -> dict:
    """Automatically reviews draft topics using AI + deterministic Python checks, edits if needed, and approves or escalates."""
    safe_limit = max(1, min(max_topics, 20))

    subjects = (await client.get(f"{supabase_url}/rest/v1/subjects?select=id,code,name,title", headers=service_headers)).json()
    units = (await client.get(f"{supabase_url}/rest/v1/units?select=id,subject_id,title,name", headers=service_headers)).json()
    topics = (await client.get(f"{supabase_url}/rest/v1/topics?select=id,unit_id,name,title", headers=service_headers)).json()
    notes = (await client.get(f"{supabase_url}/rest/v1/topic_notes?select=*", headers=service_headers)).json()
    quizzes = (await client.get(f"{supabase_url}/rest/v1/topic_quizzes?select=*", headers=service_headers)).json()

    subj_map = {str(s["id"]): s for s in subjects}
    unit_map = {str(u["id"]): u for u in units}
    note_map = {str(n["topic_id"]): n for n in notes}
    quiz_map: dict[str, list[dict]] = {}
    for q in quizzes:
        quiz_map.setdefault(str(q["topic_id"]), []).append(q)

    candidates = []
    for t in topics:
        tid = str(t["id"])
        if topic_id and tid != topic_id:
            continue
        note = note_map.get(tid)
        t_quizzes = quiz_map.get(tid, [])
        is_approved = (
            bool(note)
            and note.get("status") == "approved"
            and len(t_quizzes) > 0
            and all(q.get("status") == "approved" for q in t_quizzes)
        )
        if not topic_id and is_approved:
            continue
        u = unit_map.get(str(t.get("unit_id")), {})
        s = subj_map.get(str(u.get("subject_id")), {})
        candidates.append(
            {
                "topic_id": tid,
                "topic_name": str(t.get("name") or t.get("title") or tid),
                "subject_code": str(s.get("code") or ""),
                "subject_name": str(s.get("name") or s.get("title") or ""),
                "note": note,
                "quizzes": t_quizzes,
            }
        )

    batch = candidates[:safe_limit]
    summary = {
        "reviewed": 0,
        "approved": 0,
        "edited_and_approved": 0,
        "escalated": 0,
        "remaining_drafts": max(0, len(candidates) - len(batch)),
        "results": [],
    }

    patch_headers = {
        **service_headers,
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

    for item in batch:
        tid = item["topic_id"]
        note = item["note"]
        t_quizzes = item["quizzes"]
        summary["reviewed"] += 1

        prev_note_snap = (
            {
                "definition": note.get("definition"),
                "key_points": note.get("key_points"),
                "worked_example": note.get("worked_example"),
                "exam_priority": note.get("exam_priority"),
                "status": note.get("status") or "draft",
            }
            if note
            else None
        )
        prev_quiz_snaps = [
            {
                "id": str(q["id"]),
                "question": q.get("question"),
                "options": q.get("options"),
                "correct_index": q.get("correct_index"),
                "explanation": q.get("explanation"),
                "status": q.get("status") or "draft",
            }
            for q in t_quizzes
        ]

        # If note or quizzes are completely missing, escalate immediately without wasting an AI call
        if not note or not t_quizzes:
            missing_issues = _validate_topic_content(note, t_quizzes)
            log_row = {
                "topic_id": tid,
                "topic_name": item["topic_name"],
                "subject_code": item["subject_code"],
                "action": "escalated",
                "reviewer_model": "python_validator",
                "change_summary": "Escalated: missing required note or quiz data.",
                "issues": missing_issues,
                "previous_note": prev_note_snap,
                "previous_quizzes": prev_quiz_snaps,
            }
            await _insert_review_log(client, supabase_url, service_headers, log_row)
            summary["escalated"] += 1
            summary["results"].append({"topic_id": tid, "topic_name": item["topic_name"], "action": "escalated", "issues": missing_issues})
            continue

        user_prompt = json.dumps(
            {
                "subject": f"{item['subject_code']} {item['subject_name']}".strip(),
                "topic_name": item["topic_name"],
                "note": {
                    "definition": note.get("definition"),
                    "key_points": note.get("key_points"),
                    "worked_example": note.get("worked_example"),
                    "exam_priority": note.get("exam_priority"),
                },
                "quizzes": [
                    {
                        "id": str(q["id"]),
                        "question": q.get("question"),
                        "options": q.get("options"),
                        "correct_index": q.get("correct_index"),
                        "explanation": q.get("explanation"),
                    }
                    for q in t_quizzes
                ],
            },
            ensure_ascii=False,
        )

        try:
            routed = await route_chat(
                client,
                task="bulk",
                system_prompt=MANAGER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=2000,
                json_mode=True,
                skip_scrub=True,
            )
            reviewer_model = f"{routed['provider']}/{routed['model']}"
            parsed = _extract_json_obj(routed["answer"])
        except Exception as exc:
            parsed = None
            reviewer_model = "ai_router_error"
            parse_err = str(exc)[:180]
        else:
            parse_err = "AI Manager returned invalid JSON"

        if not parsed:
            log_row = {
                "topic_id": tid,
                "topic_name": item["topic_name"],
                "subject_code": item["subject_code"],
                "action": "escalated",
                "reviewer_model": reviewer_model,
                "change_summary": f"Escalated: {parse_err}",
                "issues": [parse_err],
                "previous_note": prev_note_snap,
                "previous_quizzes": prev_quiz_snaps,
            }
            await _insert_review_log(client, supabase_url, service_headers, log_row)
            summary["escalated"] += 1
            summary["results"].append({"topic_id": tid, "topic_name": item["topic_name"], "action": "escalated"})
            continue

        decision = str(parsed.get("decision") or "escalate").strip().lower()
        change_summary = str(parsed.get("change_summary") or "").strip()[:300]
        issues = parsed.get("issues") if isinstance(parsed.get("issues"), list) else []
        issues = [str(x)[:200] for x in issues][:10]

        if decision == "edit_and_approve":
            cand_note = parsed.get("updated_note") if isinstance(parsed.get("updated_note"), dict) else prev_note_snap
            cand_quizzes = parsed.get("updated_quizzes") if isinstance(parsed.get("updated_quizzes"), list) else prev_quiz_snaps
            val_errors = _validate_topic_content(cand_note, cand_quizzes)
            if val_errors:
                decision = "escalate"
                issues = list(dict.fromkeys(issues + val_errors))
                change_summary = "Escalated after AI edit failed schema validation."
            else:
                priority = str(cand_note.get("exam_priority") or note.get("exam_priority") or "High")
                if priority not in VALID_PRIORITIES:
                    priority = "High"
                await client.patch(
                    f"{supabase_url}/rest/v1/topic_notes?topic_id=eq.{tid}",
                    headers=patch_headers,
                    json={
                        "definition": str(cand_note["definition"]).strip(),
                        "key_points": [str(p).strip() for p in cand_note["key_points"] if str(p).strip()],
                        "worked_example": cand_note.get("worked_example"),
                        "exam_priority": priority,
                    },
                )
                valid_qids = {str(q["id"]) for q in t_quizzes}
                for q in cand_quizzes:
                    qid = str(q.get("id") or "")
                    if qid in valid_qids:
                        await client.patch(
                            f"{supabase_url}/rest/v1/topic_quizzes?id=eq.{qid}",
                            headers=patch_headers,
                            json={
                                "question": str(q["question"]).strip(),
                                "options": [str(o).strip() for o in q["options"]],
                                "correct_index": int(q["correct_index"]),
                                "explanation": str(q["explanation"]).strip(),
                            },
                        )

        elif decision == "approve":
            val_errors = _validate_topic_content(note, t_quizzes)
            if val_errors:
                decision = "escalate"
                issues = list(dict.fromkeys(issues + val_errors))
                change_summary = "Escalated: existing draft failed deterministic validation checks."

        if decision in ("approve", "edit_and_approve"):
            now_iso = datetime.now(timezone.utc).isoformat()
            approval_patch: dict[str, object] = {
                "status": "approved",
                "approved_at": now_iso,
            }
            if reviewer_user_id:
                approval_patch["approved_by"] = reviewer_user_id

            n_res = await client.patch(
                f"{supabase_url}/rest/v1/topic_notes?topic_id=eq.{tid}",
                headers=patch_headers,
                json=approval_patch,
            )
            q_res = await client.patch(
                f"{supabase_url}/rest/v1/topic_quizzes?topic_id=eq.{tid}",
                headers=patch_headers,
                json=approval_patch,
            )
            if n_res.status_code not in (200, 201) or q_res.status_code not in (200, 201):
                action = "escalated"
                issues.append("Database approval patch failed")
                summary["escalated"] += 1
            else:
                action = "edited_and_approved" if decision == "edit_and_approve" else "approved"
                summary[action] += 1
        else:
            action = "escalated"
            summary["escalated"] += 1

        log_row = {
            "topic_id": tid,
            "topic_name": item["topic_name"],
            "subject_code": item["subject_code"],
            "action": action,
            "reviewer_model": reviewer_model,
            "change_summary": change_summary or f"AI Manager marked topic as {action}.",
            "issues": issues,
            "previous_note": prev_note_snap,
            "previous_quizzes": prev_quiz_snaps,
        }
        await _insert_review_log(client, supabase_url, service_headers, log_row)
        summary["results"].append(
            {
                "topic_id": tid,
                "topic_name": item["topic_name"],
                "action": action,
                "change_summary": log_row["change_summary"],
            }
        )

    return summary


async def rollback_ai_review(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    log_id: str,
) -> dict:
    """Restores a topic's note and quizzes to their pre-AI-Manager snapshot."""
    clean_id = str(log_id).strip()
    if not clean_id or len(clean_id) > 64 or not SAFE_ID_RE.match(clean_id):
        raise ValueError("Invalid log_id")

    resp = await client.get(
        f"{supabase_url}/rest/v1/ai_review_logs?id=eq.{clean_id}&select=*",
        headers=service_headers,
        timeout=10.0,
    )
    if resp.status_code != 200 or not resp.json():
        raise LookupError("AI review log entry not found")

    entry = resp.json()[0]
    if entry.get("rolled_back"):
        return {"ok": True, "already_rolled_back": True, "topic_id": entry.get("topic_id")}

    tid = str(entry["topic_id"])
    patch_headers = {**service_headers, "Content-Type": "application/json"}

    prev_note = entry.get("previous_note")
    if isinstance(prev_note, dict):
        await client.patch(
            f"{supabase_url}/rest/v1/topic_notes?topic_id=eq.{tid}",
            headers=patch_headers,
            json={
                "definition": prev_note.get("definition"),
                "key_points": prev_note.get("key_points"),
                "worked_example": prev_note.get("worked_example"),
                "exam_priority": prev_note.get("exam_priority"),
                "status": prev_note.get("status") or "draft",
            },
        )

    prev_quizzes = entry.get("previous_quizzes")
    if isinstance(prev_quizzes, list):
        for q in prev_quizzes:
            qid = str(q.get("id") or "")
            if qid:
                await client.patch(
                    f"{supabase_url}/rest/v1/topic_quizzes?id=eq.{qid}",
                    headers=patch_headers,
                    json={
                        "question": q.get("question"),
                        "options": q.get("options"),
                        "correct_index": q.get("correct_index"),
                        "explanation": q.get("explanation"),
                        "status": q.get("status") or "draft",
                    },
                )

    await client.patch(
        f"{supabase_url}/rest/v1/ai_review_logs?id=eq.{clean_id}",
        headers=patch_headers,
        json={"rolled_back": True},
    )
    return {"ok": True, "rolled_back_log_id": clean_id, "topic_id": tid}
