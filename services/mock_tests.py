import random
import uuid
import httpx


def _validate_uuid(value: str, field_name: str) -> str:
    try:
        return str(uuid.UUID(str(value).strip()))
    except Exception as exc:
        raise ValueError(f"Invalid UUID for {field_name}") from exc


async def generate_mock_test(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    subject_id: str,
    unit_id: str | None = None,
    limit: int = 15,
    is_admin: bool = False,
) -> dict:
    clean_subject_id = _validate_uuid(subject_id, "subject_id")
    clean_unit_id = _validate_uuid(unit_id, "unit_id") if unit_id else None
    safe_limit = max(3, min(limit, 30))

    # 1. Load subject & matching units
    subj_resp = await client.get(
        f"{supabase_url}/rest/v1/subjects?id=eq.{clean_subject_id}&select=*",
        headers=service_headers,
    )
    subj_rows = subj_resp.json() if subj_resp.status_code == 200 else []
    if not subj_rows:
        raise LookupError("Subject not found")
    subject = subj_rows[0]

    unit_query = f"subject_id=eq.{clean_subject_id}&select=*"
    if clean_unit_id:
        unit_query += f"&id=eq.{clean_unit_id}"

    units_resp = await client.get(
        f"{supabase_url}/rest/v1/units?{unit_query}",
        headers=service_headers,
    )
    units = units_resp.json() if units_resp.status_code == 200 else []
    if not units:
        return {
            "subject": subject,
            "unit_id": clean_unit_id,
            "recommended_seconds": 0,
            "questions": [],
        }

    unit_map = {str(u["id"]): u for u in units}
    unit_ids_csv = ",".join(unit_map.keys())

    # 2. Load topics belonging to those units
    topics_resp = await client.get(
        f"{supabase_url}/rest/v1/topics?unit_id=in.({unit_ids_csv})&select=*",
        headers=service_headers,
    )
    topics = topics_resp.json() if topics_resp.status_code == 200 else []
    if not topics:
        return {
            "subject": subject,
            "unit_id": clean_unit_id,
            "recommended_seconds": 0,
            "questions": [],
        }

    topic_map = {str(t["id"]): t for t in topics}
    topic_ids_csv = ",".join(topic_map.keys())

    # 3. Load approved MCQs (admins can preview drafts too)
    status_filter = "" if is_admin else "&status=eq.approved"
    quizzes_resp = await client.get(
        f"{supabase_url}/rest/v1/topic_quizzes"
        f"?topic_id=in.({topic_ids_csv}){status_filter}&select=id,topic_id,question,options",
        headers=service_headers,
    )
    quizzes = quizzes_resp.json() if quizzes_resp.status_code == 200 else []

    # 4. Shuffle and strip answer keys (never expose correct_index to client)
    random.shuffle(quizzes)
    selected = quizzes[:safe_limit]

    questions = []
    for q in selected:
        t = topic_map.get(str(q["topic_id"]), {})
        u = unit_map.get(str(t.get("unit_id")), {})
        questions.append(
            {
                "quiz_id": str(q["id"]),
                "topic_id": str(q["topic_id"]),
                "topic_name": t.get("name") or t.get("title") or "Topic",
                "unit_id": str(u.get("id") or ""),
                "unit_title": u.get("title") or u.get("name") or "Unit",
                "question": q["question"],
                "options": q["options"],
            }
        )

    # 60 seconds per MCQ
    return {
        "subject": {
            "id": str(subject["id"]),
            "code": subject.get("code") or "",
            "name": subject.get("name") or subject.get("title") or "",
        },
        "unit_id": clean_unit_id,
        "recommended_seconds": len(questions) * 60,
        "questions": questions,
    }


async def grade_and_save_mock_test(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    subject_id: str,
    unit_id: str | None,
    answers: list[dict],
    duration_seconds: int = 0,
    is_admin: bool = False,
) -> dict:
    clean_subject_id = _validate_uuid(subject_id, "subject_id")
    clean_unit_id = _validate_uuid(unit_id, "unit_id") if unit_id else None

    if not answers:
        raise ValueError("No answers submitted")

    # Deduplicate and validate quiz UUIDs
    answer_by_quiz: dict[str, int | None] = {}
    ordered_quiz_ids: list[str] = []
    for item in answers[:30]:
        qid = _validate_uuid(item["quiz_id"], "quiz_id")
        if qid not in answer_by_quiz:
            ordered_quiz_ids.append(qid)
            sel = item.get("selected_index")
            answer_by_quiz[qid] = int(sel) if sel is not None else None

    ids_csv = ",".join(ordered_quiz_ids)
    status_filter = "" if is_admin else "&status=eq.approved"

    quizzes_resp = await client.get(
        f"{supabase_url}/rest/v1/topic_quizzes"
        f"?id=in.({ids_csv}){status_filter}&select=id,topic_id,question,options,correct_index,explanation",
        headers=service_headers,
    )
    if quizzes_resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch answer key: {quizzes_resp.text[:200]}")

    quiz_rows = quizzes_resp.json()
    quiz_map = {str(q["id"]): q for q in quiz_rows}
    if not quiz_map:
        raise LookupError("Submitted questions were not found")

    # Fetch topic & unit labels for unit-wise breakdown
    topic_ids_csv = ",".join({str(q["topic_id"]) for q in quiz_rows})
    topics = (
        await client.get(
            f"{supabase_url}/rest/v1/topics?id=in.({topic_ids_csv})&select=*",
            headers=service_headers,
        )
    ).json()
    topic_map = {str(t["id"]): t for t in topics}

    unit_ids_csv = ",".join({str(t["unit_id"]) for t in topics if t.get("unit_id")})
    units = (
        await client.get(
            f"{supabase_url}/rest/v1/units?id=in.({unit_ids_csv})&select=*",
            headers=service_headers,
        )
    ).json() if unit_ids_csv else []
    unit_map = {str(u["id"]): u for u in units}

    score = 0
    total = 0
    unit_stats: dict[str, dict] = {}
    review = []

    for qid in ordered_quiz_ids:
        q = quiz_map.get(qid)
        if not q:
            continue
        total += 1
        chosen = answer_by_quiz.get(qid)
        correct_idx = int(q["correct_index"])
        is_correct = chosen is not None and chosen == correct_idx
        if is_correct:
            score += 1

        t = topic_map.get(str(q["topic_id"]), {})
        u = unit_map.get(str(t.get("unit_id")), {})
        u_id = str(u.get("id") or "unknown")
        u_title = str(u.get("title") or u.get("name") or "Unit")
        t_name = str(t.get("name") or t.get("title") or "Topic")

        if u_id not in unit_stats:
            unit_stats[u_id] = {
                "unit_id": u_id,
                "unit_title": u_title,
                "correct": 0,
                "total": 0,
            }
        unit_stats[u_id]["total"] += 1
        if is_correct:
            unit_stats[u_id]["correct"] += 1

        review.append(
            {
                "quiz_id": qid,
                "topic_id": str(q["topic_id"]),
                "topic_name": t_name,
                "unit_title": u_title,
                "question": q["question"],
                "options": q["options"],
                "selected_index": chosen,
                "correct_index": correct_idx,
                "is_correct": is_correct,
                "explanation": q.get("explanation") or "",
            }
        )

    accuracy_pct = round((score / total) * 100.0, 2) if total > 0 else 0.0
    unit_breakdown = [
        {
            **st,
            "accuracy_pct": round((st["correct"] / st["total"]) * 100.0, 2)
            if st["total"] > 0
            else 0.0,
        }
        for st in unit_stats.values()
    ]
    unit_breakdown.sort(key=lambda x: x["accuracy_pct"])

    # Save attempt to Supabase
    save_resp = await client.post(
        f"{supabase_url}/rest/v1/mock_test_attempts",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        json={
            "user_id": user_id,
            "subject_id": clean_subject_id,
            "unit_id": clean_unit_id,
            "score": score,
            "total_questions": total,
            "accuracy_pct": accuracy_pct,
            "duration_seconds": max(0, int(duration_seconds)),
            "unit_breakdown": unit_breakdown,
        },
    )
    attempt_id = None
    if save_resp.status_code in (200, 201) and save_resp.json():
        attempt_id = str(save_resp.json()[0]["id"])

    return {
        "attempt_id": attempt_id,
        "score": score,
        "total_questions": total,
        "accuracy_pct": accuracy_pct,
        "duration_seconds": max(0, int(duration_seconds)),
        "unit_breakdown": unit_breakdown,
        "review": review,
    }
