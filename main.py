import asyncio
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

from services.exam_grader import build_r23_exam_prompts, grade_descriptive_answer
from services.mock_tests import generate_mock_test, grade_and_save_mock_test
from services.rag import ingest_student_file
from services.admin_ops import delete_qa_cache_entry, delete_tutor_report, list_qa_cache, list_tutor_reports
from services.tutor import handle_tutor_message
from services.system_ops import get_admin_overview_stats, get_app_settings, update_app_settings
from services.ai_manager import list_ai_review_logs, rollback_ai_review, run_ai_manager_review
from fastapi.responses import Response
from services.communication import (
    COMMUNICATION_PRESETS,
    create_comm_session,
    delete_comm_session,
    edit_comm_message,
    finish_comm_session,
    get_comm_session_detail,
    get_comm_suggestions,
    handle_comm_turn,
    list_comm_sessions,
    quick_start_comm_turn,
    create_live_call_session,
    save_live_call_transcript,
    clear_empty_comm_sessions,
    synthesize_comm_tts,
    update_comm_session_settings,
)


def _load_env_file() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file()

app = FastAPI(title="skillbuild API")

SUPABASE_URL = os.getenv(
    "SUPABASE_URL", "https://ypkuhhzltuifhdtbrknf.supabase.co"
).rstrip("/")
SUPABASE_PUBLISHABLE_KEY = (
    os.getenv("SUPABASE_PUBLISHABLE_KEY")
    or os.getenv("SUPABASE_ANON_KEY")
    or ""
)
SUPABASE_SECRET_KEY = (
    os.getenv("SUPABASE_SECRET_KEY")
    or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or ""
)

web_origin = os.getenv("WEB_ORIGIN", "http://localhost:3000").rstrip("/")
allowed_origins = list(
    dict.fromkeys(
        [
            web_origin,
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProfileUpdate(BaseModel):
    username: str | None = None
    regulation: str = "R23"
    semester: int = 4
    consent_accepted: bool
    is_adult: bool = True
    consent_version: str = "v1.0"


class ProgressUpdate(BaseModel):
    topic_id: str
    completed: bool = True
    quiz_score: int | None = None
    quiz_total: int | None = None


class NoteEdit(BaseModel):
    definition: str
    key_points: list[str]
    worked_example: str | None = None
    exam_priority: str = "High"


class QuizEdit(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    explanation: str = ""


class TutorMessageRequest(BaseModel):
    topic_id: str
    question: str
    mode: Literal["beginner", "exam"] = "beginner"
    just_explain: bool = False
    use_my_pdfs: bool = False
    document_ids: list[str] | None = None


class TutorReportRequest(BaseModel):
    message_id: str
    reason: str


class MockAnswerItem(BaseModel):
    quiz_id: str
    selected_index: int | None = None


class MockSubmitRequest(BaseModel):
    subject_id: str
    unit_id: str | None = None
    duration_seconds: int = 0
    answers: list[MockAnswerItem]


class SubjectPrefsUpdate(BaseModel):
    selected_subject_ids: list[str]


class ExamGradeRequest(BaseModel):
    topic_id: str
    marks_max: Literal[2, 5, 10] = 5
    question: str
    student_answer: str


async def _verify_user_token(client: httpx.AsyncClient, authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")

    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Empty bearer token")

    if not SUPABASE_PUBLISHABLE_KEY:
        raise HTTPException(
            status_code=500, detail="Missing SUPABASE_PUBLISHABLE_KEY in environment"
        )

    resp = await client.get(
        f"{SUPABASE_URL}/auth/v1/user",
        headers={
            "Authorization": f"Bearer {token}",
            "apikey": SUPABASE_PUBLISHABLE_KEY,
        },
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=401, detail="Invalid session token")

    user_id = resp.json().get("id")
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID missing in token response")
    return user_id


def _service_headers() -> dict[str, str]:
    if not SUPABASE_SECRET_KEY:
        raise HTTPException(
            status_code=500, detail="Missing SUPABASE_SECRET_KEY in environment"
        )
    return {
        "apikey": SUPABASE_SECRET_KEY,
        "Authorization": f"Bearer {SUPABASE_SECRET_KEY}",
    }


async def _get_profile(client: httpx.AsyncClient, user_id: str) -> dict | None:
    resp = await client.get(
        f"{SUPABASE_URL}/rest/v1/profiles?id=eq.{user_id}&select=*",
        headers=_service_headers(),
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    rows = resp.json()
    return rows[0] if rows else None


async def _require_onboarded(client: httpx.AsyncClient, user_id: str) -> dict:
    row = await _get_profile(client, user_id)
    if not row:
        raise HTTPException(status_code=403, detail="Finish onboarding first")
    if not row.get("is_adult") or not row.get("consent_accepted") or not row.get("consent_at"):
        raise HTTPException(status_code=403, detail="Age and consent are required before learning")
    return row


async def _require_admin(client: httpx.AsyncClient, user_id: str) -> dict:
    row = await _require_onboarded(client, user_id)
    if row.get("role") not in ("admin", "reviewer"):
        raise HTTPException(status_code=403, detail="Admin or reviewer role required")
    return row


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/me/profile")
async def get_my_profile(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _get_profile(client, user_id)
        return {"profile": profile}


@app.put("/me/profile")
async def upsert_profile(
    payload: ProfileUpdate,
    authorization: str | None = Header(default=None),
):
    if not payload.consent_accepted or not payload.is_adult:
        raise HTTPException(status_code=400, detail="Adult declaration and consent are required")

    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = {
            **_service_headers(),
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=representation",
        }
        db_resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/profiles?on_conflict=id",
            headers=headers,
            json={
                "id": user_id,
                **({"username": payload.username.strip()[:60]} if payload.username and payload.username.strip() else {}),
                "regulation": payload.regulation,
                "semester": payload.semester,
                "consent_accepted": payload.consent_accepted,
                "is_adult": payload.is_adult,
                "consent_version": payload.consent_version,
                "consent_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        if db_resp.status_code not in (200, 201):
            raise HTTPException(status_code=db_resp.status_code, detail=db_resp.text)
        return {"ok": True, "profile": db_resp.json()}


@app.get("/catalog")
async def get_catalog(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        headers = _service_headers()
        semester = int(profile.get("semester") or 4)

        subjects_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/subjects?semester=eq.{semester}&select=*",
            headers=headers,
        )
        if subjects_resp.status_code != 200:
            subjects_resp = await client.get(
                f"{SUPABASE_URL}/rest/v1/subjects?select=*",
                headers=headers,
            )

        hidden_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/user_hidden_subjects?user_id=eq.{user_id}&select=subject_id",
            headers=headers,
        )
        units_resp = await client.get(f"{SUPABASE_URL}/rest/v1/units?select=*", headers=headers)
        topics_resp = await client.get(f"{SUPABASE_URL}/rest/v1/topics?select=*", headers=headers)

        for resp in (subjects_resp, units_resp, topics_resp):
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)

        all_sem_subjects = subjects_resp.json()
        hidden_ids = (
            {str(r["subject_id"]) for r in hidden_resp.json()}
            if hidden_resp.status_code == 200
            else set()
        )
        visible_subjects = [s for s in all_sem_subjects if str(s["id"]) not in hidden_ids]
        # Safeguard: if everything was hidden, fall back to showing all semester subjects
        if not visible_subjects and all_sem_subjects:
            visible_subjects = all_sem_subjects

        visible_subject_ids = {str(s["id"]) for s in visible_subjects}
        visible_subject_codes = {str(s.get("code") or "") for s in visible_subjects}

        all_units = units_resp.json()
        visible_units = [
            u for u in all_units
            if str(u.get("subject_id") or "") in visible_subject_ids
            or (u.get("subject_code") and str(u.get("subject_code")) in visible_subject_codes)
        ]
        visible_unit_ids = {str(u["id"]) for u in visible_units}

        all_topics = topics_resp.json()
        visible_topics = [
            t for t in all_topics if str(t.get("unit_id") or "") in visible_unit_ids
        ]

        return {
            "semester": semester,
            "total_semester_subjects": len(all_sem_subjects),
            "hidden_count": max(0, len(all_sem_subjects) - len(visible_subjects)),
            "subjects": visible_subjects,
            "units": visible_units,
            "topics": visible_topics,
        }


@app.get("/me/subjects")
async def get_my_subject_preferences(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        headers = _service_headers()
        semester = int(profile.get("semester") or 4)

        subj_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/subjects?semester=eq.{semester}&select=*",
            headers=headers,
        )
        if subj_resp.status_code != 200:
            raise HTTPException(status_code=subj_resp.status_code, detail=subj_resp.text)

        hidden_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/user_hidden_subjects?user_id=eq.{user_id}&select=subject_id",
            headers=headers,
        )
        hidden_ids = (
            {str(r["subject_id"]) for r in hidden_resp.json()}
            if hidden_resp.status_code == 200
            else set()
        )

        subjects = []
        for s_row in subj_resp.json():
            sid = str(s_row["id"])
            subjects.append({**s_row, "selected": sid not in hidden_ids})

        subjects.sort(key=lambda x: (str(x.get("category") or ""), str(x.get("code") or "")))
        return {"semester": semester, "subjects": subjects}


@app.put("/me/subjects")
async def update_my_subject_preferences(
    payload: SubjectPrefsUpdate,
    authorization: str | None = Header(default=None),
):
    selected_set = {str(x).strip() for x in payload.selected_subject_ids if str(x).strip()}
    if not selected_set:
        raise HTTPException(status_code=400, detail="Please keep at least one subject selected.")

    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        headers = _service_headers()
        semester = int(profile.get("semester") or 4)

        subj_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/subjects?semester=eq.{semester}&select=id",
            headers=headers,
        )
        if subj_resp.status_code != 200:
            raise HTTPException(status_code=subj_resp.status_code, detail=subj_resp.text)

        sem_ids = [str(r["id"]) for r in subj_resp.json()]
        valid_selected = [sid for sid in sem_ids if sid in selected_set]
        if not valid_selected:
            raise HTTPException(status_code=400, detail="Select at least one valid Semester subject.")

        to_hide = [sid for sid in sem_ids if sid not in selected_set]

        # Clear existing hidden rows for this user, then insert unchecked ones
        await client.delete(
            f"{SUPABASE_URL}/rest/v1/user_hidden_subjects?user_id=eq.{user_id}",
            headers=headers,
        )
        if to_hide:
            ins = await client.post(
                f"{SUPABASE_URL}/rest/v1/user_hidden_subjects",
                headers={**headers, "Content-Type": "application/json"},
                json=[{"user_id": user_id, "subject_id": sid} for sid in to_hide],
            )
            if ins.status_code not in (200, 201):
                raise HTTPException(status_code=ins.status_code, detail=ins.text)

        return {
            "ok": True,
            "visible_count": len(valid_selected),
            "hidden_count": len(to_hide),
        }


@app.get("/topics/{topic_id}/content")
async def get_topic_content(
    topic_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        headers = _service_headers()

        status_filter = "" if profile.get("role") in ("admin", "reviewer") else "&status=eq.approved"

        notes_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/topic_notes?topic_id=eq.{topic_id}{status_filter}&select=*",
            headers=headers,
        )
        quizzes_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/topic_quizzes?topic_id=eq.{topic_id}{status_filter}&select=*",
            headers=headers,
        )

        for resp in (notes_resp, quizzes_resp):
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)

        notes_list = notes_resp.json()
        return {
            "notes": notes_list[0] if notes_list else None,
            "quizzes": quizzes_resp.json(),
        }


@app.get("/me/progress")
async def get_my_progress(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/user_progress?user_id=eq.{user_id}&select=*",
            headers=headers,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"progress": resp.json()}


@app.put("/me/progress")
async def upsert_my_progress(
    payload: ProgressUpdate,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = {
            **_service_headers(),
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=representation",
        }
        record: dict[str, object] = {
            "user_id": user_id,
            "topic_id": payload.topic_id,
            "completed": payload.completed,
        }
        if payload.quiz_score is not None:
            record["quiz_score"] = payload.quiz_score
        if payload.quiz_total is not None:
            record["quiz_total"] = payload.quiz_total

        db_resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/user_progress?on_conflict=user_id,topic_id",
            headers=headers,
            json=record,
        )
        if db_resp.status_code not in (200, 201):
            raise HTTPException(status_code=db_resp.status_code, detail=db_resp.text)
        return {"ok": True, "progress": db_resp.json()}


@app.get("/me/export")
async def export_my_data(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        profile_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/profiles?id=eq.{user_id}&select=*",
            headers=headers,
        )
        progress_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/user_progress?user_id=eq.{user_id}&select=*",
            headers=headers,
        )
        tutor_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/tutor_messages?user_id=eq.{user_id}&order=created_at.asc&select=*",
            headers=headers,
        )
        docs_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/student_documents?user_id=eq.{user_id}&order=created_at.desc&select=*",
            headers=headers,
        )
        mocks_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/mock_test_attempts?user_id=eq.{user_id}&order=created_at.desc&select=*",
            headers=headers,
        )
        exams_resp, comm_sess_resp, comm_msg_resp = await asyncio.gather(
            client.get(
                f"{SUPABASE_URL}/rest/v1/exam_answer_attempts?user_id=eq.{user_id}&order=created_at.desc&select=*",
                headers=headers,
            ),
            client.get(
                f"{SUPABASE_URL}/rest/v1/comm_sessions?user_id=eq.{user_id}&order=created_at.desc&select=*",
                headers=headers,
            ),
            client.get(
                f"{SUPABASE_URL}/rest/v1/comm_messages?user_id=eq.{user_id}&order=created_at.asc&select=*",
                headers=headers,
            ),
        )
        if profile_resp.status_code != 200 or progress_resp.status_code != 200:
            raise HTTPException(status_code=500, detail="Failed to export user data")

        return {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "profile": profile_resp.json(),
            "progress": progress_resp.json(),
            "tutor_messages": tutor_resp.json() if tutor_resp.status_code == 200 else [],
            "documents": docs_resp.json() if docs_resp.status_code == 200 else [],
            "mock_test_attempts": mocks_resp.json() if mocks_resp.status_code == 200 else [],
            "exam_answer_attempts": exams_resp.json() if exams_resp.status_code == 200 else [],
            "comm_sessions": comm_sess_resp.json() if comm_sess_resp.status_code == 200 else [],
            "comm_messages": comm_msg_resp.json() if comm_msg_resp.status_code == 200 else [],
        }


@app.delete("/me/account")
async def delete_my_account(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        for table in (
            "user_hidden_subjects",
            "exam_answer_attempts",
            "mock_test_attempts",
            "student_doc_chunks",
            "student_documents",
            "tutor_reports",
            "comm_messages",
            "comm_sessions",
            "tutor_messages",
            "ai_usage",
            "user_progress",
        ):
            await client.delete(
                f"{SUPABASE_URL}/rest/v1/{table}?user_id=eq.{user_id}",
                headers=headers,
            )
        await client.delete(
            f"{SUPABASE_URL}/rest/v1/profiles?id=eq.{user_id}",
            headers=headers,
        )
        auth_del = await client.delete(
            f"{SUPABASE_URL}/auth/v1/admin/users/{user_id}",
            headers=headers,
        )
        if auth_del.status_code not in (200, 204):
            raise HTTPException(status_code=auth_del.status_code, detail=auth_del.text)
        return {"ok": True, "deleted_user_id": user_id}


# --- Phase 3B: Role-Gated Admin Review & Approval Endpoints ---

@app.get("/admin/review")
async def admin_list_review(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        headers = _service_headers()

        subjects = (await client.get(f"{SUPABASE_URL}/rest/v1/subjects?select=*", headers=headers)).json()
        units = (await client.get(f"{SUPABASE_URL}/rest/v1/units?select=*", headers=headers)).json()
        topics = (await client.get(f"{SUPABASE_URL}/rest/v1/topics?select=*", headers=headers)).json()
        notes = (await client.get(f"{SUPABASE_URL}/rest/v1/topic_notes?select=*", headers=headers)).json()
        quizzes = (await client.get(f"{SUPABASE_URL}/rest/v1/topic_quizzes?select=*", headers=headers)).json()

        subj_map = {str(s["id"]): s for s in subjects}
        unit_map = {str(u["id"]): u for u in units}
        note_map = {str(n["topic_id"]): n for n in notes}
        quiz_map: dict[str, list] = {}
        for q in quizzes:
            quiz_map.setdefault(str(q["topic_id"]), []).append(q)

        items = []
        for t in topics:
            tid = str(t["id"])
            u = unit_map.get(str(t.get("unit_id")), {})
            s = subj_map.get(str(u.get("subject_id")), {})
            note = note_map.get(tid)
            t_quizzes = quiz_map.get(tid, [])
            is_approved = (
                bool(note)
                and note.get("status") == "approved"
                and len(t_quizzes) > 0
                and all(q.get("status") == "approved" for q in t_quizzes)
            )
            items.append(
                {
                    "topic_id": tid,
                    "topic_name": t.get("name") or t.get("title") or tid,
                    "unit_title": u.get("title") or u.get("name") or "",
                    "subject_code": s.get("code") or "",
                    "subject_name": s.get("name") or s.get("title") or "",
                    "overall_status": "approved" if is_approved else "draft",
                    "note": note,
                    "quizzes": t_quizzes,
                }
            )

        items.sort(key=lambda x: (x["subject_code"], x["unit_title"], x["topic_name"]))
        return {"items": items}


@app.put("/admin/topics/{topic_id}/note")
async def admin_update_note(
    topic_id: str,
    payload: NoteEdit,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        headers = {
            **_service_headers(),
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        resp = await client.patch(
            f"{SUPABASE_URL}/rest/v1/topic_notes?topic_id=eq.{topic_id}",
            headers=headers,
            json={
                "definition": payload.definition.strip(),
                "key_points": [p.strip() for p in payload.key_points if p.strip()],
                "worked_example": payload.worked_example,
                "exam_priority": payload.exam_priority,
            },
        )
        if resp.status_code not in (200, 201):
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"ok": True, "note": resp.json()}


@app.put("/admin/quizzes/{quiz_id}")
async def admin_update_quiz(
    quiz_id: str,
    payload: QuizEdit,
    authorization: str | None = Header(default=None),
):
    if len(payload.options) != 4 or payload.correct_index not in (0, 1, 2, 3):
        raise HTTPException(status_code=400, detail="Quiz must have 4 options and correct_index 0..3")

    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        headers = {
            **_service_headers(),
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        resp = await client.patch(
            f"{SUPABASE_URL}/rest/v1/topic_quizzes?id=eq.{quiz_id}",
            headers=headers,
            json={
                "question": payload.question.strip(),
                "options": [o.strip() for o in payload.options],
                "correct_index": payload.correct_index,
                "explanation": payload.explanation.strip(),
            },
        )
        if resp.status_code not in (200, 201):
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"ok": True, "quiz": resp.json()}


@app.post("/admin/topics/{topic_id}/approve")
async def admin_approve_topic(
    topic_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        headers = {
            **_service_headers(),
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        now_iso = datetime.now(timezone.utc).isoformat()
        approval_patch = {
            "status": "approved",
            "approved_by": user_id,
            "approved_at": now_iso,
        }

        note_resp = await client.patch(
            f"{SUPABASE_URL}/rest/v1/topic_notes?topic_id=eq.{topic_id}",
            headers=headers,
            json=approval_patch,
        )
        quiz_resp = await client.patch(
            f"{SUPABASE_URL}/rest/v1/topic_quizzes?topic_id=eq.{topic_id}",
            headers=headers,
            json=approval_patch,
        )
        if note_resp.status_code not in (200, 201) or quiz_resp.status_code not in (200, 201):
            raise HTTPException(status_code=500, detail="Failed to approve topic content")

        return {"ok": True, "topic_id": topic_id, "approved_at": now_iso}


# --- Phase 8: Admin Moderation (Tutor Reports & Semantic Cache Hygiene) ---

@app.get("/admin/reports")
async def admin_get_reports(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            reports = await list_tutor_reports(client, SUPABASE_URL, _service_headers())
            return {"reports": reports}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/admin/reports/{report_id}")
async def admin_delete_report(
    report_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            return await delete_tutor_report(client, SUPABASE_URL, _service_headers(), report_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.get("/admin/cache")
async def admin_get_cache(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            entries = await list_qa_cache(client, SUPABASE_URL, _service_headers())
            return {"entries": entries}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/admin/cache/{cache_id}")
async def admin_delete_cache(
    cache_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            return await delete_qa_cache_entry(client, SUPABASE_URL, _service_headers(), cache_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


# --- Phase 6: Private Student PDF Uploads (RAG) ---

@app.get("/documents")
async def list_my_documents(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/student_documents"
            f"?user_id=eq.{user_id}&order=created_at.desc&select=*",
            headers=headers,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"documents": resp.json()}


@app.post("/documents/upload")
async def upload_my_document(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    filename = file.filename or "study_file"
    file_bytes = await file.read()
    async with httpx.AsyncClient(timeout=90) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        settings = await get_app_settings(client, SUPABASE_URL, headers)
        if not settings.get("uploads_enabled", True):
            raise HTTPException(
                status_code=503,
                detail="Document uploads are temporarily paused by the administrator.",
            )

        try:
            doc = await ingest_student_file(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=headers,
                user_id=user_id,
                filename=filename,
                file_bytes=file_bytes,
                user_gemini_key=x_user_gemini_key,
            )
            return {"ok": True, "document": doc}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"File indexing failed: {exc}")


@app.delete("/documents/{document_id}")
async def delete_my_document(
    document_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        resp = await client.delete(
            f"{SUPABASE_URL}/rest/v1/student_documents?id=eq.{document_id}&user_id=eq.{user_id}",
            headers=headers,
        )
        if resp.status_code not in (200, 204):
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"ok": True, "deleted_document_id": document_id}


# --- Phase 7B: Timed Mock Tests (Zero-LLM Server-Graded) ---

@app.get("/mock-tests/questions")
async def get_mock_test_questions(
    subject_id: str,
    unit_id: str | None = None,
    limit: int = 15,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        is_admin = profile.get("role") in ("admin", "reviewer")

        try:
            return await generate_mock_test(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=_service_headers(),
                subject_id=subject_id,
                unit_id=unit_id,
                limit=limit,
                is_admin=is_admin,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.post("/mock-tests/submit")
async def submit_mock_test(
    payload: MockSubmitRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        is_admin = profile.get("role") in ("admin", "reviewer")

        try:
            return await grade_and_save_mock_test(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=_service_headers(),
                user_id=user_id,
                subject_id=payload.subject_id,
                unit_id=payload.unit_id,
                answers=[a.model_dump() for a in payload.answers],
                duration_seconds=payload.duration_seconds,
                is_admin=is_admin,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.get("/mock-tests/history")
async def get_mock_test_history(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/mock_test_attempts"
            f"?user_id=eq.{user_id}&order=created_at.desc&limit=15&select=*",
            headers=headers,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"attempts": resp.json()}


# --- Phase 7C: Descriptive 2/5/10-Mark R23 Exam Grader ---

@app.get("/exam/prompts/{topic_id}")
async def get_exam_prompts(
    topic_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        is_admin = profile.get("role") in ("admin", "reviewer")

        try:
            return await build_r23_exam_prompts(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=_service_headers(),
                topic_id=topic_id,
                is_admin=is_admin,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.post("/exam/grade")
async def post_exam_grade(
    payload: ExamGradeRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=60) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        is_admin = profile.get("role") in ("admin", "reviewer")
        headers = _service_headers()

        cd_resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/rpc/check_ai_cooldown",
            headers={**headers, "Content-Type": "application/json"},
            json={"p_user": user_id, "p_cooldown_seconds": 5},
        )
        if cd_resp.status_code == 200 and cd_resp.json() is False:
            raise HTTPException(
                status_code=429,
                detail="Please wait a few seconds before submitting another answer for grading.",
            )

        try:
            return await grade_descriptive_answer(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=headers,
                user_id=user_id,
                topic_id=payload.topic_id,
                marks_max=payload.marks_max,
                question=payload.question,
                student_answer=payload.student_answer,
                user_gemini_key=x_user_gemini_key,
                is_admin=is_admin,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError:
            raise HTTPException(
                status_code=503,
                detail="All free AI providers are temporarily busy. Please try again in a minute, or add your own free Gemini key in Settings.",
            )


@app.get("/exam/history")
async def get_exam_history(
    topic_id: str | None = None,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        query = f"user_id=eq.{user_id}&order=created_at.desc&limit=15&select=*"
        if topic_id:
            query += f"&topic_id=eq.{topic_id}"

        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/exam_answer_attempts?{query}",
            headers=headers,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"attempts": resp.json()}


# --- Phase 4 + 6: Guided AI Tutor Endpoints ---

@app.get("/tutor/history/{topic_id}")
async def get_tutor_history(
    topic_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/tutor_messages"
            f"?user_id=eq.{user_id}&topic_id=eq.{topic_id}&order=created_at.asc&limit=40&select=*",
            headers=headers,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"messages": resp.json()}


@app.post("/tutor/messages")
async def post_tutor_message(
    payload: TutorMessageRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=60) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        settings = await get_app_settings(client, SUPABASE_URL, headers)
        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Tutor is temporarily paused. Study notes and mock tests remain available.",
            )
        if tutor_mode == "byok_only" and not (x_user_gemini_key and x_user_gemini_key.strip()):
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings to use the AI Tutor.",
            )

        cd_resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/rpc/check_ai_cooldown",
            headers={**headers, "Content-Type": "application/json"},
            json={"p_user": user_id, "p_cooldown_seconds": 5},
        )
        if cd_resp.status_code == 200 and cd_resp.json() is False:
            raise HTTPException(
                status_code=429,
                detail="Please wait a few seconds before sending your next question.",
            )

        try:
            return await handle_tutor_message(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=headers,
                user_id=user_id,
                topic_id=payload.topic_id,
                question=payload.question,
                mode=payload.mode,
                just_explain=payload.just_explain,
                user_gemini_key=x_user_gemini_key,
                use_my_pdfs=payload.use_my_pdfs,
                document_ids=payload.document_ids,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError:
            raise HTTPException(
                status_code=503,
                detail="All free AI providers are temporarily busy. Please try again in a minute, or add your own free Gemini key in Settings.",
            )


@app.post("/tutor/report")
async def report_tutor_message(
    payload: TutorReportRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = {**_service_headers(), "Content-Type": "application/json"}

        resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/tutor_reports",
            headers=headers,
            json={
                "user_id": user_id,
                "message_id": payload.message_id,
                "reason": payload.reason.strip()[:500],
            },
        )
        if resp.status_code not in (200, 201):
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return {"ok": True}


class CheckEmailPayload(BaseModel):
    email: str


@app.post("/auth/check-email")
async def check_email_exists(payload: CheckEmailPayload):
    target = payload.email.strip().lower()
    if not target or "@" not in target:
        return {"exists": False}

    async with httpx.AsyncClient(timeout=15) as client:
        headers = _service_headers()
        page = 1
        while page <= 10:
            res = await client.get(
                f"{SUPABASE_URL}/auth/v1/admin/users",
                params={"page": page, "per_page": 1000},
                headers=headers,
            )
            if res.status_code != 200:
                raise HTTPException(502, "Could not verify email")
            data = res.json()
            users = data.get("users", []) if isinstance(data, dict) else []
            for u in users:
                if (u.get("email") or "").strip().lower() == target:
                    return {"exists": True}
            if len(users) < 1000:
                break
            page += 1

    return {"exists": False}


# --- Tier 1: Zero-PII Admin Operations, Provider Health, Controls & AI Manager ---

class SystemSettingsUpdate(BaseModel):
    tutor_mode: str | None = None
    uploads_enabled: bool | None = None
    site_notice: str | None = None


class AiManagerRunRequest(BaseModel):
    max_topics: int = 5
    topic_id: str | None = None


@app.get("/system/status")
async def public_system_status():
    async with httpx.AsyncClient(timeout=10) as client:
        settings = await get_app_settings(client, SUPABASE_URL, _service_headers())
        return {
            "tutor_mode": settings.get("tutor_mode", "normal"),
            "uploads_enabled": bool(settings.get("uploads_enabled", True)),
            "site_notice": settings.get("site_notice", ""),
            "updated_at": settings.get("updated_at"),
        }


@app.get("/admin/stats")
async def admin_get_stats(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=25) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            return await get_admin_overview_stats(client, SUPABASE_URL, _service_headers())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load admin stats: {exc}")


@app.put("/admin/settings")
async def admin_update_settings(
    payload: SystemSettingsUpdate,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            updated = await update_app_settings(
                client,
                SUPABASE_URL,
                _service_headers(),
                tutor_mode=payload.tutor_mode,
                uploads_enabled=payload.uploads_enabled,
                site_notice=payload.site_notice,
            )
            return {"ok": True, "settings": updated}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.get("/admin/ai-manager/logs")
async def admin_get_ai_manager_logs(
    limit: int = 30,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        logs = await list_ai_review_logs(client, SUPABASE_URL, _service_headers(), limit=limit)
        return {"logs": logs}


@app.post("/admin/ai-manager/run")
async def admin_run_ai_manager(
    payload: AiManagerRunRequest | None = None,
    authorization: str | None = Header(default=None),
):
    req = payload or AiManagerRunRequest()
    async with httpx.AsyncClient(timeout=120) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            result = await run_ai_manager_review(
                client,
                SUPABASE_URL,
                _service_headers(),
                reviewer_user_id=user_id,
                max_topics=req.max_topics,
                topic_id=req.topic_id,
            )
            return {"ok": True, **result}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"AI Manager run failed: {exc}")


@app.post("/admin/ai-manager/rollback/{log_id}")
async def admin_rollback_ai_manager(
    log_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_admin(client, user_id)
        try:
            return await rollback_ai_review(client, SUPABASE_URL, _service_headers(), log_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


# --- Communication Skills Coach Endpoints ---

class CommSessionCreateRequest(BaseModel):
    mode: Literal["conversation", "gd", "viva", "polisher"] = "conversation"
    scenario: str
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    language_hint: str = "en"


class CommTurnRequest(BaseModel):
    content: str
    duration_sec: float | None = None
    language_hint: str | None = None
    difficulty: str | None = None


@app.get("/communication/presets")
async def get_communication_presets():
    return {"presets": COMMUNICATION_PRESETS}


@app.get("/communication/sessions")
async def get_my_comm_sessions(
    limit: int = 20,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            sessions = await list_comm_sessions(
                client, SUPABASE_URL, _service_headers(), user_id=user_id, limit=limit
            )
            return {"sessions": sessions}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/sessions")
async def start_comm_session(
    payload: CommSessionCreateRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        try:
            return await create_comm_session(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                mode=payload.mode,
                scenario=payload.scenario,
                difficulty=payload.difficulty,
                language_hint=payload.language_hint,
                profile=profile,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.get("/communication/sessions/{session_id}")
async def get_single_comm_session(
    session_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await get_comm_session_detail(
                client, SUPABASE_URL, _service_headers(), user_id=user_id, session_id=session_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/sessions/{session_id}/turn")
async def post_comm_turn(
    session_id: str,
    payload: CommTurnRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=60) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        # Run onboarding check, system controls, and cooldown in parallel (saves 2 sequential round-trips)
        profile, settings, cd_resp = await asyncio.gather(
            _require_onboarded(client, user_id),
            get_app_settings(client, SUPABASE_URL, headers),
            client.post(
                f"{SUPABASE_URL}/rest/v1/rpc/check_ai_cooldown",
                headers={**headers, "Content-Type": "application/json"},
                json={"p_user": user_id, "p_cooldown_seconds": 2},
            ),
        )

        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Coach is temporarily paused by the administrator.",
            )
        if tutor_mode == "byok_only" and not (x_user_gemini_key and x_user_gemini_key.strip()):
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings to continue.",
            )

        if cd_resp.status_code == 200 and cd_resp.json() is False:
            raise HTTPException(
                status_code=429,
                detail="Please wait a moment before your next response.",
            )

        try:
            return await handle_comm_turn(
                client,
                SUPABASE_URL,
                headers,
                user_id=user_id,
                session_id=session_id,
                content=payload.content,
                duration_sec=payload.duration_sec,
                language_hint=payload.language_hint,
                difficulty=payload.difficulty,
                user_gemini_key=x_user_gemini_key,
                profile=profile,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError:
            raise HTTPException(
                status_code=503,
                detail="All free AI providers are temporarily busy. Please try again in a minute, or add your own free Gemini key in Settings.",
            )


@app.post("/communication/sessions/{session_id}/finish")
async def post_finish_comm_session(
    session_id: str,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=60) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        headers = _service_headers()

        settings = await get_app_settings(client, SUPABASE_URL, headers)
        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Coach is temporarily paused by the administrator.",
            )
        if tutor_mode == "byok_only" and not (x_user_gemini_key and x_user_gemini_key.strip()):
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings to generate a scorecard.",
            )

        try:
            return await finish_comm_session(
                client,
                SUPABASE_URL,
                headers,
                user_id=user_id,
                session_id=session_id,
                user_gemini_key=x_user_gemini_key,
                profile=profile,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError:
            raise HTTPException(
                status_code=503,
                detail="All free AI providers are temporarily busy. Please try again in a minute.",
            )


@app.delete("/communication/sessions/{session_id}")
async def remove_comm_session(
    session_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await delete_comm_session(
                client, SUPABASE_URL, _service_headers(), user_id=user_id, session_id=session_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


class CommQuickTurnRequest(BaseModel):
    mode: Literal["conversation", "gd", "viva", "polisher"] = "conversation"
    content: str
    duration_sec: float | None = None
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    language_hint: str = "en"


@app.get("/communication/suggestions")
async def get_my_comm_suggestions(
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await get_comm_suggestions(
                client, SUPABASE_URL, _service_headers(), user_id=user_id
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/quick-turn")
async def post_comm_quick_turn(
    payload: CommQuickTurnRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=60) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        profile, settings, cd_resp = await asyncio.gather(
            _require_onboarded(client, user_id),
            get_app_settings(client, SUPABASE_URL, headers),
            client.post(
                f"{SUPABASE_URL}/rest/v1/rpc/check_ai_cooldown",
                headers={**headers, "Content-Type": "application/json"},
                json={"p_user": user_id, "p_cooldown_seconds": 2},
            ),
        )

        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Coach is temporarily paused by the administrator.",
            )
        if tutor_mode == "byok_only" and not (x_user_gemini_key and x_user_gemini_key.strip()):
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings to continue.",
            )

        if cd_resp.status_code == 200 and cd_resp.json() is False:
            raise HTTPException(
                status_code=429,
                detail="Please wait a moment before your next response.",
            )

        try:
            return await quick_start_comm_turn(
                client,
                SUPABASE_URL,
                headers,
                user_id=user_id,
                mode=payload.mode,
                content=payload.content,
                duration_sec=payload.duration_sec,
                difficulty=payload.difficulty,
                language_hint=payload.language_hint,
                user_gemini_key=x_user_gemini_key,
                profile=profile,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError:
            raise HTTPException(
                status_code=503,
                detail="All free AI providers are temporarily busy. Please try again in a minute, or add your own free Gemini key in Settings.",
            )


class CommEditMessageRequest(BaseModel):
    content: str
    language_hint: str | None = None
    difficulty: str | None = None


@app.post("/communication/sessions/{session_id}/messages/{message_id}/edit")
async def post_edit_comm_message(
    session_id: str,
    message_id: str,
    payload: CommEditMessageRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=60) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        profile, settings, cd_resp = await asyncio.gather(
            _require_onboarded(client, user_id),
            get_app_settings(client, SUPABASE_URL, headers),
            client.post(
                f"{SUPABASE_URL}/rest/v1/rpc/check_ai_cooldown",
                headers={**headers, "Content-Type": "application/json"},
                json={"p_user": user_id, "p_cooldown_seconds": 2},
            ),
        )

        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Coach is temporarily paused by the administrator.",
            )
        if tutor_mode == "byok_only" and not (x_user_gemini_key and x_user_gemini_key.strip()):
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings to continue.",
            )

        if cd_resp.status_code == 200 and cd_resp.json() is False:
            raise HTTPException(
                status_code=429,
                detail="Please wait a moment before editing your message.",
            )

        try:
            return await edit_comm_message(
                client,
                SUPABASE_URL,
                headers,
                user_id=user_id,
                session_id=session_id,
                message_id=message_id,
                content=payload.content,
                language_hint=payload.language_hint,
                difficulty=payload.difficulty,
                user_gemini_key=x_user_gemini_key,
                profile=profile,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError:
            raise HTTPException(
                status_code=503,
                detail="All free AI providers are temporarily busy. Please try again in a minute.",
            )


class CommLiveTokenRequest(BaseModel):
    mode: Literal["conversation", "gd", "viva", "polisher"] = "conversation"
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    language_hint: str = "en"
    recent_context: list[dict] | None = None
    voice: str = "Fola"
    language: str = "en-US"


class CommTtsRequest(BaseModel):
    text: str
    voice: str = "Fola"
    language: str = "en-US" 


class CommLiveTurnItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    duration_sec: float | None = None


class CommLiveSaveRequest(BaseModel):
    mode: Literal["conversation", "gd", "viva", "polisher"] = "conversation"
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    language_hint: str = "en"
    session_id: str | None = None
    student_talk_pct: float | None = None
    avg_wpm: float | None = None
    turns: list[CommLiveTurnItem]


class CommUpdateSessionRequest(BaseModel):
    difficulty: Literal["beginner", "intermediate", "advanced"] | None = None
    language_hint: str | None = None


class CommClearEmptyRequest(BaseModel):
    exclude_session_id: str | None = None


@app.post("/communication/live-token")
async def post_comm_live_token(
    payload: CommLiveTokenRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=35) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()
        profile, settings, cd_resp = await asyncio.gather(
            _require_onboarded(client, user_id),
            get_app_settings(client, SUPABASE_URL, headers),
            client.post(
                f"{SUPABASE_URL}/rest/v1/rpc/check_ai_cooldown",
                headers={**headers, "Content-Type": "application/json"},
                json={"p_user": user_id, "p_cooldown_seconds": 5},
            ),
        )

        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Coach is temporarily paused by the administrator.",
            )

        user_key = (x_user_gemini_key or "").strip()
        if tutor_mode == "byok_only" and not user_key:
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings to start a live call.",
            )

        if cd_resp.status_code == 200 and cd_resp.json() is False:
            raise HTTPException(
                status_code=429,
                detail="Please wait a few seconds before starting another live call.",
            )

        server_key = (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
        effective_key = user_key or server_key

        try:
            return await create_live_call_session(
                client,
                api_key=effective_key,
                mode=payload.mode,
                difficulty=payload.difficulty,
                language_hint=payload.language_hint,
                recent_context=payload.recent_context,
                supabase_url=SUPABASE_URL,
                service_headers=headers,
                user_id=user_id,
                profile=profile,
                voice=payload.voice,
                language=payload.language,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc))




_TTS_LAST_HIT: dict[str, float] = {}


def _allow_tts_request(user_id: str, min_gap_sec: float = 0.6) -> bool:
    now = time.monotonic()
    last = _TTS_LAST_HIT.get(user_id, 0.0)
    if now - last < min_gap_sec:
        return False
    if len(_TTS_LAST_HIT) > 500:
        cutoff = now - 60.0
        for k in [uid for uid, ts in _TTS_LAST_HIT.items() if ts < cutoff]:
            _TTS_LAST_HIT.pop(k, None)
    _TTS_LAST_HIT[user_id] = now
    return True


@app.post("/communication/tts")
async def post_comm_tts(
    payload: CommTtsRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=35) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()
        _, settings = await asyncio.gather(
            _require_onboarded(client, user_id),
            get_app_settings(client, SUPABASE_URL, headers),
        )

        tutor_mode = settings.get("tutor_mode", "normal")
        if tutor_mode == "paused":
            raise HTTPException(
                status_code=503,
                detail="AI Coach is temporarily paused by the administrator.",
            )

        user_key = (x_user_gemini_key or "").strip()
        if tutor_mode == "byok_only" and not user_key:
            raise HTTPException(
                status_code=503,
                detail="High-traffic mode is active. Add your own free Gemini API key in Settings.",
            )

        if not _allow_tts_request(user_id):
            raise HTTPException(
                status_code=429,
                detail="Please wait a moment before playing another clip.",
            )

        server_key = (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
        effective_key = user_key or server_key

        try:
            audio_bytes, mime_type = await synthesize_comm_tts(
                client,
                api_key=effective_key,
                text=payload.text,
                voice=payload.voice,
                language=payload.language,
            )
            return Response(
                content=audio_bytes,
                media_type=mime_type,
                headers={"Cache-Control": "no-store"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc))


@app.post("/communication/live-save")
async def post_comm_live_save(
    payload: CommLiveSaveRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=45) as client:
        user_id = await _verify_user_token(client, authorization)
        profile = await _require_onboarded(client, user_id)
        try:
            result = await save_live_call_transcript(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                mode=payload.mode,
                difficulty=payload.difficulty,
                language_hint=payload.language_hint,
                turns=[t.model_dump() for t in payload.turns],
                session_id=payload.session_id,
                user_gemini_key=x_user_gemini_key,
                profile=profile,
            )
            # comm_session_stats_patch: persist Talk Balance & Speed (best-effort)
            sess_obj = result.get("session") if isinstance(result, dict) else None
            sess_id = sess_obj.get("id") if isinstance(sess_obj, dict) else None
            if sess_id:
                stats_patch: dict = {}
                raw_pct = payload.student_talk_pct
                if isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool):
                    stats_patch["student_talk_pct"] = max(0, min(100, round(raw_pct)))
                raw_wpm = payload.avg_wpm
                if isinstance(raw_wpm, (int, float)) and not isinstance(raw_wpm, bool) and 30 <= raw_wpm <= 260:
                    stats_patch["avg_wpm"] = round(raw_wpm)
                else:
                    saved_msgs = result.get("messages") if isinstance(result.get("messages"), list) else []
                    wpm_vals = [
                        round(m["wpm"])
                        for m in saved_msgs
                        if isinstance(m, dict)
                        and m.get("role") == "user"
                        and isinstance(m.get("wpm"), (int, float))
                        and not isinstance(m.get("wpm"), bool)
                        and 30 <= m["wpm"] <= 260
                    ]
                    if wpm_vals:
                        stats_patch["avg_wpm"] = round(sum(wpm_vals) / len(wpm_vals))
                if stats_patch:
                    try:
                        p_res = await client.patch(
                            f"{SUPABASE_URL}/rest/v1/comm_sessions?id=eq.{sess_id}&user_id=eq.{user_id}",
                            headers={**_service_headers(), "Content-Type": "application/json"},
                            json=stats_patch,
                            timeout=10.0,
                        )
                        if p_res.status_code in (200, 204):
                            sess_obj.update(stats_patch)
                        else:
                            print(f"[live-save] comm_sessions stats patch skipped ({p_res.status_code}): {p_res.text[:180]}", flush=True)
                    except Exception as exc:
                        print(f"[live-save] comm_sessions stats patch failed: {exc}", flush=True)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.patch("/communication/sessions/{session_id}")
async def patch_comm_session(
    session_id: str,
    payload: CommUpdateSessionRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await update_comm_session_settings(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                session_id=session_id,
                difficulty=payload.difficulty,
                language_hint=payload.language_hint,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/clear-empty-sessions")
async def post_clear_empty_comm_sessions(
    payload: CommClearEmptyRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=25) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await clear_empty_comm_sessions(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                exclude_session_id=payload.exclude_session_id,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


# --- Phase 3: Communication prefs sync, Mistake Deck & Fluency Drills ---
from services.comm_drills import (
    delete_mistake_card,
    get_comm_prefs,
    list_drill_attempts,
    list_mistake_cards,
    record_drill_attempt,
    review_mistake_card,
    sync_mistake_cards,
    update_comm_prefs,
)


class CommPrefsUpdateRequest(BaseModel):
    comm_goal: str | None = None
    comm_level: Literal["beginner", "intermediate", "advanced"] | None = None
    comm_voice: str | None = None
    comm_accent: Literal["en-IN", "en-US", "en-GB", "en-AU"] | None = None


class CommMistakeSyncRequest(BaseModel):
    limit: int = 120


class CommMistakeReviewRequest(BaseModel):
    rating: Literal["again", "good", "easy"]
    spoken_text: str | None = None


class CommDrillAttemptRequest(BaseModel):
    drill_type: Literal["jam_60s", "fluency_432", "shadow_audio", "listen_summarize", "mistake_review"]
    prompt_text: str = ""
    transcript: str = ""
    duration_sec: float | None = None
    target_sec: float | None = None
    accent_code: Literal["en-IN", "en-US", "en-GB", "en-AU"] | None = None


@app.get("/communication/prefs")
async def get_my_comm_prefs(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await get_comm_prefs(
                client, SUPABASE_URL, _service_headers(), user_id=user_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.patch("/communication/prefs")
async def patch_my_comm_prefs(
    payload: CommPrefsUpdateRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await update_comm_prefs(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                updates=payload.model_dump(exclude_unset=True),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/mistakes/sync")
async def post_sync_comm_mistakes(
    payload: CommMistakeSyncRequest | None = None,
    authorization: str | None = Header(default=None),
):
    limit = payload.limit if payload is not None else 120
    async with httpx.AsyncClient(timeout=25) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await sync_mistake_cards(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.get("/communication/mistakes")
async def get_my_comm_mistakes(
    status: str = "due",
    limit: int = 30,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await list_mistake_cards(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                status_filter=status,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/mistakes/{card_id}/review")
async def post_review_comm_mistake(
    card_id: str,
    payload: CommMistakeReviewRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await review_mistake_card(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                card_id=card_id,
                rating=payload.rating,
                spoken_text=payload.spoken_text,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/communication/mistakes/{card_id}")
async def delete_my_comm_mistake(
    card_id: str,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await delete_mistake_card(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                card_id=card_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/communication/drills/attempt")
async def post_comm_drill_attempt(
    payload: CommDrillAttemptRequest,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await record_drill_attempt(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                drill_type=payload.drill_type,
                prompt_text=payload.prompt_text,
                transcript=payload.transcript,
                duration_sec=payload.duration_sec,
                target_sec=payload.target_sec,
                accent_code=payload.accent_code,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.get("/communication/drills/attempts")
async def get_my_comm_drill_attempts(
    drill_type: str | None = None,
    limit: int = 20,
    authorization: str | None = Header(default=None),
):
    async with httpx.AsyncClient(timeout=20) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await list_drill_attempts(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                drill_type=drill_type,
                limit=limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))


# --- Phase 3 Step 4: Shadow & Pronunciation Lab ---
from services.comm_audio import evaluate_shadow_audio


class CommAudioEvalRequest(BaseModel):
    audio_b64: str
    mime_type: str = "audio/webm"
    target_text: str = ""
    accent_code: Literal["en-IN", "en-US", "en-GB", "en-AU"] = "en-IN"
    duration_sec: float | None = None


@app.post("/communication/audio-eval")
async def post_comm_audio_eval(
    payload: CommAudioEvalRequest,
    authorization: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None, alias="X-User-Gemini-Key"),
):
    async with httpx.AsyncClient(timeout=50) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        try:
            return await evaluate_shadow_audio(
                client,
                SUPABASE_URL,
                _service_headers(),
                user_id=user_id,
                audio_b64=payload.audio_b64,
                mime_type=payload.mime_type,
                target_text=payload.target_text,
                accent_code=payload.accent_code,
                duration_sec=payload.duration_sec,
                user_gemini_key=x_user_gemini_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
