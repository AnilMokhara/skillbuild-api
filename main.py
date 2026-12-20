import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

from services.exam_grader import build_r23_exam_prompts, grade_descriptive_answer
from services.mock_tests import generate_mock_test, grade_and_save_mock_test
from services.rag import ingest_student_pdf
from services.admin_ops import delete_qa_cache_entry, delete_tutor_report, list_qa_cache, list_tutor_reports
from services.tutor import handle_tutor_message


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
    regulation: str
    semester: int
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
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        subjects_resp = await client.get(f"{SUPABASE_URL}/rest/v1/subjects?select=*", headers=headers)
        units_resp = await client.get(f"{SUPABASE_URL}/rest/v1/units?select=*", headers=headers)
        topics_resp = await client.get(f"{SUPABASE_URL}/rest/v1/topics?select=*", headers=headers)

        for resp in (subjects_resp, units_resp, topics_resp):
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)

        return {
            "subjects": subjects_resp.json(),
            "units": units_resp.json(),
            "topics": topics_resp.json(),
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
        exams_resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/exam_answer_attempts?user_id=eq.{user_id}&order=created_at.desc&select=*",
            headers=headers,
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
        }


@app.delete("/me/account")
async def delete_my_account(authorization: str | None = Header(default=None)):
    async with httpx.AsyncClient(timeout=15) as client:
        user_id = await _verify_user_token(client, authorization)
        headers = _service_headers()

        for table in (
            "exam_answer_attempts",
            "mock_test_attempts",
            "student_doc_chunks",
            "student_documents",
            "tutor_reports",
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
):
    filename = file.filename or "notes.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    pdf_bytes = await file.read()
    async with httpx.AsyncClient(timeout=90) as client:
        user_id = await _verify_user_token(client, authorization)
        await _require_onboarded(client, user_id)
        headers = _service_headers()

        try:
            doc = await ingest_student_pdf(
                client=client,
                supabase_url=SUPABASE_URL,
                service_headers=headers,
                user_id=user_id,
                filename=filename,
                pdf_bytes=pdf_bytes,
            )
            return {"ok": True, "document": doc}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"PDF indexing failed: {exc}")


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
