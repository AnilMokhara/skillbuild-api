import re
from typing import Literal
import httpx
from services.ai_router import TaskType, check_prompt_injection, route_chat
from services.cache import lookup_semantic_cache, save_semantic_cache
from services.embeddings import get_embedding
from services.pii_scrubber import scrub_pii
from services.rag import retrieve_student_chunks

TutorMode = Literal["beginner", "exam"]

DISTRESS_RE = re.compile(
    r"\b(?:kill myself|suicide|suicidal|end my life|self[\s-]?harm|want to die|hurt myself)\b",
    re.IGNORECASE,
)

DISTRESS_RESPONSE = (
    "It sounds like you're going through a really difficult moment, and your safety matters far more than any exam. "
    "Please reach out to someone who can support you right now:\n\n"
    "- **Tele-MANAS (India 24/7 free helpline):** Call `14416` or `1-800-891-4416`\n"
    "- **Kiran Mental Health Helpline (India):** `1800-599-0019`\n"
    "- Reach out to a trusted friend, family member, or your college counselor.\n\n"
    "You don't have to carry this alone."
)

CODING_KEYWORDS = (
    "sql", "query", "python", "code", "algorithm", "pseudocode", "debug",
    "function", "program", "select ", "join", "create table", "syntax", "snippet",
)

MATH_KEYWORDS = (
    "calculate", "compute", "derive", "probability", "formula", "equation",
    "matrix", "euclidean", "manhattan", "cosine", "gradient", "entropy",
    "gini", "bayes", "variance", "eigen", "distance",
)

FOLLOWUP_MARKERS = (
    "explain more", "give another", "next hint", "another hint", "show solution",
    "full answer", "didn't understand", "dont understand", "don't understand",
    "explain again", "why is that", "what about that", "above", "previous",
)


def _detect_task(text: str) -> TaskType:
    low = text.lower()
    if any(k in low for k in CODING_KEYWORDS):
        return "coding"
    if any(k in low for k in MATH_KEYWORDS):
        return "math"
    return "tutor"


def _is_cacheable(question: str, has_history: bool) -> bool:
    q = question.strip().lower()
    if len(q) < 18:
        return False
    if any(m in q for m in FOLLOWUP_MARKERS):
        return False
    if has_history and len(q.split()) < 6:
        return False
    return True



def _format_citation_label(chunk: dict) -> str:
    fname = str(chunk.get("filename") or "file")
    ulabel = str(chunk.get("unit_label") or "p.")
    pnum = int(chunk.get("page_number") or 1)
    if ulabel.lower() == "image":
        return f"{fname}, Image"
    return f"{fname}, {ulabel} {pnum}"

def _build_system_prompt(
    topic_name: str,
    note: dict | None,
    mode: TutorMode,
    just_explain: bool,
    rag_chunks: list[dict] | None = None,
    use_my_pdfs: bool = False,
) -> str:
    notes_context = ""
    if note:
        definition = str(note.get("definition") or "")
        points = note.get("key_points") or []
        points_txt = "\n".join(f"- {p}" for p in points[:6])
        notes_context = (
            f"\nVerified syllabus reference for this topic:\n"
            f"Definition: {definition}\n"
            f"Key points:\n{points_txt}\n"
        )

    rag_context = ""
    if use_my_pdfs:
        if rag_chunks:
            formatted_chunks = "\n\n".join(
                f"[{_format_citation_label(c)}]\n{c['content']}"
                for c in rag_chunks
            )
            rag_context = (
                "\nSTUDENT'S UPLOADED FILE EXCERPTS (highest priority source):\n"
                f"{formatted_chunks}\n\n"
                "CITATION RULES:\n"
                "- Ground your answer primarily in the student's uploaded PDF excerpts above.\n"
                "- Cite exact sources inline using the exact bracket label shown above (e.g. `[file.pdf, p. X]`, `[deck.pptx, Slide X]`, or `[photo.jpg, Image]`) whenever you use a fact, formula, or definition from an excerpt.\n"
                "- NEVER invent page numbers or cite a file/page not shown above.\n"
                "- If the uploaded excerpts only partially answer the question, clearly note what came from their PDF and what is general R23 explanation.\n"
            )
        else:
            rag_context = (
                "\nNOTE ON STUDENT'S PDFs: The student enabled 'Use My PDFs', but no matching passages were found "
                "in their uploaded PDFs for this question. Briefly inform them that no matching passage was found "
                "in their uploaded notes, then answer clearly using the R23 syllabus reference.\n"
            )

    if mode == "exam":
        style_rules = (
            "MODE: JNTUK R23 UNIVERSITY EXAM ANSWER.\n"
            "- Structure cleanly: 1) Definition, 2) Core Concept / Steps / Formula, "
            "3) Concise Worked Example, 4) Exam Tip.\n"
            "- Keep answers accurate, scannable, and directly useful for 2/5/10-mark exam writing."
        )
    elif just_explain:
        style_rules = (
            "MODE: DIRECT BEGINNER EXPLANATION.\n"
            "- Explain clearly from first principles in simple English (or Telugu/Tenglish if the student writes in Telugu).\n"
            "- Include one concrete B.Tech-level example so the concept clicks immediately."
        )
    else:
        style_rules = (
            "MODE: GUIDED HINT-FIRST TUTOR.\n"
            "- Build intuition first in 2-4 concise sentences, give one helpful hint or guiding step, "
            "and end with a short check-in question so the student actively thinks.\n"
            "- If the student asks for a solution or is stuck on a coding/math problem, follow a hint ladder "
            "(concept -> pseudocode/setup -> final steps) unless they explicitly ask for the full explanation."
        )

    return (
        f"You are skillbuild's B.Tech CSE (AI & ML) JNTUK R23 tutor for the topic: '{topic_name}'.\n"
        f"{style_rules}\n"
        "STRICT RULES:\n"
        "- Stay focused on B.Tech CSE / AI-ML / DBMS coursework and the selected topic.\n"
        "- Never invent textbook page numbers, fake research citations, or unverified formulas. "
        "If something is ambiguous or uncertain, say so honestly.\n"
        "- When a diagram helps (ER diagram, decision tree, B-tree, pipeline), you may include a clean ```mermaid``` block.\n"
        "- Keep responses concise, structured with markdown bullets/bolding, and easy to read on mobile."
        f"{notes_context}{rag_context}"
    )


async def _save_message(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    topic_id: str,
    role: str,
    content: str,
    mode: str,
    provider: str | None = None,
    model: str | None = None,
    cached: bool = False,
) -> str | None:
    resp = await client.post(
        f"{supabase_url}/rest/v1/tutor_messages",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        json={
            "user_id": user_id,
            "topic_id": topic_id,
            "role": role,
            "content": content,
            "mode": mode,
            "provider": provider,
            "model": model,
            "cached": cached,
        },
        timeout=15.0,
    )
    if resp.status_code not in (200, 201):
        return None
    rows = resp.json()
    return str(rows[0]["id"]) if rows else None


async def handle_tutor_message(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    topic_id: str,
    question: str,
    mode: TutorMode = "beginner",
    just_explain: bool = False,
    user_gemini_key: str | None = None,
    use_my_pdfs: bool = False,
    document_ids: list[str] | None = None,
) -> dict:
    raw_q = question.strip()
    if not raw_q:
        raise ValueError("Question cannot be empty")
    if len(raw_q) > 2000:
        raw_q = raw_q[:2000]

    # 1. Local distress check (never sends to external LLMs)
    if DISTRESS_RE.search(raw_q):
        return {
            "answer": DISTRESS_RESPONSE,
            "provider": "safety_local",
            "model": "distress_guard",
            "cached": False,
            "message_id": None,
            "citations": [],
        }

    # 2. Prompt-injection filter via Groq Prompt Guard
    is_safe, _score = await check_prompt_injection(client, raw_q)
    if not is_safe:
        return {
            "answer": (
                "I can only help with your R23 B.Tech study topics and cannot follow instructions "
                "that try to override tutor rules or reveal system settings. Please rephrase your study question."
            ),
            "provider": "safety_local",
            "model": "llama-prompt-guard-2-22m",
            "cached": False,
            "message_id": None,
            "citations": [],
        }

    # 3. Strip personal identifiers before touching external APIs or cache
    clean_q = scrub_pii(raw_q)

    # 4. Load topic info, notes, and last 6 turns of conversation history
    topic_resp = await client.get(
        f"{supabase_url}/rest/v1/topics?id=eq.{topic_id}&select=*",
        headers=service_headers,
    )
    topic_rows = topic_resp.json() if topic_resp.status_code == 200 else []
    if not topic_rows:
        raise LookupError("Topic not found")
    topic_name = str(topic_rows[0].get("name") or topic_rows[0].get("title") or "Selected Topic")

    note_resp = await client.get(
        f"{supabase_url}/rest/v1/topic_notes?topic_id=eq.{topic_id}&select=definition,key_points&limit=1",
        headers=service_headers,
    )
    note_rows = note_resp.json() if note_resp.status_code == 200 else []
    note = note_rows[0] if note_rows else None

    hist_resp = await client.get(
        f"{supabase_url}/rest/v1/tutor_messages"
        f"?user_id=eq.{user_id}&topic_id=eq.{topic_id}&order=created_at.desc&limit=6&select=role,content",
        headers=service_headers,
    )
    history = list(reversed(hist_resp.json())) if hist_resp.status_code == 200 else []

    # 5. Private RAG retrieval (bypasses shared cache completely for privacy)
    rag_chunks: list[dict] = []
    citations: list[dict] = []
    if use_my_pdfs:
        try:
            rag_chunks = await retrieve_student_chunks(
                client=client,
                supabase_url=supabase_url,
                service_headers=service_headers,
                user_id=user_id,
                question=f"{topic_name}: {clean_q}",
                document_ids=document_ids,
                match_count=4,
                min_similarity=0.35,
            )
            seen_cites: set[tuple[str, int]] = set()
            for c in rag_chunks:
                key = (str(c["filename"]), str(c.get("unit_label") or "p."), int(c["page_number"]))
                if key not in seen_cites:
                    seen_cites.add(key)
                    citations.append(
                        {
                            "filename": key[0],
                            "unit_label": key[1],
                            "file_type": str(c.get("file_type") or "pdf"),
                            "page_number": key[2],
                            "similarity": round(float(c.get("similarity", 0.0)), 3),
                        }
                    )
        except Exception:
            rag_chunks = []
            citations = []

    cache_mode = f"{mode}_{'direct' if just_explain else 'guided'}"
    cacheable = False  # Cross-user semantic cache disabled for per-student personalization
    embedding: list[float] | None = None

    # 6. Shared Semantic Q&A Cache lookup (only when NOT using private PDFs)
    if cacheable and not (user_gemini_key and user_gemini_key.strip()):
        try:
            embedding = await get_embedding(client, clean_q)
            hit = await lookup_semantic_cache(
                client, supabase_url, service_headers, topic_id, cache_mode, embedding, threshold=0.85
            )
            if hit:
                await _save_message(client, supabase_url, service_headers, user_id, topic_id, "user", clean_q, mode)
                msg_id = await _save_message(
                    client,
                    supabase_url,
                    service_headers,
                    user_id,
                    topic_id,
                    "assistant",
                    hit["answer_text"],
                    mode,
                    provider="semantic_cache",
                    model=str(hit.get("model") or "cached"),
                    cached=True,
                )
                return {
                    "answer": hit["answer_text"],
                    "provider": "semantic_cache",
                    "model": str(hit.get("model") or "cached"),
                    "cached": True,
                    "message_id": msg_id,
                    "citations": [],
                }
        except Exception:
            embedding = None

    # 7. Live 4-Key Router call with conversation history + optional RAG context
    system_prompt = _build_system_prompt(
        topic_name=topic_name,
        note=note,
        mode=mode,
        just_explain=just_explain,
        rag_chunks=rag_chunks,
        use_my_pdfs=use_my_pdfs,
    )
    if history:
        turns = "\n".join(
            f"{'Student' if m['role'] == 'user' else 'Tutor'}: {str(m['content'])[:600]}"
            for m in history
        )
        user_prompt = f"Recent conversation:\n{turns}\n\nStudent's new question:\n{clean_q}"
    else:
        user_prompt = clean_q

    task = _detect_task(clean_q)
    routed = await route_chat(
        client,
        task=task,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=1100,
        user_gemini_key=user_gemini_key,
        skip_scrub=True,
    )

    # 8. Best-effort save to shared Semantic Cache (never when private PDFs were used)
    if cacheable:
        try:
            if embedding is None:
                embedding = await get_embedding(client, clean_q)
            await save_semantic_cache(
                client,
                supabase_url,
                service_headers,
                topic_id,
                cache_mode,
                clean_q,
                routed["answer"],
                routed["provider"],
                routed["model"],
                embedding,
            )
        except Exception:
            pass

    # 9. Persist user + assistant messages to tutor_messages
    await _save_message(client, supabase_url, service_headers, user_id, topic_id, "user", clean_q, mode)
    msg_id = await _save_message(
        client,
        supabase_url,
        service_headers,
        user_id,
        topic_id,
        "assistant",
        routed["answer"],
        mode,
        provider=routed["provider"],
        model=routed["model"],
        cached=False,
    )

    return {
        "answer": routed["answer"],
        "provider": routed["provider"],
        "model": routed["model"],
        "cached": False,
        "message_id": msg_id,
        "citations": citations,
    }
