import asyncio
import io
import re
import httpx
from pypdf import PdfReader
from services.embeddings import get_embedding

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_PAGES = 40
MAX_CHUNKS_PER_DOC = 140
MAX_DOCS_PER_USER = 5
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 120


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_and_chunk_pdf(pdf_bytes: bytes) -> tuple[int, list[dict]]:
    if len(pdf_bytes) > MAX_FILE_BYTES:
        raise ValueError("PDF exceeds the 5 MB limit.")
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("Invalid file format. Please upload a valid PDF.")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("The uploaded PDF has no pages.")
    if page_count > MAX_PAGES:
        raise ValueError(f"PDF has {page_count} pages. Max allowed is {MAX_PAGES} pages.")

    chunks: list[dict] = []
    chunk_index = 0

    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = _clean_text(raw)
        if len(cleaned) < 25:
            continue

        start = 0
        text_len = len(cleaned)
        while start < text_len and len(chunks) < MAX_CHUNKS_PER_DOC:
            end = min(start + CHUNK_SIZE, text_len)
            if end < text_len:
                # Prefer breaking at a sentence or whitespace boundary
                split_at = max(cleaned.rfind(". ", start + 250, end), cleaned.rfind("\n", start + 250, end))
                if split_at != -1:
                    end = split_at + 1

            piece = cleaned[start:end].strip()
            if len(piece) >= 25:
                chunks.append(
                    {
                        "page_number": page_num,
                        "chunk_index": chunk_index,
                        "content": piece,
                    }
                )
                chunk_index += 1

            if end >= text_len:
                break
            start = max(end - CHUNK_OVERLAP, start + 1)

        if len(chunks) >= MAX_CHUNKS_PER_DOC:
            break

    if not chunks:
        raise ValueError(
            "No selectable text found in this PDF. Scanned/image-only PDFs are not supported yet."
        )

    return page_count, chunks


async def ingest_student_pdf(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    filename: str,
    pdf_bytes: bytes,
) -> dict:
    # 1. Enforce per-student document cap
    existing_resp = await client.get(
        f"{supabase_url}/rest/v1/student_documents?user_id=eq.{user_id}&select=id",
        headers=service_headers,
    )
    if existing_resp.status_code == 200 and len(existing_resp.json()) >= MAX_DOCS_PER_USER:
        raise ValueError(
            f"You can store up to {MAX_DOCS_PER_USER} PDFs at a time. Delete an old PDF first."
        )

    # 2. Extract page-aware text chunks
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", filename).strip()[:120] or "notes.pdf"
    page_count, chunks = extract_and_chunk_pdf(pdf_bytes)

    # 3. Embed chunks with bounded concurrency via Cloudflare bge-m3
    sem = asyncio.Semaphore(4)

    async def _embed_one(item: dict) -> dict:
        async with sem:
            emb = await get_embedding(client, item["content"])
            return {**item, "embedding": _vector_literal(emb)}

    embedded_chunks = await asyncio.gather(*(_embed_one(c) for c in chunks))

    # 4. Create parent document record
    doc_resp = await client.post(
        f"{supabase_url}/rest/v1/student_documents",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        json={
            "user_id": user_id,
            "filename": safe_name,
            "file_size_bytes": len(pdf_bytes),
            "page_count": page_count,
            "chunk_count": len(embedded_chunks),
        },
    )
    if doc_resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed to save document metadata: {doc_resp.text[:200]}")

    doc_row = doc_resp.json()[0]
    doc_id = str(doc_row["id"])

    # 5. Insert vector chunks in batches of 20 (rollback doc row on failure)
    try:
        rows = [
            {
                "document_id": doc_id,
                "user_id": user_id,
                "page_number": c["page_number"],
                "chunk_index": c["chunk_index"],
                "content": c["content"],
                "embedding": c["embedding"],
            }
            for c in embedded_chunks
        ]
        for i in range(0, len(rows), 20):
            batch = rows[i : i + 20]
            ins = await client.post(
                f"{supabase_url}/rest/v1/student_doc_chunks",
                headers={**service_headers, "Content-Type": "application/json"},
                json=batch,
            )
            if ins.status_code not in (200, 201):
                raise RuntimeError(f"Chunk insert failed: {ins.text[:200]}")
    except Exception:
        await client.delete(
            f"{supabase_url}/rest/v1/student_documents?id=eq.{doc_id}",
            headers=service_headers,
        )
        raise

    return doc_row


async def retrieve_student_chunks(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    question: str,
    document_ids: list[str] | None = None,
    match_count: int = 4,
    min_similarity: float = 0.35,
) -> list[dict]:
    query_emb = await get_embedding(client, question)
    payload: dict[str, object] = {
        "p_user_id": user_id,
        "p_query_embedding": _vector_literal(query_emb),
        "p_match_count": match_count,
        "p_min_similarity": min_similarity,
    }
    if document_ids:
        payload["p_document_ids"] = document_ids

    resp = await client.post(
        f"{supabase_url}/rest/v1/rpc/match_student_chunks",
        headers={**service_headers, "Content-Type": "application/json"},
        json=payload,
        timeout=20.0,
    )
    if resp.status_code != 200:
        return []
    rows = resp.json()
    return rows if isinstance(rows, list) else []

