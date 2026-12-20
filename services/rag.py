import asyncio
import base64
import csv
import io
import os
import re
from pathlib import Path
import httpx
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader
from services.embeddings import get_embedding

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_UNITS = 60  # max pages / slides / sheets
MAX_CHUNKS_PER_DOC = 140
MAX_DOCS_PER_USER = 10
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 120

IMAGE_MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".sql", ".json", ".js", ".ts", ".tsx",
    ".jsx", ".html", ".css", ".c", ".cpp", ".java", ".xml", ".yaml", ".yml",
}

SUPPORTED_EXTENSIONS = (
    {".pdf", ".pptx", ".docx", ".xlsx", ".csv"}
    | set(IMAGE_MIME_MAP.keys())
    | TEXT_EXTENSIONS
)

LEGACY_UNSUPPORTED = {".doc", ".ppt", ".xls"}

THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_sections(sections: list[tuple[int, str]]) -> list[dict]:
    chunks: list[dict] = []
    chunk_index = 0
    for unit_num, raw_text in sections:
        cleaned = _clean_text(raw_text)
        if len(cleaned) < 15:
            continue

        start = 0
        text_len = len(cleaned)
        while start < text_len and len(chunks) < MAX_CHUNKS_PER_DOC:
            end = min(start + CHUNK_SIZE, text_len)
            if end < text_len:
                split_at = max(
                    cleaned.rfind(". ", start + 250, end),
                    cleaned.rfind("\n", start + 250, end),
                )
                if split_at != -1:
                    end = split_at + 1

            piece = cleaned[start:end].strip()
            if len(piece) >= 15:
                chunks.append(
                    {
                        "page_number": unit_num,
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
    return chunks


def _extract_pdf(file_bytes: bytes) -> tuple[str, str, int, list[dict]]:
    if not file_bytes.startswith(b"%PDF"):
        raise ValueError("Invalid PDF file header.")
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("The uploaded PDF has no pages.")
    if page_count > MAX_UNITS:
        raise ValueError(f"PDF has {page_count} pages. Max allowed is {MAX_UNITS} pages.")

    sections = [(idx, page.extract_text() or "") for idx, page in enumerate(reader.pages, start=1)]
    chunks = _chunk_sections(sections)
    if not chunks:
        raise ValueError(
            "No selectable text found in this PDF. For scanned pages, upload clear PNG/JPG screenshots instead."
        )
    return "pdf", "p.", page_count, chunks


def _extract_pptx(file_bytes: bytes) -> tuple[str, str, int, list[dict]]:
    try:
        prs = Presentation(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read PowerPoint (.pptx) file: {exc}") from exc

    slide_count = len(prs.slides)
    if slide_count == 0:
        raise ValueError("The uploaded presentation has no slides.")
    if slide_count > MAX_UNITS:
        raise ValueError(f"Presentation has {slide_count} slides. Max allowed is {MAX_UNITS}.")

    sections: list[tuple[int, str]] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes_txt = slide.notes_slide.notes_text_frame.text.strip()
                if notes_txt:
                    parts.append(f"Speaker Notes: {notes_txt}")
        except Exception:
            pass
        if parts:
            sections.append((idx, "\n".join(parts)))

    chunks = _chunk_sections(sections)
    if not chunks:
        raise ValueError("No readable text found in this PowerPoint file.")
    return "pptx", "Slide", slide_count, chunks


def _extract_docx(file_bytes: bytes) -> tuple[str, str, int, list[dict]]:
    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not read Word (.docx) file: {exc}") from exc

    blocks: list[str] = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            blocks.append(t)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    if not blocks:
        raise ValueError("No readable text found in this Word document.")

    sections: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_len = 0
    sec_num = 1
    for b in blocks:
        buf.append(b)
        buf_len += len(b)
        if buf_len >= 2500:
            sections.append((sec_num, "\n".join(buf)))
            sec_num += 1
            buf = []
            buf_len = 0
    if buf:
        sections.append((sec_num, "\n".join(buf)))

    chunks = _chunk_sections(sections)
    if not chunks:
        raise ValueError("No usable text extracted from this Word document.")
    return "docx", "Section", len(sections), chunks


def _extract_xlsx(file_bytes: bytes) -> tuple[str, str, int, list[dict]]:
    try:
        wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    except Exception as exc:
        raise ValueError(f"Could not read Excel (.xlsx) file: {exc}") from exc

    sheet_names = wb.sheetnames[:MAX_UNITS]
    if not sheet_names:
        raise ValueError("The uploaded Excel workbook has no sheets.")

    sections: list[tuple[int, str]] = []
    for idx, name in enumerate(sheet_names, start=1):
        ws = wb[name]
        lines = [f"Sheet: {name}"]
        row_count = 0
        for row in ws.iter_rows(values_only=True):
            vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
            if vals:
                lines.append(" | ".join(vals))
                row_count += 1
            if row_count >= 400:
                break
        if len(lines) > 1:
            sections.append((idx, "\n".join(lines)))
    wb.close()

    chunks = _chunk_sections(sections)
    if not chunks:
        raise ValueError("No non-empty cells found in this Excel workbook.")
    return "xlsx", "Sheet", len(sheet_names), chunks


def _extract_csv(file_bytes: bytes) -> tuple[str, str, int, list[dict]]:
    text = file_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    lines: list[str] = []
    for i, row in enumerate(reader):
        vals = [c.strip() for c in row if c.strip()]
        if vals:
            lines.append(" | ".join(vals))
        if i >= 500:
            break
    if not lines:
        raise ValueError("The uploaded CSV file is empty.")
    chunks = _chunk_sections([(1, "\n".join(lines))])
    return "csv", "Part", 1, chunks


def _extract_text_file(ext: str, file_bytes: bytes) -> tuple[str, str, int, list[dict]]:
    text = file_bytes.decode("utf-8", errors="replace").strip()
    if len(text) < 15:
        raise ValueError("The uploaded text/code file has too little readable content.")
    chunks = _chunk_sections([(1, text)])
    file_type = ext.lstrip(".") or "txt"
    return file_type, "Part", 1, chunks


def _strip_think_tags(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


async def _extract_image_with_vision(
    client: httpx.AsyncClient,
    ext: str,
    file_bytes: bytes,
    user_gemini_key: str | None = None,
) -> tuple[str, str, int, list[dict]]:
    gemini_keys = [
        k
        for k in dict.fromkeys(
            [
                (user_gemini_key or "").strip(),
                os.getenv("GEMINI_API_KEY", "").strip(),
                os.getenv("GEMINI_API_KEY_1", "").strip(),
                os.getenv("GEMINI_API_KEY_2", "").strip(),
                os.getenv("GEMINI_KEY_1", "").strip(),
                os.getenv("GEMINI_KEY_2", "").strip(),
                os.getenv("GOOGLE_API_KEY", "").strip(),
            ]
        )
        if k
    ]
    groq_keys = [
        k
        for k in dict.fromkeys(
            [
                os.getenv("GROQ_API_KEY", "").strip(),
                os.getenv("GROQ_API_KEY_1", "").strip(),
                os.getenv("GROQ_KEY", "").strip(),
            ]
        )
        if k
    ]

    if not gemini_keys and not groq_keys:
        raise ValueError(
            "Image indexing requires a Gemini or Groq API key. Add your free Gemini key in Settings or configure backend keys."
        )

    mime_type = IMAGE_MIME_MAP[ext]
    b64_img = base64.b64encode(file_bytes).decode("ascii")
    prompt = (
        "Transcribe ALL readable text, equations, formulas, code, tables, and diagram labels from this study image. "
        "If it shows a diagram or flowchart (e.g., ER diagram, neural network, circuit, memory hierarchy), "
        "briefly describe the components and connections accurately in plain text. "
        "Do not invent text that is not visible."
    )

    errors: list[str] = []
    extracted = ""

    # 1. Try Gemini Vision (current active multimodal models)
    gemini_models = [
        m
        for m in dict.fromkeys(
            [
                os.getenv("GEMINI_VISION_MODEL", "").strip(),
                os.getenv("GEMINI_MODEL", "").strip(),
                "gemini-3.8-flash",
                "gemini-helium",
                "gemini-4-neon",
                "gemini-2.5-flash",
            ]
        )
        if m
    ]
    gemini_payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1500},
    }

    for key in gemini_keys:
        for model in gemini_models:
            try:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
                    json=gemini_payload,
                    timeout=35.0,
                )
                if resp.status_code != 200:
                    errors.append(f"gemini/{model}={resp.status_code}")
                    continue
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    errors.append(f"gemini/{model}=empty")
                    continue
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = _strip_think_tags(
                    "\n".join(str(p.get("text") or "") for p in parts)
                )
                if len(text) >= 15:
                    extracted = text
                    break
                errors.append(f"gemini/{model}=short")
            except Exception as exc:
                errors.append(f"gemini/{model}={type(exc).__name__}")
                continue
        if extracted:
            break

    # 2. Fail over to Groq Vision (qwen/qwen3.8-27b & llama-4-scout)
    if not extracted and groq_keys:
        groq_models = [
            m
            for m in dict.fromkeys(
                [
                    os.getenv("GROQ_VISION_MODEL", "").strip(),
                    "qwen/qwen3.8-27b",
                    "meta-llama/llama-4-scout-17b-16e-instruct",
                ]
            )
            if m
        ]
        data_uri = f"data:{mime_type};base64,{b64_img}"
        for key in groq_keys:
            for model in groq_models:
                try:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {"type": "image_url", "image_url": {"url": data_uri}},
                                    ],
                                }
                            ],
                            "temperature": 0.1,
                            "max_tokens": 1500,
                        },
                        timeout=35.0,
                    )
                    if resp.status_code != 200:
                        errors.append(f"groq/{model}={resp.status_code}")
                        continue
                    data = resp.json()
                    choices = data.get("choices") or []
                    msg = (choices[0].get("message") or {}) if choices else {}
                    text = _strip_think_tags(str(msg.get("content") or ""))
                    if len(text) >= 15:
                        extracted = text
                        break
                    errors.append(f"groq/{model}=short")
                except Exception as exc:
                    errors.append(f"groq/{model}={type(exc).__name__}")
                    continue
            if extracted:
                break

    if not extracted:
        summary = ", ".join(errors[:5]) if errors else "no response"
        raise ValueError(
            f"Could not extract text from this image ({summary}). "
            "Try a clearer image under 3 MB, retry shortly, or add your personal Gemini key in Settings."
        )

    chunks = _chunk_sections([(1, extracted)])
    if not chunks:
        raise ValueError("Extracted image content was too short to index.")
    return "image", "Image", 1, chunks


async def ingest_student_file(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    user_id: str,
    filename: str,
    file_bytes: bytes,
    user_gemini_key: str | None = None,
) -> dict:
    if len(file_bytes) > MAX_FILE_BYTES:
        raise ValueError("File exceeds the 5 MB limit.")
    if len(file_bytes) == 0:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext in LEGACY_UNSUPPORTED:
        raise ValueError(
            f"Legacy {ext} files are not supported on the free server. Please save/export as .docx, .pptx, .xlsx, or .pdf first."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Supported: PDF, PPTX, DOCX, XLSX, CSV, PNG/JPG/WEBP images, and TXT/MD/code files."
        )

    # 1. Enforce per-student file cap
    existing_resp = await client.get(
        f"{supabase_url}/rest/v1/student_documents?user_id=eq.{user_id}&select=id",
        headers=service_headers,
    )
    if existing_resp.status_code == 200 and len(existing_resp.json()) >= MAX_DOCS_PER_USER:
        raise ValueError(
            f"You can store up to {MAX_DOCS_PER_USER} files at a time. Delete an old file first."
        )

    # 2. Extract format-appropriate text chunks
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", filename).strip()[:120] or f"file{ext}"
    if ext == ".pdf":
        file_type, unit_label, unit_count, chunks = _extract_pdf(file_bytes)
    elif ext == ".pptx":
        file_type, unit_label, unit_count, chunks = _extract_pptx(file_bytes)
    elif ext == ".docx":
        file_type, unit_label, unit_count, chunks = _extract_docx(file_bytes)
    elif ext == ".xlsx":
        file_type, unit_label, unit_count, chunks = _extract_xlsx(file_bytes)
    elif ext == ".csv":
        file_type, unit_label, unit_count, chunks = _extract_csv(file_bytes)
    elif ext in IMAGE_MIME_MAP:
        file_type, unit_label, unit_count, chunks = await _extract_image_with_vision(
            client, ext, file_bytes, user_gemini_key=user_gemini_key
        )
    else:
        file_type, unit_label, unit_count, chunks = _extract_text_file(ext, file_bytes)

    # 3. Embed chunks with bounded concurrency via Cloudflare bge-m3
    sem = asyncio.Semaphore(4)

    async def _embed_one(item: dict) -> dict:
        async with sem:
            emb = await get_embedding(client, item["content"])
            return {**item, "embedding": _vector_literal(emb)}

    embedded_chunks = await asyncio.gather(*(_embed_one(c) for c in chunks))

    # 4. Save parent file record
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
            "file_type": file_type,
            "unit_label": unit_label,
            "file_size_bytes": len(file_bytes),
            "page_count": unit_count,
            "chunk_count": len(embedded_chunks),
        },
    )
    if doc_resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed to save file metadata: {doc_resp.text[:200]}")

    doc_row = doc_resp.json()[0]
    doc_id = str(doc_row["id"])

    # 5. Insert vector chunks in batches of 20 (rollback on failure)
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


# Backward-compatible alias
ingest_student_pdf = ingest_student_file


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
