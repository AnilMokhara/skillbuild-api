# SkillBuild API

Backend REST API for **SkillBuild** — an AI-powered study platform built for **Computer Science and related students (primarily B.Tech)**. Built with **FastAPI** and **Python**, it powers curriculum management, progress tracking, multi-format document ingestion & RAG, timed mock tests, AI-assisted exam grading, guided tutoring, semantic QA caching, and admin review workflows.

**[Live API](https://skillbuild-api.onrender.com)** · **[Frontend App](https://skillbuild-web.vercel.app)** · **[Frontend Repository](https://github.com/AnilMokhara/skillbuild-web)**

---

## Overview

**SkillBuild API** serves as the server-side layer behind the [SkillBuild web application](https://skillbuild-web.vercel.app). It connects to **Supabase** (Auth and PostgREST) and routes AI, vision, and embedding requests across **Gemini**, **Groq**, **OpenRouter**, and **Cloudflare** through a modular services layer designed to scale across CS and B.Tech subjects and curricula.

### Architecture

```text
SkillBuild Web (Next.js App Router · Vercel)
        │
        ▼
SkillBuild API (FastAPI · Render)
   ├── Supabase Auth & REST API   (Token verification, profiles, content, cache, attempts)
   ├── Multi-Provider AI Layer    (Gemini · Groq · OpenRouter · Cloudflare Embeddings)
   ├── Multi-Format RAG Engine    (PDF · PPTX · DOCX · XLSX · Images with Vision failover)
   └── Admin Review & Operations  (Role-gated approvals, tutor reports, cache management)
```

---

## Key Features

- **Role-Based Access Control:** Server-side Supabase bearer token verification (`_verify_user_token`), onboarding checks (`_require_onboarded`), and role guards (`_require_admin` restricting admin routes to `admin` and `reviewer` roles).
- **Multi-Provider AI Router:** Centralized request routing (`services/ai_router.py`) supporting **Gemini**, **Groq**, and **OpenRouter** (with `WEB_ORIGIN` passed as `HTTP-Referer` for OpenRouter requests).
- **Semantic Caching & Embeddings:** Dedicated embedding generation via **Cloudflare** (`services/embeddings.py`) and semantic QA caching (`services/cache.py`) with admin inspection and deletion.
- **Multi-Format Documents & Image RAG:** Upload, parse, list, and delete **PDF**, **PPTX**, **DOCX**, **XLSX**, and **image** study materials (`services/rag.py`), including Gemini Vision with Groq Vision failover.
- **Guided AI Tutor:** Topic-scoped conversation history, AI-powered Q&A, and response reporting (`services/tutor.py`).
- **Mock Tests & Exam Grading:** Timed MCQ test fetching/submission and written exam grading with attempt history (`services/mock_tests.py`, `services/exam_grader.py`). Non-admin users only receive `approved` study content; `admin` and `reviewer` roles can preview drafts.
- **PII & Secret Redaction:** Regex-based scrubber (`services/pii_scrubber.py`) to redact recognized secret key and sensitive patterns.
- **Account Lifecycle & Portability:** Profile management, subject selection, progress tracking, data export, and account deletion endpoints.
- **Optional User Key Support:** Exam grading accepts an optional user-supplied Gemini API key via the `X-User-Gemini-Key` header.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **API Framework** | FastAPI `>=0.115.0`, Uvicorn (`uvicorn[standard]>=0.32.0`) |
| **HTTP & Validation** | `httpx>=0.28.0`, `pydantic>=2.9.0`, `python-multipart>=0.0.12` |
| **Document Parsing** | `pypdf>=5.0.0`, `python-pptx>=1.0.2`, `python-docx>=1.1.2`, `openpyxl>=3.1.5` |
| **Database & Auth** | Supabase (Auth API & PostgREST) |
| **AI & Vision Providers** | Gemini, Groq, OpenRouter (with Gemini/Groq Vision failover for image RAG) |
| **Embeddings** | Cloudflare Workers AI (`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`) |
| **Hosting** | Render (Backend API) · Vercel (`skillbuild-web` frontend) |

*(Full dependency list in [`requirements.txt`](./requirements.txt).)*

---

## API Reference

All 32 routes are defined in [`main.py`](./main.py).

### Health & Authentication

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/auth/check-email` | Checks whether an email address is registered (`{"exists": boolean}`) |

### Student Profile, Catalog & Progress

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/me/profile` | Retrieve the current user's profile |
| `PUT` | `/me/profile` | Create or update profile details (explicit allowlist: `username`, `regulation`, `semester`, consent fields; `role` cannot be self-assigned) |
| `GET` | `/catalog` | Browse available curriculum catalog items |
| `GET` | `/me/subjects` | Get the current user's selected subjects |
| `PUT` | `/me/subjects` | Update the current user's selected subjects |
| `GET` | `/topics/{topic_id}/content` | Fetch study notes and content for a topic |
| `GET` | `/me/progress` | Retrieve topic completion progress |
| `PUT` | `/me/progress` | Update topic completion progress |
| `GET` | `/me/export` | Export the current user's data |
| `DELETE` | `/me/account` | Delete the current user's account |

### Documents & RAG

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/documents` | List uploaded study documents |
| `POST` | `/documents/upload` | Upload a study document (PDF, PPTX, DOCX, XLSX, or image) |
| `DELETE` | `/documents/{document_id}` | Delete an uploaded study document |

### Mock Tests & Exam Grading

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/mock-tests/questions` | Fetch mock test questions (approved items for students; drafts visible to `admin`/`reviewer`) |
| `POST` | `/mock-tests/submit` | Submit mock test answers and record score/duration |
| `GET` | `/mock-tests/history` | Retrieve past mock test attempts |
| `GET` | `/exam/prompts/{topic_id}` | Fetch exam prompts for a topic |
| `POST` | `/exam/grade` | Grade a written student answer (supports optional `X-User-Gemini-Key` header) |
| `GET` | `/exam/history` | Retrieve past graded exam attempts |

### AI Tutor

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/tutor/history/{topic_id}` | Fetch tutor conversation history for a topic |
| `POST` | `/tutor/messages` | Send a question to the AI tutor |
| `POST` | `/tutor/report` | Flag/report a tutor response for admin review |

### Admin & Content Moderation

*Every `/admin/*` endpoint verifies the caller's bearer token and requires `role` to be `admin` or `reviewer`.*

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/admin/review` | List content awaiting review |
| `PUT` | `/admin/topics/{topic_id}/note` | Edit a topic note |
| `PUT` | `/admin/quizzes/{quiz_id}` | Edit a quiz item |
| `POST` | `/admin/topics/{topic_id}/approve` | Approve a topic's content |
| `GET` | `/admin/reports` | List flagged tutor reports |
| `DELETE` | `/admin/reports/{report_id}` | Delete/resolve a tutor report |
| `GET` | `/admin/cache` | List semantic QA cache entries |
| `DELETE` | `/admin/cache/{cache_id}` | Delete a semantic QA cache entry |

---

## Project Structure

```text
skillbuild-api/
├── main.py                  # FastAPI app, CORS, auth/role guards & all 32 API routes
├── requirements.txt         # Python dependencies
├── .gitignore               # Ignores .env, .venv/, __pycache__/, *.pyc
├── services/
│   ├── __init__.py
│   ├── admin_ops.py         # Admin tutor-report and QA cache operations
│   ├── ai_router.py         # Gemini / Groq / OpenRouter AI routing layer
│   ├── cache.py             # Semantic QA caching
│   ├── embeddings.py        # Cloudflare embedding generation
│   ├── exam_grader.py       # Written exam prompt & grading service
│   ├── mock_tests.py        # Mock test question loading & scoring
│   ├── pii_scrubber.py      # Regex-based redaction for sensitive strings/keys
│   ├── rag.py               # Multi-format RAG & Gemini/Groq Vision failover
│   └── tutor.py             # Guided AI tutor logic
└── scripts/
    ├── debug_cache.py       # Local cache inspection utility
    ├── seed_content.py      # Content seeding script
    ├── smoke_test.py        # Basic smoke testing script
    └── test_phase2.py       # Phase 2 testing script
```

---

## Security Design

- **Environment-Based Secrets:** API keys and Supabase credentials are read strictly from environment variables (never hardcoded or committed to Git).
- **Restricted CORS Policy:** `allow_origins` permits only `WEB_ORIGIN`, `http://localhost:3000`, and `http://127.0.0.1:3000` (no wildcard `"*"` origin).
- **Server-Side Authorization:** Admin endpoints enforce `_verify_user_token` and `_require_admin` on the backend; `PUT /me/profile` writes an explicit allowlist so users cannot elevate their own `role`.
- **Content Visibility Isolation:** Non-admin queries for mock tests and exam grading filter strictly to `status=eq.approved`.
- **Redaction Utilities:** `services/pii_scrubber.py` strips recognized API key patterns and sensitive formats.

---

## Local Development

### Prerequisites

- **Python 3.10+** (required for `X | Y` type union annotations) and `pip`
- A **Supabase** project with Auth and schema tables configured
- API credentials for **Gemini**, **Groq**, **OpenRouter**, and **Cloudflare** (for embeddings)

### 1. Clone and create a virtual environment

```bash
git clone [https://github.com/AnilMokhara/skillbuild-api.git](https://github.com/AnilMokhara/skillbuild-api.git)
cd skillbuild-api

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root (ignored by `.gitignore`). `main.py` automatically loads `.env` values via `os.environ.setdefault(...)`.

```env
# Supabase & CORS
SUPABASE_URL=your-supabase-project-url
SUPABASE_PUBLISHABLE_KEY=your-supabase-publishable-key
SUPABASE_SECRET_KEY=your-supabase-secret-key
WEB_ORIGIN=http://localhost:3000

# AI Router
GEMINI_API_KEY=your-gemini-api-key
GROQ_API_KEY=your-groq-api-key
OPENROUTER_API_KEY=your-openrouter-api-key

# Cloudflare Embeddings
CLOUDFLARE_ACCOUNT_ID=your-cloudflare-account-id
CLOUDFLARE_API_TOKEN=your-cloudflare-api-token
```

| Variable | Description |
| :--- | :--- |
| `SUPABASE_URL` | Your Supabase project URL |
| `SUPABASE_PUBLISHABLE_KEY` | Supabase public key (falls back to `SUPABASE_ANON_KEY`) |
| `SUPABASE_SECRET_KEY` | Supabase server-side secret key (falls back to `SUPABASE_SERVICE_ROLE_KEY`) |
| `WEB_ORIGIN` | Allowed frontend origin for CORS and OpenRouter `HTTP-Referer` (defaults to `http://localhost:3000`) |
| `GEMINI_API_KEY` | Gemini API key for AI routing and vision RAG *(RAG also checks `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, `GEMINI_KEY_1`, `GEMINI_KEY_2`, `GOOGLE_API_KEY`)* |
| `GROQ_API_KEY` | Groq API key for AI routing and vision failover *(RAG also checks `GROQ_API_KEY_1`, `GROQ_KEY`)* |
| `OPENROUTER_API_KEY` | OpenRouter API key for AI routing |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account ID for embedding generation |
| `CLOUDFLARE_API_TOKEN` | Cloudflare API token for embedding generation |
| `GEMINI_VISION_MODEL` *(optional)* | Override model name for Gemini Vision in `services/rag.py` |
| `GEMINI_MODEL` *(optional)* | Fallback Gemini model override in `services/rag.py` |
| `GROQ_VISION_MODEL` *(optional)* | Override model name for Groq Vision in `services/rag.py` |

### 4. Start the development server

```bash
uvicorn main:app --reload
```

The API runs locally at `http://127.0.0.1:8000` (health check: `GET /health`).

---

## Deployment

- **Backend API:** Deployed on **Render** at [skillbuild-api.onrender.com](https://skillbuild-api.onrender.com) with `WEB_ORIGIN` configured to `https://skillbuild-web.vercel.app`.
- **Frontend Web App:** Deployed on **Vercel** at [skillbuild-web.vercel.app](https://skillbuild-web.vercel.app) from [`AnilMokhara/skillbuild-web`](https://github.com/AnilMokhara/skillbuild-web).

---

## Related Repositories

- **Backend API:** [AnilMokhara/skillbuild-api](https://github.com/AnilMokhara/skillbuild-api)
- **Frontend Web App:** [AnilMokhara/skillbuild-web](https://github.com/AnilMokhara/skillbuild-web)

---

## Author

**Mokhara Anil**  
B.Tech CSE (AI & ML) · Lakireddy Bali Reddy College of Engineering (LBRCE)

- **GitHub:** [@AnilMokhara](https://github.com/AnilMokhara)
- **LinkedIn:** [linkedin.com/in/anil-mokhara](https://www.linkedin.com/in/anil-mokhara)
