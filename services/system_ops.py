from datetime import datetime, timedelta, timezone
import re
import httpx

VALID_TUTOR_MODES = ("normal", "byok_only", "paused")

DEFAULT_SETTINGS = {
    "id": 1,
    "tutor_mode": "normal",
    "uploads_enabled": True,
    "site_notice": "",
    "updated_at": None,
}


async def get_app_settings(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
) -> dict:
    """Returns live kill-switch settings. Fails open with defaults if table is unavailable."""
    try:
        resp = await client.get(
            f"{supabase_url}/rest/v1/app_settings?id=eq.1&select=*",
            headers=service_headers,
            timeout=6.0,
        )
        if resp.status_code == 200:
            rows = resp.json()
            if isinstance(rows, list) and rows:
                row = rows[0]
                mode = str(row.get("tutor_mode") or "normal")
                return {
                    "id": 1,
                    "tutor_mode": mode if mode in VALID_TUTOR_MODES else "normal",
                    "uploads_enabled": bool(row.get("uploads_enabled", True)),
                    "site_notice": str(row.get("site_notice") or "").strip(),
                    "updated_at": row.get("updated_at"),
                }
    except Exception:
        pass
    return dict(DEFAULT_SETTINGS)


async def update_app_settings(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    *,
    tutor_mode: str | None = None,
    uploads_enabled: bool | None = None,
    site_notice: str | None = None,
) -> dict:
    current = await get_app_settings(client, supabase_url, service_headers)
    next_mode = current["tutor_mode"]
    if tutor_mode is not None:
        cleaned_mode = tutor_mode.strip().lower()
        if cleaned_mode not in VALID_TUTOR_MODES:
            raise ValueError(f"tutor_mode must be one of: {', '.join(VALID_TUTOR_MODES)}")
        next_mode = cleaned_mode

    next_uploads = current["uploads_enabled"] if uploads_enabled is None else bool(uploads_enabled)
    next_notice = current["site_notice"] if site_notice is None else site_notice.strip()[:240]
    now_iso = datetime.now(timezone.utc).isoformat()

    resp = await client.post(
        f"{supabase_url}/rest/v1/app_settings?on_conflict=id",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=representation",
        },
        json={
            "id": 1,
            "tutor_mode": next_mode,
            "uploads_enabled": next_uploads,
            "site_notice": next_notice,
            "updated_at": now_iso,
        },
        timeout=10.0,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed to update app_settings: {resp.text[:200]}")

    rows = resp.json()
    if isinstance(rows, list) and rows:
        return rows[0]
    return {
        "id": 1,
        "tutor_mode": next_mode,
        "uploads_enabled": next_uploads,
        "site_notice": next_notice,
        "updated_at": now_iso,
    }


def _parse_content_range_total(content_range: str | None) -> int:
    if not content_range or "/" not in content_range:
        return 0
    tail = content_range.rsplit("/", 1)[-1].strip()
    return int(tail) if tail.isdigit() else 0


async def _count_rows(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    rest_query: str,
) -> int:
    try:
        resp = await client.get(
            f"{supabase_url}/rest/v1/{rest_query}",
            headers={**service_headers, "Prefer": "count=exact", "Range": "0-0"},
            timeout=10.0,
        )
        if resp.status_code in (200, 206):
            return _parse_content_range_total(resp.headers.get("content-range"))
    except Exception:
        pass
    return 0


async def _count_auth_users(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
) -> int:
    """Counts total Supabase Auth accounts without returning any user details or emails."""
    total = 0
    page = 1
    try:
        while page <= 20:
            resp = await client.get(
                f"{supabase_url}/auth/v1/admin/users",
                params={"page": page, "per_page": 1000},
                headers=service_headers,
                timeout=12.0,
            )
            if resp.status_code != 200:
                break
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("total"), int):
                return data["total"]
            users = data.get("users", []) if isinstance(data, dict) else []
            total += len(users)
            if len(users) < 1000:
                break
            page += 1
    except Exception:
        pass
    return total


def _aggregate_provider_logs(rows: list[dict], since_dt: datetime) -> dict:
    buckets: dict[tuple[str, str], dict] = {}
    total_calls = 0
    total_errors = 0
    total_fallbacks = 0

    for row in rows:
        created_raw = str(row.get("created_at") or "").strip()
        try:
            norm = created_raw.replace("Z", "+00:00")
            if re.search(r"[+-]\d{2}$", norm):
                norm = norm + ":00"
            norm = re.sub(
                r"\.(\d+)(?=[+-]\d{2}:\d{2}$)",
                lambda m: "." + m.group(1)[:6].ljust(6, "0"),
                norm,
            )
            created_dt = datetime.fromisoformat(norm)
        except Exception:
            continue
        if created_dt < since_dt:
            continue

        provider = str(row.get("provider") or "unknown")
        model = str(row.get("model") or "unknown")
        status = str(row.get("status") or "error")
        is_fallback = bool(row.get("is_fallback", False))
        latency_ms = int(row.get("latency_ms") or 0)

        total_calls += 1
        if status != "ok":
            total_errors += 1
        if is_fallback:
            total_fallbacks += 1

        key = (provider, model)
        b = buckets.setdefault(
            key,
            {
                "provider": provider,
                "model": model,
                "calls": 0,
                "ok": 0,
                "rate_limited": 0,
                "errors": 0,
                "fallbacks": 0,
                "latency_sum": 0,
            },
        )
        b["calls"] += 1
        if status == "ok":
            b["ok"] += 1
        elif status == "rate_limited":
            b["rate_limited"] += 1
        else:
            b["errors"] += 1
        if is_fallback:
            b["fallbacks"] += 1
        b["latency_sum"] += latency_ms

    items = []
    for b in buckets.values():
        calls = b["calls"]
        failures = b["rate_limited"] + b["errors"]
        items.append(
            {
                "provider": b["provider"],
                "model": b["model"],
                "calls": calls,
                "ok": b["ok"],
                "rate_limited": b["rate_limited"],
                "errors": b["errors"],
                "error_rate_pct": round((failures / calls) * 100, 1) if calls else 0.0,
                "fallback_rate_pct": round((b["fallbacks"] / calls) * 100, 1) if calls else 0.0,
                "avg_latency_ms": round(b["latency_sum"] / calls) if calls else 0,
            }
        )

    items.sort(key=lambda x: (-x["calls"], x["provider"], x["model"]))
    return {
        "total_calls": total_calls,
        "total_errors": total_errors,
        "total_fallbacks": total_fallbacks,
        "error_rate_pct": round((total_errors / total_calls) * 100, 1) if total_calls else 0.0,
        "fallback_rate_pct": round((total_fallbacks / total_calls) * 100, 1) if total_calls else 0.0,
        "providers": items,
    }


async def get_admin_overview_stats(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
) -> dict:
    """Returns strictly zero-PII aggregate metrics for the Admin Console."""
    now = datetime.now(timezone.utc)
    since_24h = now - timedelta(hours=24)
    since_7d = now - timedelta(days=7)
    since_7d_iso = since_7d.strftime("%Y-%m-%dT%H:%M:%SZ")

    total_auth = await _count_auth_users(client, supabase_url, service_headers)
    onboarded = await _count_rows(client, supabase_url, service_headers, "profiles?select=id")
    open_reports = await _count_rows(client, supabase_url, service_headers, "tutor_reports?select=id")

    tutor_q_7d = await _count_rows(
        client,
        supabase_url,
        service_headers,
        f"tutor_messages?role=eq.user&created_at=gte.{since_7d_iso}&select=id",
    )
    mock_tests_7d = await _count_rows(
        client,
        supabase_url,
        service_headers,
        f"mock_test_attempts?created_at=gte.{since_7d_iso}&select=id",
    )
    graded_exams_7d = await _count_rows(
        client,
        supabase_url,
        service_headers,
        f"exam_answer_attempts?created_at=gte.{since_7d_iso}&select=id",
    )
    comm_sessions_7d = await _count_rows(
        client,
        supabase_url,
        service_headers,
        f"comm_sessions?created_at=gte.{since_7d_iso}&select=id",
    )

    # Active users in last 7 days (computed in memory; IDs are never returned)
    active_ids: set[str] = set()
    for table in ("tutor_messages", "mock_test_attempts", "exam_answer_attempts", "comm_sessions", "comm_messages"):
        try:
            r = await client.get(
                f"{supabase_url}/rest/v1/{table}?created_at=gte.{since_7d_iso}&select=user_id&limit=2000",
                headers=service_headers,
                timeout=10.0,
            )
            if r.status_code == 200:
                for row in r.json():
                    uid = row.get("user_id")
                    if uid:
                        active_ids.add(str(uid))
        except Exception:
            pass

    # RAG & Storage health (no filenames or user IDs selected)
    rag_stats = {
        "total_documents": 0,
        "total_chunks": 0,
        "total_size_mb": 0.0,
        "failed_parses": 0,
    }
    try:
        doc_resp = await client.get(
            f"{supabase_url}/rest/v1/student_documents?select=file_size_bytes,chunk_count&limit=2000",
            headers=service_headers,
            timeout=10.0,
        )
        if doc_resp.status_code == 200:
            docs = doc_resp.json()
            total_bytes = sum(int(d.get("file_size_bytes") or 0) for d in docs)
            total_chunks = sum(int(d.get("chunk_count") or 0) for d in docs)
            failed_parses = sum(1 for d in docs if int(d.get("chunk_count") or 0) <= 0)
            rag_stats = {
                "total_documents": len(docs),
                "total_chunks": total_chunks,
                "total_size_mb": round(total_bytes / (1024 * 1024), 2),
                "failed_parses": failed_parses,
            }
    except Exception:
        pass

    # Pending draft topics count (for AI Manager badge only)
    pending_drafts = 0
    total_topics = 0
    try:
        t_resp = await client.get(f"{supabase_url}/rest/v1/topics?select=id", headers=service_headers, timeout=10.0)
        n_resp = await client.get(
            f"{supabase_url}/rest/v1/topic_notes?select=topic_id,status", headers=service_headers, timeout=10.0
        )
        q_resp = await client.get(
            f"{supabase_url}/rest/v1/topic_quizzes?select=topic_id,status", headers=service_headers, timeout=10.0
        )
        if t_resp.status_code == 200 and n_resp.status_code == 200 and q_resp.status_code == 200:
            topics = t_resp.json()
            total_topics = len(topics)
            note_status = {str(n["topic_id"]): n.get("status") for n in n_resp.json()}
            quiz_map: dict[str, list[str]] = {}
            for q in q_resp.json():
                quiz_map.setdefault(str(q["topic_id"]), []).append(str(q.get("status") or ""))
            for t in topics:
                tid = str(t["id"])
                q_statuses = quiz_map.get(tid, [])
                is_approved = (
                    note_status.get(tid) == "approved"
                    and len(q_statuses) > 0
                    and all(s == "approved" for s in q_statuses)
                )
                if not is_approved:
                    pending_drafts += 1
    except Exception:
        pass

    # AI Provider Health (24h & 7d)
    provider_rows: list[dict] = []
    try:
        p_resp = await client.get(
            f"{supabase_url}/rest/v1/ai_provider_logs"
            f"?created_at=gte.{since_7d_iso}&order=created_at.desc&limit=2000"
            f"&select=provider,model,status,is_fallback,latency_ms,created_at",
            headers=service_headers,
            timeout=10.0,
        )
        if p_resp.status_code == 200:
            provider_rows = p_resp.json()
    except Exception:
        pass

    settings = await get_app_settings(client, supabase_url, service_headers)

    return {
        "accounts": {
            "total_auth": total_auth,
            "onboarded": onboarded,
            "active_7d": len(active_ids),
        },
        "activity_7d": {
            "tutor_questions": tutor_q_7d,
            "mock_tests": mock_tests_7d,
            "graded_exams": graded_exams_7d,
            "comm_sessions": comm_sessions_7d,
        },
        "rag": rag_stats,
        "reports": {
            "open_count": open_reports,
        },
        "content": {
            "total_topics": total_topics,
            "pending_drafts": pending_drafts,
        },
        "provider_health": {
            "last_24h": _aggregate_provider_logs(provider_rows, since_24h),
            "last_7d": _aggregate_provider_logs(provider_rows, since_7d),
        },
        "settings": settings,
    }
