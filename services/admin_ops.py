import re
import httpx

SAFE_ID_RE = re.compile(r"^[0-9a-fA-F-]+$")


def _validate_safe_id(value: str, field_name: str) -> str:
    cleaned = str(value).strip()
    if not cleaned or len(cleaned) > 64 or not SAFE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}")
    return cleaned


async def list_tutor_reports(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    limit: int = 50,
) -> list[dict]:
    safe_limit = max(1, min(limit, 100))
    rep_resp = await client.get(
        f"{supabase_url}/rest/v1/tutor_reports?order=created_at.desc&limit={safe_limit}&select=*",
        headers=service_headers,
    )
    if rep_resp.status_code != 200:
        raise RuntimeError(f"Failed to load tutor reports: {rep_resp.text[:200]}")

    reports = rep_resp.json()
    if not reports:
        return []

    msg_ids = list({str(r["message_id"]) for r in reports if r.get("message_id")})
    msg_map: dict[str, dict] = {}
    if msg_ids:
        msg_csv = ",".join(msg_ids)
        msg_resp = await client.get(
            f"{supabase_url}/rest/v1/tutor_messages"
            f"?id=in.({msg_csv})&select=id,topic_id,content,mode,provider,model,cached,created_at",
            headers=service_headers,
        )
        if msg_resp.status_code == 200:
            msg_map = {str(m["id"]): m for m in msg_resp.json()}

    topic_ids = list({str(m["topic_id"]) for m in msg_map.values() if m.get("topic_id")})
    topic_map: dict[str, str] = {}
    if topic_ids:
        t_csv = ",".join(topic_ids)
        t_resp = await client.get(
            f"{supabase_url}/rest/v1/topics?id=in.({t_csv})&select=id,name,title",
            headers=service_headers,
        )
        if t_resp.status_code == 200:
            for t in t_resp.json():
                topic_map[str(t["id"])] = str(t.get("name") or t.get("title") or t["id"])

    enriched = []
    for r in reports:
        mid = str(r.get("message_id") or "")
        msg = msg_map.get(mid)
        tid = str(msg.get("topic_id") or "") if msg else ""
        enriched.append(
            {
                "id": str(r["id"]),
                "message_id": mid,
                "reason": str(r.get("reason") or ""),
                "created_at": r.get("created_at"),
                "topic_id": tid or None,
                "topic_name": topic_map.get(tid, "Unknown Topic") if tid else "Unknown Topic",
                "message_content": msg.get("content") if msg else None,
                "provider": msg.get("provider") if msg else None,
                "model": msg.get("model") if msg else None,
                "mode": msg.get("mode") if msg else None,
            }
        )
    return enriched


async def delete_tutor_report(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    report_id: str,
) -> dict:
    clean_id = _validate_safe_id(report_id, "report_id")
    resp = await client.delete(
        f"{supabase_url}/rest/v1/tutor_reports?id=eq.{clean_id}",
        headers=service_headers,
    )
    if resp.status_code not in (200, 204):
        raise RuntimeError(f"Failed to delete report: {resp.text[:200]}")
    return {"ok": True, "deleted_report_id": clean_id}


async def list_qa_cache(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    limit: int = 50,
) -> list[dict]:
    safe_limit = max(1, min(limit, 100))
    resp = await client.get(
        f"{supabase_url}/rest/v1/qa_cache?order=created_at.desc&limit={safe_limit}&select=*",
        headers=service_headers,
    )
    if resp.status_code != 200:
        resp = await client.get(
            f"{supabase_url}/rest/v1/qa_cache?limit={safe_limit}&select=*",
            headers=service_headers,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to load qa_cache: {resp.text[:200]}")

    rows = resp.json()
    if not rows:
        return []

    topic_ids = list({str(r["topic_id"]) for r in rows if r.get("topic_id")})
    topic_map: dict[str, str] = {}
    if topic_ids:
        t_csv = ",".join(topic_ids)
        t_resp = await client.get(
            f"{supabase_url}/rest/v1/topics?id=in.({t_csv})&select=id,name,title",
            headers=service_headers,
        )
        if t_resp.status_code == 200:
            for t in t_resp.json():
                topic_map[str(t["id"])] = str(t.get("name") or t.get("title") or t["id"])

    cleaned = []
    for r in rows:
        tid = str(r.get("topic_id") or "")
        cleaned.append(
            {
                "id": str(r["id"]),
                "topic_id": tid or None,
                "topic_name": topic_map.get(tid, "General") if tid else "General",
                "mode": str(r.get("mode") or r.get("cache_mode") or ""),
                "question_text": str(r.get("question_text") or r.get("question") or ""),
                "answer_text": str(r.get("answer_text") or r.get("answer") or ""),
                "provider": r.get("provider"),
                "model": r.get("model"),
                "hit_count": r.get("hit_count"),
                "created_at": r.get("created_at"),
            }
        )
    return cleaned


async def delete_qa_cache_entry(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    cache_id: str,
) -> dict:
    clean_id = _validate_safe_id(cache_id, "cache_id")
    resp = await client.delete(
        f"{supabase_url}/rest/v1/qa_cache?id=eq.{clean_id}",
        headers=service_headers,
    )
    if resp.status_code not in (200, 204):
        raise RuntimeError(f"Failed to delete cache entry: {resp.text[:200]}")
    return {"ok": True, "deleted_cache_id": clean_id}
