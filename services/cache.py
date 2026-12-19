import httpx
from services.embeddings import to_pgvector_literal


async def lookup_semantic_cache(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    topic_id: str,
    mode: str,
    embedding: list[float],
    threshold: float = 0.82,
) -> dict | None:
    resp = await client.post(
        f"{supabase_url}/rest/v1/rpc/match_qa_cache",
        headers={**service_headers, "Content-Type": "application/json"},
        json={
            "query_embedding": to_pgvector_literal(embedding),
            "p_topic_id": topic_id,
            "p_mode": mode,
            "match_threshold": threshold,
        },
        timeout=15.0,
    )
    if resp.status_code != 200:
        print(f"   [cache RPC error] status={resp.status_code} body={resp.text[:300]}")
        return None
    rows = resp.json()
    if not rows:
        return None
    return rows[0]


async def save_semantic_cache(
    client: httpx.AsyncClient,
    supabase_url: str,
    service_headers: dict[str, str],
    topic_id: str,
    mode: str,
    question_text: str,
    answer_text: str,
    provider: str,
    model: str,
    embedding: list[float],
) -> str | None:
    resp = await client.post(
        f"{supabase_url}/rest/v1/qa_cache",
        headers={
            **service_headers,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        json={
            "topic_id": topic_id,
            "mode": mode,
            "question_text": question_text[:1000],
            "answer_text": answer_text,
            "provider": provider,
            "model": model,
            "embedding": to_pgvector_literal(embedding),
        },
        timeout=15.0,
    )
    if resp.status_code not in (200, 201):
        print(f"   [cache save error] status={resp.status_code} body={resp.text[:300]}")
        return None
    rows = resp.json()
    return str(rows[0]["id"]) if rows else None
