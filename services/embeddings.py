import os
import httpx


async def get_embedding(client: httpx.AsyncClient, text: str) -> list[float]:
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if not token or not account_id:
        raise RuntimeError("Missing CLOUDFLARE_API_TOKEN or CLOUDFLARE_ACCOUNT_ID")

    resp = await client.post(
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/baai/bge-m3",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={"text": [text[:4000]]},
        timeout=20.0,
    )
    resp.raise_for_status()
    data = resp.json().get("result", {}).get("data", [])
    if not data or len(data[0]) != 1024:
        raise RuntimeError("Unexpected embedding shape from Cloudflare bge-m3")
    return [float(x) for x in data[0]]


def to_pgvector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
