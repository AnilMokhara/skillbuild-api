import asyncio, os, sys
from pathlib import Path
import httpx

API_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(API_DIR))
from services.embeddings import get_embedding
from services.cache import lookup_semantic_cache, save_semantic_cache

for raw in (API_DIR / ".env").read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

async def main():
    sb_url = os.environ["SUPABASE_URL"].rstrip("/")
    sb_secret = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    headers = {"apikey": sb_secret, "Authorization": f"Bearer {sb_secret}"}

    async with httpx.AsyncClient() as client:
        topic_id = str((await client.get(f"{sb_url}/rest/v1/topics?select=id&limit=1", headers=headers)).json()[0]["id"])
        q1 = "Explain Boyce-Codd Normal Form in DBMS with an example"
        q2 = "What is BCNF in database management systems? Give an example"
        q3 = "Explain Boyce-Codd Normal Form in DBMS using an example"

        emb1 = await get_embedding(client, q1)
        cid = await save_semantic_cache(client, sb_url, headers, topic_id, "test_mode", q1, "BCNF answer", "test", "test", emb1)

        try:
            for label, q in [("Acronym paraphrase", q2), ("Close paraphrase", q3)]:
                emb = await get_embedding(client, q)
                hit = await lookup_semantic_cache(client, sb_url, headers, topic_id, "test_mode", emb, threshold=0.0)
                print(f"{label}: hit={bool(hit)}", f"similarity={hit['similarity']:.4f}" if hit else "")
        finally:
            if cid:
                await client.delete(f"{sb_url}/rest/v1/qa_cache?id=eq.{cid}", headers=headers)

asyncio.run(main())
