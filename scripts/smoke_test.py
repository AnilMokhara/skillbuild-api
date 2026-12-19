import os
import time
from pathlib import Path
import httpx

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def record(results: list, provider: str, model: str, ok: bool, status: int | str, ms: int, info: str) -> None:
    results.append((provider, model, "PASS" if ok else "FAIL", status, f"{ms}ms", info))


def test_gemini(client: httpx.Client, api_key: str, results: list) -> None:
    models = [
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    any_404 = False
    for model in models:
        t0 = time.perf_counter()
        try:
            resp = client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": "Reply with exactly one word: OK"}]}],
                    "generationConfig": {"maxOutputTokens": 128},
                },
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                parts = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                record(results, "Gemini", model, True, 200, ms, text[:40] or "(empty text)")
            else:
                if resp.status_code == 404:
                    any_404 = True
                err = resp.text.replace("\n", " ")[:90]
                record(results, "Gemini", model, False, resp.status_code, ms, err)
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            record(results, "Gemini", model, False, "ERR", ms, str(exc)[:90])

    if any_404:
        try:
            r = client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": api_key},
            )
            if r.status_code == 200:
                names = [
                    m.get("name", "").removeprefix("models/")
                    for m in r.json().get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])
                ]
                print("\n[Gemini available generateContent models]:")
                print(", ".join(names[:25]))
        except Exception:
            pass


def test_cloudflare(client: httpx.Client, token: str, account_id: str, results: list) -> None:
    model = "@cf/baai/bge-m3"
    t0 = time.perf_counter()
    try:
        resp = client.post(
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"text": ["What is Boyce-Codd Normal Form in DBMS?"]},
        )
        ms = int((time.perf_counter() - t0) * 1000)
        if resp.status_code == 200:
            data = resp.json().get("result", {}).get("data", [])
            dims = len(data[0]) if data and isinstance(data[0], list) else 0
            ok = dims == 1024
            record(results, "Cloudflare", model, ok, 200, ms, f"vector_dims={dims}")
        else:
            err = resp.text.replace("\n", " ")[:90]
            record(results, "Cloudflare", model, False, resp.status_code, ms, err)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        record(results, "Cloudflare", model, False, "ERR", ms, str(exc)[:90])


def test_groq(client: httpx.Client, api_key: str, results: list) -> None:
    tests = [
        ("qwen/qwen3.8-27b", "Reply with exactly one word: OK"),
        ("openai/gpt-oss-120b", "Reply with exactly one word: OK"),
        ("meta-llama/llama-prompt-guard-2-22m", "Explain 3NF in DBMS"),
    ]
    any_404 = False
    for model, prompt in tests:
        t0 = time.perf_counter()
        try:
            resp = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                },
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                msg = resp.json()["choices"][0]["message"].get("content", "").strip()
                record(results, "Groq", model, True, 200, ms, msg[:40] or "(ok)")
            else:
                if resp.status_code == 404:
                    any_404 = True
                err = resp.text.replace("\n", " ")[:90]
                record(results, "Groq", model, False, resp.status_code, ms, err)
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            record(results, "Groq", model, False, "ERR", ms, str(exc)[:90])

    if any_404:
        try:
            r = client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if r.status_code == 200:
                ids = [m.get("id", "") for m in r.json().get("data", [])]
                print("\n[Groq available model IDs]:")
                print(", ".join(ids[:25]))
        except Exception:
            pass


def test_openrouter(client: httpx.Client, api_key: str, results: list) -> None:
    models = [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "google/gemma-4-31b-it:free",
    ]
    for model in models:
        t0 = time.perf_counter()
        try:
            resp = client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "http://localhost:3000",
                    "X-Title": "skillbuild",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Reply with exactly one word: OK"}],
                    "max_tokens": 64,
                    "provider": {"data_collection": "deny"},
                },
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                msg = resp.json()["choices"][0]["message"].get("content", "").strip()
                record(results, "OpenRouter", model, True, 200, ms, msg[:40] or "(ok)")
            else:
                err = resp.text.replace("\n", " ")[:90]
                record(results, "OpenRouter", model, False, resp.status_code, ms, err)
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            record(results, "OpenRouter", model, False, "ERR", ms, str(exc)[:90])


def main() -> None:
    load_env(ENV_PATH)

    required = [
        "GEMINI_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ]
    print("=== Checking api/.env variables (values hidden) ===")
    missing = []
    for var in required:
        val = os.getenv(var, "")
        present = bool(val) and "paste_your_" not in val
        print(f"  {var:<24} : {'SET' if present else 'MISSING'}")
        if not present:
            missing.append(var)

    if missing:
        print("\nAdd the missing values to C:\\Users\\mokha\\skillbuild\\api\\.env and re-run.")
        return

    results: list = []
    with httpx.Client(timeout=30) as client:
        test_gemini(client, os.environ["GEMINI_API_KEY"], results)
        test_cloudflare(
            client,
            os.environ["CLOUDFLARE_API_TOKEN"],
            os.environ["CLOUDFLARE_ACCOUNT_ID"],
            results,
        )
        test_groq(client, os.environ["GROQ_API_KEY"], results)
        test_openrouter(client, os.environ["OPENROUTER_API_KEY"], results)

    print("\n=== Live API Smoke Test Results ===")
    print(f"{'Provider':<12} {'Model':<38} {'Status':<6} {'Code':<5} {'Time':<8} Details")
    print("-" * 100)
    for row in results:
        print(f"{row[0]:<12} {row[1]:<38} {row[2]:<6} {str(row[3]):<5} {row[4]:<8} {row[5]}")


if __name__ == "__main__":
    main()
