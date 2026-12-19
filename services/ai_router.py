import os
from typing import Literal
import httpx
from services.pii_scrubber import scrub_pii

TaskType = Literal["tutor", "coding", "math", "bulk"]

ROUTES: dict[TaskType, list[tuple[str, str]]] = {
    "tutor": [
        ("gemini", "gemini-3.8-flash"),
        ("groq", "qwen/qwen3.8-27b"),
        ("gemini", "gemini-3.6-flash"),
        ("groq", "openai/gpt-oss-120b"),
        ("openrouter", "openrouter/free"),
    ],
    "coding": [
        ("groq", "qwen/qwen3.8-27b"),
        ("gemini", "gemini-3.8-flash"),
        ("gemini", "gemini-3.6-flash"),
        ("openrouter", "openrouter/free"),
    ],
    "math": [
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "qwen/qwen3.8-27b"),
        ("gemini", "gemini-3.8-flash"),
    ],
    "bulk": [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.6-flash"),
        ("groq", "openai/gpt-oss-120b"),
    ],
}


async def check_prompt_injection(client: httpx.AsyncClient, text: str) -> tuple[bool, float]:
    """Returns (is_safe, risk_score) using Groq llama-prompt-guard-2-22m. Fails open on error."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        return True, 0.0
    try:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {groq_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "meta-llama/llama-prompt-guard-2-22m",
                "messages": [{"role": "user", "content": text[:1500]}],
                "max_tokens": 16,
            },
            timeout=8.0,
        )
        if resp.status_code != 200:
            return True, 0.0
        raw = resp.json()["choices"][0]["message"].get("content", "").strip()
        score = float(raw)
        return (score < 0.85), score
    except Exception:
        return True, 0.0


async def _call_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    json_mode: bool,
) -> str:
    gen_config: dict[str, object] = {"maxOutputTokens": max_tokens}
    if json_mode:
        gen_config["responseMimeType"] = "application/json"

    resp = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        },
        timeout=35.0,
    )
    resp.raise_for_status()
    candidates = resp.json().get("candidates", [])
    if not candidates:
        raise RuntimeError("Empty Gemini candidates")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError("Empty Gemini text output")
    return text


async def _call_openai_compat(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, object] | None = None,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }
    payload: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        **(extra_body or {}),
    }
    resp = await client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=25.0,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"].get("content", "").strip()
    if not text:
        raise RuntimeError(f"Empty output from {model}")
    return text


async def route_chat(
    client: httpx.AsyncClient,
    task: TaskType,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 800,
    json_mode: bool = False,
    user_gemini_key: str | None = None,
    skip_scrub: bool = False,
) -> dict[str, str]:
    clean_prompt = user_prompt if skip_scrub else scrub_pii(user_prompt)

    chain: list[tuple[str, str, str | None]] = []
    if user_gemini_key and user_gemini_key.strip():
        chain.append(("gemini_byok", "gemini-3.8-flash", user_gemini_key.strip()))

    for provider, model in ROUTES[task]:
        chain.append((provider, model, None))

    errors: list[str] = []
    for provider, model, override_key in chain:
        try:
            if provider in ("gemini", "gemini_byok"):
                key = override_key or os.getenv("GEMINI_API_KEY", "").strip()
                if not key:
                    continue
                answer = await _call_gemini(
                    client, key, model, system_prompt, clean_prompt, max_tokens, json_mode
                )
                return {"answer": answer, "provider": provider, "model": model}

            if provider == "groq":
                key = os.getenv("GROQ_API_KEY", "").strip()
                if not key:
                    continue
                # Groq free tier enforces 8K TPM; keep prompt compact for failover safety
                answer = await _call_openai_compat(
                    client,
                    "https://api.groq.com/openai/v1",
                    key,
                    model,
                    system_prompt,
                    clean_prompt[:6000],
                    max_tokens,
                )
                return {"answer": answer, "provider": provider, "model": model}

            if provider == "openrouter":
                key = os.getenv("OPENROUTER_API_KEY", "").strip()
                if not key:
                    continue
                answer = await _call_openai_compat(
                    client,
                    "https://openrouter.ai/api/v1",
                    key,
                    model,
                    system_prompt,
                    clean_prompt[:6000],
                    max_tokens,
                    extra_headers={
                        "HTTP-Referer": os.getenv("WEB_ORIGIN", "http://localhost:3000"),
                        "X-Title": "skillbuild",
                    },
                    extra_body={"provider": {"data_collection": "deny"}},
                )
                return {"answer": answer, "provider": provider, "model": model}

        except Exception as exc:
            errors.append(f"{provider}/{model}: {type(exc).__name__} ({str(exc)[:80]})")
            continue

    raise RuntimeError("All AI providers failed: " + " | ".join(errors))
