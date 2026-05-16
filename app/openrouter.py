import json
import os
from typing import List, Optional

import httpx
from dotenv import load_dotenv

from . import cache

load_dotenv()

OPENROUTER_API_BASE = os.getenv("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1").rstrip("/")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "Study Buddy")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "")
OPENROUTER_TIMEOUT_SECONDS = float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "120"))
EMBEDDING_DIMENSIONS = int(os.getenv("OPENROUTER_EMBEDDING_DIMENSIONS", "1536"))


def is_configured() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def get_api_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    return api_key


def headers() -> dict:
    request_headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json",
        "X-Title": OPENROUTER_APP_NAME,
    }
    if OPENROUTER_SITE_URL:
        request_headers["HTTP-Referer"] = OPENROUTER_SITE_URL
    return request_headers


def build_messages(
    prompt: str,
    history: str = "",
    system: Optional[str] = None,
    image_urls: Optional[List[str]] = None,
) -> List[dict]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    if history:
        messages.append({"role": "system", "content": f"Previous conversation for context:\n{history}"})

    if image_urls:
        content = [{"type": "text", "text": prompt}]
        content.extend({"type": "image_url", "image_url": {"url": image_url}} for image_url in image_urls)
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": prompt})
    return messages


async def stream_openrouter(
    prompt: str,
    history: str = "",
    system: Optional[str] = None,
    image_urls: Optional[List[str]] = None,
):
    body = {
        "model": OPENROUTER_MODEL,
        "messages": build_messages(prompt, history, system, image_urls),
        "temperature": 0.35,
        "stream": True,
    }

    try:
        async with httpx.AsyncClient(timeout=OPENROUTER_TIMEOUT_SECONDS) as client:
            async with client.stream(
                "POST",
                f"{OPENROUTER_API_BASE}/chat/completions",
                headers=headers(),
                json=body,
            ) as response:
                if response.status_code != 200:
                    error = (await response.aread()).decode("utf-8", errors="ignore")
                    yield f"[OpenRouter Error]: {response.status_code} {error}"
                    return

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line.removeprefix("data: ").strip()
                    if payload == "[DONE]":
                        return
                    text = extract_stream_text(payload)
                    if text:
                        yield text
    except Exception as exc:
        yield f"[OpenRouter Error]: {exc}"


async def ask_openrouter(
    prompt: str,
    history: str = "",
    system: Optional[str] = None,
    image_urls: Optional[List[str]] = None,
) -> str:
    body = {
        "model": OPENROUTER_MODEL,
        "messages": build_messages(prompt, history, system, image_urls),
        "temperature": 0.25,
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=OPENROUTER_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{OPENROUTER_API_BASE}/chat/completions",
            headers=headers(),
            json=body,
        )
        response.raise_for_status()
        data = response.json()

    return extract_message_text(data)


def extract_message_text(data: dict) -> str:
    parts = []
    for choice in data.get("choices", []):
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "".join(parts).strip()


def extract_stream_text(payload: str) -> str:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return ""

    parts = []
    for choice in data.get("choices", []):
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "".join(parts)


async def embed_text(text: str, redis_client=None) -> Optional[List[float]]:
    text = (text or "").strip()
    if not text or not is_configured():
        return None

    cache_key = cache.make_key("embedding", OPENROUTER_EMBEDDING_MODEL, text)
    cached = await cache.get_json(redis_client, cache_key)
    if cached:
        return cached

    async with httpx.AsyncClient(timeout=OPENROUTER_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{OPENROUTER_API_BASE}/embeddings",
            headers=headers(),
            json={
                "model": OPENROUTER_EMBEDDING_MODEL,
                "input": text,
                "encoding_format": "float",
            },
        )
        response.raise_for_status()
        data = response.json()
        embedding = data["data"][0]["embedding"]

    await cache.set_json(redis_client, cache_key, embedding, cache.EMBEDDING_CACHE_TTL_SECONDS)
    return embedding
