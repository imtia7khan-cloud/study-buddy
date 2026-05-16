from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Optional

from dotenv import load_dotenv

try:
    import redis.asyncio as redis
except ImportError:
    redis = None

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "").strip()
ANSWER_CACHE_TTL_SECONDS = int(os.getenv("ANSWER_CACHE_TTL_SECONDS", "86400"))
EMBEDDING_CACHE_TTL_SECONDS = int(os.getenv("EMBEDDING_CACHE_TTL_SECONDS", "604800"))


def is_configured() -> bool:
    return bool(REDIS_URL)


async def get_client() -> Optional[redis.Redis]:
    if redis is None:
        raise RuntimeError("Install redis to enable Redis caching")
    if not is_configured():
        return None

    client = redis.from_url(REDIS_URL, encoding="utf-8", decode_responses=True)
    await client.ping()
    return client


async def close_client(client: Optional[redis.Redis]):
    if client:
        await client.aclose()


def make_key(prefix: str, *parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=True, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"study-buddy:{prefix}:{digest}"


async def get_json(client: Optional[redis.Redis], key: str):
    if not client:
        return None
    try:
        value = await client.get(key)
        return json.loads(value) if value else None
    except Exception:
        return None


async def set_json(client: Optional[redis.Redis], key: str, value: Any, ttl: int):
    if not client:
        return
    try:
        await client.set(key, json.dumps(value), ex=ttl)
    except Exception:
        return


async def delete(client: Optional[redis.Redis], key: str):
    if not client:
        return
    try:
        await client.delete(key)
    except Exception:
        return
