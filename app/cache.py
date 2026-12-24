import json
import logging
from typing import Any, Optional

import redis

from app.config import settings

logger = logging.getLogger(__name__)

try:
    redis_client: Optional[redis.Redis] = redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    redis_client.ping()
except Exception as exc:
    logger.warning("Redis unavailable, continuing without cache: %s", exc)
    redis_client = None


def cache_get(key: str) -> Optional[Any]:
    if redis_client is None:
        return None
    try:
        raw = redis_client.get(key)
        return json.loads(raw) if raw else None
    except Exception as exc:
        logger.debug("Redis GET failed for %s: %s", key, exc)
        return None


def cache_set(key: str, value: Any, ttl_seconds: int) -> None:
    if redis_client is None:
        return
    try:
        redis_client.setex(key, ttl_seconds, json.dumps(value))
    except Exception as exc:
        logger.debug("Redis SET failed for %s: %s", key, exc)


def cache_delete_pattern(pattern: str) -> int:
    if redis_client is None:
        return 0
    try:
        keys = list(redis_client.scan_iter(match=pattern))
        if not keys:
            return 0
        return int(redis_client.delete(*keys))
    except Exception as exc:
        logger.debug("Redis DELETE pattern failed for %s: %s", pattern, exc)
        return 0