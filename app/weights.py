import logging
from typing import Any, Dict, Optional

import httpx
import psycopg

from app.cache import cache_delete_pattern, cache_get, cache_set
from app.config import settings

logger = logging.getLogger("weights")

DEFAULT_WEIGHTS: Dict[str, float] = {
    "treatment": 30.0,
    "location": 20.0,
    "content": 25.0,
    "response_rate": 15.0,
    "agreement": 10.0,
}


def _normalize_weights(raw: Dict[str, Any]) -> Optional[Dict[str, float]]:
    if not isinstance(raw, dict):
        return None

    # Unwrap common nested JSON envelopes if present
    data = raw.get("weights") if isinstance(raw.get("weights"), dict) else raw
    if isinstance(data.get("data"), dict):
        data = data["data"]

    parsed: Dict[str, float] = {}
    for key in DEFAULT_WEIGHTS:
        val = data.get(key)
        if val is None or str(val).strip() == "":
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        if num < 0:
            return None
        parsed[key] = num

    total = sum(parsed.values())
    if total <= 0:
        return None

    return {k: round((v / total) * 100.0, 2) for k, v in parsed.items()}


def _fetch_weights_from_api() -> Optional[Dict[str, float]]:
    url = (settings.weights_api_url or "").strip()
    if not url:
        return None

    headers: Dict[str, str] = {}
    if settings.clinics_sync_api_key:
        headers["X-API-Key"] = settings.clinics_sync_api_key.strip()

    try:
        with httpx.Client(timeout=10.0, headers=headers) as client:
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            normalized = _normalize_weights(payload)
            if normalized is not None:
                return normalized
            logger.warning("Weights API returned invalid/incomplete payload: %s", payload)
            return None
    except Exception as exc:
        logger.warning("Failed to fetch weights from %s: %s", url, exc)
        return None


def get_matching_weights(profile_name: str = "default") -> Dict[str, float]:
    cache_key = f"matching:weights:{profile_name}"
    cached = cache_get(cache_key)
    if isinstance(cached, dict):
        normalized = _normalize_weights(cached)
        if normalized is not None:
            return normalized

    api_weights = _fetch_weights_from_api()
    if api_weights is not None:
        cache_set(cache_key, api_weights, settings.weights_cache_ttl_seconds)
        return api_weights

    logger.warning("Using DEFAULT_WEIGHTS because weights API is unavailable or invalid.")
    return dict(DEFAULT_WEIGHTS)


def update_matching_weights(weights: Dict[str, float], profile_name: str = "default") -> Dict[str, float]:
    normalized = _normalize_weights(weights)
    if normalized is None:
        raise ValueError("Invalid weights payload")

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO matching_weights (
                    profile_name, treatment, location, content, response_rate, agreement
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (profile_name) DO UPDATE SET
                    treatment = EXCLUDED.treatment,
                    location = EXCLUDED.location,
                    content = EXCLUDED.content,
                    response_rate = EXCLUDED.response_rate,
                    agreement = EXCLUDED.agreement
                """,
                (
                    profile_name,
                    normalized["treatment"],
                    normalized["location"],
                    normalized["content"],
                    normalized["response_rate"],
                    normalized["agreement"],
                ),
            )
        conn.commit()

    cache_delete_pattern("matching:weights:*")
    cache_delete_pattern("match_v2:*")
    cache_delete_pattern("match:*")
    return normalized

def upsert_matching_weights(weights: Dict[str, float], profile_name: str = "default") -> Dict[str, float]:
    return update_matching_weights(weights, profile_name=profile_name)