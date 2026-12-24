import logging
from typing import Dict, List, Tuple

import httpx

from app.cache import cache_get, cache_set
from app.config import settings

logger = logging.getLogger("treatments")


def get_treatment_taxonomy() -> Tuple[List[str], Dict[str, List[str]], Dict[str, str]]:
    """
    Returns:
      - categories: sorted list of top-level treatment names
      - subtreatments_by_category: {treatment: [subtreatments...]}
      - parent_by_subtreatment: {subtreatment.lower(): treatment}
    """
    cache_key = "taxonomy:all_treatments"
    cached = cache_get(cache_key)
    if isinstance(cached, dict) and cached.get("categories"):
        return (
            cached["categories"],
            cached["subtreatments_by_category"],
            cached["parent_by_subtreatment"],
        )

    categories: List[str] = []
    subtreatments_by_category: Dict[str, List[str]] = {}
    parent_by_subtreatment: Dict[str, str] = {}

    headers: Dict[str, str] = {}
    if settings.clinics_sync_api_key:
        headers["X-API-Key"] = settings.clinics_sync_api_key.strip()

    try:
        with httpx.Client(timeout=15.0, headers=headers) as client:
            resp = client.get(settings.treatments_api_url)
            resp.raise_for_status()
            payload = resp.json()

        items = payload if isinstance(payload, list) else payload.get("data", [])
        for entry in items:
            if not isinstance(entry, dict):
                continue
            t = str(entry.get("treatment") or "").strip()
            if not t:
                continue
            subs = [
                str(s).strip()
                for s in (entry.get("subtreatments") or [])
                if str(s).strip()
            ]
            categories.append(t)
            subtreatments_by_category[t] = subs
            for s in subs:
                parent_by_subtreatment[s.lower()] = t

        result = {
            "categories": sorted(set(categories)),
            "subtreatments_by_category": subtreatments_by_category,
            "parent_by_subtreatment": parent_by_subtreatment,
        }
        cache_set(cache_key, result, settings.treatments_cache_ttl_seconds)
        return (
            result["categories"],
            result["subtreatments_by_category"],
            result["parent_by_subtreatment"],
        )
    except Exception as exc:
        logger.warning(
            "Failed to fetch treatment taxonomy from %s: %s",
            settings.treatments_api_url,
            exc,
        )
        return [], {}, {}