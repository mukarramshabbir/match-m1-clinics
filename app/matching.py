from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import psycopg

from app.cache import cache_get, cache_set
from app.config import settings
from app.llm import CATEGORIES, embed_texts, extract_intent_llm, rank_candidates_with_llm
from app.treatments import get_treatment_taxonomy
from app.weights import get_matching_weights

logger = logging.getLogger("matching")

AGREEMENT_SCORES: Dict[str, float] = {
    "placidway search anywhere": 100.0,
    "diamond": 85.0,
    "platinum": 80.0,
    "gold": 70.0,
    "silver": 55.0,
    "premium": 50.0,
    "basic": 25.0,
}

VALID_MATCH_LEVELS = {"exact", "related_procedure", "same_country", "region", "exclude"}

CONDITION_TAXONOMY_OVERRIDES: Dict[str, Tuple[str, Optional[str]]] = {
    "autism": ("Stem Cell Therapy", "Stem Cell Therapy for Autism"),
    "asd": ("Stem Cell Therapy", "Stem Cell Therapy for Autism"),
}


def compute_agreement_score(
    agreement_type: Optional[str],
    t_score: float,
    l_score: float,
    is_exact_or_category_match: bool,
) -> float:
    if not is_exact_or_category_match or t_score < 60.0 or l_score < 60.0:
        return 0.0
    key = (agreement_type or "").strip().lower()
    return AGREEMENT_SCORES.get(key, 25.0)


def compute_fit_score(
    t_score: float,
    l_score: float,
    c_score: float,
    response_rate: Optional[float],
    agreement_type: Optional[str],
    is_exact_or_category_match: bool,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    w = weights or get_matching_weights()

    r_score = 70.0 if response_rate is None else max(0.0, min(100.0, float(response_rate)))
    a_score = compute_agreement_score(agreement_type, t_score, l_score, is_exact_or_category_match)

    fit_score = round(
        (
            t_score * w["treatment"]
            + l_score * w["location"]
            + c_score * w["content"]
            + r_score * w["response_rate"]
            + a_score * w["agreement"]
        )
        / 100.0,
        1,
    )

    breakdown = {
        "treatment": round(t_score, 1),
        "location": round(l_score, 1),
        "content": round(c_score, 1),
        "response_rate": round(r_score, 1),
        "agreement": round(a_score, 1),
    }
    return fit_score, breakdown


def sort_by_score_desc(items: List[Dict[str, Any]], limit: Optional[int] = None) -> List[Dict[str, Any]]:
    ordered = sorted(
        items,
        key=lambda x: (-float(x.get("fit_score", 0.0)), str(x.get("id", ""))),
    )
    return ordered[:limit] if limit is not None else ordered


def _clean_center_name(name: str) -> str:
    s = (name or "").strip()
    if s.startswith('("') and s.endswith('")'):
        s = s[2:-2].strip()
    elif s.startswith("('") and s.endswith("')"):
        s = s[2:-2].strip()
    return s


def _format_output_item(c: Dict[str, Any], fit_score: float) -> Dict[str, Any]:
    return {
        "id": c["id"],
        "center_name": _clean_center_name(c["name"]),
        "url": c["url"],
        "thumbnail": c["thumbnail"],
        "description": c["overview"],
        "city": c["city"],
        "country": c["country"],
        "agreement_type": c["agreement_type"],
        "fit_score": fit_score,
    }


def _get_data_version() -> str:
    ver = cache_get("sync:data_version")
    return str(ver) if ver else "0"


def _weights_digest(weights: Dict[str, float]) -> str:
    canonical = json.dumps(weights, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _load_catalog_options(cur: psycopg.Cursor, data_version: str) -> Tuple[List[str], List[str], List[str]]:
    cache_key = f"catalog:options_v1:{data_version}"
    cached_opts = cache_get(cache_key)
    if isinstance(cached_opts, dict) and cached_opts.get("categories"):
        return (
            cached_opts["categories"],
            cached_opts["cities"],
            cached_opts["countries"],
        )

    api_categories, _, _ = get_treatment_taxonomy()
    cur.execute("SELECT DISTINCT treatment_name FROM provider_treatments WHERE treatment_name <> ''")
    categories = sorted(set(CATEGORIES) | set(api_categories) | {r[0] for r in cur.fetchall()})

    cur.execute("SELECT DISTINCT city FROM providers WHERE city <> ''")
    cities = [r[0] for r in cur.fetchall()]

    cur.execute("SELECT DISTINCT country FROM providers WHERE country <> ''")
    countries = [r[0] for r in cur.fetchall()]

    cache_set(
        cache_key,
        {"categories": categories, "cities": cities, "countries": countries},
        ttl_seconds=900,
    )
    return categories, cities, countries


def _apply_taxonomy_overrides(
    query_text: str,
    intent: Dict[str, Any],
    categories: List[str],
    subtreatments_by_category: Dict[str, List[str]],
    parent_by_sub: Dict[str, str],
) -> None:
    q_lower = (query_text or "").lower()
    cat_lookup = {c.lower(): c for c in categories}
    sub_lookup: Dict[str, str] = {}
    for subs in subtreatments_by_category.values():
        for s in subs:
            sub_lookup.setdefault(s.lower(), s)

    for cond, (preferred_cat, preferred_sub) in CONDITION_TAXONOMY_OVERRIDES.items():
        if re.search(r"(?<!\w)" + re.escape(cond) + r"(?!\w)", q_lower):
            matched_sub = None
            if preferred_sub and preferred_sub.lower() in sub_lookup:
                matched_sub = sub_lookup[preferred_sub.lower()]
            else:
                for sub_lower, sub_orig in sub_lookup.items():
                    if cond in sub_lower and "stem cell" in sub_lower:
                        matched_sub = sub_orig
                        break

            resolved_cat = (
                parent_by_sub.get((matched_sub or "").lower())
                or cat_lookup.get(preferred_cat.lower())
                or preferred_cat
            )
            intent["treatment"] = {"value": resolved_cat, "confidence": 0.96}
            if matched_sub:
                intent["sub_treatment"] = {"value": matched_sub, "confidence": 0.96}
            return

    req_sub_val = (intent["sub_treatment"].get("value") or "").strip()
    req_treat_val = (intent["treatment"].get("value") or "").strip()

    if not req_sub_val and q_lower and parent_by_sub:
        for sub_lower in sorted(parent_by_sub.keys(), key=len, reverse=True):
            if len(sub_lower) < 4:
                continue
            if re.search(r"(?<!\w)" + re.escape(sub_lower) + r"(?!\w)", q_lower):
                intent["sub_treatment"] = {"value": sub_lookup.get(sub_lower, sub_lower.title()), "confidence": 0.95}
                intent["treatment"] = {"value": parent_by_sub[sub_lower], "confidence": 0.95}
                return

    if req_sub_val and not req_treat_val and req_sub_val.lower() in parent_by_sub:
        intent["treatment"] = {"value": parent_by_sub[req_sub_val.lower()], "confidence": 0.95}


def _get_cached_embedding(text: str) -> List[float]:
    key = "emb_v1:" + hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()
    cached = cache_get(key)
    if isinstance(cached, list) and cached:
        return cached
    vec = embed_texts([text])[0]
    cache_set(key, vec, ttl_seconds=86400)
    return vec


def _classify_candidate_deterministically(
    c: Dict[str, Any],
    intent: Dict[str, Any],
    weights: Dict[str, float],
    query_text: str = "",
) -> Tuple[Optional[str], Dict[str, Any]]:
    req_treatment = (intent["treatment"].get("value") or "").strip()
    req_sub = (intent["sub_treatment"].get("value") or "").strip()
    req_city = (intent["city"].get("value") or "").strip()
    req_country = (intent["country"].get("value") or "").strip()
    q_lower = query_text.strip().lower()
    no_location = not req_city and not req_country

    city = c["city"]
    country = c["country"]
    name_lower = _clean_center_name(c["name"]).lower()
    overview_lower = (c["overview"] or "").lower()
    t_lower = (c["treatments"] or "").lower()
    c_score = float(c["content_score"])

    name_match = bool(q_lower and len(q_lower) >= 3 and q_lower in name_lower)
    city_match = bool(req_city and city and req_city.lower() in city.lower())
    country_match = bool(req_country and country and req_country.lower() == country.lower())

    if no_location:
        l_score, l_level = 100.0, "exact"
    elif city_match:
        l_score, l_level = 100.0, "exact"
    elif country_match:
        l_score, l_level = 55.0 if req_city else 100.0, "same_country" if req_city else "exact"
    else:
        l_score, l_level = 30.0, "region"

    sub_match = bool(
        req_sub and (req_sub.lower() in t_lower or req_sub.lower() in overview_lower)
    )
    cat_match = bool(
        req_treatment and (req_treatment.lower() in t_lower or req_treatment.lower() in overview_lower)
    )

    if sub_match:
        t_score, t_kind = 100.0, "exact"
    elif name_match:
        t_score, t_kind = 95.0, "exact"
    elif cat_match:
        t_score, t_kind = 70.0 if not req_sub else 60.0, "category"
    else:
        t_score, t_kind = 35.0, "related_procedure"

    is_exact_treatment = (t_kind == "exact") or (not req_sub and cat_match)
    fit_score, _ = compute_fit_score(
        t_score=t_score,
        l_score=l_score,
        c_score=c_score,
        response_rate=c["response_rate"],
        agreement_type=c["agreement_type"],
        is_exact_or_category_match=is_exact_treatment or name_match,
        weights=weights,
    )

    item = _format_output_item(c, fit_score)

    if (name_match or is_exact_treatment) and l_level == "exact":
        return "exact", item
    if t_score >= 60.0 or l_level in ("exact", "same_country"):
        return "relevant", item
    return None, item


def _score_deterministically(
    candidates: List[Dict[str, Any]],
    intent: Dict[str, Any],
    weights: Dict[str, float],
    query_text: str = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    req_treatment = (intent["treatment"].get("value") or "").strip()
    req_sub = (intent["sub_treatment"].get("value") or "").strip()
    req_city = (intent["city"].get("value") or "").strip()
    req_country = (intent["country"].get("value") or "").strip()

    exact_list: List[Dict[str, Any]] = []
    relevant_list: List[Dict[str, Any]] = []

    for c in candidates:
        bucket, item = _classify_candidate_deterministically(c, intent, weights, query_text=query_text)
        if bucket == "exact":
            exact_list.append(item)
        elif bucket == "relevant":
            relevant_list.append(item)

    exact_empty_reason = None
    if not exact_list:
        target = req_sub or req_treatment or query_text or "this query"
        dest = req_city or req_country
        exact_empty_reason = (
            f"No exact matches found for {target} in {dest}."
            if dest
            else f"No exact matches found for {target}."
        )

    return exact_list, relevant_list, exact_empty_reason


def match_clinics(payload: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data_version = _get_data_version()
    weights = get_matching_weights()
    weights_hash = _weights_digest(weights)

    payload_digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    cache_key = f"match_v7:{data_version}:{weights_hash}:{payload_digest}"
    cached = cache_get(cache_key)
    if isinstance(cached, dict):
        return cached

    query_text = (payload.get("query") or "").strip()

    with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            categories, cities, countries = _load_catalog_options(cur, data_version)

        t_llm_start = time.perf_counter()
        stage_timeout = float(getattr(settings, "llm_stage_timeout_seconds", 15.0))
        if query_text:
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    intent_fut = pool.submit(
                        extract_intent_llm,
                        query=query_text,
                        categories=categories,
                        cities=cities,
                        countries=countries,
                    )
                    vec_fut = pool.submit(_get_cached_embedding, query_text)
                    intent = intent_fut.result(timeout=stage_timeout)
                    q_vec = vec_fut.result(timeout=stage_timeout)
            except Exception as exc:
                logger.warning("Intent/embedding stage failed or timed out, using fallback: %s", exc)
                intent = {
                    "treatment": {"value": None, "confidence": 0.0},
                    "sub_treatment": {"value": None, "confidence": 0.0},
                    "city": {"value": None, "confidence": 0.0},
                    "country": {"value": None, "confidence": 0.0},
                    "budget": {"value": None, "confidence": 0.0},
                    "timing": {"value": None, "confidence": 0.0},
                    "language": {"value": payload.get("language") or "en", "confidence": 1.0},
                }
                q_vec = _get_cached_embedding(query_text)
        else:
            intent = {
                "treatment": {"value": payload.get("treatment"), "confidence": 1.0 if payload.get("treatment") else 0.0},
                "sub_treatment": {"value": payload.get("sub_treatment"), "confidence": 1.0 if payload.get("sub_treatment") else 0.0},
                "city": {"value": payload.get("city"), "confidence": 1.0 if payload.get("city") else 0.0},
                "country": {"value": payload.get("country"), "confidence": 1.0 if payload.get("country") else 0.0},
                "budget": {"value": None, "confidence": 0.0},
                "timing": {"value": None, "confidence": 0.0},
                "language": {"value": payload.get("language") or "en", "confidence": 1.0},
            }
            embed_query = " ".join(
                x
                for x in (
                    intent["treatment"].get("value"),
                    intent["sub_treatment"].get("value"),
                    intent["city"].get("value"),
                    intent["country"].get("value"),
                )
                if x
            )
            q_vec = _get_cached_embedding(embed_query or "clinic")
        intent_embed_ms = (time.perf_counter() - t_llm_start) * 1000.0

        _, subs_by_cat, parent_by_sub = get_treatment_taxonomy()
        _apply_taxonomy_overrides(query_text, intent, categories, subs_by_cat, parent_by_sub)

        req_treatment = (intent["treatment"].get("value") or "").strip()
        req_sub = (intent["sub_treatment"].get("value") or "").strip()
        req_city = (intent["city"].get("value") or "").strip()
        req_country = (intent["country"].get("value") or "").strip()

        name_pattern = f"%{query_text}%" if len(query_text) >= 2 else ""
        sub_pattern = f"%{req_sub}%" if req_sub else ""
        treat_pattern = f"%{req_treatment}%" if req_treatment else ""
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
        vec_fallback_limit = max(24, int(getattr(settings, "match_candidate_limit", 24)))

        t_db_start = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH name_hits AS (
                    SELECT
                        p.id, p.name, p.type, p.city, p.country, p.url,
                        p.agreement_type, p.response_rate, p.thumbnail, p.overview,
                        pe.embedding, 0 AS source_rank
                    FROM providers p
                    LEFT JOIN provider_embeddings pe ON pe.provider_id = p.id
                    WHERE %s <> '' AND p.name ILIKE %s
                ),
                treatment_hits AS (
                    SELECT DISTINCT ON (p.id)
                        p.id, p.name, p.type, p.city, p.country, p.url,
                        p.agreement_type, p.response_rate, p.thumbnail, p.overview,
                        pe.embedding, 1 AS source_rank
                    FROM providers p
                    LEFT JOIN provider_embeddings pe ON pe.provider_id = p.id
                    LEFT JOIN provider_treatments pt ON pt.provider_id = p.id
                    WHERE (
                        (%s <> '' AND (pt.treatment_name ILIKE %s OR p.overview ILIKE %s))
                        OR (%s <> '' AND (pt.treatment_name ILIKE %s OR p.overview ILIKE %s))
                    )
                ),
                location_hits AS (
                    SELECT
                        p.id, p.name, p.type, p.city, p.country, p.url,
                        p.agreement_type, p.response_rate, p.thumbnail, p.overview,
                        pe.embedding, 2 AS source_rank
                    FROM providers p
                    LEFT JOIN provider_embeddings pe ON pe.provider_id = p.id
                    WHERE (
                        (%s <> '' AND LOWER(p.city) LIKE LOWER(%s))
                        OR (%s <> '' AND LOWER(p.country) = LOWER(%s))
                    )
                ),
                nearest_vec AS (
                    SELECT
                        p.id, p.name, p.type, p.city, p.country, p.url,
                        p.agreement_type, p.response_rate, p.thumbnail, p.overview,
                        pe.embedding, 3 AS source_rank
                    FROM providers p
                    LEFT JOIN provider_embeddings pe ON pe.provider_id = p.id
                    ORDER BY (pe.embedding <=> %s::vector) ASC NULLS LAST
                    LIMIT %s
                ),
                combined AS (
                    SELECT * FROM name_hits
                    UNION ALL
                    SELECT * FROM treatment_hits
                    UNION ALL
                    SELECT * FROM location_hits
                    UNION ALL
                    SELECT * FROM nearest_vec
                ),
                pool AS (
                    SELECT DISTINCT ON (id)
                        id, name, type, city, country, url, agreement_type,
                        response_rate, thumbnail, overview, embedding
                    FROM combined
                    ORDER BY id, source_rank ASC
                )
                SELECT
                    pool.id,
                    pool.name,
                    pool.type,
                    pool.city,
                    pool.country,
                    pool.url,
                    pool.agreement_type,
                    pool.response_rate,
                    pool.thumbnail,
                    pool.overview,
                    COALESCE(string_agg(DISTINCT pt.treatment_name, ', '), '') AS treatments,
                    CASE
                        WHEN pool.embedding IS NULL THEN 50.0
                        ELSE GREATEST(0.0, LEAST(100.0, (1.0 - (pool.embedding <=> %s::vector)) * 100.0))
                    END AS content_score
                FROM pool
                LEFT JOIN provider_treatments pt ON pt.provider_id = pool.id
                GROUP BY
                    pool.id, pool.name, pool.type, pool.city, pool.country, pool.url,
                    pool.agreement_type, pool.response_rate, pool.thumbnail, pool.overview, pool.embedding
                ORDER BY content_score DESC NULLS LAST
                """,
                (
                    name_pattern, name_pattern,
                    sub_pattern, sub_pattern, sub_pattern,
                    treat_pattern, treat_pattern, treat_pattern,
                    req_city, f"%{req_city}%",
                    req_country, req_country,
                    vec_literal, vec_fallback_limit,
                    vec_literal,
                ),
            )
            rows = cur.fetchall()
        db_ms = (time.perf_counter() - t_db_start) * 1000.0

    candidates = [
        {
            "id": str(r[0]),
            "name": r[1],
            "type": r[2] or "clinic",
            "city": r[3] or "",
            "country": r[4] or "",
            "url": r[5] or "",
            "agreement_type": r[6] or "Basic",
            "response_rate": float(r[7]) if r[7] is not None else 70.0,
            "thumbnail": "" if r[8] is None else str(r[8]),
            "overview": "" if r[9] is None else str(r[9]),
            "treatments": r[10] or "",
            "content_score": float(r[11] or 50.0),
        }
        for r in rows
    ]
    by_id = {c["id"]: c for c in candidates}

    # Only send the top slice to the LLM reranker for speed; score the rest deterministically
    rank_pool = candidates[: max(1, int(getattr(settings, "rank_llm_max_candidates", 12)))]

    llm_query = query_text or " ".join(x for x in (req_treatment, req_sub, req_city, req_country) if x)
    t_rank_start = time.perf_counter()
    try:
        llm_result = rank_candidates_with_llm(query=llm_query, intent=intent, candidates=rank_pool)
    except Exception as exc:
        logger.warning("LLM ranking timed out or failed, falling back to deterministic scoring: %s", exc)
        llm_result = None
    rank_ms = (time.perf_counter() - t_rank_start) * 1000.0

    exact_list: List[Dict[str, Any]] = []
    relevant_list: List[Dict[str, Any]] = []
    exact_empty_reason: Optional[str] = None
    seen_ids = set()

    if llm_result is not None and llm_result.decisions:
        exact_empty_reason = llm_result.exact_empty_reason

        for dec in llm_result.decisions:
            cid = str(dec.id)
            if cid not in by_id or cid in seen_ids:
                continue
            seen_ids.add(cid)

            level = (dec.match_level or "").strip().lower()
            if level not in VALID_MATCH_LEVELS or level == "exclude":
                continue

            c = by_id[cid]
            t_score = max(0.0, min(100.0, float(dec.treatment_score)))
            l_score = max(0.0, min(100.0, float(dec.location_score)))
            is_exact = level == "exact"

            fit_score, _ = compute_fit_score(
                t_score=t_score,
                l_score=l_score,
                c_score=c["content_score"],
                response_rate=c["response_rate"],
                agreement_type=c["agreement_type"],
                is_exact_or_category_match=is_exact,
                weights=weights,
            )

            item = _format_output_item(c, fit_score)
            if is_exact:
                exact_list.append(item)
            else:
                relevant_list.append(item)

    # Deterministically score any remaining candidates from PostgreSQL not handled by the LLM slice
    for c in candidates:
        if c["id"] in seen_ids:
            continue
        bucket, item = _classify_candidate_deterministically(c, intent, weights, query_text=query_text)
        if bucket == "exact":
            exact_list.append(item)
        elif bucket == "relevant":
            relevant_list.append(item)
    exact_limit = max(1, int(getattr(settings, "exact_results_limit", 10)))
    relevant_limit = max(1, int(getattr(settings, "relevant_results_limit", 10)))
    exact_sorted = sort_by_score_desc(exact_list, limit=exact_limit)
    relevant_sorted = sort_by_score_desc(relevant_list, limit=relevant_limit)

    if not exact_sorted and not exact_empty_reason:
        target = req_sub or req_treatment or query_text or "this query"
        dest = req_city or req_country
        exact_empty_reason = ( 
            f"No exact matches found for {target} in {dest}."
            if dest
            else f"No exact matches found for {target}."
        )

    result = {
        "intent": intent,
        "exact_matches": exact_sorted,
        "relevant_results": relevant_sorted,
        "exact_empty_reason": exact_empty_reason,
    }
    cache_set(cache_key, result, settings.match_cache_ttl_seconds)

    total_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "match_clinics timing: intent_embed=%.1fms db=%.1fms rank=%.1fms total=%.1fms candidates=%d ranked=%d exact=%d relevant=%d",
        intent_embed_ms,
        db_ms,
        rank_ms,
        total_ms,
        len(candidates),
        len(rank_pool),
        len(exact_sorted),
        len(relevant_sorted),
    )
    return result