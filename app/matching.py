import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import psycopg

from app.cache import cache_get, cache_set
from app.config import settings
from app.llm import CATEGORIES, embed_texts, extract_intent_llm, rank_candidates_with_llm
from app.treatments import get_treatment_taxonomy
from app.weights import get_matching_weights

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

# Explicit condition -> preferred taxonomy overrides when LLM picks a generic bucket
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


def _format_output_item(c: Dict[str, Any], fit_score: float) -> Dict[str, Any]:
    return {
        "id": c["id"],
        "center_name": c["name"],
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

    # 1. Explicit condition overrides (e.g., autism -> stem cell therapy for autism)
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

    # 2. Direct sub-treatment match in query text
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


def _score_deterministically(
    candidates: List[Dict[str, Any]],
    intent: Dict[str, Any],
    weights: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    req_treatment = (intent["treatment"].get("value") or "").strip()
    req_sub = (intent["sub_treatment"].get("value") or "").strip()
    req_city = (intent["city"].get("value") or "").strip()
    req_country = (intent["country"].get("value") or "").strip()

    exact_list: List[Dict[str, Any]] = []
    relevant_list: List[Dict[str, Any]] = []

    for c in candidates:
        city = c["city"]
        country = c["country"]
        c_score = float(c["content_score"])
        t_lower = (c["treatments"] or "").lower()

        city_match = bool(req_city and city and req_city.lower() == city.lower())
        country_match = bool(req_country and country and req_country.lower() == country.lower())

        if city_match:
            l_score, l_level = 100.0, "exact"
        elif country_match:
            l_score, l_level = 55.0, "same_country"
        else:
            l_score, l_level = 30.0, "region"

        cat_match = bool(req_treatment and req_treatment.lower() in t_lower)
        if req_sub and req_sub.lower() in t_lower:
            t_score, t_kind = 100.0, "exact"
        elif cat_match:
            t_score, t_kind = 60.0, "category"
        else:
            t_score, t_kind = 35.0, "related_procedure"

        is_exact_treatment = (t_kind == "exact") or (not req_sub and bool(req_treatment) and t_score >= 60.0)
        fit_score, _ = compute_fit_score(
            t_score=t_score,
            l_score=l_score,
            c_score=c_score,
            response_rate=c["response_rate"],
            agreement_type=c["agreement_type"],
            is_exact_or_category_match=is_exact_treatment,
            weights=weights,
        )

        item = _format_output_item(c, fit_score)
        if is_exact_treatment and (l_level == "exact" or (not req_city and country_match)):
            exact_list.append(item)
        elif t_score >= 60.0 or l_level in ("exact", "same_country"):
            relevant_list.append(item)

    exact_empty_reason = None
    if not exact_list:
        target = req_sub or req_treatment or "this treatment"
        dest = req_city or req_country or "your destination"
        exact_empty_reason = f"No exact matches found for {target} in {dest}."

    return exact_list, relevant_list, exact_empty_reason


def _prerank(candidates, intent):
    sub = (intent["sub_treatment"].get("value") or "").lower()
    treat = (intent["treatment"].get("value") or "").lower()
    city = (intent["city"].get("value") or "").lower()
    country = (intent["country"].get("value") or "").lower()

    def key(c):
        t = c["treatments"].lower()
        return (
            bool(sub) and sub in t,
            bool(treat) and treat in t,
            bool(city) and c["city"].lower() == city,
            bool(country) and c["country"].lower() == country,
            c["content_score"],
        )

    return sorted(candidates, key=key, reverse=True)


def match_clinics(payload: Dict[str, Any]) -> Dict[str, Any]:
    data_version = _get_data_version()
    weights = get_matching_weights()
    weights_hash = _weights_digest(weights)

    payload_digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    cache_key = f"match_v5:{data_version}:{weights_hash}:{payload_digest}"
    cached = cache_get(cache_key)
    if isinstance(cached, dict):
        return cached

    query_text = (payload.get("query") or "").strip()

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            categories, cities, countries = _load_catalog_options(cur, data_version)

            if query_text:
                intent = extract_intent_llm(
                    query=query_text,
                    categories=categories,
                    cities=cities,
                    countries=countries,
                )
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

            _, subs_by_cat, parent_by_sub = get_treatment_taxonomy()
            _apply_taxonomy_overrides(query_text, intent, categories, subs_by_cat, parent_by_sub)

            req_treatment = (intent["treatment"].get("value") or "").strip()
            req_sub = (intent["sub_treatment"].get("value") or "").strip()
            req_city = (intent["city"].get("value") or "").strip()
            req_country = (intent["country"].get("value") or "").strip()

            embed_query = query_text or " ".join(x for x in (req_treatment, req_sub, req_city, req_country) if x)
            q_vec = _get_cached_embedding(embed_query)
            vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"

            cur.execute(
                """
                WITH filtered_providers AS (
                    SELECT
                        p.id,
                        p.name,
                        p.type,
                        p.city,
                        p.country,
                        p.url,
                        p.agreement_type,
                        p.response_rate,
                        p.thumbnail,
                        p.overview,
                        pe.embedding
                    FROM providers p
                    LEFT JOIN provider_embeddings pe ON pe.provider_id = p.id
                    ORDER BY
                        CASE
                            WHEN %s <> '' AND LOWER(p.city) = LOWER(%s) THEN 0
                            WHEN %s <> '' AND LOWER(p.country) = LOWER(%s) THEN 1
                            ELSE 2
                        END,
                        (pe.embedding <=> %s::vector) ASC NULLS LAST
                    LIMIT 100
                )
                SELECT
                    fp.id,
                    fp.name,
                    fp.type,
                    fp.city,
                    fp.country,
                    fp.url,
                    fp.agreement_type,
                    fp.response_rate,
                    fp.thumbnail,
                    fp.overview,
                    COALESCE(string_agg(DISTINCT pt.treatment_name, ', '), '') AS treatments,
                    GREATEST(0.0, LEAST(100.0, (1.0 - (fp.embedding <=> %s::vector)) * 100.0)) AS content_score
                FROM filtered_providers fp
                LEFT JOIN provider_treatments pt ON pt.provider_id = fp.id
                GROUP BY
                    fp.id, fp.name, fp.type, fp.city, fp.country, fp.url,
                    fp.agreement_type, fp.response_rate, fp.thumbnail, fp.overview, fp.embedding
                ORDER BY content_score DESC NULLS LAST
                """,
                (req_city, req_city, req_country, req_country, vec_literal, vec_literal),
            )
            rows = cur.fetchall()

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

    llm_query = query_text or " ".join(x for x in (req_treatment, req_sub, req_city, req_country) if x)
    llm_result = rank_candidates_with_llm(query=llm_query, intent=intent, candidates=candidates)

    exact_list: List[Dict[str, Any]] = []
    relevant_list: List[Dict[str, Any]] = []
    exact_empty_reason: Optional[str] = None

    if llm_result is not None and llm_result.decisions:
        exact_empty_reason = llm_result.exact_empty_reason
        seen_ids = set()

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

        if not exact_list and not exact_empty_reason:
            target = req_sub or req_treatment or "this treatment"
            dest = req_city or req_country or "your destination"
            exact_empty_reason = f"No exact matches found for {target} in {dest}."
    else:
        exact_list, relevant_list, exact_empty_reason = _score_deterministically(candidates, intent, weights)

    exact_sorted = sort_by_score_desc(exact_list)
    relevant_sorted = sort_by_score_desc(relevant_list, limit=10)

    result = {
        "intent": intent,
        "exact_matches": exact_sorted,
        "relevant_results": relevant_sorted,
        "exact_empty_reason": exact_empty_reason,
    }
    cache_set(cache_key, result, settings.match_cache_ttl_seconds)
    return result