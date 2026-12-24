import hashlib
import json
import random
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


def fair_distribute_exact(exact_list: List[Dict[str, Any]], tie_band: float = 3.0) -> List[Dict[str, Any]]:
    if len(exact_list) <= 1:
        return exact_list

    remaining = sorted(exact_list, key=lambda x: x["fit_score"], reverse=True)
    top_score = remaining[0]["fit_score"]
    band = [x for x in remaining if (top_score - x["fit_score"]) <= tie_band]
    rest = [x for x in remaining if (top_score - x["fit_score"]) > tie_band]

    ordered: List[Dict[str, Any]] = []
    while band:
        weights = [max(float(item["fit_score"]), 1.0) for item in band]
        chosen = random.choices(band, weights=weights, k=1)[0]
        ordered.append(chosen)
        band.remove(chosen)

    return ordered + rest


def _format_location_label(city: str, country: str) -> str:
    city_clean = (city or "").strip()
    country_clean = (country or "").strip()
    if city_clean and country_clean:
        return f"{city_clean}, {country_clean}"
    return city_clean or country_clean or "the requested location"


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


def _load_catalog_options(cur: psycopg.Cursor) -> Tuple[List[str], List[str], List[str]]:
    api_categories, _, _ = get_treatment_taxonomy()
    cur.execute("SELECT DISTINCT treatment_name FROM provider_treatments WHERE treatment_name <> ''")
    categories = sorted(set(CATEGORIES) | set(api_categories) | {r[0] for r in cur.fetchall()})

    cur.execute("SELECT DISTINCT city FROM providers WHERE city <> ''")
    cities = [r[0] for r in cur.fetchall()]

    cur.execute("SELECT DISTINCT country FROM providers WHERE country <> ''")
    countries = [r[0] for r in cur.fetchall()]
    return categories, cities, countries


def _resolve_subtreatment_from_query(
    query_text: str,
    subtreatments_by_category: Dict[str, List[str]],
    parent_by_sub: Dict[str, str],
) -> Optional[Tuple[str, str]]:
    if not query_text or not parent_by_sub:
        return None

    canonical_sub: Dict[str, str] = {}
    for subs in subtreatments_by_category.values():
        for s in subs:
            canonical_sub.setdefault(s.lower(), s)

    q_lower = query_text.lower()
    for sub_lower in sorted(parent_by_sub.keys(), key=len, reverse=True):
        if len(sub_lower) < 4:
            continue
        pattern = r"(?<!\w)" + re.escape(sub_lower) + r"(?!\w)"
        if re.search(pattern, q_lower):
            sub_label = canonical_sub.get(sub_lower, sub_lower.title())
            parent_label = parent_by_sub[sub_lower]
            return parent_label, sub_label

    return None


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

        is_exact_bucket = is_exact_treatment and l_level == "exact"
        item = _format_output_item(c, fit_score)

        if is_exact_bucket:
            exact_list.append(item)
        elif t_score >= 60.0 or l_level in ("exact", "same_country"):
            relevant_list.append(item)

    exact_empty_reason = None
    if not exact_list:
        target = req_sub or req_treatment or "this treatment"
        dest = req_city or req_country or "your destination"
        exact_empty_reason = (
            f"No exact sub-treatment matches for {target} in {dest}; showing category and nearby matches."
            if req_sub
            else f"No providers offering {target} in {dest}."
        )

    return exact_list, relevant_list, exact_empty_reason


def match_clinics(payload: Dict[str, Any]) -> Dict[str, Any]:
    cache_key = "match_v3:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    cached = cache_get(cache_key)
    if isinstance(cached, dict):
        return cached

    query_text = (payload.get("query") or "").strip()

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            categories, cities, countries = _load_catalog_options(cur)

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
            req_sub_val = (intent["sub_treatment"].get("value") or "").strip()
            req_treat_val = (intent["treatment"].get("value") or "").strip()

            if not req_sub_val and query_text:
                resolved = _resolve_subtreatment_from_query(query_text, subs_by_cat, parent_by_sub)
                if resolved is not None:
                    parent_label, sub_label = resolved
                    intent["sub_treatment"] = {"value": sub_label, "confidence": 0.95}
                    intent["treatment"] = {"value": parent_label, "confidence": 0.95}
            elif req_sub_val and not req_treat_val and req_sub_val.lower() in parent_by_sub:
                intent["treatment"] = {
                    "value": parent_by_sub[req_sub_val.lower()],
                    "confidence": 0.95,
                }

            req_treatment = (intent["treatment"].get("value") or "").strip()
            req_sub = (intent["sub_treatment"].get("value") or "").strip()
            req_city = (intent["city"].get("value") or "").strip()
            req_country = (intent["country"].get("value") or "").strip()

            embed_query = query_text or " ".join(x for x in (req_treatment, req_sub, req_city, req_country) if x)
            q_vec = embed_texts([embed_query])[0]
            vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"

            cur.execute(
                """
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
                    COALESCE(string_agg(DISTINCT pt.treatment_name, ', '), '') AS treatments,
                    GREATEST(0.0, LEAST(100.0, (1.0 - (pe.embedding <=> %s::vector)) * 100.0)) AS content_score
                FROM providers p
                LEFT JOIN provider_treatments pt ON pt.provider_id = p.id
                LEFT JOIN provider_embeddings pe ON pe.provider_id = p.id
                GROUP BY
                    p.id, p.name, p.type, p.city, p.country, p.url,
                    p.agreement_type, p.response_rate, p.thumbnail, p.overview, pe.embedding
                ORDER BY content_score DESC NULLS LAST
                LIMIT 100
                """,
                (vec_literal,),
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
    weights = get_matching_weights()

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

    exact_sorted = fair_distribute_exact(exact_list)
    relevant_sorted = sorted(relevant_list, key=lambda x: x["fit_score"], reverse=True)[:10]

    result = {
        "intent": intent,
        "exact_matches": exact_sorted,
        "relevant_results": relevant_sorted,
        "exact_empty_reason": exact_empty_reason,
    }
    cache_set(cache_key, result, settings.match_cache_ttl_seconds)
    return result