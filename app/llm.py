import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

from app.config import settings

logger = logging.getLogger(__name__)

_client: Optional[genai.Client] = (
    genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    if settings.gemini_api_key
    else None
)

COUNTRY_ALIASES = {
    "united arab emirates": "UAE",
    "u.a.e.": "UAE",
    "u.a.e": "UAE",
    "usa": "United States",
    "u.s.a.": "United States",
    "u.s.": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
}

CATEGORIES = [
    "Cancer Treatment",
    "Alternative Medicine",
    "Eye/Lasik Care",
    "Stem Cell Therapy",
    "Dental Care",
    "Cosmetic Surgery",
    "Orthopedics",
    "Fertility & IVF",
    "Cardiology",
    "General Medicine",
]


def _clean_str(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def match_to_canonical(
    value: Optional[str],
    options: List[str],
    cutoff: int = 75,
) -> Tuple[Optional[str], float]:
    cleaned = _clean_str(value)
    if not cleaned or not options:
        return None, 0.0
    result = process.extractOne(cleaned, options, scorer=fuzz.WRatio, score_cutoff=cutoff)
    if not result:
        return None, 0.0
    matched, score, _ = result
    return matched, round(float(score) / 100.0, 2)


def _normalize_sub_treatment(
    val: Optional[str],
    llm_conf: float,
    sub_treatments: List[str],
    min_confidence: float = 0.75,
) -> Dict[str, Any]:
    cleaned = _clean_str(val)
    if not cleaned or llm_conf < 0.70 or not sub_treatments:
        return {"value": None, "confidence": 0.0}

    matched, match_conf = match_to_canonical(cleaned, sub_treatments, cutoff=85)
    if not matched:
        return {"value": None, "confidence": 0.0}

    val_tokens = {t for t in cleaned.lower().split() if len(t) > 3}
    matched_tokens = {t for t in matched.lower().split() if len(t) > 3}
    if val_tokens and matched_tokens and not (val_tokens & matched_tokens) and match_conf < 0.90:
        return {"value": None, "confidence": 0.0}

    final_conf = round(min(llm_conf, match_conf), 2)
    return {
        "value": matched if final_conf >= min_confidence else None,
        "confidence": final_conf,
    }


def _fallback_intent(
    query: str,
    categories: List[str],
    cities: List[str],
    countries: List[str],
) -> Dict[str, Any]:
    q_clean = _clean_str(query) or ""
    q_lower = q_clean.lower()
    treatment, t_conf = match_to_canonical(q_clean, categories, cutoff=70)
    city = next((c for c in cities if c and c.lower() in q_lower), None)
    country = next((c for c in countries if c and c.lower() in q_lower), None)
    lang = "es" if any(w in q_lower.split() for w in ("de", "en", "para", "clinica", "tratamiento")) else "en"

    return {
        "treatment": {"value": treatment if t_conf >= 0.7 else None, "confidence": t_conf},
        "sub_treatment": {"value": None, "confidence": 0.0},
        "city": {"value": city, "confidence": 1.0 if city else 0.0},
        "country": {"value": country, "confidence": 1.0 if country else 0.0},
        "budget": {"value": None, "confidence": 0.0},
        "timing": {"value": None, "confidence": 0.0},
        "language": {"value": lang, "confidence": 0.7},
    }


def extract_intent_llm(
    query: str,
    categories: Optional[List[str]] = None,
    sub_treatments: Optional[List[str]] = None,
    cities: Optional[List[str]] = None,
    countries: Optional[List[str]] = None,
    min_confidence: float = 0.65,
) -> Dict[str, Any]:
    cats = categories or CATEGORIES
    subs = sub_treatments or []
    city_opts = cities or []
    country_opts = countries or []

    if _client is None:
        return _fallback_intent(query, cats, city_opts, country_opts)

    prompt = (
        "Extract medical tourism search intent as JSON with keys: "
        "treatment, sub_treatment, city, country, budget, timing, language. "
        'Each key must map to {"value": string|null, "confidence": number 0..1}. '
        "Only set sub_treatment if the user explicitly asks for a specific procedure/sub-specialty. "
        f"Allowed treatment categories: {cats}\n"
        f"Query: {query}"
    )

    try:
        resp = _client.models.generate_content(
            model=settings.gemini_chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        raw_text = (_clean_str(getattr(resp, "text", None)) or "{}")
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            return _fallback_intent(query, cats, city_opts, country_opts)
    except Exception as exc:
        logger.warning("Gemini intent extraction failed, using fallback: %s", exc)
        return _fallback_intent(query, cats, city_opts, country_opts)

    for field, allowed in (
        ("treatment", cats),
        ("city", city_opts),
        ("country", country_opts),
    ):
        item = data.get(field) if isinstance(data.get(field), dict) else {}
        val = _clean_str(item.get("value"))
        try:
            llm_conf = float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            llm_conf = 0.0

        if allowed:
            if field == "country" and val:
                val = COUNTRY_ALIASES.get(val.lower(), val)
            matched, match_conf = match_to_canonical(val, allowed, cutoff=72)
            final_conf = round(min(llm_conf, match_conf), 2) if matched else 0.0
            data[field] = {
                "value": matched if final_conf >= min_confidence else None,
                "confidence": final_conf,
            }
        else:
            data[field] = {
                "value": val,
                "confidence": round(llm_conf, 2) if val else 0.0,
            }

    sub_item = data.get("sub_treatment") if isinstance(data.get("sub_treatment"), dict) else {}
    try:
        sub_conf = float(sub_item.get("confidence") or 0.0)
    except (TypeError, ValueError):
        sub_conf = 0.0
    data["sub_treatment"] = _normalize_sub_treatment(
        sub_item.get("value"),
        sub_conf,
        subs,
    )

    for field in ("budget", "timing"):
        item = data.get(field)
        if not isinstance(item, dict):
            data[field] = {"value": _clean_str(item), "confidence": 0.0}
        else:
            try:
                conf = float(item.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            data[field] = {
                "value": _clean_str(item.get("value")),
                "confidence": conf,
            }

    lang_item = data.get("language") if isinstance(data.get("language"), dict) else {}
    lang_val = _clean_str(lang_item.get("value")) or "en"
    try:
        lang_conf = float(lang_item.get("confidence") or 0.8)
    except (TypeError, ValueError):
        lang_conf = 0.8
    data["language"] = {
        "value": lang_val,
        "confidence": lang_conf,
    }

    return data


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    if _client is None:
        return [[0.0] * settings.embedding_dim for _ in texts]

    vectors: List[List[float]] = []
    for text in texts:
        resp = _client.models.embed_content(
            model=settings.gemini_embed_model,
            contents=text or "",
            config=types.EmbedContentConfig(output_dimensionality=settings.embedding_dim),
        )
        emb = resp.embeddings[0].values
        vectors.append([float(x) for x in emb])
    return vectors


class RankedClinicDecision(BaseModel):
    id: str = Field(description="Exact clinic ID from the provided candidate list.")
    match_level: str = Field(
        description="Must be one of: exact, related_procedure, same_country, region, exclude"
    )
    treatment_score: float = Field(description="0 to 100 clinical relevance score for the user's exact query.")
    location_score: float = Field(description="0 to 100 location match score.")


class LLMRankingResult(BaseModel):
    exact_empty_reason: Optional[str] = Field(
        default=None,
        description="Clear explanation if no clinic is an exact match for the requested treatment and city.",
    )
    decisions: List[RankedClinicDecision]


def rank_candidates_with_llm(
    query: str,
    intent: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Optional[LLMRankingResult]:
    if _client is None or not candidates:
        return None

    compact_candidates = [
        {
            "id": str(c["id"]),
            "name": c["name"],
            "city": c["city"],
            "country": c["country"],
            "treatments": c["treatments"],
            "content_score": round(float(c["content_score"]), 1),
        }
        for c in candidates
    ]

    prompt = f"""You are a medical tourism matching engine. Evaluate ONLY the clinics listed below against the patient's query.
Never invent IDs. If a clinic does not genuinely treat the requested condition (for example, a dental clinic for an autism query), set match_level to "exclude".

Patient Query: {query}
Extracted Intent: {json.dumps(intent)}

Classification rules:
- "exact": The clinic genuinely offers the requested treatment/condition AND matches the requested location (or ANY location if both city and country are null).
- "related_procedure": Right location, related specialty (e.g., neurology/stem cell/rehab for autism), not an exact treatment match.
- "same_country": Offers the treatment in the same country, different city.
- "region": Relevant treatment in another country.
- "exclude": Unrelated specialty (e.g., dentistry/bariatrics when asking for cancer or autism).

Candidates:
{json.dumps(compact_candidates)}
"""

    try:
        resp = _client.models.generate_content(
            model=settings.gemini_chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=LLMRankingResult,
                temperature=0.0,
            ),
        )
        if not resp.text:
            return None
        return LLMRankingResult.model_validate_json(resp.text)
    except Exception as exc:
        logger.warning("LLM ranking failed, falling back to deterministic scoring: %s", exc)
        return None