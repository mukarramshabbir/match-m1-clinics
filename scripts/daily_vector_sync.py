import hashlib
import json
import logging
import os
import re
from html import unescape
from typing import Any, Dict, List, Optional

import httpx
import psycopg

from app.config import settings
from app.llm import embed_texts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("daily_vector_sync")


def repair_mojibake(text: Optional[str]) -> str:
    if not text:
        return ""
    s = str(text)
    if any(marker in s for marker in ("Ã", "Â", "â€", "â")):
        for enc in ("latin1", "cp1252"):
            try:
                fixed = s.encode(enc).decode("utf-8")
                if fixed != s:
                    s = fixed
                    break
            except Exception:
                continue
    return unescape(s).strip()


def clean_html(raw: Any) -> str:
    if raw is None:
        return ""
    text = repair_mojibake(str(raw))
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_city(raw: Any) -> str:
    city = clean_html(raw)
    city = re.sub(r"\s*\([^)]*\)\s*$", "", city).strip()
    return city


def _extract_page_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("data", "clinics", "items", "results", "providers"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def fetch_clinics_paginated(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    per_page: Optional[int] = None,
) -> List[Dict[str, Any]]:
    target_url = (url or os.getenv("CLINICS_SYNC_URL") or settings.clinics_sync_url).strip()
    target_key = (
        api_key
        if api_key is not None
        else (os.getenv("CLINICS_SYNC_API_KEY") or settings.clinics_sync_api_key)
    ).strip()
    page_size = int(
        per_page
        if per_page is not None
        else (os.getenv("CLINICS_SYNC_PER_PAGE") or settings.clinics_sync_per_page)
    )

    headers: Dict[str, str] = {}
    if target_key:
        headers["X-API-Key"] = target_key

    all_rows: List[Dict[str, Any]] = []
    page = 1

    logger.info("Fetching clinics from %s (per_page=%s)", target_url, page_size)
    with httpx.Client(timeout=120.0, headers=headers) as client:
        while True:
            resp = client.get(target_url, params={"page": page, "per_page": page_size})
            resp.raise_for_status()
            payload = resp.json()

            items = _extract_page_items(payload)
            if not items:
                break

            all_rows.extend(items)
            logger.info("Fetched page %s: %s rows (cumulative: %s)", page, len(items), len(all_rows))

            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            if not isinstance(meta, dict):
                meta = {}

            total_pages = meta.get("total_pages") or meta.get("last_page")
            has_more = meta.get("has_more") if "has_more" in meta else meta.get("has_next")

            if has_more is False:
                break
            if total_pages is not None and page >= int(total_pages):
                break
            if total_pages is None and has_more is None and len(items) < page_size:
                break

            page += 1

    return all_rows


def _extract_treatments(row: Dict[str, Any]) -> List[str]:
    raw = row.get("treatments") or row.get("treatment_categories") or row.get("categories") or []
    names: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                val = clean_html(item.get("name") or item.get("title") or item.get("treatment_name") or "")
            else:
                val = clean_html(item)
            if val:
                names.append(val)
    elif isinstance(raw, str):
        for part in re.split(r"[,;|]", raw):
            val = clean_html(part)
            if val:
                names.append(val)
    return sorted(set(names))


def build_embedding_document(row: Dict[str, Any], treatments: List[str]) -> str:
    parts = [
        clean_html(row.get("title") or row.get("center_name") or row.get("name") or ""),
        clean_city(row.get("city") or ""),
        clean_html(row.get("country") or ""),
        ", ".join(treatments),
        clean_html(row.get("overview") or "")[:1200],
        clean_html(row.get("about") or row.get("description") or "")[:1200],
    ]
    return "\n".join(p for p in parts if p).strip()


def _parse_response_rate(row: Dict[str, Any]) -> float:
    for key in ("response_score", "response_rate", "responseRate"):
        val = row.get(key)
        if val is not None and str(val).strip() != "":
            try:
                return max(0.0, min(100.0, float(val)))
            except ValueError:
                pass
    return 70.0


def sync_clinics_daily(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    total = len(rows)
    embedded_count = 0
    skipped_count = 0

    pending_docs: List[tuple[str, str, str]] = []

    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            # Fetch existing hashes so we only embed changed clinics
            cur.execute("SELECT provider_id, content_hash FROM provider_embeddings")
            existing_hashes = {str(r[0]): r[1] for r in cur.fetchall()}

            for row in rows:
                provider_id = str(row.get("id") or row.get("provider_id") or "").strip()
                if not provider_id:
                    continue

                name = clean_html(row.get("title") or row.get("center_name") or row.get("name") or ""),
                provider_type = clean_html(row.get("type") or "clinic") or "clinic"
                city = clean_city(row.get("city") or "")
                country = clean_html(row.get("country") or "")
                profile_url = str(row.get("url") or row.get("profile_url") or "").strip()
                agreement_type = clean_html(row.get("agreement_type") or "Basic") or "Basic"
                response_rate = _parse_response_rate(row)

                # Keep thumbnail and overview verbatim as returned by the upstream API
                raw_thumbnail = "" if row.get("thumbnail") is None else str(row.get("thumbnail"))
                raw_overview = "" if row.get("overview") is None else str(row.get("overview"))

                cur.execute(
                    """
                    INSERT INTO providers (
                        id, name, type, city, country, url, agreement_type, response_rate, thumbnail, overview
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name,
                        type = EXCLUDED.type,
                        city = EXCLUDED.city,
                        country = EXCLUDED.country,
                        url = EXCLUDED.url,
                        agreement_type = EXCLUDED.agreement_type,
                        response_rate = EXCLUDED.response_rate,
                        thumbnail = EXCLUDED.thumbnail,
                        overview = EXCLUDED.overview
                    """,
                    (
                        provider_id,
                        name,
                        provider_type,
                        city,
                        country,
                        profile_url,
                        agreement_type,
                        response_rate,
                        raw_thumbnail,
                        raw_overview,
                    ),
                )

                treatments = _extract_treatments(row)
                cur.execute("DELETE FROM provider_treatments WHERE provider_id = %s", (provider_id,))
                for t_name in treatments:
                    cur.execute(
                        """
                        INSERT INTO provider_treatments (provider_id, treatment_name)
                        VALUES (%s, %s)
                        ON CONFLICT DO NOTHING
                        """,
                        (provider_id, t_name),
                    )

                doc = build_embedding_document(row, treatments)
                doc_hash = hashlib.sha256(doc.encode("utf-8")).hexdigest()

                if existing_hashes.get(provider_id) == doc_hash:
                    skipped_count += 1
                else:
                    pending_docs.append((provider_id, doc, doc_hash))

            batch_size = 50
            for i in range(0, len(pending_docs), batch_size):
                batch = pending_docs[i : i + batch_size]
                vectors = embed_texts([item[1] for item in batch])
                for (provider_id, _, doc_hash), vec in zip(batch, vectors):
                    vec_literal = "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"
                    cur.execute(
                        """
                        INSERT INTO provider_embeddings (provider_id, embedding, content_hash)
                        VALUES (%s, %s::vector, %s)
                        ON CONFLICT (provider_id) DO UPDATE SET
                            embedding = EXCLUDED.embedding,
                            content_hash = EXCLUDED.content_hash
                        """,
                        (provider_id, vec_literal, doc_hash),
                    )
                    embedded_count += 1

        conn.commit()

    return {"total": total, "embedded": embedded_count, "skipped": skipped_count}


def main() -> None:
    local_json = os.getenv("CLINICS_SYNC_FILE", "").strip()
    if local_json and os.path.exists(local_json):
        with open(local_json, "r", encoding="utf-8") as f:
            rows = _extract_page_items(json.load(f))
    else:
        rows = fetch_clinics_paginated()

    stats = sync_clinics_daily(rows)
    logger.info("Daily vector sync complete: %s", stats)


if __name__ == "__main__":
    main()