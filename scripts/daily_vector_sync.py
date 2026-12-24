import argparse
import logging
import time
from typing import Any, Dict, List

import httpx
import psycopg

from app.cache import cache_delete, cache_set
from app.config import settings
from app.llm import embed_texts

logger = logging.getLogger("daily_vector_sync")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DATA_VERSION_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days
EMBED_BATCH_SIZE = 32


def _extract_treatments(record: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for key in (
        "treatments",
        "treatment_categories",
        "categories",
        "subtreatments",
        "sub_treatments",
    ):
        val = record.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    t = str(item.get("name") or item.get("treatment") or "").strip()
                else:
                    t = str(item or "").strip()
                if t:
                    names.append(t)

    seen = set()
    unique: List[str] = []
    for n in names:
        low = n.lower()
        if low not in seen:
            seen.add(low)
            unique.append(n)
    return unique


def _build_embedding_text(record: Dict[str, Any], treatments: List[str]) -> str:
    parts = [
        str(record.get("name") or record.get("center_name") or "").strip(),
        str(record.get("type") or "clinic").strip(),
        str(record.get("city") or "").strip(),
        str(record.get("country") or "").strip(),
        ", ".join(treatments),
        str(record.get("overview") or record.get("description") or "").strip(),
        str(record.get("about") or "").strip(),
    ]
    return "\n".join(p for p in parts if p)


def _fetch_page(client: httpx.Client, page: int, per_page: int) -> List[Dict[str, Any]]:
    resp = client.get(
        settings.clinics_sync_url,
        params={"page": page, "per_page": per_page},
    )
    resp.raise_for_status()
    payload = resp.json()

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "clinics", "providers", "results"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def _embed_in_batches(texts: List[str], batch_size: int = EMBED_BATCH_SIZE) -> List[List[float]]:
    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        vectors.extend(embed_texts(chunk))
    return vectors


def _upsert_batch(conn: psycopg.Connection, records: List[Dict[str, Any]]) -> None:
    if not records:
        return

    parsed: List[Dict[str, Any]] = []
    texts: List[str] = []

    for rec in records:
        pid = str(rec.get("id") or "").strip()
        if not pid:
            continue

        treatments = _extract_treatments(rec)
        overview = rec.get("overview") if rec.get("overview") is not None else rec.get("description")
        response_rate = rec.get("response_rate")
        try:
            response_rate_val = float(response_rate) if response_rate is not None and response_rate != "" else None
        except (TypeError, ValueError):
            response_rate_val = None

        row = {
            "id": pid,
            "name": str(rec.get("name") or rec.get("center_name") or "").strip(),
            "type": str(rec.get("type") or "clinic").strip(),
            "city": str(rec.get("city") or "").strip(),
            "country": str(rec.get("country") or "").strip(),
            "url": str(rec.get("url") or "").strip(),
            "agreement_type": str(rec.get("agreement_type") or "Basic").strip(),
            "response_rate": response_rate_val,
            "thumbnail": "" if rec.get("thumbnail") is None else str(rec.get("thumbnail")),
            "overview": "" if overview is None else str(overview),
            "treatments": treatments,
            "embed_text": _build_embedding_text(rec, treatments),
        }
        parsed.append(row)
        texts.append(row["embed_text"])

    if not parsed:
        return

    embeddings = _embed_in_batches(texts)

    with conn.cursor() as cur:
        for row, vec in zip(parsed, embeddings):
            vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"

            cur.execute(
                """
                INSERT INTO providers (
                    id, name, type, city, country, url, agreement_type,
                    response_rate, thumbnail, overview, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    type = EXCLUDED.type,
                    city = EXCLUDED.city,
                    country = EXCLUDED.country,
                    url = EXCLUDED.url,
                    agreement_type = EXCLUDED.agreement_type,
                    response_rate = EXCLUDED.response_rate,
                    thumbnail = EXCLUDED.thumbnail,
                    overview = EXCLUDED.overview,
                    updated_at = NOW()
                """,
                (
                    row["id"],
                    row["name"],
                    row["type"],
                    row["city"],
                    row["country"],
                    row["url"],
                    row["agreement_type"],
                    row["response_rate"],
                    row["thumbnail"],
                    row["overview"],
                ),
            )

            cur.execute("DELETE FROM provider_treatments WHERE provider_id = %s", (row["id"],))
            for t_name in row["treatments"]:
                cur.execute(
                    "INSERT INTO provider_treatments (provider_id, treatment_name) VALUES (%s, %s)",
                    (row["id"], t_name),
                )

            cur.execute(
                """
                INSERT INTO provider_embeddings (provider_id, embedding, updated_at)
                VALUES (%s, %s::vector, NOW())
                ON CONFLICT (provider_id) DO UPDATE SET
                    embedding = EXCLUDED.embedding,
                    updated_at = NOW()
                """,
                (row["id"], vec_literal),
            )

    conn.commit()


def bump_cache_epoch() -> str:
    version = str(int(time.time()))
    cache_set("sync:data_version", version, ttl_seconds=DATA_VERSION_TTL_SECONDS)
    cache_delete("taxonomy:all_treatments")
    logger.info("Bumped Redis sync:data_version to %s and cleared taxonomy cache", version)
    return version


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync PlacidWay clinics and pgvector embeddings")
    parser.add_argument("--per-page", type=int, default=settings.clinics_sync_per_page)
    parser.add_argument("--max-pages", type=int, default=0, help="0 means sync until empty page")
    args = parser.parse_args()

    headers: Dict[str, str] = {}
    if settings.clinics_sync_api_key:
        headers["X-API-Key"] = settings.clinics_sync_api_key.strip()

    total_synced = 0
    page = 1

    with httpx.Client(timeout=30.0, headers=headers) as client, psycopg.connect(settings.database_url) as conn:
        while True:
            if args.max_pages and page > args.max_pages:
                break

            records = _fetch_page(client, page=page, per_page=args.per_page)
            if not records:
                break

            _upsert_batch(conn, records)
            total_synced += len(records)
            logger.info("Synced page %d (%d records, total %d)", page, len(records), total_synced)

            if len(records) < args.per_page:
                break
            page += 1

    new_version = bump_cache_epoch()
    logger.info("Daily vector sync completed: %d providers (data_version=%s)", total_synced, new_version)


if __name__ == "__main__":
    main()