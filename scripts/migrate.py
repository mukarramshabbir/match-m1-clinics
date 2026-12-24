"""Apply sql/*.sql in order. Every file is idempotent, so this is safe on each deploy."""
from pathlib import Path

import psycopg

from app.config import settings


def main() -> None:
    files = sorted((Path(__file__).resolve().parent.parent / "sql").glob("*.sql"))
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        for path in files:
            conn.execute(path.read_text(encoding="utf-8"))
            print(f"applied {path.name}")


if __name__ == "__main__":
    main()
