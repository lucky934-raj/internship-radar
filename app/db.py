"""PostgreSQL + pgvector storage."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import settings
from .models import Listing

_COLUMNS = ["id", "source_url", "company", "title", "description", "stipend_min", "stipend_max",
            "duration_min", "duration_max", "remote", "part_time", "location",
            "eligible_branches", "skills", "deadline", "posted_on", "is_open"]


def connect():
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(settings.database_url, autocommit=True)
    register_vector(conn)
    return conn


def _row_to_listing(row) -> Listing:
    return Listing(**dict(zip(_COLUMNS, row)))


def upsert(conn, listing: Listing, embedding: np.ndarray) -> int:
    """Insert or update by source_url. Returns the row id."""
    d = listing.to_dict()
    d.pop("id")
    d["embedding"] = embedding
    cols = list(d)
    placeholders = ", ".join(f"%({c})s" for c in cols)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "source_url")
    sql = (f"INSERT INTO listings ({', '.join(cols)}) VALUES ({placeholders}) "
           f"ON CONFLICT (source_url) DO UPDATE SET {updates}, updated_at = now() RETURNING id")
    return conn.execute(sql, d).fetchone()[0]


def nearest(conn, query_vec: np.ndarray, limit: int = 50) -> list[tuple[Listing, float]]:
    """Top listings by cosine similarity (1 - cosine distance)."""
    sql = (f"SELECT {', '.join(_COLUMNS)}, 1 - (embedding <=> %s) AS sim "
           f"FROM listings WHERE embedding IS NOT NULL AND is_open IS NOT FALSE "
           f"ORDER BY embedding <=> %s LIMIT %s")
    rows = conn.execute(sql, (query_vec, query_vec, limit)).fetchall()
    return [(_row_to_listing(r[:-1]), float(r[-1])) for r in rows]


def get(conn, listing_id: int) -> Optional[Listing]:
    row = conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM listings WHERE id = %s",
                       (listing_id,)).fetchone()
    return _row_to_listing(row) if row else None


def count(conn) -> int:
    return conn.execute("SELECT count(*) FROM listings").fetchone()[0]
