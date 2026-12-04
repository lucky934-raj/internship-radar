"""Load raw listings, extract fields with the LLM, embed, and store.

Raw input is a JSON file: a list of {"source_url", "text"} objects
(see data/raw/README.md for how to collect them).

    python -m app.ingest data/raw/listings.json
"""
from __future__ import annotations

import json
import sys
import time

from .embed import embed_texts, listing_text
from .extract import extract
from .llm import OllamaClient
from . import db


def main(path: str) -> None:
    raw = json.load(open(path, encoding="utf-8"))
    llm = OllamaClient()
    conn = db.connect()
    ok = failed = 0
    for i, item in enumerate(raw, 1):
        t0 = time.time()
        try:
            listing = extract(item["text"], item["source_url"], llm)
            vec = embed_texts([listing_text(listing)])[0]
            db.upsert(conn, listing, vec)
            ok += 1
            print(f"[{i}/{len(raw)}] {listing.company} | {listing.title} ({time.time() - t0:.1f}s)")
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(raw)}] FAILED {item.get('source_url')}: {e}")
    print(f"Done: {ok} stored, {failed} failed, {db.count(conn)} listings in DB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/listings.json")
