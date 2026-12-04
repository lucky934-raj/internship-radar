-- Runs automatically the first time the Postgres container starts.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS listings (
    id                SERIAL PRIMARY KEY,
    source_url        TEXT UNIQUE NOT NULL,
    company           TEXT NOT NULL,
    title             TEXT NOT NULL,
    description       TEXT NOT NULL DEFAULT '',
    stipend_min       INTEGER,          -- INR per month
    stipend_max       INTEGER,
    duration_min      REAL,             -- months
    duration_max      REAL,
    remote            BOOLEAN,
    part_time         BOOLEAN,
    location          TEXT,
    eligible_branches TEXT[] NOT NULL DEFAULT '{}',
    skills            TEXT[] NOT NULL DEFAULT '{}',
    deadline          DATE,
    posted_on         DATE,
    is_open           BOOLEAN,
    embedding         vector(384),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Approximate nearest-neighbour index for cosine distance
CREATE INDEX IF NOT EXISTS listings_embedding_idx
    ON listings USING hnsw (embedding vector_cosine_ops);
