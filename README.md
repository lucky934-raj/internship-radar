# Internship Radar

Find internships that actually fit you: right branch, right dates, enough pay.

Students waste hours opening listings only to find "CS/IT only", "6 months",
or no stipend. Internship Radar reads listings with an LLM, turns them into
structured data, and matches them to your resume with semantic search,
explaining every match and flagging what the listing doesn't say.

![Matches for a Civil student: ranked, explained, with checks](docs/screenshots/matches.png)

| Set aside, with the reason | Tool-calling agent |
|---|---|
| ![Set-aside listings](docs/screenshots/set-aside.png) | ![Agent answer with the tools it used](docs/screenshots/agent.png) |

## How it works

```
raw listing text ──► LLM extraction (JSON schema) ──► validation ──► PostgreSQL + pgvector
                                                                         │
resume / query ──► embedding ──► nearest 50 listings ──► eligibility checks ──► ranking + reasons
                                                                         │
question ──► tool-calling agent (search_listings, get_listing, check_eligibility) ──► answer
```

- **Structured extraction** (`app/extract.py`): the LLM must answer in a fixed JSON
  schema. It only *copies* pay and duration text; deterministic parsers
  (`app/normalize.py`) convert it to INR/month and months. Copied text that does
  not appear in the listing is discarded, so made-up stipends never get stored.
- **Eligibility** (`app/eligibility.py`): branch, date window, pay floor, remote,
  still-open. Each is yes / no / unknown; only a definite "no" removes a listing.
- **Ranking** (`app/ranking.py`): semantic similarity + skill overlap + pay, with a
  one-line reason per match.
- **Agent** (`app/agent.py`): answers questions like "remote ML roles I can do during
  the semester" by calling tools, and answers only from tool results.
- **Evaluation** (`eval/`): field-level extraction accuracy on hand-labelled listings,
  and Recall@5 / MRR for matching.

## Run it locally

Needs Python 3.11+, Docker, and [Ollama](https://ollama.com).

```bash
make setup     # virtualenv + packages
make test      # core logic tests
make db        # Postgres + pgvector in Docker (schema loads automatically)
make model     # llama3.2:3b via Ollama (use MODEL=llama3.1:8b on 16 GB+ RAM)
make seed      # extract + embed + store 16 real listings (data/raw/seed_listings.json)
make run       # http://localhost:8000 for the app, /docs for the API
```

`data/raw/seed_listings.json` holds short summaries of 16 real listings (written
for this project, with links to the originals), so the app has data on first run.

Settings come from environment variables (defaults in `.env.example`).

Example request to `POST /match`:

```json
{"profile": {"branch": "civil", "skills": ["python", "llm", "rag", "sql"],
             "min_stipend": 50000, "window_start": "2027-05-15", "window_end": "2027-07-16"},
 "query": "remote machine learning internship"}
```

## Evaluate

```bash
cp eval/labels.example.jsonl eval/labels.jsonl      # then add 50 hand-labelled listings
python -m eval.eval_extraction eval/labels.jsonl
python -m eval.eval_matching eval/students.jsonl
```

## Results

_Fill in after running the evaluations. Only report numbers you measured._

| Metric | Value |
|---|---|
| Listings indexed | |
| Extraction accuracy (field-level, N labelled) | |
| Matching Recall@5 / MRR (N test students) | |
| Users | |

## Project layout

```
app/       models, normalize, eligibility, ranking, extract, llm, embed, db, service, agent, api, ingest
app/static the web page (served at /)
eval/      metrics + extraction and matching evaluations
db/        Postgres schema (pgvector)
tests/     unit tests for the core logic (no LLM or database needed)
```
