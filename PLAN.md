# Build plan (about 2 weeks)

The core is already written. Your job: run every piece yourself, understand
it well enough to explain it, fill it with real data, and measure it.
Don't put a number on your resume until you've measured it.

## Week 1: working version

| Day | Do this | You're done when |
|---|---|---|
| 1 | Read every file in `app/` top to bottom. Run `pytest -q`. Break a test on purpose and fix it. | You can explain extract → normalize → eligibility → ranking out loud. |
| 2 | Install Ollama + Docker, `docker compose up -d db`, ingest `data/raw/example.json`, call `/match` from `/docs`. | Two listings come back with reasons. |
| 3 | Collect 50 real listings by hand into `data/raw/listings.json` (see `data/raw/README.md`). Ingest them. | 50 rows in Postgres. |
| 4 | Hand-label 30 of them into `eval/labels.jsonl`. Run `eval_extraction`. Read every mismatch. | You have a first accuracy number per field. |
| 5 | Improve the prompt / parsers from the mismatches. Re-run the eval. | Accuracy went up, and you know why. |
| 6 | Try `/agent` with 10 real questions. Fix tool descriptions where the model picks the wrong tool. | It answers 8 of 10 sensibly. |
| 7 | Buffer / catch up. | |

## Week 2: make it real

| Day | Do this |
|---|---|
| 8 | Grow to 150+ listings; add a small fetcher for 1 source that allows it. |
| 9 | Add a simple web page (one HTML file served by FastAPI): paste resume, pick filters, see matches. |
| 10 | Make 10 test students in `eval/students.jsonl`; run `eval_matching`; tune the ranking weights. |
| 11 | Deploy: Postgres on Neon/Supabase (free, pgvector supported); API on Render/Railway. For the LLM in production, switch `llm.py` to any OpenAI-compatible hosted API (Groq has a free tier) since Ollama won't run on a free server. |
| 12 | Share in your hostel and branch groups. Track how many people use it. |
| 13 | Fill the Results table in README with measured numbers. Record a 2-minute demo video. |
| 14 | Update resume + send the live link to Elip's founder. |

## Resume bullets (template: fill in only measured numbers)

- Built an LLM pipeline that extracts stipend, duration and eligibility from **N** internship listings into a fixed JSON schema, at **X%** field-level accuracy on **M** hand-labelled listings.
- Implemented semantic search with **SentenceTransformers + PostgreSQL/pgvector** and eligibility-aware ranking, reaching **Recall@5 of Y%** on **K** test profiles.
- Shipped a tool-calling agent and **FastAPI** backend in **Docker**, deployed live and used by **U** IIT Delhi students.

## Interview questions you should be ready for

- Why does the LLM copy text instead of returning numbers directly?
- Why keep "unknown" separate from "no" in eligibility?
- What does the HNSW index do, and why cosine distance?
- How did you pick the ranking weights? What would you change with more data?
- What happens when a listing closes? How would you keep data fresh?
- How did you know the agent wasn't making up listings?
