# Internship Radar

Find internships that actually fit you: right branch, right dates, enough pay.

Students waste hours opening listings only to find "CS/IT only", "6 months",
or no stipend. Internship Radar reads listings with an LLM, turns them into
structured data, and matches them to your resume with semantic search,
explaining every match and flagging what the listing doesn't say.

![Matches for a Civil student: ranked, explained, with checks](docs/screenshots/matches.png)

| Set aside, with the reason | Tool-calling agent |
|---|---|
| ![Set-aside listings](docs/screenshots/set-aside.png) | ![Agent answer: listings chosen by the model, facts from the database, tools it used](docs/screenshots/agent.png) |

The agent screenshot shows the current agent code and page over the 16 real seed
listings, with real local embeddings and eligibility checks (fixed date 2026-12-04). The
model's moves (the tool calls, the three listings picked and their one-line reasons) were
scripted because Ollama was not running; pay, duration, deadline, links and the "Check"
lines all come from the code.

## How it works

```
raw listing text ──► LLM extraction (JSON schema) ──► validation ──► PostgreSQL + pgvector
                                                                         │
resume / query ──► embedding ──► nearest 50 listings ──► eligibility checks ──► ranking + reasons
                                                                         │
question ──► tool-calling agent (search_listings, get_listing, check_eligibility) ──► answer
```

- **Structured extraction** (`app/extract.py`, `app/grounding.py`): the LLM must answer
  in a fixed JSON schema. It only *copies* pay and duration text; deterministic parsers
  (`app/normalize.py`) convert it to INR/month and months. Every field the model returns
  is then checked against the listing text; a value that cannot be grounded becomes
  "not stated" (see [Extraction reliability](#extraction-reliability)).
- **Eligibility** (`app/eligibility.py`): branch, date window, pay floor, remote,
  still-open. Each is yes / no / unknown; only a definite "no" removes a listing.
- **Ranking** (`app/ranking.py`): semantic similarity + skill overlap + pay, with a
  one-line reason per match.
- **Agent** (`app/agent.py`): answers questions like "remote ML roles I can do during
  the semester" by calling tools (`search_listings`, `get_listing`, `check_eligibility`).
  - **Arguments are validated** before a tool runs: the model can only tighten the
    student's limits (higher pay floor, remote only), never loosen them; it can only look
    up listings a search returned; bad or malformed arguments go back to the model as an
    error instead of crashing the request.
  - **Evidence from every tool** (listings and eligibility results) is kept per question.
  - **Facts never come from the model.** The model picks listing ids and writes one
    sentence on why each fits; company, role, pay, duration, deadline and link are filled
    in from the database. A reason containing numbers or another company's name is
    replaced by the ranker's reason. If the model's choice is unusable (bad JSON, unknown
    or ineligible ids, model unreachable), the answer is the search results as found.
    The response says which happened (`answer_source`: model, fallback, none, error).
- **Evaluation** (`eval/`): replayable extraction evaluation (field- and decision-level,
  no Ollama needed) and a reproducible matching evaluation (Recall@5 / MRR / NDCG@5,
  offline, fixed date).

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

## Extraction reliability

A wrong "no" hides a listing a student could have applied to, so the extractor is
built around one rule: **a value the listing text does not support becomes "not
stated" (unknown), never a guess and never "no".** Eligibility only removes a
listing on a definite "no", so a validation failure can never exclude anyone.

Four improvements, chosen from a measured baseline of `main` (see below):

1. **Branch scope is never broadened.** "Any branch" means anyone; "any engineering
   branch" (or "B.E./B.Tech students from any branch") means engineering branches only;
   "circuit branches (ECE, EEE)" means exactly ECE and EEE. A branch name is kept only if
   it appears in the text as whole words in an eligibility context ("open to",
   "B.Tech in", "... students"). Short codes such as IT, CS, ME must be upper case unless
   the whole listing is in capitals, so "build it with Python" or "an IT services
   company" never becomes an IT-only restriction. If the model names a branch the text
   cannot confirm, the whole branch list becomes "not stated" rather than a narrower
   (wrongly excluding) list. "All branches except Civil" is unknown, not "anyone".
2. **`is_open` comes from the text only.** Closed only on explicit wording ("position has
   been filled", "no longer accepting applications"); open only on explicit wording.
   On `main`, the model's invented "open" was kept in 10 of 11 cases.
3. **`part_time` comes from the text only**, ignoring "full-time" that describes a degree
   ("enrolled in a full-time M.Tech program") and listings offering both modes.
4. **Deadlines must be grounded.** Written dates ("15 March 2027") are read, but a date
   counts only if it is the single date after a deadline cue ("apply by", "last date",
   "applications close") in the same clause. A missing year is never filled in, posting
   and start dates are not deadlines, and ambiguous numeric dates (05/01/2027) are not
   guessed. Copied pay text must also match as a whole number (`50,000` is not accepted
   from `1,50,000`).

A mixed work arrangement ("1 month onsite training, then remote") is also left unknown.
No database or schema change was needed: the existing `eligible_branches` column holds
the markers documented in `app/extract.py`.

## Evaluate

The extraction evaluation and all tests run without Ollama:

```bash
make test                                   # all unit tests, no LLM or database
make eval                                   # replay the recorded LLM outputs, print metrics
.venv/bin/python -m eval.compare eval/reports/before_main_6fb10fd.json eval/reports/after_grounding.json
```

How the extraction evaluation works:

- **Gold labels**: `eval/fixtures/extraction_gold.jsonl`, 31 listings: 16 summaries of
  real listings (`real_summary`) and 15 synthetic edge cases (`synthetic_adversarial`).
  Branch eligibility is labelled as `unrestricted` / `restricted` (categories + named
  branches) / `not_stated`, kept separate on purpose.
- **Record/replay** (`eval/replay.py`): each model call is keyed by
  sha256(model + messages + schema) and its raw output stored in
  `eval/recordings/llama3.2_3b.jsonl`. Replay feeds the same outputs to the current
  code, so before/after runs differ only in code. A changed prompt or schema changes the
  key, and replay fails instead of silently re-running the model.
- **Only 24 of the 31 listings have recorded outputs.** The other 7 (listed in
  `eval/recordings/unrecorded.txt`) were never run through the model, and no output was
  fabricated for them. They are covered by `tests/test_extract_unrecorded.py`, which
  feeds explicitly hand-written model outputs (each containing the mistake the case
  targets) through the real validation code and checks the result against the gold label.
- **Metrics** (`eval/metrics.py`), always reported together with sample counts and
  Wilson 95% intervals:
  - *false-exclusion rate* (primary safety metric): the system says "no" where the gold
    answer is yes or unknown;
  - *false-inclusion rate*, *decision accuracy*, *decision coverage* (how often a definite
    gold answer gets a definite prediction) and *unknown rate*;
  - field *coverage* and *hallucination rate* (a value where the text states none).

  An `all_unknown` reference row is always printed: it has zero false exclusions and zero
  coverage, so a system that answers "unknown" to everything cannot look good.
  Decisions are scored for fixed probe students (10 branches, 2 date windows, 2 pay
  floors, remote-only) using reference rules in `eval/reference.py`, written
  independently of `app/eligibility.py`.

Your own private labels and matching evaluation (as before; `eval/labels.jsonl` and
`eval/students.jsonl` are git-ignored):

```bash
cp eval/labels.example.jsonl eval/labels.jsonl      # then add hand-labelled listings
python -m eval.eval_extraction eval/labels.jsonl --mode live     # needs Ollama; stores nothing
python -m eval.eval_matching eval/students.jsonl --record-embeddings   # once, after adding students
python -m eval.eval_matching eval/students.jsonl
```

How the matching evaluation works (`eval/eval_matching.py`):

- **Labels**: one line per test student with a profile, a search query and your own
  rating of each listing: 2 = great fit, 1 = okay fit, 0 or missing = not a fit.
  `eval/fixtures/matching_students.jsonl` holds 12 draft-rated students (see Known
  limitations); `eval/fixtures/students.example.jsonl` shows the format; its two students are
  **format examples, not judgements**, and the report says so.
- **Offline and reproducible by default**: the 16 seed listings come from the recorded
  extraction, embedding vectors from `eval/recordings/embeddings_all-MiniLM-L6-v2.json`,
  and the search is exact cosine (with 16 listings, the same result the HNSW search
  returns). No Ollama, Postgres or network. `--record-embeddings` stores vectors for new
  students using the local embedding model. `--mode db` runs against the live database.
- **Fixed date**: `--today` (default 2026-12-04) is passed to the deadline check, so a
  listing whose deadline passes does not silently change the results.
- **Metrics**: Recall@5, MRR and NDCG@5 (graded) with seeded bootstrap 95% intervals and
  student counts, plus "relevant set aside": listings rated as a fit that the eligibility
  checks removed, reported separately because that is a filtering problem, not a ranking
  one. `similarity_only` and `random` orderings are printed as baselines.
- With 16 listings this measures the re-ranking step, not the vector search itself.

To record outputs for new labelled listings (needs Ollama), use
`python -m eval.eval_extraction <labels.jsonl> --mode record`; only missing outputs are
recorded, and a failed call fails the run instead of being stored.

CI (`.github/workflows/tests.yml`) runs all unit tests, the extraction replay check and
the matching evaluation. Besides stale recordings, label-format errors and crashes, CI
fails if a result crosses a limit in `eval/thresholds.json` (also `make eval`):

| Extraction (all recorded listings) | Limit | Today | Matching (12 students) | Limit | Today |
|---|---|---|---|---|---|
| False exclusions | 0 | 0 | Recall@5 | ≥ 0.70 | 0.759 |
| Hallucinated fields | 0 | 0 | MRR | ≥ 0.85 | 0.917 |
| False inclusions | ≤ 2 | 0 | NDCG@5 | ≥ 0.75 | 0.798 |
| Decision accuracy | ≥ 99% | 99.5% | Relevant set aside | ≤ 2 | 1 |
| | | | NDCG@5 above random | ≥ 0.20 | 0.438 |

Both evaluations are deterministic (recorded LLM outputs, stored embeddings, fixed date),
so any change in these numbers comes from a code or label change, never from chance.
The safety limits are exact (no false exclusion, no made-up field); the others leave a
small margin for deliberate changes. Limits only apply to fully reviewed labels; change
one only on purpose, in its own commit, with the reason. Limits are not a quality
guarantee: they catch regressions on these 24 listings and 12 students only. For example,
turning off pay grounding alone is not caught, because no recorded output invents a
stipend; turning off branch grounding is (8 false exclusions).

## Results

See the caveat below.


**Evaluation-set performance, not production accuracy.** All 31 gold labels were
checked field by field against their text and marked reviewed by the project owner on
2026-12-10 (no label changed in that check). They, the synthetic cases and the rules
were still written by the same author, so the set tests the cases its author thought of. Same 24 llama3.2:3b recordings
for both columns; "before" is `main@6fb10fd`'s `app/` code, "after" this branch.

| 24 recorded listings (16 real, 8 synthetic) | before (`main`) | after |
|---|---|---|
| False exclusion | 4/313 (1.3%) | 0/313 |
| False inclusion | 4/71 (5.6%) | 0/71 |
| Decision accuracy | 361/384 (94.0%) | 382/384 (99.5%) |
| Decision coverage | 169/175 (96.6%) | 173/175 (98.9%) |
| Unknown rate | 194/384 (50.5%) | 211/384 (54.9%) |
| Field coverage | 123/130 (94.6%) | 128/130 (98.5%) |
| Field hallucination | 24/147 (16.3%) | 0/128 (0.0%) |

On the 16 real summaries alone: false exclusion 2/222 → 0/222, false inclusion 2/34 → 0/34,
accuracy 94.9% → 99.2%,
field hallucination 15/89 → 0/76. The model's raw output, without any validation but scored
by the same eligibility rules, has an 11.5% false-exclusion rate (36/313) on the same probes, which is what the validation layer exists
to prevent. The unknown rate rises on purpose: invented "open" and "full-time" values
now show as unknown. Full reports: `eval/reports/`.

| Metric | Value |
|---|---|
| Listings indexed | 16 seed listings (no larger crawl measured) |
| Extraction (24 recorded of 31 labelled listings) | see the table above |
| Matching, 12 rated students × 16 listings (current weights) | Recall@5 0.759 [0.647–0.867], MRR 0.917 [0.792–1.000], NDCG@5 0.798 [0.699–0.885]; relevant listings set aside by eligibility 1/59. Similarity alone: 0.737 / 0.958 / 0.776; random: 0.442 / 0.618 / 0.360 |
| Users | not yet measured |

## Known limitations

- **The agent's final JSON step is not yet tested with the real model.** Ollama was
  disabled while the agent was hardened, so the loop is tested with a scripted fake model
  (`tests/test_agent.py`). How often llama3.2:3b produces a usable listing choice, rather
  than the evidence-only fallback, is not measured. Either way no fact comes from the model.

- **Small, author-written evaluation set.** 24 scored listings. The synthetic 100% mostly
  shows the rules handle the cases they were written for; the real summaries matter more.
  Some rules (IBM's "B.Tech ... any branch", Salesforce's listed circuit branches, the
  Incubyte mixed arrangement) were set by owner decisions on listings that are in this
  set, so those gains are in-sample.
- **Gold decisions for window, pay, remote and open** reuse `app/eligibility.py` (only
  branch decisions have an independent reference). Those functions were not changed, so
  before/after is fair, but a bug in them would not be detected.
- **Safety costs information.** If the model expands an abbreviation the text does not
  contain ("ECE" → "Electronics and Communication Engineering"), the whole branch list
  becomes unknown. Lower-case "cs"/"it" in ordinary text is not trusted.
- **Not handled:** stitched duration text (left unknown), batch/graduation-year limits,
  negations other than "not (a) part-time", and student branches outside the known
  vocabulary (always treated as unknown, never guessed; e.g. "Mathematics and Computing").
- **Stored rows are not re-extracted.** Listings already in the database keep `main`'s
  extraction until `make seed` re-runs it (needs Ollama). Generic stored entries such as
  "Engineering" or "STEM" are now read as unknown.
- **Matching ratings were drafted by the coding assistant.** `eval/fixtures/matching_students.jsonl`
  (12 students, all 192 student–listing pairs rated 0/1/2) was rated from the listing text
  alone, without looking at the ranker's output, checked a second time against the rubric
  in `eval/fixtures/matching_rubric.md` (8 ratings corrected), and accepted by the project
  owner on 2026-12-10 (`"reviewed": true`). The ratings were not written independently of
  the ranking rules, and 12 students × 16 listings is small, so treat the numbers as a
  sanity check rather than a benchmark. Each student's `student` note records degree and
  year, which the profile cannot express.
- **The current weights are not shown to beat similarity alone.** On these ratings the
  two are within each other's 95% intervals (both clearly beat random). With 12 students
  and 16 listings that is a "no evidence either way", not proof the extra terms are useless.
  Tune weights only on the `"split": "dev"` students and confirm on `"test"`.
- With 16 listings the evaluation measures re-ranking, not the vector search itself.

## Project layout

```
app/       models, normalize, eligibility, ranking, extract, llm, embed, db, service, agent, api, ingest
app/static the web page (served at /)
eval/      metrics, reference semantics, record/replay, extraction and matching evaluations
eval/fixtures/    31 gold-labelled listings (16 real summaries + 15 synthetic edge cases)
eval/recordings/  recorded llama3.2:3b outputs (24 listings) for replay
eval/reports/     before/after evaluation reports
db/        Postgres schema (pgvector)
tests/     unit tests for the core logic (no LLM or database needed)
```
