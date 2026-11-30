# Integration testing: `integration/mood-seed-why-peers`

> **Testing version — not ready to merge.** This branch exists so the team can try the four
> recommendation branches together. Do not merge it into `main`; each feature still lands
> through its own reviewed PR. Report problems as GitHub issues that name this branch.

## What is in it

| Branch | Commit | Adds |
| --- | --- | --- |
| `feature/mood-seed-why` (base) | `2519ea9` | combined mood + seed search ranks the seed's nearest songs by the words; list-aware "why" lines with a summary; "Why this song?" details; "Use as seed"; closeness; show more |
| `feature/query-space-mapping` | `608fe0c` | open-ended searches ("music for the gym") read as a sound plus energy/tempo boosts, shown as removable chips; weak matches hidden |
| `feature/hubness-correction` | `a48c48f` | CSLS hub correction so a few tracks stop topping unrelated queries (off until `hubness.json` is built) |
| `feature/pgvector-similar` | `11e0de9` | similar songs from Postgres + pgvector (`VECTOR_BACKEND=pgvector`) |

Merged one at a time: `9346f91`, `14f1fb8`, `5a9e7b3`. Each merge commit message lists its
conflict resolutions.

### Merge decisions to review

Owners of each branch: please check the ones that touch your work.

1. **Combined search uses the interpreted sound, not the boosts.** A query plus a seed ranks the
   seed's 200 nearest songs by the interpreted query vector; energy/tempo boosts are reported as
   `unavailable` for combined searches, as on the query-space-mapping branch.
2. **Hub correction in combined search.** Audio penalties pick the seed's neighbourhood, text
   penalties rank it (replaces the correction inside the old z-score blend).
3. **One ordering score.** Interpretation boosts and hub penalties both feed `rank_score`, which
   the MMR diversity rerank uses, so neither is undone by the rerank. Reported `similarity` is
   still the raw cosine.
4. **Weak matches** are counted over the top `k`, not the 50-track rerank pool.
5. **Why-line wording** follows the list-aware format; boosts, "read as similar to" and
   "(weak match)" are part of it. Five tests that pinned the old one-line wording were updated
   to the new wording with the same intent; one z-score hub test was replaced by an equivalent
   test of the new blend.
6. **pgvector + hub correction is refused at startup** (the store cannot apply hub penalties).
   Use `HUB_WEIGHT=0` or `VECTOR_BACKEND=numpy`.
7. **`uv.lock` now includes psycopg**, which the pgvector branch added to `pyproject.toml`
   without relocking.

## Setup from scratch

Nothing here depends on another machine's files. You build your own music index; audio,
indexes, model weights and `.env*` files are git-ignored and must never be committed.

**Requirements:** [uv](https://docs.astral.sh/uv/) (installs the pinned Python 3.12),
Node 20+, 7-Zip (`brew install sevenzip`; macOS `unzip` cannot read the FMA archives), and
about 16 GB free disk for the full catalog build (the 7.2 GiB archive, about as much again
extracted, and ~1.2 GB of model weights; the archive can be deleted afterwards). The models download once from Hugging Face; after that everything
runs offline.

```bash
git fetch origin && git switch integration/mood-seed-why-peers
uv sync && npm install && npx prisma generate
```

### Get the music index

The index is built from the Free Music Archive's `fma_small` set (8,000 Creative Commons
30-second clips) with the pinned CLAP checkpoint `laion/larger_clap_general@ada0c23` and AST
attributes `MIT/ast-finetuned-audioset-10-10-0.4593@f826b80`. It is not shared through git.

**Full catalog (what the results below were checked on):** one command downloads, verifies,
extracts and indexes, skipping steps already done. Expect roughly 1.5 h on Apple silicon with
`--device mps`, longer on CPU. It builds in stages (800, 3,200, then all 8,000 tracks); the
800-track index is usable after ~10 minutes and an interrupted run keeps finished stages.

```bash
uv run python -m ingestion.fma_catalog --index-dir .index-fma-small --device auto
```

**Quick 40-track index** for a smoke test (needs the FMA archives from
[ingestion/README.md](ingestion/README.md)):

```bash
uv run python -m ingestion.fma --metadata data/audio/fma/fma_metadata \
    --audio data/audio/fma/fma_small --per-genre 5 --out data/manifest.json
uv run python -m recommendation_engine.demo build-index --manifest data/manifest.json
uv run python -m recommendation_engine.attributes
```

That writes `.index`; use `INDEX_DIR=.index` below. A few FMA clips are empty or truncated and
are listed as `FAILED`; the full build ends at 7,993 tracks.

### Environment variables

Backend (`api/app.py`, set on the command line):

| Variable | Default | Use |
| --- | --- | --- |
| `INDEX_DIR` | `.index` | the index directory you built |
| `DEVICE` | `cpu` | query encoding device (`mps`, `cuda`, `auto`) |
| `QUERY_INTERPRETATION` | `on` | `off` sends searches to CLAP exactly as typed |
| `HUB_WEIGHT` | `0.5` | hub correction strength; only active once `hubness.json` exists; `0` = off |
| `VECTOR_BACKEND` | `numpy` | `pgvector` for similar songs from Postgres |
| `PGVECTOR_URL` | — | Postgres with the `vector` extension, for `VECTOR_BACKEND=pgvector` |

Frontend (`.env.local` in the repo root, never committed):

```bash
echo 'RECOMMENDATION_API_URL="http://127.0.0.1:8000"' > .env.local
echo "JWT_SECRET=\"$(openssl rand -hex 32)\"" >> .env.local
```

Without `RECOMMENDATION_API_URL` the page shows clearly marked mock results. `DATABASE_URL` and
`DIRECT_URL` (see `.env.example`) are only needed for sign-up, save/reject and playlists;
discovery works without them.

### Run it

```bash
# Terminal 1 — API on :8000. The first start downloads the ~90 MB sentence model and builds
# .cache/intents (~20-30 s); later starts take a few seconds.
INDEX_DIR=.index-fma-small uv run uvicorn api.app:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health    # tracks, embedding space, vectorBackend

# Terminal 2 — frontend on :3001
npm run dev -- --port 3001              # open http://localhost:3001/discover
```

### What to try

- **Mood:** "calm piano at night". Check the summary line, the "Why this song?" details, and that
  why lines do not repeat what the summary already says.
- **Activity:** "music for the gym", "rainy day". Check the "Read as …" chips; remove one and the
  list should re-run without it.
- **Seed:** pick a seed song, then "Use as seed" on any result.
- **Combined:** a seed plus a query. Change "How close to the seed?" and check that results stay
  near the seed (each why line gives its seed rank).
- **Show more**, and the attribute chips with filters applied.

Grade lists by ear, not by the scores: the scores show what each method optimises, not which list
sounds better ([recommendation_engine/EVALUATION.md](recommendation_engine/EVALUATION.md)).

### Optional: hub correction and pgvector

```bash
uv run python -m recommendation_engine.hubness --index-dir .index-fma-small       # writes hubness.json
uv run python -m recommendation_engine.hubness_eval --index-dir .index-fma-small  # weight report

export PGVECTOR_URL="postgresql://user:pass@host:5432/postgres"
uv run python -m recommendation_engine.pgvector_store load  --index-dir .index-fma-small
uv run python -m recommendation_engine.pgvector_store check --index-dir .index-fma-small
VECTOR_BACKEND=pgvector HUB_WEIGHT=0 INDEX_DIR=.index-fma-small uv run uvicorn api.app:app --port 8000
```

## Test results at `5a9e7b3`

| Suite | Command | Result |
| --- | --- | --- |
| Engine, API, ingestion | `uv run pytest` | 459 passed, 2 skipped (need `PGVECTOR_TEST_URL`) |
| Real checkpoints | `uv run pytest -m real_model` | 13 passed, 2 skipped (need audio files in `tests/fixtures/audio`) |
| Frontend | `npm test && npm run lint && npm run build` | 14 passed, lint clean, build succeeds |
| Live smoke test | API + frontend on the 7,993-track index | mood, activity, seed and combined searches return live results |

## Known limitations

- **Diversity regression still fails.** `test_mmr_reduces_cross_query_overlap_for_nearby_queries`
  from `instinct/query-diversity-regression` (not merged here) fails on this branch, and also on
  `feature/recommendation-integration` alone, so it predates these merges: the MMR rerank's
  pool-scaled relevance does not lower cross-query overlap in that synthetic case. The test or
  the rerank needs a decision.
- **Activity searches are unproven on real music.** In a smoke test, "music for the gym" returned
  tracks the tagger estimates as calm; the query-space-mapping branch lists FMA ranking and
  listener checks as pending.
- **Combined search ignores energy/tempo boosts** (decision 1); turning them on is untested.
- **Hub correction is untuned** and inactive until `hubness.json` is built.
- **pgvector has only been checked against a stand-in database**, never a real one, and serves
  seed-only requests; mood and combined searches stay in NumPy. It cannot run with hub correction.
- **Recommendation quality has not been graded by listeners** on this branch.
