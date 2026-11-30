# API

FastAPI service over the recommendation engine. Responsibility: API and database
integration. Status: **implemented over the local NumPy index**; similar songs can also run on pgvector (below). Full PostgreSQL/pgvector is the
next step (it must return identical rankings — `similarity.py` is the reference).

```bash
uv run uvicorn api.app:app --port 8000      # interactive docs at http://localhost:8000/docs
```

| Env var | Default | Meaning |
| --- | --- | --- |
| `INDEX_DIR` | `.index` | index from `demo build-index` (+ `attributes.json` for filters and reasons) |
| `DEVICE` | `cpu` | device for query text encoding (`mps`, `cuda`, `auto`) |
| `PUBLIC_API_URL` | request URL | base for `previewUrl` links, when the API sits behind a proxy |
| `QUERY_INTERPRETATION` | `on` | `off` sends every query to CLAP as typed, with no reading |
| `VECTOR_BACKEND` | `numpy` | `pgvector` runs similar-song retrieval in Postgres (seed-only requests) |
| `PGVECTOR_URL` | — | Postgres URL holding the vectors; load them first with `pgvector_store load` |

CLAP loads **once** at startup and encodes one warm-up query. With interpretation on, the
sentence model loads too (~90 MB download once), and the first start encodes the labelled
searches into `.cache/intents/` (~20 s on CPU; later starts load it in under a second). A reading
then costs ~5 ms on CPU. Routes are plain `def` (FastAPI runs them in a worker
thread), never `async def`: CPU-bound encoding would otherwise block every request.
If the index is missing, the service still starts and answers `503` with the reason.

## Routes

| Route | Purpose |
| --- | --- |
| `POST /recommendations` | **Product endpoint** used by the frontend: `{query?, seed?, filters?, k?, max_per_artist?}` |
| `POST /search` | mood search: `{query, k?, max_per_artist?, filters?}` |
| `GET /similar/{track_id}` | similar songs; filters as query params (`?vocals=instrumental&tempo_min=90`) |
| `GET /tracks?q=` | seed-picker lookup on title / artist |
| `GET /tracks/{track_id}` | metadata, model estimates, measurements, preview availability |
| `GET /filters` | allowed filter values and how many catalog tracks carry each |
| `GET /audio/{track_id}` | the clip itself, served only when the track's license is recorded |
| `GET /health` | catalog size, embedding space, whether attributes are loaded |

**Which path runs.** Query only → mood search. Seed only → similar songs (seed excluded).
Both → **blend**: the seed's `seed_neighborhood` nearest tracks (default 200, after filters)
are ranked by how closely they match the words, so every result sounds like the seed and is
the best match for the words among those. A catalog-wide sum of z-scored cosines (the first
version) let in tracks that matched neither: on FMA-small the median worst seed rank in a
top 10 was 1,421 of 7,992; with a 200-track neighbourhood it cannot exceed 200.

**Diversity rerank.** Every path retrieves `max(k, 50)` candidates (after filters and the artist
cap), then MMR (`recommendation_engine/diversity.py`) picks `k`, trading relevance against
sounding like a track already picked. Relevance is rescaled within the pool so the weight means
the same in every mode. Scores and similarity ranks are never changed; `evidence.diversity`
records each result's `similarity_rank` and final `position`.

**Seed.** `{"providerId": "<track_id>"}` from the picker, or `{"title": ...}`, which must match
exactly one catalog title (otherwise 404, "pick the seed from the suggestions").
`seed_neighborhood` (1-2000, default 200) applies only when both a query and a seed are sent.

**Interpretation.** Each search ("music for the gym", "winding down before bed") is read from
the most similar searches a language model labelled offline, into a sound blended with the
query, plus energy and tempo **boosts** that reorder results and never hide any — see the
engine README,
[Query interpretation](../recommendation_engine/README.md#query-interpretation).
`/recommendations` and `/search` accept `infer` (default `true`) and `ignore_inferred` (any of
`"energy"`, `"tempo"`, `"sound"`; an unknown part is 422). An explicit filter on an attribute
replaces its boost. The response lists the reading under `interpreted`, each entry with a
`status` of `applied`, `overridden`, `ignored` or `unavailable` (no `attributes.json`, so energy
and tempo cannot be checked, or a query+seed blend, which uses the sound but not the boosts yet); the `sound` entry's `value` is the labelled search it matched. A
search unlike every labelled one gets no reading (`interpreted: []`) and runs as typed. The discover
page turns every applied entry into a removable chip that re-sends the search with that part in
`ignore_inferred`.

**Filters.** `vocals`, `genre`, `mood`, `energy`, `tempo_min`, `tempo_max`; `""` means "any".
Filters apply **before** the top-`k` cut, so a filter never shrinks a list that had other
matching tracks. `hidden` reports how many tracks a filter removed for mismatching versus for
having no estimate.

**Weak matches.** A text search hides results whose cosine is less than one standard deviation
above the catalog's mean for that query (`evidence.MIN_MATCH_Z`): they sound no closer to the
search than a typical track, and a boost never rescues one. `hidden.weak` counts them, so a
search can return fewer than `k`. `show_weak: true` keeps them instead, each marked with
`evidence.match.weak` and "(weak match)" in its `why`; the discover page's *Show them* button
sends it. Similar-song and blended searches are not cut.
`/recommendations` caps results at 2 per artist unless
`max_per_artist` says otherwise (`null` = no cap); the other routes default to no cap.

## Response

```json
{
  "queryId": "8f1c…", "mode": "search | similar | blend", "elapsedMs": 15.4,
  "summary": "Ranked by how closely each song sounds like \"…\" · all 10: …",
  "hidden": { "mismatch": 0, "unknown": 0, "weak": 2 },
  "interpreted": [{ "attribute": "energy", "value": "high", "status": "applied" },
                  { "attribute": "tempo", "value": [120, 160], "status": "applied" },
                  { "attribute": "sound", "value": "cycling workout music", "status": "applied" }],
  "results": [{
    "providerId": "fma-000002", "title": "Food", "artist": "AWOL",
    "album": null, "coverArtUrl": null,
    "providerUrl": "http://freemusicarchive.org/music/AWOL/…",
    "previewUrl": "http://localhost:8000/audio/fma-000002",
    "source": "FMA …; genre_top=Hip-Hop", "license": "Attribution-NonCommercial-ShareAlike…",
    "why": "#1 of 7,993 by sound · estimated vocal · 92 BPM, high energy for this catalog (measured)",
    "details": ["Why: closest sound match to \"…\" (rank 1 of 7,993)", "Model estimates: vocal · hip hop", "Measured: 92 BPM · high energy for this catalog"],
    "score": 0.35, "similarities": { "query": 0.35 },
    "evidence": { "match": { … }, "estimates": { … }, "measured": { … } }
  }]
}
```

`score` is what the list was ranked on: a cosine in `[-1, 1]` — for a blend, the query
cosine within the seed's neighbourhood. **It is a ranking score, not a percentage** — order by it, never display it as
"35% match". `why` is built only from the actual match, filters that kept the track, and
labelled model estimates/measurements (see `recommendation_engine/evidence.py`): the strongest
true reason, the rank the similarity gave the track (for a blend, its rank for the words and its rank by closeness to the seed), "chosen for
variety" when the rerank moved it above closer matches, then its own known attributes.
Attributes the track does not have are never mentioned. `evidence`
is the full structure behind it, for a debug view.

`summary` states once what the list was ranked on and every fact all results share; each `why` then keeps only what sets its track apart. `details` is the full per-result wording for a 'Why this song?' view.

## Errors

| Condition | Status |
| --- | --- |
| unknown `track_id` / seed | 404 |
| empty request, bad `k`, unknown filter value, unknown field, query > 400 chars | 422 |
| filters requested but no `attributes.json` | 422 |
| index missing or corrupt | 503 |
| index built in a different embedding space than the encoder | 500 |

Tests: `tests/test_api.py` (contract, blend ordering, filters, artist cap, previews, errors),
run with the default `uv run pytest` — no model weights needed.

## PostgreSQL + pgvector

With `VECTOR_BACKEND=pgvector`, seed-only requests (`GET /similar/{id}` and
`/recommendations` with just a seed) retrieve neighbours from pgvector; filters, the artist cap
and reasons work exactly as before. At startup the service checks that the database holds the
same tracks as the index for the same embedding space, and answers `503` with the reason if not.
`/health` reports `vectorBackend`. Mood search and blends still run in NumPy. Details and the
agreement check: [recommendation_engine/README.md → Similar songs on pgvector](../recommendation_engine/README.md#similar-songs-on-pgvector).
`PGVECTOR_URL` is separate from Prisma's `DATABASE_URL` because Prisma's URL carries
`?pgbouncer=true`, which psycopg rejects; on Supabase use the session (5432) URL.
