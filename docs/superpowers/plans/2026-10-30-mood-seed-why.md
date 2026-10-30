# Mood + Seed Search and "Why This Song" Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish the two P0 recommendation paths and their explanations: a combined mood + seed search that stays close to the seed, "why this song" lines that stop repeating the same clause down a list, a full "Why this song?" detail view, more than 5 results, and a one-click way to search from any result.

**Architecture:** Retrieval stays exact NumPy cosine over the in-memory index. A combined request now takes the seed's `seed_neighborhood` (default 200) nearest tracks after filters and ranks them by the words (`evidence.explained_blend`). This replaces the global z-score sum. Wording becomes list-aware: `evidence.list_reasons` moves every clause that all results share into one `summary` line, and each `why` keeps only what is specific to its track. The Next.js route builds the engine request in a pure, tested module (`src/lib/recommendation-request.js`); the discover page adds the summary, details, "Use as seed", closeness and "Show more".

**Tech Stack:** Python 3.12, NumPy, FastAPI, pytest (`HF_HUB_OFFLINE=1 uv run --frozen --offline pytest`); Next.js 15 / React 19 (`npm test` = `node --test`, `npm run lint`, `npm run build`).

**Spec:** this request (2026-10-30): "I'll take mood + seed song search and the 'why this song' explanations." The scope comes from the two mentor-meeting summaries the user pasted (reasons must be specific, not the same phrase; combine mood search and seed search; expand past the 5-song cap). Also read `AGENTS.md`, `recommendation_engine/README.md` (evidence rules 1-4) and `recommendation_engine/PLAN.md` (P0 status).

## Global Constraints

- Branch: `feature/mood-seed-why`, created from `feature/recommendation-integration` @ `7db0e83` (6 unpushed commits containing the earlier why-line fix). Never commit to `main`. Never push, open a PR or post to GitHub without the user's explicit yes.
- **Out of scope, owned by teammates — do not touch:** activity-word / "gym music" query mapping (PLAN.md "P1: activity auto-filter", any `intents.py`); auth, login, playlists, feedback, Prisma (`src/app/api/auth`, `src/app/api/playlists`, `src/app/api/feedback`, `src/lib/auth.js`, `src/lib/playlist-access.js`, `prisma/`); playback/provider links; the demo video.
- Do not change the embedding space (`config.py`, `audio.py`, `embeddings.py`, `vectors.py`, `index.py`): any change invalidates the 7,993-track index.
- Preserve `data/audio/fma/`, `.index-fma-small/`, `.index/`, `data/manifest*.json`, `~/.cache/huggingface/hub`. No `git clean`/`reset`, no model or song download, no reindex.
- Run Python with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
- Explanations use only measured evidence. Estimates (`ESTIMATE_KIND = "ast-audioset"`) are worded as estimates, measurements (`MEASURED_KIND = "measured"`) as measured, and unknown values are never mentioned.
- No team-member names in code or documentation.
- Keep `tests/test_api.py::TestDiscoverPagePayload` passing unchanged.
- Tests exercise behaviour (ranking arithmetic, contract edge cases), not imports or startup.

## Measured baseline (live API, full FMA-small index, 2026-10-30)

- **Repeated why clauses.** "calm piano at night" (k=10): 8 of 10 lines start `Matches "calm" in your search (model estimate)`. "dark" with Energy=high: all 10 start `High energy (measured)`. Seed "Machines and Muscles": every line starts `Both instrumental, … energetic (model estimates)`.
- **Combined search drifts from the seed.** "sad acoustic guitar" + seed "Machines and Muscles" returns tracks at seed rank #655, #444 and #406, several estimated *happy*. Over 54 seed×query pairs (9 seeds × 6 queries), the current global z-score sum has median query rank 107, median seed rank 270, and a median *worst* seed rank in the top 10 of **1,421** of 7,992.
- **Seed-neighbourhood ranking on the same 54 pairs.** Taking the seed's 200 nearest and ranking them by the query gives median query rank 632, median seed rank 120 and median worst seed rank **189**. Every result stays near the seed by construction. (100 → 922/61/95; 400 → 404/236/378.) Ranking by a z-sum *inside* the neighbourhood collapses onto the seed (median query rank 1,621), so the query alone ranks the neighbourhood.
- Blend latency is 310 ms, because the current path explains the whole catalog twice. Mood search runs 30-180 ms; seed search about 12 ms.
- The route requests `k=5` (`src/app/api/recommendations/route.js`: `RESULT_COUNT = 5`, sized for the old 40-track catalog).
- Baseline suites: `uv run pytest` 270 passed; `npm test` 3 passed.

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `recommendation_engine/evidence.py` | modify | `explained_blend` (seed neighbourhood ranked by words); atomic facts; `short_reason`; `list_reasons`; blend wording in `summarize` |
| `api/service.py` | modify | choose the path, validate `seed_neighborhood`, rerank, attach list reasons and `summary`; drop z-score blend |
| `api/app.py` | modify | `seed_neighborhood` request field; `summary` and `details` in responses |
| `recommendation_engine/diversity.py` | modify | docstring only (blend scores are now cosines) |
| `src/lib/recommendation-request.js` | create | pure builder for the engine request: page size, show-more `k`, closeness → neighbourhood |
| `src/app/api/recommendations/route.js` | modify | use the builder |
| `src/lib/recommendation-client.js` | modify | pass `summary` through |
| `src/app/discover/page.js` | modify | summary line, "Why this song?" details, "Use as seed", closeness select, "Show more" |
| `src/app/discover/discovery.css` | modify | styles for the above |
| `tests/test_evidence.py` | modify | blend explainer, list reasons, honesty |
| `tests/test_service.py` | modify | blend score meaning, neighbourhood validation |
| `tests/test_api.py` | modify | blend contract, `summary`/`details`, show-more prefix stability |
| `tests/recommendation-request.test.js` | create | request builder and summary pass-through |
| `api/README.md`, `recommendation_engine/README.md`, `recommendation_engine/PLAN.md` | modify | blend semantics, response fields, wording, status |

---

### Task 0: Branch and coordination (no code)

**Files:** `docs/superpowers/plans/2026-10-30-mood-seed-why.md` (this plan)

- [ ] **Step 1: Confirm the branch**

Run: `git branch --show-current && git log --oneline -1`
Expected: `feature/mood-seed-why` at `7db0e83 docs(plan): diversity status after wiring the MMR rerank`. If it is missing: `git switch -c feature/mood-seed-why feature/recommendation-integration`.

- [ ] **Step 2: Commit this plan**

```bash
git add docs/superpowers/plans/2026-10-30-mood-seed-why.md
git commit -m "docs(plan): mood + seed search and why-this-song plan"
```

- [ ] **Step 3: Ask the user (do not act without a yes)**

Ask the user three things:

1. May I push `feature/recommendation-integration` and open a draft PR into `main`? Teammates still see the repeating why lines on `main`; the fix sits in these unpushed commits.
2. May I push `feature/mood-seed-why`? Its PR stacks on the integration PR.
3. May I post this claim on a GitHub issue? Proposed text:

   > Claiming: mood search, seed-song search, combining the two, and the "why this song" lines (branch `feature/mood-seed-why`). Not touching: activity-word query mapping, auth/login, playlists, playback. Combined search will accept `seed_neighborhood`; responses gain `summary` and per-result `details`.

---

### Task 1: Combined search ranks the seed's neighbourhood by the words

**Files:**
- Modify: `recommendation_engine/evidence.py` (`_with_evidence`, new `_agreement`, new `explained_blend`, `_anchor`, `summarize`)
- Modify: `api/service.py` (imports, constants, `recommend`, delete `_blend` and `_zscore`, new `_similarities`)
- Modify: `api/app.py` (`RecommendationRequest`, `/recommendations` route)
- Modify: `recommendation_engine/diversity.py` (`_pool_scaled` docstring)
- Modify: `api/README.md` ("Which path runs" paragraph, `score` sentence)
- Test: `tests/test_evidence.py`, `tests/test_service.py`, `tests/test_api.py`

**Interfaces:**
- Produces: `evidence.explained_blend(catalog, query_vector, seed_id, *, query_text: str, attributes, filters=AttributeFilters(), k=10, neighborhood=200, query_space=None, max_per_artist=None) -> ExplainedResults`.
- Blend `evidence["match"]` = `{"kind": "blend", "rank": int, "of": int, "query": str, "similarity": float, "seed_track_id": str, "seed_title": str, "seed_rank": int, "seed_of": int, "seed_similarity": float}`. Here `rank`/`of` count within the neighbourhood, and `seed_rank`/`seed_of` count among all candidates.
- `api.service.SEED_NEIGHBORHOOD = 200`, `api.service.MAX_NEIGHBORHOOD = 2000`. `Recommender.recommend(..., seed_neighborhood: int = SEED_NEIGHBORHOOD)`. A blend's `Ranked.score` is its query cosine; `similarities == {"query": cos, "seed": cos}`.
- HTTP: `POST /recommendations` accepts `"seed_neighborhood": int` in 1..2000 (default 200); it only matters when both `query` and `seed` are sent.
- Removed: `api.service.BLEND_WEIGHTS`, `api.service._zscore`, evidence keys `"blend"`, `"query"`, `"seed"` on blend results.

- [ ] **Step 1: Write failing evidence tests**

In `tests/test_evidence.py`, add `explained_blend` to the `from recommendation_engine.evidence import (...)` list and append this class after `TestExplainedSimilar`:

```python
class TestExplainedBlend:
    """Seeded from d [-1,0,0,0], the other tracks rank b (0.0) > c (-0.707) > a (-1.0);
    the query [1,0,0,0] ranks a > c > b. With a 2-track neighbourhood only b and c are
    eligible, so a never appears even though it is the best match for the words."""

    def test_seed_picks_the_neighbourhood_and_words_rank_it(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                              neighborhood=2)
        assert ids(out) == ["c", "b"]

    def test_match_reports_both_ranks(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                              neighborhood=2)
        assert out.results[0].evidence["match"] == {
            "kind": "blend", "rank": 1, "of": 2, "query": "q", "similarity": 0.7071,
            "seed_track_id": "d", "seed_title": "Title d", "seed_rank": 2, "seed_of": 3,
            "seed_similarity": -0.7071,
        }

    def test_filters_apply_before_the_neighbourhood(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                              filters=AttributeFilters(vocals="instrumental"), neighborhood=2)
        # a is vocal (mismatch), c has no vocals estimate (unknown): only b is left.
        assert ids(out) == ["b"]
        assert (out.hidden_mismatch, out.hidden_unknown) == (1, 1)

    def test_nothing_left_after_filters_is_an_empty_list(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                              filters=AttributeFilters(genre="rock"))
        assert out.results == []
        assert (out.hidden_mismatch, out.hidden_unknown) == (2, 1)

    def test_artist_cap_applies_within_the_neighbourhood(self, catalog):
        out = explained_blend(catalog, QUERY, "b", query_text="q", attributes=ATTRS,
                              neighborhood=3, max_per_artist=1)
        assert ids(out) == ["a", "d"]  # c shares a's artist

    def test_search_words_the_tagger_agrees_with_are_reported(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="calm", attributes=ATTRS,
                              neighborhood=2)
        by_id = {r.track_id: r.evidence for r in out.results}
        assert by_id["b"]["query_agreement"]["terms"] == [
            {"term": "calm", "attribute": "mood", "value": "calm"}]
        assert "query_agreement" not in by_id["c"]

    def test_what_the_result_shares_with_the_seed_is_kept(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                              neighborhood=2)
        b = {r.track_id: r.evidence for r in out.results}["b"]
        assert b["shared_with_seed"] == {"estimates": {"kind": ESTIMATE_KIND,
                                                       "vocals": "instrumental"}}

    def test_wording_names_the_words_rank_and_the_seed_rank(self, catalog):
        c = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                            neighborhood=2).results[0].evidence
        assert short_reason(c) == (
            '#1 for "q" among the 2 songs closest to Title d (#2 closest) · '
            "estimated jazz · high energy for this catalog (measured)"
        )
        assert summarize(c)[0] == (
            'Why: best match for "q" (rank 1) among the 2 songs that sound closest '
            "to Title d (#2 closest)"
        )
```

- [ ] **Step 2: Run them, expect failure**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_evidence.py -q`
Expected: collection ERROR, `ImportError: cannot import name 'explained_blend'`.

- [ ] **Step 3: Implement `explained_blend` and the shared agreement helper**

In `recommendation_engine/evidence.py`, add this helper directly after `_agrees`:

```python
def _agreement(
    terms: list[dict[str, str]],
    estimates: dict[str, object],
    filters_passed: list[dict[str, object]],
) -> list[dict[str, str]]:
    """Search words the tagger agrees with, minus any a filter already states."""
    filtered = {(e["attribute"], e["value"]) for e in filters_passed
                if isinstance(e["value"], str)}  # a tempo filter's value is a range
    return [t for t in terms
            if _agrees(t, estimates) and (t["attribute"], t["value"]) not in filtered]
```

In `_with_evidence`, replace

```python
            filtered = {(e["attribute"], e["value"]) for e in evidence.get("filters_passed", [])
                        if isinstance(e["value"], str)}  # a tempo filter's value is a range
            agreed = [t for t in terms or [] if _agrees(t, estimates)
                      and (t["attribute"], t["value"]) not in filtered]
```

with

```python
            agreed = _agreement(terms or [], estimates, evidence.get("filters_passed", []))
```

Append after `explained_similar`, before the `# --- wording` divider:

```python
def explained_blend(
    catalog: Catalog,
    query_vector: np.ndarray,
    seed_id: str,
    *,
    query_text: str,
    attributes: dict[str, dict[str, object]] | None,
    filters: AttributeFilters = AttributeFilters(),
    k: int = 10,
    neighborhood: int = 200,
    query_space: EmbeddingSpace | None = None,
    max_per_artist: int | None = None,
) -> ExplainedResults:
    """A seed and a search together: the seed picks the neighbourhood, the words rank it.

    The ``neighborhood`` tracks that sound closest to the seed (filters applied, seed
    excluded) are ranked by how closely they match the query. Every result therefore
    sounds like the seed, and among those it is the best match for the words. A
    catalog-wide sum of z-scored cosines let in compromise tracks that matched
    neither (FMA-small: median worst seed rank 1,421 of 7,992 in a top 10).
    """
    hood = explained_similar(catalog, seed_id, attributes=attributes, filters=filters,
                             k=neighborhood)
    near = {r.track_id: r for r in hood.results}
    if not near:
        return ExplainedResults([], hood.hidden_mismatch, hood.hidden_unknown)
    ranked = search(catalog, query_vector, k=min(k, len(near)), query_space=query_space,
                    exclude=frozenset(catalog.track_ids) - near.keys(),
                    max_per_artist=max_per_artist)
    seed_title = str(catalog.metadata.get(seed_id, {}).get("title", seed_id))
    terms = query_terms(query_text)
    explained = []
    for rank, rec in enumerate(ranked, start=1):
        seed_evidence = near[rec.track_id].evidence
        seed_match = seed_evidence["match"]
        evidence = {key: value for key, value in seed_evidence.items() if key != "match"}
        evidence["match"] = {
            "kind": "blend", "rank": rank, "of": len(near), "query": query_text,
            "similarity": round(rec.similarity, 4),
            "seed_track_id": seed_id, "seed_title": seed_title,
            "seed_rank": seed_match["rank"], "seed_of": seed_match["of"],
            "seed_similarity": seed_match["similarity"],
        }
        agreed = _agreement(terms, evidence.get("estimates", {}),
                            evidence.get("filters_passed", []))
        if agreed:
            evidence["query_agreement"] = {"kind": ESTIMATE_KIND, "terms": agreed}
        explained.append(dataclasses.replace(rec, evidence=evidence))
    return ExplainedResults(explained, hood.hidden_mismatch, hood.hidden_unknown)
```

In `_anchor`, replace the final `return (f"#{match['query_rank']} …(equal weight)")` with:

```python
    return (f"#{match['rank']} for \"{match['query']}\" among the {match['of']:,} songs "
            f"closest to {match['seed_title']} (#{match['seed_rank']} closest)")
```

In `summarize`, replace the first five lines of the body (from `match = evidence["match"]` through `why += f" (rank {match['rank']} of {match['of']})"`) with:

```python
    match = evidence["match"]
    if match["kind"] == "query":
        why = f"closest sound match to \"{match['query']}\" (rank {match['rank']} of {match['of']})"
    elif match["kind"] == "seed":
        why = f"sounds closest to {match['seed_title']} (rank {match['rank']} of {match['of']})"
    else:
        why = (f"best match for \"{match['query']}\" (rank {match['rank']}) among the "
               f"{match['of']} songs that sound closest to {match['seed_title']} "
               f"(#{match['seed_rank']} closest)")
```

- [ ] **Step 4: Run evidence tests, expect PASS**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_evidence.py -q`
Expected: all pass, including every existing `TestShortReason` / `TestSummary` test.

- [ ] **Step 5: Rewrite the service blend tests (failing)**

In `tests/test_service.py`, replace the import line `from api.service import BLEND_WEIGHTS, Recommender, _zscore` with `from api.service import MAX_NEIGHBORHOOD, Recommender`. Then replace everything from `def test_both_together_score_is_the_weighted_sum_of_z_scores` to the end of the file with:

```python
def test_both_together_rank_the_seeds_neighbourhood_by_the_query(rec, catalog):
    """Seed d's two nearest are b and c; the query puts c first. a matches the query
    best but is d's farthest track, so it is not eligible."""
    answer = rec.recommend(query="toward a", seed_id="d", k=3, seed_neighborhood=2)
    cos_q = cosines(catalog, TOWARD_A)
    cos_s = cosines(catalog, catalog.vector_of("d"))
    assert answer.mode == "blend"
    assert [r.track_id for r in answer.results] == ["c", "b"]
    for r in answer.results:
        assert r.score == pytest.approx(cos_q[r.track_id])
        assert r.similarities == {"query": pytest.approx(cos_q[r.track_id]),
                                  "seed": pytest.approx(cos_s[r.track_id], abs=1e-4)}


def test_default_neighbourhood_covers_a_small_catalog(rec):
    answer = rec.recommend(query="toward a", seed_id="b", k=3)
    assert answer.results[0].track_id == "a"
    assert sorted(r.track_id for r in answer.results) == ["a", "c", "d"]


def test_blend_match_names_the_word_rank_and_the_seed_rank(rec):
    answer = rec.recommend(query="toward a", seed_id="d", k=3, seed_neighborhood=2)
    assert answer.results[0].evidence["match"] == {
        "kind": "blend", "rank": 1, "of": 2, "query": "toward a", "similarity": 0.7071,
        "seed_track_id": "d", "seed_title": "Title d", "seed_rank": 2, "seed_of": 3,
        "seed_similarity": -0.7071,
    }


@pytest.mark.parametrize("size", [0, -5, True, 2.5, MAX_NEIGHBORHOOD + 1])
def test_neighbourhood_size_is_validated(rec, size):
    with pytest.raises(ValueError, match="seed_neighborhood"):
        rec.recommend(query="toward a", seed_id="b", seed_neighborhood=size)


def test_blend_hides_filtered_tracks_and_never_returns_the_seed(rec):
    answer = rec.recommend(query="toward a", seed_id="b", k=4,
                           filters=AttributeFilters(vocals="instrumental"))
    assert [r.track_id for r in answer.results] == ["d"]
    assert (answer.hidden_mismatch, answer.hidden_unknown) == (1, 1)
    assert answer.results[0].evidence["filters_passed"][0]["value"] == "instrumental"
```

- [ ] **Step 6: Rewrite the API blend tests (failing)**

In `tests/test_api.py`, replace `test_query_and_seed_blend_z_scored_cosines` and `test_blend_why_names_both_contributions` with:

```python
    def test_query_and_seed_rank_the_seeds_neighbourhood(self, client):
        response = client.post("/recommendations", json={
            "query": "toward a", "seed": {"providerId": "d"}, "seed_neighborhood": 2})
        body = response.json()
        assert body["mode"] == "blend"
        assert ids(response) == ["c", "b"]
        first = body["results"][0]
        assert first["similarities"] == {"query": pytest.approx(0.7071, abs=1e-4),
                                         "seed": pytest.approx(-0.7071, abs=1e-4)}
        assert {"match", "diversity"} <= set(first["evidence"])
        assert not {"blend", "query", "seed"} & set(first["evidence"])

    def test_blend_why_names_the_word_rank_and_the_seed_rank(self, client):
        body = client.post("/recommendations", json={
            "query": "toward a", "seed": {"providerId": "d"}, "seed_neighborhood": 2}).json()
        assert '#1 for "toward a" among the 2 songs closest to Title d (#2 closest)' in \
            body["results"][0]["why"]

    @pytest.mark.parametrize("size", [0, 2001, "many"])
    def test_bad_neighbourhood_is_422(self, client, size):
        response = client.post("/recommendations", json={
            "query": "toward a", "seed": {"providerId": "d"}, "seed_neighborhood": size})
        assert response.status_code == 422
```

- [ ] **Step 7: Run them, expect failures**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_service.py tests/test_api.py -q`
Expected: `ImportError: cannot import name 'MAX_NEIGHBORHOOD'` in `test_service.py`. In `test_api.py`, the three new tests FAIL (the request field is unknown, so `extra` 422 / the old ordering applies).

- [ ] **Step 8: Implement in `api/service.py`**

Replace the module docstring's second sentence-group ("…this module only chooses the path, blends scores when a query and a seed arrive together, and shapes results for the frontend.") with "…this module only chooses the path, validates the request, and shapes results for the frontend."

Replace the import block with:

```python
from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

import numpy as np

from recommendation_engine.attributes import LABELS, load_attributes
from recommendation_engine.diversity import DEFAULT_LAMBDA, DEFAULT_POOL, mmr_rerank
from recommendation_engine.errors import IndexCorruptError
from recommendation_engine.evidence import (
    explained_blend,
    explained_search,
    explained_similar,
    short_reason,
    track_estimates,
    track_measurements,
)
from recommendation_engine.filters import ENERGY_BANDS, TEMPO_LIMITS, AttributeFilters
from recommendation_engine.index import load_index
from recommendation_engine.similarity import Catalog
```

Replace the `BLEND_WEIGHTS` constant and its comment with:

```python
#: When a query and a seed arrive together, the words rank this many of the seed's
#: nearest tracks. On FMA-small, 200 kept every top-10 result within the seed's 200
#: nearest while reaching a median query rank of 632 (a catalog-wide z-score sum:
#: median worst seed rank 1,421). The page offers 50 / 200 / 800.
SEED_NEIGHBORHOOD = 200
MAX_NEIGHBORHOOD = 2000
```

Delete `_zscore` and add in its place:

```python
def _similarities(mode: str, rec) -> dict[str, float]:
    """Cosine per path that contributed; a blend is ranked on its query cosine."""
    if mode == "blend":
        return {"query": rec.similarity, "seed": rec.evidence["match"]["seed_similarity"]}
    return {("seed" if mode == "similar" else "query"): rec.similarity}
```

Replace `recommend` with:

```python
    def recommend(
        self,
        *,
        query: str | None = None,
        seed_id: str | None = None,
        filters: AttributeFilters = AttributeFilters(),
        k: int = 10,
        max_per_artist: int | None = None,
        seed_neighborhood: int = SEED_NEIGHBORHOOD,
    ) -> Answer:
        query = (query or "").strip()
        if not query and not seed_id:
            raise ValueError("send a query, a seed track, or both")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query is longer than {MAX_QUERY_CHARS} characters")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
            raise ValueError(f"k must be an integer from 1 to {MAX_K}")
        if (isinstance(seed_neighborhood, bool) or not isinstance(seed_neighborhood, int)
                or not 1 <= seed_neighborhood <= MAX_NEIGHBORHOOD):
            raise ValueError(
                f"seed_neighborhood must be an integer from 1 to {MAX_NEIGHBORHOOD}")
        filters.validate()
        if seed_id:
            self.catalog.position_of(seed_id)  # 404 before any encoding work

        # Retrieve a pool, then let the diversity rerank choose the final ``k``.
        pool_k = max(k, CANDIDATE_POOL)
        if query and seed_id:
            mode = "blend"
            out = explained_blend(self.catalog, self.encode(query), seed_id, query_text=query,
                                  attributes=self.attributes, filters=filters, k=pool_k,
                                  neighborhood=seed_neighborhood,
                                  query_space=self.encoder.space, max_per_artist=max_per_artist)
        elif seed_id:
            mode = "similar"
            out = explained_similar(self.catalog, seed_id, attributes=self.attributes,
                                    filters=filters, k=pool_k, max_per_artist=max_per_artist)
        else:
            mode = "search"
            out = explained_search(self.catalog, self.encode(query), query_text=query,
                                   attributes=self.attributes, filters=filters, k=pool_k,
                                   query_space=self.encoder.space, max_per_artist=max_per_artist)
        results = [
            Ranked(r.track_id, self.catalog.metadata[r.track_id], r.similarity,
                   _similarities(mode, r), short_reason(r.evidence), r.evidence)
            for r in self._rerank(out.results, k)
        ]
        return Answer(mode, results, out.hidden_mismatch, out.hidden_unknown)
```

Delete the whole `_blend` method.

- [ ] **Step 9: Implement in `api/app.py`**

Change the service import to `from .service import MAX_K, MAX_NEIGHBORHOOD, MAX_QUERY_CHARS, SEED_NEIGHBORHOOD, Answer, Ranked, Recommender`. Add this field to `RecommendationRequest` after `max_per_artist`:

```python
    #: Combined search only: how many of the seed's nearest tracks the words rank.
    seed_neighborhood: int = Field(default=SEED_NEIGHBORHOOD, ge=1, le=MAX_NEIGHBORHOOD)
```

In the `recommendations` route, pass it through:

```python
        answer = call(rec.recommend, query=body.query, seed_id=seed_id,
                      filters=body.filters.engine(), k=body.k,
                      max_per_artist=body.max_per_artist,
                      seed_neighborhood=body.seed_neighborhood)
```

- [ ] **Step 10: Docstring and README**

In `recommendation_engine/diversity.py` `_pool_scaled`, change "similar-song scores (audio-to-audio cosine) ~0.15, and blended scores are sums of z-scores." to "and similar-song scores (audio-to-audio cosine) ~0.15; a blend is ranked on its text-to-audio cosine."

In `api/README.md`, replace the "**Which path runs.**" paragraph with:

```markdown
**Which path runs.** Query only → mood search. Seed only → similar songs (seed excluded).
Both → **blend**: the seed's `seed_neighborhood` nearest tracks (default 200, after filters)
are ranked by how closely they match the words, so every result sounds like the seed and is
the best match for the words among those. A catalog-wide sum of z-scored cosines (the first
version) let in tracks that matched neither: on FMA-small the median worst seed rank in a
top 10 was 1,421 of 7,992; with a 200-track neighbourhood it cannot exceed 200.
```

In the response section, change "a cosine in `[-1, 1]` for one path, a z-score sum for a blend." to "a cosine in `[-1, 1]` — for a blend, the query cosine within the seed's neighbourhood." Also change "(both path ranks for a blend)" to "(for a blend, its rank for the words and its rank by closeness to the seed)". Finally, add a request-body line under "**Seed.**": "`seed_neighborhood` (1-2000, default 200) applies only when both a query and a seed are sent."

- [ ] **Step 11: Run the full Python suite, expect PASS**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest -q`
Expected: all pass. If `TestRerankIsWired::test_every_mode_reranks_a_pool_larger_than_k` fails for the blend payload, check that its expected pool is 11 (the default 200-track neighbourhood holds all 11 non-seed tracks). Then: `git grep -n -E "BLEND_WEIGHTS|_zscore|equal weight" -- ':!docs/superpowers'` should print nothing except `tests/test_diversity.py`'s docstring. Change that docstring to `"""Relevance can arrive on any scale; an affine rescale must not matter."""`.

- [ ] **Step 12: Commit**

```bash
git add recommendation_engine/evidence.py recommendation_engine/diversity.py api/service.py api/app.py api/README.md tests/test_evidence.py tests/test_service.py tests/test_api.py tests/test_diversity.py
git commit -m "feat(blend): rank the seed's neighbourhood by the words instead of a z-score sum"
```

---

### Task 2: List-aware why lines, a summary, and full details

**Files:**
- Modify: `recommendation_engine/evidence.py` (wording section: replace `_lead`, `_own_facts`, `_anchor`, `short_reason`; add `_Fact`, `_estimate_values`, `_facts`, `_render`, `_moved`, `_context`, `ListReasons`, `list_reasons`)
- Modify: `api/service.py` (`Answer.summary`, use `list_reasons`)
- Modify: `api/app.py` (`summary` and `details` in JSON)
- Modify: `api/README.md` (response example)
- Test: `tests/test_evidence.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: Task 1's blend `match` shape (`rank`, `of`, `query`, `seed_title`, `seed_rank`).
- Produces: `evidence.list_reasons(evidences: list[dict]) -> ListReasons` with `ListReasons.summary: str` and `ListReasons.lines: list[str]` (same order as the input). `short_reason(evidence) -> str` keeps its current output for single results.
- `api.service.Answer(mode, results, hidden_mismatch=0, hidden_unknown=0, summary="")`; each `Ranked.why` is the list line.
- HTTP responses (`/recommendations`, `/search`, `/similar/{id}`) gain top-level `"summary": str`, and each result gains `"details": list[str]` (from `summarize`).

- [ ] **Step 1: Write failing evidence tests**

In `tests/test_evidence.py`, add `list_reasons` to the evidence import list and append after `TestWhyIsHonest`:

```python
def clauses(line):
    return set(line.split(" · "))


class TestListReasons:
    def test_a_clause_every_result_shares_moves_to_the_summary(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS,
                               filters=AttributeFilters(mood="calm"), k=4)
        reasons = list_reasons([r.evidence for r in out.results])
        assert ids(out) == ["a", "b"]
        assert reasons.summary == (
            'Ranked by how closely each song sounds like "q" · all 2: calm mood (model estimate)')
        assert reasons.lines == [
            "#1 of 2 by sound · estimated vocal, jazz · "
            "120 BPM, low energy for this catalog (measured)",
            "#2 of 2 by sound · estimated instrumental · "
            "124 BPM, medium energy for this catalog (measured)",
        ]

    def test_seed_lists_name_the_seed_once(self, catalog):
        out = explained_similar(catalog, "a", attributes=ATTRS,
                                filters=AttributeFilters(vocals="instrumental"), k=4)
        reasons = list_reasons([r.evidence for r in out.results])
        assert ids(out) == ["b", "d"]
        assert reasons.summary == (
            "Ranked by how close each song sounds to Title a · all 2: "
            "instrumental (model estimate)")
        assert reasons.lines[0].startswith("#1 of 2 closest in sound · ")
        assert all("Title a" not in line for line in reasons.lines)

    def test_blend_summary_states_how_the_list_was_built(self, catalog):
        out = explained_blend(catalog, QUERY, "d", query_text="q", attributes=ATTRS,
                              neighborhood=2)
        reasons = list_reasons([r.evidence for r in out.results])
        assert reasons.summary.startswith(
            'The 2 songs that sound closest to Title d, ranked by how closely each '
            'sounds like "q"')
        assert reasons.lines[0].startswith("#1 for your words, #2 closest to the seed")

    @pytest.mark.parametrize("make", [
        lambda cat: explained_search(cat, QUERY, query_text="calm", attributes=ATTRS, k=4),
        lambda cat: explained_search(cat, QUERY, query_text="q", attributes=ATTRS,
                                     filters=AttributeFilters(vocals="instrumental"), k=4),
        lambda cat: explained_similar(cat, "a", attributes=ATTRS, k=3),
        lambda cat: explained_blend(cat, QUERY, "d", query_text="calm", attributes=ATTRS),
    ])
    def test_no_clause_repeats_on_every_line(self, catalog, make):
        lines = list_reasons([r.evidence for r in make(catalog).results]).lines
        assert len(lines) >= 2
        assert not set.intersection(*(clauses(line) for line in lines))

    def test_the_summary_never_claims_what_one_result_lacks(self, catalog):
        # c has no vocals estimate, so "instrumental"/"vocal" cannot be common.
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4)
        summary = list_reasons([r.evidence for r in out.results]).summary
        assert summary == 'Ranked by how closely each song sounds like "q"'

    def test_one_result_keeps_everything_on_its_own_line(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS,
                               filters=AttributeFilters(vocals="instrumental"), k=1)
        reasons = list_reasons([out.results[0].evidence])
        assert reasons.summary == 'Ranked by how closely each song sounds like "q"'
        assert reasons.lines == ["Instrumental (model estimate) · #1 of 2 by sound · "
                                 "estimated calm · 124 BPM, medium energy for this catalog "
                                 "(measured)"]

    def test_empty_list(self):
        reasons = list_reasons([])
        assert (reasons.summary, reasons.lines) == ("", [])
```

- [ ] **Step 2: Run them, expect failure**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_evidence.py -q`
Expected: collection ERROR, `ImportError: cannot import name 'list_reasons'`.

- [ ] **Step 3: Implement the wording**

In `recommendation_engine/evidence.py`, delete `_anchor`, `_lead`, `_own_facts` and `short_reason` (everything after `_capitalize`), and append:

```python
@dataclasses.dataclass(frozen=True)
class _Fact:
    """One clause a why line may state. Equal facts read identically."""

    group: str  # "filter" | "agree" | "shared_est" | "shared_meas" | "est" | "meas"
    text: str


def _estimate_values(est: dict[str, object]) -> list[str]:
    return [est[k] for k in ("vocals", "genre") if k in est] + list(est.get("mood", []))


def _facts(evidence: dict[str, object]) -> list[_Fact]:
    """Every clause the evidence supports, one atomic fact each, in display order.

    The lead is the strongest true statement: filters that kept the track, else
    search words the tagger agrees with, else what a similar song shares with its
    seed. The track's own known attributes follow, minus any the lead already named.
    """
    facts: list[_Fact] = []
    named: set[str] = set()
    if "filters_passed" in evidence:
        for entry in evidence["filters_passed"]:
            facts.append(_Fact("filter", _describe_filter(entry)))
            named.add("tempo_bpm" if entry["attribute"] == "tempo" else entry["attribute"])
    elif "query_agreement" in evidence:
        for term in evidence["query_agreement"]["terms"]:
            facts.append(_Fact("agree", _describe_term(term)))
            named.add(term["attribute"])
    elif evidence.get("shared_with_seed"):
        shared = evidence["shared_with_seed"]
        estimates = shared.get("estimates", {})
        facts += [_Fact("shared_est", value) for value in _estimate_values(estimates)]
        named |= set(estimates) - {"kind"}
        measured = shared.get("measured", {})
        if "tempo_bpm" in measured:
            facts.append(_Fact("shared_meas", "similar tempo"))
            named.add("tempo_bpm")
        if "energy" in measured:
            facts.append(_Fact("shared_meas", f"both {measured['energy']} energy"))
            named.add("energy")
    est = {k: v for k, v in evidence.get("estimates", {}).items() if k != "kind" and k not in named}
    facts += [_Fact("est", value) for value in _estimate_values(est)]
    meas = {k: v for k, v in evidence.get("measured", {}).items() if k != "kind" and k not in named}
    facts += [_Fact("meas", text) for text in _describe_measured(meas)]
    return facts


def _render(facts: list[_Fact], anchor: str | None = None, moved: bool = False) -> list[str]:
    """Clauses in reading order: lead, anchor, variety note, estimates, measurements."""
    def texts(group: str) -> list[str]:
        return [f.text for f in facts if f.group == group]

    lead = []
    if texts("filter"):
        lead.append(", ".join(texts("filter")))
    if texts("agree"):
        lead.append(f"matches {', '.join(texts('agree'))} in your search (model estimate)")
    if texts("shared_est"):
        lead.append("both " + ", ".join(texts("shared_est")) + " (model estimates)")
    lead += texts("shared_meas")
    parts = [", ".join(lead)] if lead else []
    if anchor:
        parts.append(anchor)
    if moved:
        parts.append("chosen for variety")
    if texts("est"):
        parts.append("estimated " + ", ".join(texts("est")))
    if texts("meas"):
        parts.append(", ".join(texts("meas")) + " (measured)")
    return parts


def _moved(evidence: dict[str, object]) -> bool:
    """True when the diversity rerank placed this track above closer matches."""
    moved = evidence.get("diversity")
    return bool(moved) and moved["position"] < moved["similarity_rank"]


def _anchor(match: dict[str, object], *, compact: bool = False) -> str:
    """The actual ranking contribution: where the similarity put this track.

    ``compact`` leaves out what a list summary already says (the query, the seed).
    """
    rank, of = match["rank"], match["of"]
    if match["kind"] == "query":
        return f"#{rank} of {of:,} by sound" if compact else f"#{rank} of {of:,} for \"{match['query']}\""
    if match["kind"] == "seed":
        tail = "" if compact else f" to {match['seed_title']}"
        return f"#{rank} of {of:,} closest in sound{tail}"
    if compact:
        return f"#{rank} for your words, #{match['seed_rank']} closest to the seed"
    return (f"#{rank} for \"{match['query']}\" among the {of:,} songs "
            f"closest to {match['seed_title']} (#{match['seed_rank']} closest)")


def _context(match: dict[str, object]) -> str:
    """What every result in a list was ranked on: the opening of its summary."""
    if match["kind"] == "query":
        return f"Ranked by how closely each song sounds like \"{match['query']}\""
    if match["kind"] == "seed":
        return f"Ranked by how close each song sounds to {match['seed_title']}"
    return (f"The {match['of']:,} songs that sound closest to {match['seed_title']}, "
            f"ranked by how closely each sounds like \"{match['query']}\"")


def short_reason(evidence: dict[str, object]) -> str:
    """One specific line for a single result, every clause a measured or estimated fact.

    1. the lead (see ``_facts``);
    2. the anchor: the rank the similarity gave this track, always present because
       it is the actual ranking criterion;
    3. "chosen for variety" when the diversity rerank moved it above closer matches;
    4. the track's own known attributes, estimates and measurements labelled apart.
    """
    parts = _render(_facts(evidence), _anchor(evidence["match"]), _moved(evidence))
    return _capitalize(" · ".join(parts))


@dataclasses.dataclass(frozen=True)
class ListReasons:
    #: What the list was ranked on, plus every fact all results share.
    summary: str
    #: One line per result, in order, with the shared facts left out.
    lines: list[str]


def list_reasons(evidences: list[dict[str, object]]) -> ListReasons:
    """Why lines for a whole result list, so no line repeats what all of them say.

    A fact true of every result ("all 10: high energy (measured)") is stated once
    in the summary; each line keeps its rank and what sets it apart. A single
    result keeps everything on its own line.
    """
    if not evidences:
        return ListReasons("", [])
    facts = [_facts(e) for e in evidences]
    common: set[_Fact] = set()
    if len(facts) > 1:
        common = set(facts[0]).intersection(*facts[1:])
    summary = _context(evidences[0]["match"])
    shared = [f for f in facts[0] if f in common]
    if shared:
        summary += f" · all {len(evidences)}: " + " · ".join(_render(shared))
    lines = [
        _capitalize(" · ".join(_render([f for f in own if f not in common],
                                       _anchor(e["match"], compact=True), _moved(e))))
        for own, e in zip(facts, evidences)
    ]
    return ListReasons(_capitalize(summary), lines)
```

- [ ] **Step 4: Run evidence tests, expect PASS**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_evidence.py -q`
Expected: all pass. The existing `TestShortReason`, `TestWhyIsHonest` and Task 1 blend wording tests must pass unchanged; they pin that `short_reason` output did not move.

- [ ] **Step 5: Write failing API tests**

In `tests/test_api.py`, add `"details"` to `RESULT_KEYS`. Replace the last assertion of `test_filters_hide_tracks_and_report_why` with:

```python
        assert body["summary"].endswith("all 2: instrumental (model estimate)")
        assert all("nstrumental (model estimate)" not in r["why"] for r in body["results"])
```

Replace the body of `test_blend_why_names_the_word_rank_and_the_seed_rank` (from Task 1) with:

```python
        body = client.post("/recommendations", json={
            "query": "toward a", "seed": {"providerId": "d"}, "seed_neighborhood": 2}).json()
        assert body["summary"].startswith(
            'The 2 songs that sound closest to Title d, ranked by how closely each '
            'sounds like "toward a"')
        assert body["results"][0]["why"].startswith("#1 for your words, #2 closest to the seed")
```

Add to `TestRecommendationsContract`:

```python
    def test_details_give_the_full_wording(self, client):
        first = client.post("/recommendations", json={"query": "toward a"}).json()["results"][0]
        assert first["details"][0] == 'Why: closest sound match to "toward a" (rank 1 of 4)'
        assert "Model estimates: vocal · jazz · calm, sad" in first["details"]

    def test_design_doc_routes_carry_a_summary_too(self, client):
        assert client.post("/search", json={"query": "toward a"}).json()["summary"]
        assert client.get("/similar/a").json()["summary"].startswith(
            "Ranked by how close each song sounds to Title a")
```

- [ ] **Step 6: Run them, expect failures**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_api.py -q`
Expected: FAIL with `KeyError: 'summary'` and the `RESULT_KEYS` mismatch.

- [ ] **Step 7: Implement in `api/service.py` and `api/app.py`**

`api/service.py`: in the evidence import list, replace `short_reason` with `list_reasons`. Add a field to `Answer`:

```python
    #: What the list was ranked on and what every result shares (``list_reasons``).
    summary: str = ""
```

Replace the `results = [...]` / `return Answer(...)` tail of `recommend` with:

```python
        picked = self._rerank(out.results, k)
        reasons = list_reasons([r.evidence for r in picked])
        results = [
            Ranked(r.track_id, self.catalog.metadata[r.track_id], r.similarity,
                   _similarities(mode, r), line, r.evidence)
            for r, line in zip(picked, reasons.lines)
        ]
        return Answer(mode, results, out.hidden_mismatch, out.hidden_unknown,
                      summary=reasons.summary)
```

`api/app.py`: add `from recommendation_engine.evidence import summarize`. In `result_json`, add `"details": summarize(item.evidence),` after `"why": item.why,`. In `answer_json`, add `"summary": answer.summary,` after `"mode": answer.mode,`.

- [ ] **Step 8: Update the README response example**

In `api/README.md`'s Response JSON, add `"summary": "Ranked by how closely each song sounds like \"…\" · all 10: …",` after the `"mode"` line. Replace the result's `"why"` with `"why": "#1 of 7,993 by sound · estimated vocal · 92 BPM, high energy for this catalog (measured)",` and add `"details": ["Why: closest sound match to \"…\" (rank 1 of 7,993)", "Model estimates: vocal · hip hop", "Measured: 92 BPM · high energy for this catalog"],`. In the paragraph after it, add: "`summary` states once what the list was ranked on and every fact all results share; each `why` then keeps only what sets its track apart. `details` is the full per-result wording for a 'Why this song?' view."

- [ ] **Step 9: Run the full Python suite, expect PASS**

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest -q`
Expected: all pass, including `TestDiscoverPagePayload` unchanged.

- [ ] **Step 10: Commit**

```bash
git add recommendation_engine/evidence.py api/service.py api/app.py api/README.md tests/test_evidence.py tests/test_api.py
git commit -m "feat(evidence): list summary carries shared facts so why lines stop repeating"
```

---

### Task 3: Request builder — page size, show more, closeness

**Files:**
- Create: `src/lib/recommendation-request.js`
- Modify: `src/app/api/recommendations/route.js`
- Modify: `src/lib/recommendation-client.js` (`getRecommendations` return)
- Test: `tests/recommendation-request.test.js`, `tests/test_api.py`

**Interfaces:**
- Consumes: HTTP `seed_neighborhood` (Task 1), top-level `summary` (Task 2).
- Produces: `PAGE_SIZE = 10`, `MAX_RESULTS = 50`, `CLOSENESS = { close: 50, balanced: 200, loose: 800 }`, and `buildRecommendationRequest(body) -> { payload } | { error }`. Its input is `{ query, seed, filters, k, closeness }` and the payload is `{ query, seed, filters, k, seed_neighborhood? }`. `getRecommendations(payload)` resolves to `{ results, mode, queryId, hidden, summary }`.

- [ ] **Step 1: Write failing JS tests**

Create `tests/recommendation-request.test.js`:

```js
import test from 'node:test';
import assert from 'node:assert/strict';
import { buildRecommendationRequest, CLOSENESS, MAX_RESULTS, PAGE_SIZE } from '../src/lib/recommendation-request.js';

test('a search asks for one page of results by default', () => {
  const { payload } = buildRecommendationRequest({ query: '  calm piano  ', filters: { mood: '' } });
  assert.deepEqual(payload, { query: 'calm piano', seed: null, filters: { mood: '' }, k: PAGE_SIZE });
});

test('show more asks for more, never past the engine limit', () => {
  assert.equal(buildRecommendationRequest({ query: 'x', k: 20 }).payload.k, 20);
  assert.equal(buildRecommendationRequest({ query: 'x', k: '30' }).payload.k, 30);
  assert.equal(buildRecommendationRequest({ query: 'x', k: 500 }).payload.k, MAX_RESULTS);
  assert.equal(buildRecommendationRequest({ query: 'x', k: 0 }).payload.k, 1);
  assert.equal(buildRecommendationRequest({ query: 'x', k: 'lots' }).payload.k, PAGE_SIZE);
});

test('closeness travels only with a combined search', () => {
  const seed = { providerId: 'fma-1', title: 'T', artist: 'A' };
  assert.equal(buildRecommendationRequest({ query: 'sad', seed, closeness: 'close' }).payload.seed_neighborhood, CLOSENESS.close);
  assert.equal(buildRecommendationRequest({ query: 'sad', seed, closeness: 'nonsense' }).payload.seed_neighborhood, CLOSENESS.balanced);
  assert.equal('seed_neighborhood' in buildRecommendationRequest({ query: '', seed, closeness: 'close' }).payload, false);
  assert.equal('seed_neighborhood' in buildRecommendationRequest({ query: 'sad', closeness: 'close' }).payload, false);
});

test('an empty request is refused before reaching the engine', () => {
  assert.match(buildRecommendationRequest({ query: '   ', seed: null }).error, /seed song/);
  assert.match(buildRecommendationRequest({}).error, /seed song/);
  assert.ok(buildRecommendationRequest({ seed: { providerId: 'fma-1' } }).payload);
});

test('long queries are cut to the engine limit', () => {
  assert.equal(buildRecommendationRequest({ query: 'a'.repeat(450) }).payload.query.length, 400);
});

test('the engine summary reaches the page', async () => {
  const realFetch = globalThis.fetch;
  process.env.RECOMMENDATION_API_URL = 'http://engine.test';
  globalThis.fetch = async () => new Response(JSON.stringify({ mode: 'search', queryId: 'q1', summary: 'Ranked by sound', results: [], hidden: { mismatch: 0, unknown: 0 } }), { status: 200 });
  try {
    const { getRecommendations } = await import('../src/lib/recommendation-client.js');
    assert.equal((await getRecommendations({ query: 'x', k: 10 })).summary, 'Ranked by sound');
  } finally {
    globalThis.fetch = realFetch;
    delete process.env.RECOMMENDATION_API_URL;
  }
});
```

- [ ] **Step 2: Run, expect failure**

Run: `npm test`
Expected: FAIL with `Cannot find module '…/src/lib/recommendation-request.js'`. The 3 existing tests still pass.

- [ ] **Step 3: Implement the builder**

Create `src/lib/recommendation-request.js`:

```js
// Results per page, and the most "Show more" can reach (the engine's MAX_K).
export const PAGE_SIZE = 10;
export const MAX_RESULTS = 50;
// Combined search: how many of the seed's nearest songs the words rank
// (api/service.py SEED_NEIGHBORHOOD). Smaller stays closer to the seed.
export const CLOSENESS = { close: 50, balanced: 200, loose: 800 };

export function buildRecommendationRequest(body) {
  const query = String(body?.query || '').trim().slice(0, 400);
  const seed = body?.seed && typeof body.seed === 'object' ? body.seed : null;
  if (!query && !seed?.providerId && !seed?.title) return { error: 'Describe what you want or select a seed song.' };
  const asked = Number.parseInt(body?.k, 10);
  const k = Number.isFinite(asked) ? Math.min(Math.max(asked, 1), MAX_RESULTS) : PAGE_SIZE;
  const payload = { query, seed, filters: body?.filters || {}, k };
  if (query && seed) payload.seed_neighborhood = CLOSENESS[body?.closeness] ?? CLOSENESS.balanced;
  return { payload };
}
```

Replace `src/app/api/recommendations/route.js` with:

```js
import { NextResponse } from 'next/server';
import { getRecommendations } from '@/lib/recommendation-client';
import { buildRecommendationRequest } from '@/lib/recommendation-request';

export async function POST(request) {
  try {
    const { payload, error } = buildRecommendationRequest(await request.json());
    if (error) return NextResponse.json({ error }, { status: 400 });
    return NextResponse.json(await getRecommendations(payload));
  } catch (error) { return NextResponse.json({ error: error.message || 'Recommendations are unavailable.' }, { status: error.status && error.status < 500 ? error.status : 503 }); }
}
```

In `src/lib/recommendation-client.js` `getRecommendations`, change the final `return` to:

```js
  return { results: Array.isArray(data.results) ? data.results : [], mode: data.mode || 'live', queryId: data.queryId || null, hidden: data.hidden || null, summary: typeof data.summary === 'string' ? data.summary : '' };
```

- [ ] **Step 4: Run JS tests, expect PASS**

Run: `npm test`
Expected: `pass 9`, `fail 0`.

- [ ] **Step 5: Pin the property "Show more" relies on**

In `tests/test_api.py` `TestRerankIsWired`, add:

```python
    def test_asking_for_more_extends_the_same_list(self):
        """Show more re-asks with a larger k; the first page must not reshuffle."""
        with TestClient(create_app(Recommender(wide_catalog(30), None, Between()))) as c:
            first = ids(c.post("/recommendations", json={"query": "x", "k": 5, "max_per_artist": None}))
            more = ids(c.post("/recommendations", json={"query": "x", "k": 10, "max_per_artist": None}))
        assert more[:5] == first
```

Run: `HF_HUB_OFFLINE=1 uv run --frozen --offline pytest tests/test_api.py -q -k extends`
Expected: PASS. Greedy MMR over the same 50-candidate pool is prefix-stable, and this test pins that, so a future pool or rerank change cannot quietly break "Show more".

- [ ] **Step 6: Lint and commit**

Run: `npm run lint`
Expected: no errors.

```bash
git add src/lib/recommendation-request.js src/app/api/recommendations/route.js src/lib/recommendation-client.js tests/recommendation-request.test.js tests/test_api.py
git commit -m "feat(discover): 10 results per page, show-more k and closeness in a tested request builder"
```

---

### Task 4: Discover page — summary, "Why this song?", "Use as seed", closeness, show more

**Files:**
- Modify: `src/app/discover/page.js` (whole file below)
- Modify: `src/app/discover/discovery.css` (append)

**Interfaces:**
- Consumes: `PAGE_SIZE`, `MAX_RESULTS` (Task 3); route body `{ query, seed, filters, closeness, k }`; response `summary`, results `why` and `details`.
- Produces: UI only.

There is no React test harness in this repo, so this task is verified by lint, build and a scripted browser walkthrough (Step 4). Do not add jsdom or a testing library for it.

- [ ] **Step 1: Replace `src/app/discover/page.js`**

```js
'use client';
import './discovery.css';
import { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import Nav from '@/components/Nav';
import { MAX_RESULTS, PAGE_SIZE } from '@/lib/recommendation-request';

const emptyFilters = { vocals: '', genre: '', mood: '', energy: '', tempo_min: '', tempo_max: '' };

export default function Discover() {
  const [query, setQuery] = useState(''); const [seed, setSeed] = useState(null); const [filters, setFilters] = useState(emptyFilters); const [closeness, setCloseness] = useState('balanced');
  const [options, setOptions] = useState(null); const [seedText, setSeedText] = useState(''); const [suggestions, setSuggestions] = useState([]);
  const [results, setResults] = useState([]); const [summary, setSummary] = useState(''); const [mode, setMode] = useState(null); const [hidden, setHidden] = useState(null); const [queryId, setQueryId] = useState(null); const [lastRequest, setLastRequest] = useState(null); const [canShowMore, setCanShowMore] = useState(false); const [error, setError] = useState(''); const [loading, setLoading] = useState(false); const [user, setUser] = useState(null); const [playlists, setPlaylists] = useState([]); const [notice, setNotice] = useState('');
  const lookup = useRef(0);
  useEffect(() => { fetch('/api/auth/session').then((r) => r.json()).then(({ user }) => { setUser(user); if (user) fetch('/api/playlists').then((r) => r.json()).then((d) => setPlaylists(d.playlists || [])); }).catch(() => {}); fetch('/api/filters').then((r) => r.json()).then(setOptions).catch(() => setOptions({ available: false })); }, []);
  useEffect(() => {
    const text = seedText.trim(); const ticket = ++lookup.current;
    if (!text || seed) { setSuggestions([]); return; }
    const timer = setTimeout(() => fetch(`/api/tracks?${new URLSearchParams({ q: text })}`).then((r) => r.json()).then((d) => { if (ticket === lookup.current) setSuggestions(d.tracks || []); }).catch(() => {}), 180);
    return () => clearTimeout(timer);
  }, [seedText, seed]);
  function chooseSeed(track) { setSeed({ providerId: track.track_id, title: track.title, artist: track.artist }); setSeedText(''); setSuggestions([]); }
  function clearSeed() { setSeed(null); setSeedText(''); }
  async function run(body) { setError(''); setNotice(''); setLoading(true); const r = await fetch('/api/recommendations', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); const data = await r.json(); setLoading(false); if (!r.ok) { setResults([]); setSummary(''); setHidden(null); setCanShowMore(false); return setError(data.error); } setResults(data.results); setSummary(data.summary || ''); setMode(data.mode); setHidden(data.hidden || null); setQueryId(data.queryId); setLastRequest(body); setCanShowMore(data.results.length === body.k && body.k < MAX_RESULTS); }
  function search(e) { e.preventDefault(); run({ query, seed, filters, closeness, k: PAGE_SIZE }); }
  function showMore() { run({ ...lastRequest, k: Math.min(lastRequest.k + PAGE_SIZE, MAX_RESULTS) }); }
  function seedFrom(track) { const next = { providerId: track.providerId, title: track.title, artist: track.artist }; setSeed(next); setSeedText(''); setSuggestions([]); window.scrollTo({ top: 0, behavior: 'smooth' }); run({ query, seed: next, filters, closeness, k: PAGE_SIZE }); }
  async function feedback(track, action) { if (!user) { window.location.href = '/login'; return; } const r = await fetch('/api/feedback', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ track, action, queryId }) }); const data = await r.json(); if (!r.ok) return setNotice(data.error); setNotice(action === 'REJECT' ? 'Marked as not for you.' : 'Saved to your listening feedback.'); if (action === 'REJECT') setResults((items) => items.filter((item) => item.providerId !== track.providerId)); }
  async function addToPlaylist(track, playlistId) { if (!playlistId) return; if (!user) { window.location.href = '/login'; return; } const r = await fetch(`/api/playlists/${playlistId}/tracks`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ track }) }); const data = await r.json(); setNotice(r.ok ? 'Added to playlist.' : data.error); }
  const hiddenCount = hidden ? hidden.mismatch + hidden.unknown : 0;
  return <main><Nav /><section className="discover-header"><p className="eyebrow">DISCOVERY STATION</p><h1>What do you want to hear?</h1><p>Start with a feeling—or a song already in your head.</p></section><section className="discovery-shell"><form className="search-panel" onSubmit={search}><div className="search-line"><span aria-hidden="true">⌕</span><input aria-label="Describe music you want to hear" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="upbeat study music without heavy vocals" /><button className="button" disabled={loading}>{loading ? 'Finding…' : 'Discover'}</button></div>
    <div className="seed-row"><label>Seed song<div className="seed-picker">{seed ? <button type="button" className="seed-chip" onClick={clearSeed}>Starting from: {seed.title} — {seed.artist} <span aria-label="Remove seed">×</span></button> : <input value={seedText} onChange={(e) => setSeedText(e.target.value)} placeholder="Search the catalog for a song to begin with" aria-autocomplete="list" />}{suggestions.length > 0 && <ul className="seed-suggestions" role="listbox">{suggestions.map((t) => <li key={t.track_id}><button type="button" role="option" onClick={() => chooseSeed(t)}>{t.title} <span>— {t.artist}</span></button></li>)}</ul>}</div></label>{seed && query.trim() && <label className="closeness">How close to the seed?<select value={closeness} onChange={(e) => setCloseness(e.target.value)}><option value="close">Very close</option><option value="balanced">Balanced</option><option value="loose">Explore further</option></select></label>}</div>
    <FilterRow options={options} filters={filters} setFilters={setFilters} /></form>
    {error && <p className="form-error" role="alert">{error}</p>}{notice && <p className="notice" role="status">{notice}</p>}<section className="results-area" aria-live="polite">{!loading && !results.length && !error && <div className="empty-state"><span>♫</span><h2>Your next turn starts here.</h2><p>Give us a mood, a moment, or a seed song. Results will show what the recommendation service returns.</p></div>}{mode === 'mock' && <p className="mock-note">Development mock results — connect the recommendation service to receive live matches.</p>}{summary && results.length > 0 && <p className="results-summary">{summary}</p>}{hiddenCount > 0 && <p className="mock-note">Filters hid {hidden.mismatch} song{hidden.mismatch === 1 ? '' : 's'} that did not match{hidden.unknown ? ` and ${hidden.unknown} we could not estimate` : ''}.</p>}{loading && <div className="empty-state"><span className="pulse">◌</span><h2>Listening for a direction…</h2></div>}{results.map((track, index) => <TrackResult key={track.providerId || index} track={track} playlists={playlists} onFeedback={feedback} onAdd={addToPlaylist} onSeed={seedFrom} />)}{canShowMore && !loading && <button type="button" className="button small show-more" onClick={showMore}>Show {PAGE_SIZE} more</button>}</section></section></main>;
}

function FilterRow({ options, filters, setFilters }) {
  if (!options) return null;
  if (!options.available) return <p className="filter-note">Filters appear once the recommendation service is connected and track attributes are computed.</p>;
  const set = (key) => (e) => setFilters({ ...filters, [key]: e.target.value });
  const select = (key, label, values) => <select aria-label={label} value={filters[key]} onChange={set(key)}><option value="">{label}: any</option>{values.map((o) => <option key={o.value} value={o.value} disabled={o.count === 0}>{o.value}{o.count !== undefined ? ` (${o.count})` : ''}</option>)}</select>;
  return <div className="filter-row">{select('mood', 'Mood', options.mood)}{select('energy', 'Energy', options.energy)}{select('vocals', 'Vocals', options.vocals)}{select('genre', 'Genre', options.genre)}<input type="number" aria-label="Minimum tempo (BPM)" min={options.tempo.min} max={options.tempo.max} value={filters.tempo_min} onChange={set('tempo_min')} placeholder="BPM min" /><input type="number" aria-label="Maximum tempo (BPM)" min={options.tempo.min} max={options.tempo.max} value={filters.tempo_max} onChange={set('tempo_max')} placeholder="BPM max" />{Object.values(filters).some(Boolean) && <button type="button" className="text-button filter-clear" onClick={() => setFilters(emptyFilters)}>Clear filters</button>}</div>;
}

function TrackResult({ track, playlists, onFeedback, onAdd, onSeed }) { const [playing, setPlaying] = useState(false); return <article className="track-row"><div className="cover">{track.coverArtUrl ? <img src={track.coverArtUrl} alt={`Cover art for ${track.title}`} /> : <span aria-hidden="true">{track.title.slice(0, 1)}</span>}</div><div className="track-main"><p className="track-title">{track.title}</p><p>{track.artist}{track.album ? ` · ${track.album}` : ''}</p><p className="match-reason">{track.why}</p>{track.details?.length > 0 && <details className="why-details"><summary>Why this song?</summary><ul>{track.details.map((line) => <li key={line}>{line}</li>)}</ul></details>}{track.license && <p className="track-license">{track.license}</p>}</div><div className="track-actions">{track.previewUrl && <button className="icon-button" aria-label={`${playing ? 'Pause' : 'Play'} preview of ${track.title}`} onClick={() => setPlaying(!playing)}>{playing ? 'Ⅱ' : '▶'}{playing && <audio autoPlay src={track.previewUrl} onEnded={() => setPlaying(false)} />}</button>} {track.providerUrl && <a className="icon-button" href={track.providerUrl} target="_blank" rel="noreferrer" aria-label={`Open ${track.title} on its music provider`} onClick={() => onFeedback(track, 'OPEN')}>↗</a>}{track.providerId && !String(track.providerId).startsWith('mock-') && <button type="button" className="text-button seed-button" onClick={() => onSeed(track)}>Use as seed</button>}<button className="save-button" onClick={() => onFeedback(track, 'SAVE')}>Save</button><button className="reject-button" onClick={() => onFeedback(track, 'REJECT')} aria-label={`Reject ${track.title}`}>×</button>{playlists.length > 0 ? <select aria-label={`Add ${track.title} to playlist`} defaultValue="" onChange={(e) => { onAdd(track, e.target.value); e.target.value = ''; }}><option value="">Add to playlist</option>{playlists.map((p) => <option key={p.id} value={p.id}>{p.title}</option>)}</select> : <Link className="playlist-link" href="/playlists">+ playlist</Link>}</div></article>; }
```

Compared with the current file, the changes are: the closeness/summary/lastRequest/canShowMore state, `run`, `showMore`, `seedFrom`, the closeness `<label>`, `results-summary` (replacing the blend `mock-note`), the "Show more" button, and the `details` and "Use as seed" elements in `TrackResult`. Feedback, playlist, auth and filter code is byte-for-byte unchanged; those parts are teammates' areas.

- [ ] **Step 2: Append styles to `src/app/discover/discovery.css`**

```css
.results-summary {
  font: 0.7rem 'DM Mono', monospace;
  color: var(--lime);
  margin: 0 0 1rem;
  line-height: 1.6;
}

.why-details {
  margin-top: 0.35rem;
  font-size: 0.72rem;
  color: var(--muted);
}

.why-details summary {
  cursor: pointer;
  color: #b7bdb6;
  width: fit-content;
}

.why-details ul {
  margin: 0.4rem 0 0;
  padding-left: 1rem;
  line-height: 1.6;
}

.seed-button {
  font-size: 0.72rem;
  color: var(--lime);
}

/* .seed-row label sets flex: 1; the closeness label must not stretch. */
.seed-row .closeness {
  flex: 0 0 auto;
}

.closeness select {
  background: transparent;
  border: 1px solid var(--line);
  border-radius: 999px;
  color: var(--paper);
  padding: 0.6rem 0.8rem;
  font-size: 0.72rem;
}

.closeness select option {
  color: var(--ink);
}

.show-more {
  display: flex;
  margin: 1.6rem auto 0;
}
```

- [ ] **Step 3: Lint, test and build**

Run: `npm run lint && npm test && npm run build`
Expected: lint clean, `pass 9`, and the build succeeds. The build compiles `/discover` and `/api/recommendations` with no errors.

- [ ] **Step 4: Walk through it in the browser**

With the API on :8000 (`INDEX_DIR=.index-fma-small HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run uvicorn api.app:app --port 8000`) and `npm run dev -- --port 3001`, open http://localhost:3001/discover and check each item:

1. "calm piano at night" → 10 results. A lime summary line reads `Ranked by how closely each song sounds like "calm piano at night"`, followed by ` · all 10: …` only if something truly is common. No why line starts with `Matches "calm"` when the summary already says it.
2. "Why this song?" on any row expands to the `details` lines.
3. "Show 10 more" → 20 results, with the first 10 unchanged. Clicking it until 50 hides the button.
4. "Use as seed" on result #3 → the seed chip shows that track, a closeness select appears (the query is still set), and the summary starts `The 200 songs that sound closest to …`.
5. Switch closeness to "Very close" and press Discover → the summary says `The 50 songs…`.
6. Clear the query and press Discover → mode similar; the summary starts `Ranked by how close each song sounds to …`, and the closeness select is hidden.
7. Energy = high with "dark" → the summary ends `all 10: high energy (measured)`, and no line repeats it.

Save a screenshot of items 1, 4 and 7 for the PR description (the scratchpad, not the repo).

- [ ] **Step 5: Commit**

```bash
git add src/app/discover/page.js src/app/discover/discovery.css
git commit -m "feat(discover): list summary, why-this-song details, use-as-seed, closeness and show more"
```

---

### Task 5: Real-index verification and status docs

**Files:**
- Modify: `recommendation_engine/PLAN.md` (P0 status table)
- Modify: `recommendation_engine/README.md` ("One short reason per result" section)
- Measurement script: scratchpad only, **not committed**

- [ ] **Step 1: Measure on the live API**

With the API running on the full index (Task 4 Step 4 command), save this to the session scratchpad as `measure_why.py` and run it with `uv run --frozen --offline python <scratchpad>/measure_why.py`:

```python
"""Why-line repetition, blend closeness to the seed, and latency on the live API."""
import json
import statistics
import urllib.request

API = "http://127.0.0.1:8000"
QUERIES = ["calm piano at night", "dark", "hip hop with rap vocals", "sad acoustic guitar",
           "fast music", "upbeat happy pop", "aggressive heavy metal", "dreamy ambient synths",
           "jazz", "late-night beats without heavy vocals"]


def post(body):
    req = urllib.request.Request(f"{API}/recommendations", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def repeated(results):
    lines = [set(r["why"].split(" · ")) for r in results]
    return len(lines) > 1 and bool(set.intersection(*lines))


answers, elapsed = [], []
seeds = [post({"query": q, "k": 1})["results"][0]["providerId"] for q in QUERIES[:5]]
for q in QUERIES:
    answers.append(("search", post({"query": q, "k": 10})))
    answers.append(("search+energy", post({"query": q, "k": 10, "filters": {"energy": "high"}})))
for s in seeds:
    answers.append(("similar", post({"seed": {"providerId": s}, "k": 10})))
worst_seed_ranks = []
for s in seeds:
    for q in QUERIES[5:]:
        body = post({"query": q, "seed": {"providerId": s}, "k": 10})
        answers.append(("blend", body))
        worst_seed_ranks.append(max(r["evidence"]["match"]["seed_rank"] for r in body["results"]))
for mode in ("search", "search+energy", "similar", "blend"):
    lists = [a for m, a in answers if m == mode]
    print(f"{mode:14s} lists={len(lists):3d} repeating-a-clause={sum(repeated(a['results']) for a in lists)}")
elapsed = sorted(a["elapsedMs"] for _, a in answers)
print("blend worst seed rank in top 10: median", statistics.median(worst_seed_ranks),
      "max", max(worst_seed_ranks))
print("latency ms: median", statistics.median(elapsed), "p95", elapsed[int(0.95 * len(elapsed)) - 1],
      "max", elapsed[-1])
print("example summary:", answers[0][1]["summary"])
print("example line:", answers[0][1]["results"][0]["why"])
```

Expected:
- `repeating-a-clause=0` for every mode.
- Blend worst seed rank max ≤ 200 (the baseline median was 1,421).
- p95 latency < 2000 ms (design target: 10 results in under 2 s).

If any list repeats a clause, print its `why` lines and fix the cause in Task 2's `_facts`; do not special-case the test.

- [ ] **Step 2: Update `recommendation_engine/PLAN.md` P0 status**

Replace the "Short evidence-based reason per result" row with the following. Substitute the numbers Step 1 printed (`<N>` = the total number of lists, `<p95>` = the p95 latency), and use real numbers only:

```markdown
| Short evidence-based reason per result | done | `why` built only from the match, applied filters and labelled estimates; a list `summary` states once what every result shares, so on FMA-small 0 of <N> lists (search, filtered, similar, blend) repeat a clause on every line; `details` gives the full wording |
```

Directly below the "Similar songs from a seed" row, add:

```markdown
| Mood + seed combined | done | the seed's 200 nearest tracks (page: 50 / 200 / 800) ranked by the words; every result stays in the seed's neighbourhood (a catalog-wide z-score sum had a median worst seed rank of 1,421 of 7,992); p95 <p95> ms |
```

- [ ] **Step 3: Update `recommendation_engine/README.md`**

Replace the "**One short reason per result.**" paragraph and its example table with:

```markdown
**Reasons for a list, not just a result.** `list_reasons(evidences)` returns a `summary` that
says what the list was ranked on, plus every fact *all* results share ("all 10: high energy
(measured)"), and one line per result that keeps its rank and what sets it apart. Each line
leads with the strongest true statement (a filter that kept it, a search word the tagger
agrees with, or what it shares with the seed), then its similarity rank, "chosen for variety"
when the rerank moved it up, then its own known attributes. `short_reason(evidence)` is the
same wording for a single result.

| Situation | Summary | Line |
| --- | --- | --- |
| mood search | `Ranked by how closely each song sounds like "calm piano at night"` | `Matches "calm" in your search (model estimate) · #1 of 7,993 by sound · estimated instrumental, ambient · low energy for this catalog (measured)` |
| filter on every result | `… · all 10: high energy (measured)` | `#2 of 1,964 by sound · estimated vocal, hip hop, energetic · 112 BPM (measured)` |
| seed + words | `The 200 songs that sound closest to Machines and Muscles, ranked by how closely each sounds like "sad acoustic guitar"` | `Matches "sad" in your search (model estimate) · #1 for your words, #37 closest to the seed · …` |
```

Fill the table's example lines from real output of Step 1 or the browser; do not invent them.

- [ ] **Step 4: Full verification**

Run each and read the output:

```bash
HF_HUB_OFFLINE=1 uv run --frozen --offline pytest -q
npm test && npm run lint && npm run build
git diff --check origin/main...HEAD
git log --oneline origin/main..HEAD
git diff origin/main...HEAD --stat
```

Expected: pytest all pass (≥ 270 + the new tests), `pass 9`, lint/build clean, and no whitespace errors. The stat must show no files under `src/app/api/auth`, `src/app/api/playlists`, `src/app/api/feedback`, `src/lib/auth.js`, `src/lib/playlist-access.js`, `prisma/`, or any `intents.py`.

- [ ] **Step 5: Commit**

```bash
git add recommendation_engine/PLAN.md recommendation_engine/README.md
git commit -m "docs: mood + seed combined and list-aware reasons, measured on FMA-small"
```

- [ ] **Step 6: Report and ask before publishing**

Report to the user: the test counts, the Step 1 numbers, the screenshots, and anything unverified. Listener grading of the results is still pending; this plan does not grade quality by ear. Then ask whether to push `feature/mood-seed-why` and open a draft PR stacked on the integration PR. Do not push without a yes.

---

## Out of scope (recorded so nobody re-plans it here)

- Activity words ("gym music" → high energy): a teammate's work. This branch only changes how reasons are worded. When the teammate's inferred-filter evidence arrives as `filters_passed` entries, `_facts` words it like any other filter, with no change needed here.
- Cross-query "hub" tracks (one track in 7 of 12 mood top-5s on the 800-track sample): a ranking-quality problem; measure on FMA-small before planning a fix.
- Listener grading (10 mood queries + 20 seeds), pgvector, auth/playlists/playback, the demo video.

---

## Addendum (2026-10-30, after the Task 4 walkthrough) — execute Tasks 6 and 7 before Task 5

**Why.** The user checked the page: the why lines still read alike ("Matches "calm" … estimated instrumental, ambient") and do not say *why the audio matched*. They also could not tell whether the filters worked. Measured on the full index:

- **Filters work.** 5 filter combinations × 10 results each, all on "calm piano at night": 0 violations. Hidden counts were plausible: Energy high hid 6,029; mood sad hid 3,666 mismatches plus 3,216 unknown. The problem is visibility: once a filter is common to every result it moves into the summary, so the rows never show it.
- **The audio model can say which of the user's words each song matched, and the answer differs per song.** Each content word of the query was embedded alone and ranked against the catalog. For "calm piano at night", "Escape" is top 0.9% for "piano" but top 19% for "calm"; "Old Ally" is top 6% for "piano" and top 43% for "calm". For "dark electronic with heavy bass", "Summon" is top 8% for "electronic" and top 5% for "heavy bass", but top 55% for "dark". This is the same model and the same cosine that ranked the list, so it is evidence of *why*, not an invented label.
- **Tempo has double-time errors.** About 16% of low-energy/ambient tracks measure ≥ 140 BPM, and beat clarity does not predict it (13-22% across every clarity band). Fixing it means re-running the tempo analysis; that is out of scope here, so it is recorded for the user. This task does not hide or alter BPM values.

### Task 6: Say which words the audio matched, and make seed comparisons numeric

**Files:**
- Modify: `recommendation_engine/evidence.py`
- Modify: `api/service.py` (`recommend`: attach sound-match evidence to the picked results, search and blend modes)
- Test: `tests/test_evidence.py`, `tests/test_service.py`, `tests/test_api.py` (update every pinned string the wording change moves)

**Interfaces:**
- `evidence.SOUND_KIND = "clap-text-audio"`, `evidence.MAX_SOUND_TERMS = 4`, `evidence.STOPWORDS: frozenset[str]` containing exactly: a, an, the, and, or, with, for, of, to, in, on, at, my, me, some, something, that, this, is, it, like, music, song, songs, track, tracks, playlist, vibe, vibes.
- `evidence.search_terms(query: str) -> list[str]`: lowercase words matching `[a-z&]+` (fold "hip hop"/"hip-hop" to "hip hop", as `query_terms` does). Drop stopwords, negation words, and any word within `NEGATION_WINDOW` after a negation (reuse `NEGATIONS`). De-duplicate and keep order, then cut to `MAX_SOUND_TERMS`. Return `[]` when fewer than 2 terms remain, because one term just repeats the query.
- `evidence.sound_match(catalog, term_vectors: dict[str, np.ndarray], track_ids: list[str]) -> dict[str, dict]`: for each track id, `{"kind": SOUND_KIND, "terms": [{"term": str, "top_percent": float}, ...]}`, sorted by `top_percent` ascending (best first; ties keep `term_vectors` order). Compute `top_percent` = 100 × (catalog tracks with a strictly higher cosine for that term) / len(catalog), rounded to 1 decimal, using `cosine_scores(vector, catalog.vectors)`.
- Results gain `evidence["sound_match"]` in search and blend modes when `search_terms(query)` is non-empty. `Recommender.recommend` encodes each term with `self.encode` once per request, only for the final `k` picked results, after the rerank and before `list_reasons`.
- `shared_with_seed`: measured `energy` becomes `{"band": str, "percentile": float, "seed_percentile": float}` (it used to be the bare band string); `tempo_bpm` stays `[seed_bpm, result_bpm]`.

**Wording (in `_facts` / `_render` / `summarize`):**
- New fact group `"sound"`: one fact per term. It renders first in a line, before the lead, as one clause: `Audio model: sounds like "piano" (top 1% of songs), "night" (top 15%), "calm" (top 19%)`. The percentage is `max(1, math.ceil(top_percent))`, so it never overclaims. Only the first term carries "of songs". `summarize` adds a line `Audio match by word: "piano" top 1% · "night" top 15% · "calm" top 19%` after the `Why:` line.
- Own energy fact: `low energy for this catalog` → `low energy (12th percentile)`, using percentile × 100 rounded with a correct ordinal suffix (1st, 2nd, 3rd, 4th, 11th, 12th, 13th, 21st, 22nd, 23rd, 100th). `summarize`'s `Measured:` line uses the same text.
- Shared tempo fact: `similar tempo` → `similar tempo (124 vs seed 120 BPM)`, result BPM first.
- Shared energy fact: `both low energy` → `both low energy (12th vs seed 15th percentile)`.
- Everything else (filters, query agreement, estimates, anchors, summary context) is unchanged.

**Tests (concrete; 4-track fixture a=[1,0,0,0], b=[0,1,0,0], c=[.707,.707,0,0], d=[-1,0,0,0]):**
- `search_terms`:
  - "calm piano at night" → ["calm", "piano", "night"]
  - "calm calm piano" → ["calm", "piano"]
  - "music without heavy vocals" → []
  - "jazz" → []
  - "sad acoustic guitar songs for a rainy day" → ["sad", "acoustic", "guitar", "rainy"]
  - "dark hip-hop beats" → ["dark", "hip hop", "beats"]
- `sound_match(catalog, {"x": [1,0,0,0], "y": [0,1,0,0]}, ["a", "c"])`:
  - a → terms [x 0.0, y 50.0]. For y, b scores 1 and c 0.707 are strictly higher than a's 0, so 2 of 4 = 50.0.
  - c → [x 25.0, y 25.0], in that order (tie keeps input order).
- `short_reason` with `sound_match` terms [piano 0.4, calm 18.6] and no other evidence except the query match → `Audio model: sounds like "piano" (top 1% of songs), "calm" (top 19%) · #1 of 4 for "q"`.
- Ordinal energy text for percentiles 0.01, 0.02, 0.03, 0.11, 0.12, 0.13, 0.21, 0.5 and 1.0 → 1st, 2nd, 3rd, 11th, 12th, 13th, 21st, 50th, 100th.
- Seed wording: `explained_similar(catalog, "a", attributes=ATTRS, k=2)`, result b → `Both calm (model estimates), similar tempo (124 vs seed 120 BPM) · #2 of 3 closest in sound to Title a · estimated instrumental · medium energy (50th percentile) (measured)`.
- Service: `recommend(query="toward a and b", k=2)` with the API tests' `StubEncoder`. "toward a" encodes to a's direction and any other text to b's; `search_terms("toward a and b")` = ["toward", "b"]. Every result gets `evidence["sound_match"]["terms"]`, with 2 entries whose percentages match a hand computation. `recommend(seed_id="a")` (no query) results have no `sound_match`.
- `list_reasons`: a list whose sound facts differ per result keeps them on each line, never in the summary. Add a parametrized case to `test_no_clause_repeats_on_every_line`.
- Update every existing test whose pinned string moves (energy, shared tempo/energy). Change only the moved substring; keep each test's intent. Expect about 11 assertions.
- Honesty: a track without `sound_match` evidence never mentions "Audio model".

**Steps:** TDD as usual. Write the failing tests and run them (RED). Implement. Update the pinned strings. Run the full suite (GREEN). Run `git diff --check`. Commit with `feat(evidence): name the words the audio matched and compare seed tempo/energy in numbers`.

### Task 7: Show each song's attributes as chips so filters are visible

**Files:**
- Modify: `src/app/discover/page.js` (`TrackResult` only)
- Modify: `src/app/discover/discovery.css` (append)
- Create: `src/lib/track-chips.js` (pure function) and test `tests/track-chips.test.js`

**Interfaces:**
- `trackChips(evidence) -> Array<{ key: string, label: string, matched: boolean }>`. Order: genre, vocals, each mood, tempo, energy, built from `evidence.estimates` and `evidence.measured`. Labels:
  - genre: `rock (est.)`
  - vocals: `instrumental (est.)`
  - mood: `calm (est.)`, one chip each
  - tempo: `136 BPM`
  - energy: `low energy · 12th pct`
- `matched` is true when `evidence.filters_passed` has an entry for that attribute (tempo → `tempo`, energy → `energy`, a mood chip only when its value equals the filter value). Missing attributes produce no chip. Nothing is invented.
- `TrackResult` renders `<ul className="track-chips">` with `<li className={matched ? 'chip matched' : 'chip'}>` under the why line. Matched chips get the lime border and a `title="Passed your filter"`.

**Tests (`node --test`):**
- A full evidence object yields the chips in order, with the exact labels.
- `filters_passed` for energy and mood=calm marks exactly those chips as matched.
- Empty evidence → `[]`.
- A track with no tempo has no tempo chip.

**Steps:** write the failing JS tests and run `npm test` (RED). Implement. Run `npm test && npm run lint` (GREEN). Do not run `npm run build`. Commit with `feat(discover): attribute chips per result, highlighted when they passed a filter`.
