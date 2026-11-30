"""The logic behind the HTTP routes, with no HTTP in it.

``Recommender`` holds one loaded catalog, its attribute estimates, one text
encoder, and an optional query interpreter, and answers the three questions the
frontend asks: mood search, similar songs, and the two combined. Everything
ranking-related is delegated to ``recommendation_engine``; this module only reads
the query (``intents.py``), chooses the path, validates the request, and shapes
results for the frontend.
"""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

import numpy as np

from recommendation_engine.attributes import LABELS, load_attributes
from recommendation_engine.diversity import DEFAULT_LAMBDA, DEFAULT_POOL, mmr_rerank
from recommendation_engine.errors import IndexCorruptError, RecommenderError
from recommendation_engine.evidence import (
    MIN_MATCH_Z,
    explained_blend,
    explained_search,
    explained_similar,
    list_reasons,
    search_terms,
    sound_match,
    track_estimates,
    track_measurements,
)
from recommendation_engine.filters import ENERGY_BANDS, TEMPO_LIMITS, AttributeFilters
from recommendation_engine.hubness import (
    DEFAULT_HUB_WEIGHT,
    HubPenalties,
    adjustment,
    load_hubness,
    validate_weight,
)
from recommendation_engine.index import load_index
from recommendation_engine.intents import QueryInterpreter, read_query
from recommendation_engine.similarity import Catalog, similar_to

#: Upper bound on results per request; the design target is 10.
MAX_K = 50
#: Longest query accepted. CLAP's text tower truncates long input anyway, and the
#: frontend already cuts at 400 characters.
MAX_QUERY_CHARS = 400
#: Candidates retrieved per request before the diversity rerank picks ``k``.
CANDIDATE_POOL = DEFAULT_POOL
#: When a query and a seed arrive together, the words rank this many of the seed's
#: nearest tracks. On FMA-small, 200 kept every top-10 result within the seed's 200
#: nearest while reaching a median query rank of 632 (a catalog-wide z-score sum:
#: median worst seed rank 1,421). The page offers 50 / 200 / 800.
SEED_NEIGHBORHOOD = 200
MAX_NEIGHBORHOOD = 2000


@dataclasses.dataclass(frozen=True)
class Ranked:
    """One result: catalog metadata, what it was ranked on, and why."""

    track_id: str
    metadata: dict[str, object]
    score: float
    #: Cosine similarity per path that contributed ("query", "seed").
    similarities: dict[str, float]
    why: str
    evidence: dict[str, object]


@dataclasses.dataclass(frozen=True)
class Answer:
    mode: str  # "search" | "similar" | "blend"
    results: list[Ranked]
    hidden_mismatch: int = 0
    hidden_unknown: int = 0
    #: What the list was ranked on and what every result shares (``list_reasons``).
    summary: str = ""
    hidden_weak: int = 0
    #: What the query was read as (``intents.apply``); empty when nothing was inferred.
    interpreted: list[dict[str, object]] = dataclasses.field(default_factory=list)


def _similarities(mode: str, rec) -> dict[str, float]:
    """Cosine per path that contributed; a blend is ranked on its query cosine."""
    if mode == "blend":
        return {"query": rec.similarity, "seed": rec.evidence["match"]["seed_similarity"]}
    return {("seed" if mode == "similar" else "query"): rec.similarity}


class Recommender:
    """One catalog plus one encoder, shared by every request in the process."""

    def __init__(self, catalog: Catalog, attributes, encoder, *,
                 diversity: float = DEFAULT_LAMBDA,
                 interpreter: QueryInterpreter | None = None,
                 min_match_z: float | None = None,
                 hubness: HubPenalties | None = None,
                 hub_weight: float = DEFAULT_HUB_WEIGHT,
                 neighbours=similar_to, vector_backend: str = "numpy") -> None:
        self.catalog = catalog
        self.attributes = attributes
        self.encoder = encoder
        #: MMR weight on relevance; 1.0 switches the diversity rerank off.
        self.diversity = diversity
        #: Reads situations ("gym") as a sound plus energy and tempo boosts; ``None``
        #: sends every query to CLAP exactly as typed.
        self.interpreter = interpreter
        #: Text-search results this far below the catalog's typical match are hidden
        #: (``evidence.MIN_MATCH_Z``); ``None`` keeps every result.
        self.min_match_z = min_match_z
        #: Per-track hub penalties (``hubness.py``); ``None`` = no correction.
        self.hubness = hubness
        #: 0.5 ranks like CSLS; 0 switches hub correction off.
        self.hub_weight = validate_weight(hub_weight)
        #: Seed-song retrieval: exact NumPy cosine, or ``PgVectorStore.similar_to``.
        self.neighbours = neighbours
        self.vector_backend = vector_backend
        if vector_backend != "numpy" and self._hub("audio") is not None:
            # PgVectorStore orders by plain cosine distance; serving it with audio hub
            # penalties would silently drop the correction for seed songs.
            raise RecommenderError(
                "hub correction for similar songs is not implemented on pgvector; "
                "set HUB_WEIGHT=0 or VECTOR_BACKEND=numpy")
        # Torch modules are not documented as safe for concurrent forward passes;
        # text encoding is ~15 ms, so serialising it costs little.
        self._encode_lock = threading.Lock()

    @classmethod
    def from_index(cls, index_dir, *, device: str = "cpu", interpret: bool = True,
                   hub_weight: float = DEFAULT_HUB_WEIGHT, vector_backend: str = "numpy",
                   pgvector_url: str | None = None) -> "Recommender":
        catalog = load_index(index_dir)
        neighbours = similar_to
        if vector_backend == "pgvector":
            from recommendation_engine.pgvector_store import PgVectorStore

            store = PgVectorStore.from_url(pgvector_url or "", catalog.space)
            store.verify_matches(catalog)  # refuse to serve a stale copy of the index
            neighbours = store.similar_to
        elif vector_backend != "numpy":
            raise RecommenderError(
                f"VECTOR_BACKEND must be 'numpy' or 'pgvector', got {vector_backend!r}")
        try:
            attributes = load_attributes(index_dir, catalog)
        except IndexCorruptError:
            # No (or stale) attributes: search still works, filters are refused,
            # and reasons fall back to the similarity match alone.
            attributes = None
        try:
            hubness = load_hubness(index_dir, catalog)
        except IndexCorruptError:
            # Not built, or built for an older index: rank by plain cosine.
            hubness = None
        from recommendation_engine.embeddings import ClapEncoder

        encoder = ClapEncoder(space=catalog.space, device=device)
        # Builds its vector cache on the first start (~30 s on CPU), then loads it.
        interpreter = (QueryInterpreter.load(encoder.embed_text, catalog.space.describe())
                       if interpret else None)
        recommender = cls(catalog, attributes, encoder, interpreter=interpreter,
                          min_match_z=MIN_MATCH_Z, hubness=hubness, hub_weight=hub_weight,
                          neighbours=neighbours, vector_backend=vector_backend)
        # The first forward pass pays one-off setup (~1.4 s measured on CPU); pay it
        # at startup so the first user's search meets the latency target.
        recommender.encode("warm-up")
        if interpreter is not None:
            interpreter.interpret("warm-up")
        return recommender

    # ------------------------------------------------------------------ lookups

    def track(self, track_id: str) -> dict[str, object]:
        self.catalog.position_of(track_id)  # UnknownTrackError if absent
        meta = dict(self.catalog.metadata[track_id])
        attrs = (self.attributes or {}).get(track_id, {})
        return {
            **meta,
            "estimates": track_estimates(attrs),
            "measured": track_measurements(attrs),
        }

    def audio_file(self, track_id: str) -> Path | None:
        """The clip to serve as a preview, only when its license is recorded."""
        self.catalog.position_of(track_id)  # UnknownTrackError if absent
        meta = self.catalog.metadata[track_id]
        path, license_ = meta.get("audio_path"), meta.get("license")
        if not isinstance(path, str) or not license_ or str(license_).startswith("unknown"):
            return None
        file = Path(path)
        return file if file.is_file() else None

    def find_tracks(self, text: str, *, limit: int = 10) -> list[dict[str, object]]:
        """Seed-picker lookup: case-insensitive match on title or artist."""
        needle = text.strip().casefold()
        if not needle:
            return []
        hits = []
        for track_id in self.catalog.track_ids:
            meta = self.catalog.metadata[track_id]
            title, artist = str(meta.get("title", "")), str(meta.get("artist", ""))
            haystack = f"{title} {artist}".casefold()
            if needle in haystack:
                # Title prefix first, then any title match, then artist-only matches.
                rank = 0 if title.casefold().startswith(needle) else (
                    1 if needle in title.casefold() else 2)
                hits.append((rank, title.casefold(), track_id, title, artist))
        hits.sort()
        return [{"track_id": t, "title": title, "artist": artist}
                for _, _, t, title, artist in hits[:limit]]

    def filter_options(self) -> dict[str, object]:
        """Values a filter can take, with how many catalog tracks carry each."""
        counts: dict[str, dict[str, int]] = {"vocals": {}, "genre": {}, "mood": {}}
        for attrs in (self.attributes or {}).values():
            estimates = track_estimates(attrs)
            for name in ("vocals", "genre"):
                if name in estimates:
                    counts[name][estimates[name]] = counts[name].get(estimates[name], 0) + 1
            for mood in estimates.get("mood", []):
                counts["mood"][mood] = counts["mood"].get(mood, 0) + 1
        available = self.attributes is not None
        return {
            "available": available,
            "vocals": [{"value": v, "count": counts["vocals"].get(v, 0)} for v in LABELS["vocals"]],
            "genre": [{"value": v, "count": counts["genre"].get(v, 0)} for v in LABELS["genre"]],
            "mood": [{"value": v, "count": counts["mood"].get(v, 0)} for v in LABELS["mood"]],
            "energy": [{"value": v} for v in ENERGY_BANDS],
            "tempo": {"min": TEMPO_LIMITS[0], "max": TEMPO_LIMITS[1]},
        }

    # ---------------------------------------------------------------- ranking

    def encode(self, text: str) -> np.ndarray:
        with self._encode_lock:
            return self.encoder.embed_text([text])[0]

    def recommend(
        self,
        *,
        query: str | None = None,
        seed_id: str | None = None,
        filters: AttributeFilters = AttributeFilters(),
        k: int = 10,
        max_per_artist: int | None = None,
        seed_neighborhood: int = SEED_NEIGHBORHOOD,
        infer: bool = True,
        ignore_inferred: tuple[str, ...] = (),
        show_weak: bool = False,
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

        applied = None
        if query:
            query_vector, applied = read_query(
                query, filters, encode=self.encode,
                interpreter=self.interpreter if infer else None,
                ignore=tuple(ignore_inferred), measurable=self.attributes is not None)
        interpreted = applied.interpreted if applied else []

        # Retrieve a pool, then let the diversity rerank choose the final ``k``.
        pool_k = max(k, CANDIDATE_POOL)
        if query and seed_id:
            mode = "blend"
            out = explained_blend(self.catalog, query_vector, seed_id, query_text=query,
                                  attributes=self.attributes, filters=filters, k=pool_k,
                                  neighborhood=seed_neighborhood,
                                  query_space=self.encoder.space, max_per_artist=max_per_artist,
                                  similar_to=applied.similar_to if applied else None,
                                  seed_hub=self._hub("audio"), query_hub=self._hub("text"))
            # The interpreted sound ranks the seed's neighbourhood, but the energy and
            # tempo boosts are not applied to blends yet: say so.
            interpreted = [{**e, "status": "unavailable"}
                           if e["attribute"] in ("energy", "tempo") and e["status"] == "applied"
                           else e for e in interpreted]
        elif seed_id:
            mode = "similar"
            out = explained_similar(self.catalog, seed_id, attributes=self.attributes,
                                    filters=filters, k=pool_k, max_per_artist=max_per_artist,
                                    hub=self._hub("audio"), neighbours=self.neighbours)
        else:
            mode = "search"
            out = explained_search(
                self.catalog, query_vector, query_text=query, attributes=self.attributes,
                filters=filters, k=pool_k, query_space=self.encoder.space,
                max_per_artist=max_per_artist,
                boosts=applied.boosts if applied else (),
                similar_to=applied.similar_to if applied else None,
                min_z=self.min_match_z, hide_weak=False, hub=self._hub("text"),
            )
        pool, hidden_weak = out.results, 0
        if not show_weak:
            # Counted over the top ``k`` a plain ranking would show, not the whole pool.
            hidden_weak = sum(1 for r in pool[:k] if r.evidence["match"].get("weak"))
            pool = [r for r in pool if not r.evidence["match"].get("weak")]
        picked = self._with_word_associations(self._rerank(pool, k), query)
        reasons = list_reasons([r.evidence for r in picked])
        results = [
            Ranked(r.track_id, self.catalog.metadata[r.track_id], r.similarity,
                   _similarities(mode, r), line, r.evidence)
            for r, line in zip(picked, reasons.lines)
        ]
        return Answer(mode, results, out.hidden_mismatch, out.hidden_unknown,
                      summary=reasons.summary, hidden_weak=hidden_weak, interpreted=interpreted)

    def _with_word_associations(self, picked: list, query: str) -> list:
        """Each search word's catalog standing for the returned tracks only.

        Explanation only: it runs after ranking and the rerank and never changes the
        order. Seed-only and one-word searches have nothing to decompose.
        """
        terms = search_terms(query)
        if not terms or not picked:
            return picked
        words = sound_match(self.catalog, {t: self.encode(t) for t in terms},
                            [r.track_id for r in picked])
        return [dataclasses.replace(r, evidence={**r.evidence, "sound_match": words[r.track_id]})
                for r in picked]

    def _hub(self, path: str):
        """Hub correction for one path ("text" = mood search, "audio" = seed)."""
        return adjustment(self.hubness, path, self.hub_weight)

    def _rerank(self, pool: list, k: int) -> list:
        """Pick ``k`` of ``pool`` with MMR; similarity ranks and scores are untouched."""
        picked = mmr_rerank(self.catalog, pool, k=k, lambda_=self.diversity)
        rank_of = {r.track_id: i for i, r in enumerate(pool, start=1)}
        return [
            dataclasses.replace(r, evidence={**r.evidence, "diversity": {
                "method": "mmr", "lambda": self.diversity, "pool": len(pool),
                "similarity_rank": rank_of[r.track_id], "position": position}})
            for position, r in enumerate(picked, start=1)
        ]
