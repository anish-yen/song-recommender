"""Evidence-based reasons for each recommendation.

Evidence is structured data, not prose, so the wording a frontend shows can never
drift from what was measured. ``short_reason`` is the one-line wording for a result
list; ``summarize`` is the full version.

Rules, from the project's README:

1. ``match`` is always present and always true: the result's rank and cosine
   similarity against the query or seed.
2. An attribute is a *reason* only when it changed the result: a filter the user
   applied actually kept the track (``filters_passed``), or a measured value
   fitted the query interpretation and raised the track (``boosts``).
3. Agreement is reported as agreement, never as the cause of the ranking:
   ``query_agreement`` when a word in the search names a value the tagger also
   found, ``shared_with_seed`` when a similar song shares the seed's attributes.
   Both come from AST and measurement, not from the CLAP search embedding.
4. Model estimates (vocals, genre, mood; ``kind: ast-audioset``) are worded as
   estimates. Energy (``kind: measured``) is stated as a within-catalog percentile.
   Tempo is stored with the measurements but worded as an approximate beat-tracker
   estimate: on FMA-small about 1 in 6 calm or ambient tracks reads double time.
   Unknown values are omitted, never guessed.
5. Word associations (``sound_match``) score each search word alone with the same
   audio model that ranked the list. They are labelled as associations: the full
   query is one embedding, so they do not add up to its score.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Callable

import numpy as np

from .attributes import ESTIMATE_KIND, LABELS, MEASURED_KIND
from .config import EmbeddingSpace
from .errors import RecommenderError
from .filters import AttributeFilters, FilterOutcome, apply_filters, energy_band
from .hubness import HubAdjustment
from .similarity import Catalog, Recommendation, cosine_scores, search, similar_to

#: Two tempos within this fraction of the seed's count as "similar tempo".
TEMPO_CLOSE = 0.08

#: Search words that name an attribute value: every label, plus a few unambiguous
#: synonyms. Matching is whole-word and case-insensitive; nothing else is parsed.
SYNONYMS: dict[str, tuple[str, str]] = {
    "vocals": ("vocals", "vocal"), "singing": ("vocals", "vocal"),
    "singer": ("vocals", "vocal"), "sung": ("vocals", "vocal"),
    "rapping": ("vocals", "vocal"), "rapper": ("vocals", "vocal"),
    "rap": ("genre", "hip hop"), "hiphop": ("genre", "hip hop"),
    "edm": ("genre", "electronic"), "electronica": ("genre", "electronic"),
    "relaxing": ("mood", "calm"), "relaxed": ("mood", "calm"), "chill": ("mood", "calm"),
    "peaceful": ("mood", "calm"), "gentle": ("mood", "calm"),
    "melancholy": ("mood", "sad"), "melancholic": ("mood", "sad"),
    "cheerful": ("mood", "happy"), "joyful": ("mood", "happy"),
    "exciting": ("mood", "energetic"), "aggressive": ("mood", "angry"),
    "scary": ("mood", "dark"), "eerie": ("mood", "dark"), "spooky": ("mood", "dark"),
}
#: A word within this many words after a negation is skipped: "without heavy
#: vocals" must not claim agreement with vocal tracks.
NEGATIONS = frozenset({"no", "not", "without", "non", "never"})
NEGATION_WINDOW = 3

#: Word associations: each content word of a search, scored alone against every
#: track by the same audio model that ranked the list. They show which words a track
#: leans on; they are associations, not a decomposition of the full-query score.
SOUND_KIND = "clap-text-audio"
MAX_SOUND_TERMS = 4
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "with", "for", "of", "to", "in", "on", "at", "my", "me",
    "some", "something", "that", "this", "is", "it", "like", "music", "song", "songs",
    "track", "tracks", "playlist", "vibe", "vibes",
})


def _vocabulary() -> dict[str, tuple[str, str]]:
    words = {
        label.replace(" ", ""): (attribute, label)
        for attribute in ("vocals", "genre", "mood")
        for label in LABELS[attribute]
    }
    return {**words, **SYNONYMS}


def query_terms(query: str) -> list[dict[str, str]]:
    """Attribute values a search names, in order, skipping negated ones."""
    text = re.sub(r"\bhip[\s-]+hop\b", "hiphop", query.lower())
    words = re.findall(r"[a-z&]+", text)
    vocabulary = _vocabulary()
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for i, word in enumerate(words):
        if word not in vocabulary:
            continue
        if NEGATIONS & set(words[max(0, i - NEGATION_WINDOW) : i]):
            continue
        attribute, value = vocabulary[word]
        if (attribute, value) in seen:
            continue
        seen.add((attribute, value))
        term = "hip hop" if word == "hiphop" else word
        found.append({"term": term, "attribute": attribute, "value": value})
    return found


def search_terms(query: str) -> list[str]:
    """Content words of a search, in order, for word associations.

    Stopwords and negated words are dropped ("without heavy vocals" names nothing to
    match). Fewer than two words would only repeat the query itself, so they give
    ``[]``.
    """
    text = re.sub(r"\bhip[\s-]+hop\b", "hiphop", query.lower())
    words = re.findall(r"[a-z&]+", text)
    terms: list[str] = []
    for i, word in enumerate(words):
        if word in STOPWORDS or word in NEGATIONS:
            continue
        if NEGATIONS & set(words[max(0, i - NEGATION_WINDOW) : i]):
            continue
        term = "hip hop" if word == "hiphop" else word
        if term not in terms:
            terms.append(term)
    terms = terms[:MAX_SOUND_TERMS]
    return terms if len(terms) >= 2 else []


def sound_match(
    catalog: Catalog,
    term_vectors: dict[str, np.ndarray],
    track_ids: list[str],
) -> dict[str, dict[str, object]]:
    """Each track's standing for each search word alone, as a catalog percentage.

    ``top_percent`` is the share of the catalog scoring strictly higher for that
    word, so 0.0 means no track matches the word better. Terms are listed best
    first; ties keep ``term_vectors`` order.
    """
    n = len(catalog)
    scored = []
    for term, vector in term_vectors.items():
        scores = cosine_scores(vector, catalog.vectors)
        scored.append((term, scores, np.sort(scores)))
    out: dict[str, dict[str, object]] = {}
    for track_id in track_ids:
        i = catalog.position_of(track_id)
        terms = []
        for term, scores, ordered in scored:
            higher = n - int(np.searchsorted(ordered, scores[i], side="right"))
            terms.append({"term": term, "top_percent": round(100.0 * higher / n, 1)})
        terms.sort(key=lambda t: t["top_percent"])
        out[track_id] = {"kind": SOUND_KIND, "terms": terms}
    return out


def _agrees(term: dict[str, str], estimates: dict[str, object]) -> bool:
    if term["attribute"] == "mood":
        return term["value"] in estimates.get("mood", [])
    return estimates.get(term["attribute"]) == term["value"]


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


@dataclasses.dataclass(frozen=True)
class Boost:
    """Raise tracks whose *measured* energy band or tempo fits the search by ``amount``.

    A ranking nudge, never a filter: a track without that measurement is neither
    boosted nor hidden. ``value`` is a band for energy, ``(low, high)`` BPM for tempo.
    """

    attribute: str  # "energy" | "tempo"
    value: str | tuple[float | None, float | None]
    amount: float

    def fits(self, attrs: dict[str, dict[str, object]]) -> object | None:
        """The track's measured value when it fits (a band or a BPM), else ``None``."""
        if self.attribute == "energy":
            percentile = attrs.get("energy", {}).get("value")
            band = None if percentile is None else energy_band(percentile)
            return band if band == self.value else None
        bpm = attrs.get("tempo", {}).get("bpm")
        low, high = self.value
        if bpm is None or (low is not None and bpm < low) or (high is not None and bpm > high):
            return None
        return bpm


@dataclasses.dataclass(frozen=True)
class ExplainedResults:
    results: list[Recommendation]
    #: Tracks a filter hid because their estimate did not match.
    hidden_mismatch: int = 0
    #: Tracks a filter hid because their estimate is unknown.
    hidden_unknown: int = 0
    #: Top-``k`` tracks hidden as weak matches (``min_z`` with ``hide_weak``).
    hidden_weak: int = 0


def track_estimates(attrs: dict[str, dict[str, object]]) -> dict[str, object]:
    """Known model estimates for one track; unknown ones are left out entirely."""
    out: dict[str, object] = {}
    for name in ("vocals", "genre"):
        entry = attrs.get(name)
        if isinstance(entry, dict) and entry.get("label") is not None:
            out[name] = entry["label"]
    mood = attrs.get("mood")
    if isinstance(mood, dict) and mood.get("labels"):
        out["mood"] = list(mood["labels"])
    return out


def track_measurements(attrs: dict[str, dict[str, object]]) -> dict[str, object]:
    """Measured facts for one track."""
    out: dict[str, object] = {}
    tempo = attrs.get("tempo")
    if isinstance(tempo, dict) and tempo.get("bpm") is not None:
        out["tempo_bpm"] = tempo["bpm"]
    energy = attrs.get("energy")
    if isinstance(energy, dict) and energy.get("value") is not None:
        out["energy"] = {"band": energy_band(energy["value"]), "percentile": energy["value"]}
    return out


def shared_with_seed(
    seed: tuple[dict[str, object], dict[str, object]],
    result: tuple[dict[str, object], dict[str, object]],
) -> dict[str, object]:
    """What the seed and the result agree on: agreement, not causation.

    Takes ``(estimates, measurements)`` pairs and returns ``{"estimates": ...,
    "measured": ...}``, dropping an empty half.
    """
    (seed_est, seed_meas), (est, meas) = seed, result
    shared_est: dict[str, object] = {}
    for name in ("vocals", "genre"):
        if name in seed_est and seed_est[name] == est.get(name):
            shared_est[name] = est[name]
    moods = [m for m in est.get("mood", []) if m in seed_est.get("mood", [])]
    if moods:
        shared_est["mood"] = moods
    shared_meas: dict[str, object] = {}
    if "tempo_bpm" in seed_meas and "tempo_bpm" in meas:
        a, b = seed_meas["tempo_bpm"], meas["tempo_bpm"]
        if abs(a - b) <= TEMPO_CLOSE * a:
            shared_meas["tempo_bpm"] = [a, b]
    if ("energy" in seed_meas and "energy" in meas
            and seed_meas["energy"]["band"] == meas["energy"]["band"]):
        shared_meas["energy"] = {**meas["energy"],
                                 "seed_percentile": seed_meas["energy"]["percentile"]}
    shared: dict[str, object] = {}
    if shared_est:
        shared["estimates"] = {"kind": ESTIMATE_KIND, **shared_est}
    if shared_meas:
        shared["measured"] = {"kind": MEASURED_KIND, **shared_meas}
    return shared


def _with_evidence(
    results: list[Recommendation],
    *,
    match: dict[str, object],
    candidates: int,
    attributes: dict[str, dict[str, object]] | None,
    outcome: FilterOutcome | None,
    seed_attrs: tuple[dict[str, object], dict[str, object]] | None = None,
    terms: list[dict[str, str]] | None = None,
    boosts: tuple[Boost, ...] = (),
    catalog: Catalog | None = None,
    hub: HubAdjustment | None = None,
) -> list[Recommendation]:
    explained = []
    for rank, rec in enumerate(results, start=1):
        evidence: dict[str, object] = {
            "match": {**match, "rank": rank, "of": candidates,
                      "similarity": round(rec.similarity, 4)},
        }
        if outcome is not None and outcome.passed.get(rec.track_id):
            evidence["filters_passed"] = list(outcome.passed[rec.track_id])
        if attributes is not None:
            attrs = attributes.get(rec.track_id, {})
            estimates, measurements = track_estimates(attrs), track_measurements(attrs)
            if estimates:
                evidence["estimates"] = {"kind": ESTIMATE_KIND, **estimates}
            if measurements:
                evidence["measured"] = {"kind": MEASURED_KIND, **measurements}
            if seed_attrs is not None:
                shared = shared_with_seed(seed_attrs, (estimates, measurements))
                if shared:
                    evidence["shared_with_seed"] = shared
            agreed = _agreement(terms or [], estimates, evidence.get("filters_passed", []))
            if agreed:
                evidence["query_agreement"] = {"kind": ESTIMATE_KIND, "terms": agreed}
            fitted = [(b, b.fits(attrs)) for b in boosts]
            if any(measured is not None for _, measured in fitted):
                evidence["boosts"] = [
                    {"attribute": b.attribute, "kind": MEASURED_KIND, "measured": measured,
                     "wanted": list(b.value) if b.attribute == "tempo" else b.value,
                     "amount": b.amount}
                    for b, measured in fitted if measured is not None
                ]
        if hub is not None and catalog is not None:
            evidence["hubness"] = hub.evidence(catalog.position_of(rec.track_id))
        explained.append(dataclasses.replace(rec, evidence=evidence))
    return explained


def _filter(
    catalog: Catalog,
    attributes: dict[str, dict[str, object]] | None,
    filters: AttributeFilters,
) -> FilterOutcome | None:
    if not filters.active():
        return None
    if attributes is None:
        raise RecommenderError(
            "attribute filters need attributes; run "
            "'python -m recommendation_engine.attributes' first"
        )
    return apply_filters(catalog.track_ids, attributes, filters)


#: A text search result must score at least this many standard deviations above the
#: catalog's mean cosine for that query, or it is hidden as a weak match: a track
#: that resembles the search no more than a typical track does. Relative, because
#: CLAP's text-to-audio cosines sit at different levels for different queries. A
#: testing guess: on the 11-track starter catalog every evaluation query kept 1-4 of
#: its top 5 (usually 2); 1.5 left 42 of 82 queries with nothing. Unmeasured on FMA,
#: where a top 10 drawn from ~8,000 tracks should rarely come near it.
MIN_MATCH_Z = 1.0


def explained_search(
    catalog: Catalog,
    query_vector: np.ndarray,
    *,
    query_text: str,
    attributes: dict[str, dict[str, object]] | None,
    filters: AttributeFilters = AttributeFilters(),
    k: int = 10,
    query_space: EmbeddingSpace | None = None,
    max_per_artist: int | None = None,
    boosts: tuple[Boost, ...] = (),
    similar_to: str | None = None,
    min_z: float | None = None,
    hide_weak: bool = True,
    hub: HubAdjustment | None = None,
) -> ExplainedResults:
    """Mood search with filters applied before the ``k`` cut, plus evidence.

    The query interpretation (``intents.py``) arrives already applied: ``boosts``
    nudge tracks whose measured energy or tempo fits, and ``similar_to`` names the
    labelled search whose sound was blended into ``query_vector``. Both are
    recorded in the evidence so the reason can say so. With ``min_z``, results
    whose cosine is below ``mean + min_z * std`` of the whole catalog's cosines are
    weak matches: dropped and counted in ``hidden_weak``, or with ``hide_weak=False``
    kept and marked (``match["weak"]``). A boost never rescues one.

    ``hub`` reorders by hub-corrected score (``hubness.py``); each result's
    evidence then records the penalty that was applied.
    """
    outcome = _filter(catalog, attributes, filters)
    excluded = outcome.excluded if outcome else frozenset()
    if attributes is None:
        boosts = ()
    bonus = None
    if boosts:
        bonus = np.array([
            sum(b.amount for b in boosts if b.fits(attributes.get(t, {})) is not None)
            for t in catalog.track_ids
        ], dtype=np.float32)
    results = search(catalog, query_vector, k=k, query_space=query_space,
                     exclude=excluded, max_per_artist=max_per_artist, bonus=bonus,
                     penalty=hub.offsets() if hub else None)
    weak: set[str] = set()
    if min_z is not None and results:
        scores = cosine_scores(query_vector, catalog.vectors)
        spread = float(scores.std())
        if spread > 1e-9:  # every track scores the same: nothing stands out to cut
            floor = float(scores.mean()) + min_z * spread
            weak = {r.track_id for r in results if r.similarity < floor}
    hidden_weak = len(weak) if hide_weak else 0
    if hide_weak:
        results = [r for r in results if r.track_id not in weak]
    match: dict[str, object] = {"kind": "query", "query": query_text}
    if similar_to:
        match["similar_to"] = similar_to
    explained = _with_evidence(
        results, match=match,
        candidates=len(catalog) - len(excluded), attributes=attributes, outcome=outcome,
        terms=query_terms(query_text), boosts=boosts, catalog=catalog, hub=hub,
    )
    for r in explained:
        if r.track_id in weak:
            r.evidence["match"]["weak"] = True
    return ExplainedResults(
        explained,
        hidden_mismatch=len(outcome.mismatched) if outcome else 0,
        hidden_unknown=len(outcome.unknown) if outcome else 0,
        hidden_weak=hidden_weak,
    )


def explained_similar(
    catalog: Catalog,
    track_id: str,
    *,
    attributes: dict[str, dict[str, object]] | None,
    filters: AttributeFilters = AttributeFilters(),
    k: int = 10,
    max_per_artist: int | None = None,
    hub: HubAdjustment | None = None,
    neighbours: Callable[..., list[Recommendation]] = similar_to,
) -> ExplainedResults:
    """Similar songs with filters applied before the ``k`` cut, plus evidence.

    ``neighbours`` does the retrieval: exact NumPy ``similar_to`` by default, or
    ``PgVectorStore.similar_to``, which takes the same arguments and must agree.
    """
    catalog.position_of(track_id)  # unknown seed -> UnknownTrackError before filtering
    outcome = _filter(catalog, attributes, filters)
    excluded = (outcome.excluded if outcome else frozenset()) - {track_id}
    # A pgvector store has no hub penalty; the service refuses that combination.
    adjust = {"penalty": hub.offsets()} if hub else {}
    results = neighbours(catalog, track_id, k=k, exclude=excluded,
                         max_per_artist=max_per_artist, **adjust)
    seed_title = str(catalog.metadata.get(track_id, {}).get("title", track_id))
    seed_attrs = None
    if attributes is not None:
        seed = attributes.get(track_id, {})
        seed_attrs = (track_estimates(seed), track_measurements(seed))
    explained = _with_evidence(
        results,
        match={"kind": "seed", "seed_track_id": track_id, "seed_title": seed_title},
        candidates=len(catalog) - len(excluded) - 1,
        attributes=attributes, outcome=outcome, seed_attrs=seed_attrs,
        catalog=catalog, hub=hub,
    )
    return ExplainedResults(
        explained,
        hidden_mismatch=len(outcome.mismatched - {track_id}) if outcome else 0,
        hidden_unknown=len(outcome.unknown - {track_id}) if outcome else 0,
    )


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
    similar_to: str | None = None,
    seed_hub: HubAdjustment | None = None,
    query_hub: HubAdjustment | None = None,
) -> ExplainedResults:
    """A seed and a search together: the seed picks the neighbourhood, the words rank it.

    The ``neighborhood`` tracks that sound closest to the seed (filters applied, seed
    excluded) are ranked by how closely they match the query. Every result therefore
    sounds like the seed, and among those it is the best match for the words. A
    catalog-wide sum of z-scored cosines let in compromise tracks that matched
    neither (FMA-small: median worst seed rank 1,421 of 7,992 in a top 10).

    ``similar_to`` names the labelled search whose sound ``intents.py`` blended into
    ``query_vector``, as in ``explained_search``. Interpretation boosts are not
    applied here yet.

    Hub correction (``hubness.py``) applies to both steps, so a hub cannot get in
    through whichever step is uncorrected: ``seed_hub`` (audio) picks the
    neighbourhood, ``query_hub`` (text) ranks it. Results then record both penalties.
    """
    hood = explained_similar(catalog, seed_id, attributes=attributes, filters=filters,
                             k=neighborhood, hub=seed_hub)
    near = {r.track_id: r for r in hood.results}
    if not near:
        return ExplainedResults([], hood.hidden_mismatch, hood.hidden_unknown)
    ranked = search(catalog, query_vector, k=min(k, len(near)), query_space=query_space,
                    exclude=frozenset(catalog.track_ids) - near.keys(),
                    max_per_artist=max_per_artist,
                    penalty=query_hub.offsets() if query_hub else None)
    seed_title = str(catalog.metadata.get(seed_id, {}).get("title", seed_id))
    terms = query_terms(query_text)
    explained = []
    for rank, rec in enumerate(ranked, start=1):
        seed_evidence = near[rec.track_id].evidence
        seed_match = seed_evidence["match"]
        evidence = {key: value for key, value in seed_evidence.items()
                    if key not in ("match", "hubness")}
        evidence["match"] = {
            "kind": "blend", "rank": rank, "of": len(near), "query": query_text,
            "similarity": round(rec.similarity, 4),
            "seed_track_id": seed_id, "seed_title": seed_title,
            "seed_rank": seed_match["rank"], "seed_of": seed_match["of"],
            "seed_similarity": seed_match["similarity"],
        }
        if similar_to:
            evidence["match"]["similar_to"] = similar_to
        hub_ev = {}
        if query_hub is not None:
            hub_ev["query"] = query_hub.evidence(catalog.position_of(rec.track_id))
        if "hubness" in seed_evidence:
            hub_ev["seed"] = seed_evidence["hubness"]
        if hub_ev:
            evidence["hubness"] = hub_ev
        agreed = _agreement(terms, evidence.get("estimates", {}),
                            evidence.get("filters_passed", []))
        if agreed:
            evidence["query_agreement"] = {"kind": ESTIMATE_KIND, "terms": agreed}
        explained.append(dataclasses.replace(rec, evidence=evidence))
    return ExplainedResults(explained, hood.hidden_mismatch, hood.hidden_unknown)


# ------------------------------------------------------------------------ wording


def _describe_filter(entry: dict[str, object]) -> str:
    name, value = entry["attribute"], entry["value"]
    if name == "tempo":
        low, high = value
        if low is not None and high is not None:
            span = f"{low:g}-{high:g} BPM"
        elif low is not None:
            span = f"at least {low:g} BPM"
        else:
            span = f"at most {high:g} BPM"
        return f"{span} (beat-tracker estimate ~{entry['bpm']:.0f})"
    if name == "energy":
        return f"{value} energy (measured)"
    if name == "mood":
        return f"{value} mood (model estimate)"
    return f"{value} (model estimate)"


def _describe_estimates(est: dict[str, object]) -> list[str]:
    parts = [est[k] for k in ("vocals", "genre") if k in est]
    if "mood" in est:
        parts.append(", ".join(est["mood"]))
    return parts


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _percentile(value: float) -> str:
    return _ordinal(round(value * 100))


def _describe_energy(energy: dict[str, object]) -> str:
    """Energy is a within-catalog percentile; shared energy compares it to the seed's."""
    if "seed_percentile" in energy:
        return (f"both {energy['band']} energy ({_percentile(energy['percentile'])} vs seed "
                f"{_percentile(energy['seed_percentile'])} percentile)")
    return f"{energy['band']} energy, {_percentile(energy['percentile'])} percentile"


def _describe_tempo(tempo) -> str:
    """Tempo comes from a beat tracker that can read half or double time: approximate."""
    if isinstance(tempo, list):
        seed, result = tempo
        return f"similar tempo (~{result:.0f} vs seed ~{seed:.0f} BPM, beat-tracker estimate)"
    return f"~{tempo:.0f} BPM"


def _describe_measured(meas: dict[str, object]) -> list[str]:
    """Measured facts other than tempo, which is worded as an estimate."""
    return [_describe_energy(meas["energy"])] if "energy" in meas else []


def _describe_words(sound: dict[str, object]) -> list[str]:
    """Word associations, rounded up so a track is never claimed better than it is."""
    return [f"\"{t['term']}\" top {max(1, math.ceil(t['top_percent']))}%"
            for t in sound["terms"]]


def summarize(evidence: dict[str, object]) -> list[str]:
    """Reference wording: measured facts stated plainly, estimates marked as such."""
    match = evidence["match"]
    if match["kind"] == "query":
        why = f"closest sound match to \"{match['query']}\" (rank {match['rank']} of {match['of']})"
    elif match["kind"] == "seed":
        why = f"sounds closest to {match['seed_title']} (rank {match['rank']} of {match['of']})"
    else:
        why = (f"best match for \"{match['query']}\" (rank {match['rank']}) among the "
               f"{match['of']} songs that sound closest to {match['seed_title']} "
               f"(#{match['seed_rank']} closest)")
    if "filters_passed" in evidence:
        why += "; passed your filters: " + ", ".join(
            _describe_filter(e) for e in evidence["filters_passed"]
        )
    lines = [f"Why: {why}"]
    if match.get("weak"):
        lines.append("Weak match: sounds no closer to the search than a typical track")
    if "similar_to" in match:
        lines.append(f"Search read as similar to \"{match['similar_to']}\" "
                     "(the sound of similar searches added to your words)")
    if "boosts" in evidence:
        lines.append(_capitalize(_describe_boosts(evidence["boosts"]))
                     + ", ranked a little higher")
    if "sound_match" in evidence:
        lines.append("Word associations (audio model, each word scored alone; not the "
                     "full-query score): " + " · ".join(_describe_words(evidence["sound_match"])))
    if "query_agreement" in evidence:
        lines.append("Agrees with your search: " + ", ".join(
            _describe_term(t) for t in evidence["query_agreement"]["terms"]
        ) + " (model estimate)")
    shared = evidence.get("shared_with_seed", {})
    parts = []
    if "estimates" in shared:
        parts.append(", ".join(_describe_estimates(shared["estimates"])) + " (model estimates)")
    if _describe_measured(shared.get("measured", {})):
        parts.append(", ".join(_describe_measured(shared["measured"])) + " (measured)")
    if "tempo_bpm" in shared.get("measured", {}):
        parts.append(_describe_tempo(shared["measured"]["tempo_bpm"]))
    if parts:
        lines.append("Shared with seed: " + " · ".join(parts))
    if "estimates" in evidence:
        lines.append("Model estimates: " + " · ".join(_describe_estimates(evidence["estimates"])))
    if _describe_measured(evidence.get("measured", {})):
        lines.append("Measured: " + " · ".join(_describe_measured(evidence["measured"])))
    if "tempo_bpm" in evidence.get("measured", {}):
        lines.append(f"Tempo estimate: {_describe_tempo(evidence['measured']['tempo_bpm'])} "
                     "(beat tracker; can read half or double time)")
    return lines


def _describe_boost(boost: dict[str, object]) -> str:
    if boost["attribute"] == "energy":
        return f"{boost['measured']} energy"
    return f"{boost['measured']:.0f} BPM"


def _describe_boosts(boosts: list[dict[str, object]]) -> str:
    return "fits your search: " + ", ".join(_describe_boost(b) for b in boosts) + " (measured)"


def _describe_term(term: dict[str, str]) -> str:
    if term["term"] == term["value"]:
        return f"\"{term['term']}\""
    return f"\"{term['term']}\" ({term['value']})"


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


@dataclasses.dataclass(frozen=True)
class _Fact:
    """One clause a why line may state. Equal facts read identically."""

    group: str  # "filter" | "boost" | "agree" | "shared_est" | "shared_meas" | "words" | "est" | "meas" | "tempo"
    text: str


def _estimate_values(est: dict[str, object]) -> list[str]:
    return [est[k] for k in ("vocals", "genre") if k in est] + list(est.get("mood", []))


def _facts(evidence: dict[str, object]) -> list[_Fact]:
    """Every clause the evidence supports, one atomic fact each, in display order.

    The lead is the strongest true statement: filters that kept the track and
    measured values that earned an interpretation boost, else search words the
    tagger agrees with, else what a similar song shares with its seed. The track's
    own known attributes follow, minus any the lead already named.
    """
    facts: list[_Fact] = []
    named: set[str] = set()
    for entry in evidence.get("filters_passed", []):
        facts.append(_Fact("filter", _describe_filter(entry)))
        named.add("tempo_bpm" if entry["attribute"] == "tempo" else entry["attribute"])
    for boost in evidence.get("boosts", []):
        facts.append(_Fact("boost", _describe_boost(boost)))
        named.add("tempo_bpm" if boost["attribute"] == "tempo" else boost["attribute"])
    if facts:
        pass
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
            facts.append(_Fact("shared_meas", _describe_tempo(measured["tempo_bpm"])))
            named.add("tempo_bpm")
        if "energy" in measured:
            facts.append(_Fact("shared_meas", _describe_energy(measured["energy"])))
            named.add("energy")
    if "sound_match" in evidence:
        facts += [_Fact("words", text) for text in _describe_words(evidence["sound_match"])]
    est = {k: v for k, v in evidence.get("estimates", {}).items() if k != "kind" and k not in named}
    facts += [_Fact("est", value) for value in _estimate_values(est)]
    meas = {k: v for k, v in evidence.get("measured", {}).items() if k != "kind" and k not in named}
    facts += [_Fact("meas", text) for text in _describe_measured(meas)]
    if "tempo_bpm" in meas:
        facts.append(_Fact("tempo", _describe_tempo(meas["tempo_bpm"])))
    return facts


def _render(facts: list[_Fact], anchor: str | None = None, moved: bool = False) -> list[str]:
    """Clauses in reading order: lead, anchor, word associations, variety note,
    estimates, measurements, tempo estimate."""
    def texts(group: str) -> list[str]:
        return [f.text for f in facts if f.group == group]

    lead = []
    if texts("filter"):
        lead.append(", ".join(texts("filter")))
    if texts("boost"):
        lead.append("fits your search: " + ", ".join(texts("boost")) + " (measured)")
    if texts("agree"):
        lead.append(f"matches {', '.join(texts('agree'))} in your search (model estimate)")
    if texts("shared_est"):
        lead.append("both " + ", ".join(texts("shared_est")) + " (model estimates)")
    lead += texts("shared_meas")
    parts = [", ".join(lead)] if lead else []
    if anchor:
        parts.append(anchor)
    if texts("words"):
        parts.append("word associations (audio model): " + ", ".join(texts("words")))
    if moved:
        parts.append("chosen for variety")
    if texts("est"):
        parts.append("estimated " + ", ".join(texts("est")))
    if texts("meas"):
        parts.append(", ".join(texts("meas")) + " (measured)")
    if texts("tempo"):
        parts.append("tempo " + ", ".join(texts("tempo")) + " (beat-tracker estimate)")
    return parts


def _moved(evidence: dict[str, object]) -> bool:
    """True when the diversity rerank placed this track above closer matches."""
    moved = evidence.get("diversity")
    return bool(moved) and moved["position"] < moved["similarity_rank"]


def _anchor(match: dict[str, object], *, compact: bool = False) -> str:
    """The actual ranking contribution: where the similarity put this track.

    ``compact`` leaves out what a list summary already says (the query, the seed,
    what the query was read as). A weak match is per track, so it is always said.
    """
    rank, of = match["rank"], match["of"]
    read_as = _read_as(match)
    if match["kind"] == "query":
        anchor = (f"#{rank} of {of:,} by sound" if compact
                  else f"#{rank} of {of:,} for \"{match['query']}\"{read_as}")
        return anchor + (" (weak match)" if match.get("weak") else "")
    if match["kind"] == "seed":
        tail = "" if compact else f" to {match['seed_title']}"
        return f"#{rank} of {of:,} closest in sound{tail}"
    if compact:
        return f"#{rank} for your words, #{match['seed_rank']} closest to the seed"
    return (f"#{rank} for \"{match['query']}\"{read_as} among the {of:,} songs "
            f"closest to {match['seed_title']} (#{match['seed_rank']} closest)")


def _read_as(match: dict[str, object]) -> str:
    """The labelled search whose sound ``intents.py`` blended into the query, if any."""
    return f", read as similar to \"{match['similar_to']}\"" if match.get("similar_to") else ""


def _context(match: dict[str, object]) -> str:
    """What every result in a list was ranked on: the opening of its summary."""
    if match["kind"] == "query":
        return f"Ranked by how closely each song sounds like \"{match['query']}\"{_read_as(match)}"
    if match["kind"] == "seed":
        return f"Ranked by how close each song sounds to {match['seed_title']}"
    return (f"The {match['of']:,} songs that sound closest to {match['seed_title']}, "
            f"ranked by how closely each sounds like \"{match['query']}\"{_read_as(match)}")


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
