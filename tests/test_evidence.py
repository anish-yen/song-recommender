"""Filters, evidence, and hand-label agreement over hand-written attributes.

Uses the shared 4-track ``catalog`` fixture. Against the query [1,0,0,0] it ranks
a (1.0) > c (0.707) > b (0.0) > d (-1.0); seeded from ``a`` it ranks c > b > d.
"""

from __future__ import annotations

import numpy as np
import pytest

from recommendation_engine.agreement import compare_with_labels
from recommendation_engine.attributes import ESTIMATE_KIND, MEASURED_KIND
from recommendation_engine.errors import RecommenderError
from recommendation_engine.evidence import (
    Boost,
    explained_blend,
    explained_search,
    explained_similar,
    list_reasons,
    query_terms,
    search_terms,
    short_reason,
    sound_match,
    summarize,
)
from recommendation_engine.filters import AttributeFilters, apply_filters, energy_band

QUERY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def track(vocals, genre, energy, bpm, moods=()):
    return {
        "mood": {"labels": list(moods), "scores": {m: 0.02 for m in moods}},
        "vocals": {"label": vocals, "vocal_score": 0.07 if vocals == "vocal" else 0.002,
                   "top_class": "Singing"},
        "genre": {"label": genre, "score": 0.25 if genre else 0.001, "scores": {}},
        "energy": {"value": energy, "loudness_dbfs": -12.0, "onset_rate": 2.0},
        "tempo": {"bpm": bpm, "pulse_clarity": 0.5 if bpm else 0.1},
    }


ATTRS = {
    "a": track("vocal", "jazz", 0.1, 120.0, ["calm", "sad"]),
    "b": track("instrumental", None, 0.5, 124.0, ["calm"]),
    "c": track(None, "jazz", 0.9, None),
    "d": track("instrumental", "rock", 0.2, 90.0, ["dark"]),
}


def ids(explained):
    return [r.track_id for r in explained.results]


class TestFilters:
    def test_mismatch_outranks_unknown_and_each_is_counted_apart(self):
        outcome = apply_filters(
            "abcd", ATTRS, AttributeFilters(vocals="instrumental", genre="rock")
        )
        assert set(outcome.passed) == {"d"}
        # c: vocals unknown *and* genre mismatch -> a mismatch, not an unknown.
        assert outcome.mismatched == {"a", "c"}
        assert outcome.unknown == {"b"}

    def test_tempo_range_hides_unmeasurable_tempo_as_unknown(self):
        outcome = apply_filters("abcd", ATTRS, AttributeFilters(tempo_min=100, tempo_max=130))
        assert set(outcome.passed) == {"a", "b"}
        assert outcome.mismatched == {"d"}
        assert outcome.unknown == {"c"}
        assert outcome.passed["b"] == [{"attribute": "tempo", "value": [100, 130],
                                        "kind": MEASURED_KIND, "bpm": 124.0}]

    def test_unknown_filter_value_is_rejected_not_silently_empty(self):
        with pytest.raises(ValueError, match="polka"):
            AttributeFilters(genre="polka").validate()

    def test_no_detected_mood_is_unknown_not_a_mismatch(self):
        outcome = apply_filters("abcd", ATTRS, AttributeFilters(mood="calm"))
        assert set(outcome.passed) == {"a", "b"}
        assert outcome.mismatched == {"d"}
        assert outcome.unknown == {"c"}
        assert outcome.passed["b"] == [{"attribute": "mood", "value": "calm",
                                        "kind": ESTIMATE_KIND, "score": 0.02}]

    def test_attribute_without_an_estimator_reports_it(self):
        labels = {"vocals": ["vocal"], "genre": ["jazz"], "mood": []}
        with pytest.raises(ValueError, match="unavailable"):
            AttributeFilters(mood="calm").validate(labels)

    @pytest.mark.parametrize("filters, message", [
        (AttributeFilters(tempo_min=140, tempo_max=120), "exceeds"),
        (AttributeFilters(tempo_max=1000), "between"),
    ])
    def test_impossible_tempo_ranges_are_rejected(self, filters, message):
        with pytest.raises(ValueError, match=message):
            filters.validate()

    @pytest.mark.parametrize("percentile, band", [
        (0.0, "low"), (0.33, "low"), (1 / 3, "medium"), (0.66, "medium"),
        (2 / 3, "high"), (1.0, "high"),
    ])
    def test_energy_bands_are_catalog_thirds(self, percentile, band):
        assert energy_band(percentile) == band


class TestFilterBoundaries:
    @pytest.mark.parametrize("filters, passes", [
        (AttributeFilters(tempo_min=120.0), True),
        (AttributeFilters(tempo_max=120.0), True),
        (AttributeFilters(tempo_min=120.0, tempo_max=120.0), True),
        (AttributeFilters(tempo_min=120.01), False),
        (AttributeFilters(tempo_max=119.99), False),
    ])
    def test_tempo_bounds_are_inclusive(self, filters, passes):
        outcome = apply_filters(["a"], {"a": ATTRS["a"]}, filters)  # a: 120 BPM
        assert ("a" in outcome.passed) is passes

    @pytest.mark.parametrize("bpm", [30.0, 300.0])
    def test_tempo_limits_themselves_are_accepted(self, bpm):
        AttributeFilters(tempo_min=bpm).validate()

    @pytest.mark.parametrize("bpm", [29.99, 300.01])
    def test_tempo_just_outside_the_limits_is_rejected(self, bpm):
        with pytest.raises(ValueError):
            AttributeFilters(tempo_max=bpm).validate()

    @pytest.mark.parametrize("percentile, low, medium", [
        (1 / 3 - 1e-9, True, False), (1 / 3, False, True),
    ])
    def test_energy_band_edges(self, percentile, low, medium):
        attrs = {"x": track("vocal", "jazz", percentile, 100.0)}
        assert ("x" in apply_filters(["x"], attrs, AttributeFilters(energy="low")).passed) is low
        assert ("x" in apply_filters(["x"], attrs, AttributeFilters(energy="medium")).passed) is medium

    def test_mood_filter_passes_any_detected_mood_and_hides_undetected_as_unknown(self):
        outcome = apply_filters(list(ATTRS), ATTRS, AttributeFilters(mood="sad"))
        assert set(outcome.passed) == {"a"}
        assert outcome.unknown == {"c"}
        assert outcome.mismatched == {"b", "d"}


class TestExplainedSearch:
    def test_filters_apply_before_the_k_cut(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS,
                               filters=AttributeFilters(vocals="instrumental"), k=1)
        # a (best match) is vocal and c is unknown; b is the best track that passes.
        assert ids(out) == ["b"]
        assert (out.hidden_mismatch, out.hidden_unknown) == (1, 1)
        assert out.results[0].evidence["match"] == {
            "kind": "query", "query": "q", "rank": 1, "of": 2, "similarity": 0.0,
        }

    def test_only_applied_filters_become_reasons(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS,
                               filters=AttributeFilters(vocals="instrumental"), k=4)
        assert out.results[0].evidence["filters_passed"] == [{
            "attribute": "vocals", "value": "instrumental", "kind": ESTIMATE_KIND,
            "vocal_score": 0.002,
        }]

    def test_without_filters_attributes_are_described_not_given_as_reasons(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4)
        assert ids(out) == ["a", "c", "b", "d"]
        assert all("filters_passed" not in r.evidence for r in out.results)
        c = out.results[1].evidence
        # Unknown vocals, no detected mood, and an unmeasurable tempo are omitted.
        assert c["estimates"] == {"kind": ESTIMATE_KIND, "genre": "jazz"}
        assert c["measured"] == {"kind": MEASURED_KIND,
                                 "energy": {"band": "high", "percentile": 0.9}}

    def test_missing_attributes_degrade_to_the_match_alone(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=None, k=2)
        assert [set(r.evidence) for r in out.results] == [{"match"}, {"match"}]

    def test_filters_without_attributes_are_an_error(self, catalog):
        with pytest.raises(RecommenderError, match="need attributes"):
            explained_search(catalog, QUERY, query_text="q", attributes=None,
                             filters=AttributeFilters(vocals="vocal"))


class TestExplainedSimilar:
    def test_reports_agreement_with_the_seed_by_kind(self, catalog):
        out = explained_similar(catalog, "a", attributes=ATTRS, k=3)
        assert ids(out) == ["c", "b", "d"]
        shared = {r.track_id: r.evidence.get("shared_with_seed") for r in out.results}
        assert shared == {
            "c": {"estimates": {"kind": ESTIMATE_KIND, "genre": "jazz"}},
            # 124 is within 8% of the seed's 120 BPM; 90 is not.
            "b": {"estimates": {"kind": ESTIMATE_KIND, "mood": ["calm"]},
                  "measured": {"kind": MEASURED_KIND, "tempo_bpm": [120.0, 124.0]}},
            "d": {"measured": {"kind": MEASURED_KIND, "energy": {
                "band": "low", "percentile": 0.2, "seed_percentile": 0.1}}},
        }

    def test_seed_failing_a_filter_is_not_counted_as_hidden(self, catalog):
        # Seed a is vocal; the filter would reject it, but it is never a candidate.
        out = explained_similar(catalog, "a", attributes=ATTRS,
                                filters=AttributeFilters(vocals="instrumental"))
        assert ids(out) == ["b", "d"]
        assert (out.hidden_mismatch, out.hidden_unknown) == (0, 1)
        assert out.results[0].evidence["match"]["of"] == 2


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
            "estimated jazz · high energy, 90th percentile (measured)"
        )
        assert summarize(c)[0] == (
            'Why: best match for "q" (rank 1) among the 2 songs that sound closest '
            "to Title d (#2 closest)"
        )


class TestSummary:
    def test_estimates_are_marked_and_measurements_stated(self, catalog):
        out = explained_search(catalog, QUERY, query_text="calm", attributes=ATTRS,
                               filters=AttributeFilters(vocals="instrumental"), k=1)
        assert summarize(out.results[0].evidence) == [
            'Why: closest sound match to "calm" (rank 1 of 2); '
            "passed your filters: instrumental (model estimate)",
            'Agrees with your search: "calm" (model estimate)',
            "Model estimates: instrumental · calm",
            "Measured: medium energy, 50th percentile",
            "Tempo estimate: ~124 BPM (beat tracker; can read half or double time)",
        ]

    def test_tempo_reason_quotes_the_measured_value(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS,
                               filters=AttributeFilters(tempo_min=100, tempo_max=130), k=1)
        assert summarize(out.results[0].evidence)[0].endswith(
            "passed your filters: 100-130 BPM (beat-tracker estimate ~120)"
        )

    def test_shared_with_seed_separates_estimates_from_measurements(self, catalog):
        out = explained_similar(catalog, "a", attributes=ATTRS, k=2)
        assert summarize(out.results[1].evidence)[1] == (
            "Shared with seed: calm (model estimates) · "
            "similar tempo (~124 vs seed ~120 BPM, beat-tracker estimate)"
        )



class TestQueryAgreement:
    def test_terms_include_synonyms_and_multiword_genres(self):
        terms = query_terms("Relaxing hip-hop with a female singer")
        assert [(t["term"], t["attribute"], t["value"]) for t in terms] == [
            ("relaxing", "mood", "calm"), ("hip hop", "genre", "hip hop"),
            ("singer", "vocals", "vocal"),
        ]

    @pytest.mark.parametrize("query", [
        "late-night beats without heavy vocals", "no vocals please", "not sad at all",
    ])
    def test_negated_words_never_count(self, query):
        assert query_terms(query) == []

    def test_only_terms_the_tagger_agrees_with_are_reported(self, catalog):
        out = explained_search(catalog, QUERY, query_text="calm jazz", attributes=ATTRS, k=4)
        agreement = {r.track_id: r.evidence.get("query_agreement") for r in out.results}
        # a: calm and jazz; c: jazz only (no mood); b: calm only; d: neither.
        assert [t["value"] for t in agreement["a"]["terms"]] == ["calm", "jazz"]
        assert [t["value"] for t in agreement["c"]["terms"]] == ["jazz"]
        assert [t["value"] for t in agreement["b"]["terms"]] == ["calm"]
        assert agreement["d"] is None

    def test_a_filter_is_not_repeated_as_agreement(self, catalog):
        out = explained_search(catalog, QUERY, query_text="calm", attributes=ATTRS,
                               filters=AttributeFilters(mood="calm"), k=1)
        assert "query_agreement" not in out.results[0].evidence


class TestShortReason:
    def test_filters_come_first(self, catalog):
        out = explained_search(catalog, QUERY, query_text="calm", attributes=ATTRS,
                               filters=AttributeFilters(vocals="instrumental"), k=1)
        assert short_reason(out.results[0].evidence) == (
            'Instrumental (model estimate) · #1 of 2 for "calm" · '
            'estimated calm · medium energy, 50th percentile (measured) · '
            'tempo ~124 BPM (beat-tracker estimate)'
        )

    def test_query_agreement_next(self, catalog):
        out = explained_search(catalog, QUERY, query_text="relaxing", attributes=ATTRS, k=1)
        assert short_reason(out.results[0].evidence) == (
            'Matches "relaxing" (calm) in your search (model estimate) · #1 of 4 for "relaxing" · '
            'estimated vocal, jazz · low energy, 10th percentile (measured) · '
            'tempo ~120 BPM (beat-tracker estimate)'
        )

    def test_similar_songs_name_what_they_share(self, catalog):
        out = explained_similar(catalog, "a", attributes=ATTRS, k=2)
        assert short_reason(out.results[1].evidence) == (
            "Both calm (model estimates), similar tempo (~124 vs seed ~120 BPM, beat-tracker "
            "estimate) · #2 of 3 closest in sound to Title a · estimated instrumental · "
            "medium energy, 50th percentile (measured)"
        )

    def test_otherwise_only_the_match(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=None, k=1)
        assert short_reason(out.results[0].evidence) == '#1 of 4 for "q"'


class TestWhyIsHonest:
    def test_missing_attributes_are_never_mentioned(self, catalog):
        # c: vocals unknown, no mood, no tempo; only genre and energy are known
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=2)
        assert out.results[1].track_id == "c"
        why = short_reason(out.results[1].evidence)
        assert "jazz" in why and "high energy" in why
        for absent in ("BPM", "tempo", "vocal", "instrumental", "calm", "sad"):
            assert absent not in why

    def test_estimates_and_measurements_are_labelled(self, catalog):
        why = short_reason(explained_search(catalog, QUERY, query_text="q",
                                            attributes=ATTRS, k=1).results[0].evidence)
        assert "estimated vocal, jazz, calm, sad" in why
        assert "low energy, 10th percentile (measured)" in why
        assert "tempo ~120 BPM (beat-tracker estimate)" in why

    def test_each_result_reads_differently(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4)
        whys = [short_reason(r.evidence) for r in out.results]
        assert len(set(whys)) == 4

    def test_variety_note_only_when_moved_up(self, catalog):
        ev = explained_search(catalog, QUERY, query_text="q", attributes=None, k=1).results[0].evidence
        moved = {**ev, "diversity": {"position": 2, "similarity_rank": 3}}
        kept = {**ev, "diversity": {"position": 3, "similarity_rank": 2}}
        assert "chosen for variety" in short_reason(moved)
        assert "chosen for variety" not in short_reason(kept)


VOCAB = {"vocals": ["vocal", "instrumental"], "genre": ["jazz", "rock"],
         "mood": ["calm", "sad", "dark"]}


class TestAgreement:
    def test_counts_agreement_and_keeps_abstentions_apart(self):
        report = compare_with_labels(ATTRS, {
            "a": {"vocals": "vocal", "genre": "rock", "mood": ["calm"], "energy": "low"},
            "c": {"vocals": "vocal", "genre": None, "mood": ["sad"]},
            "d": {"mood": ["calm"]},
        }, vocabulary=VOCAB)
        assert [t for t, *_ in report["vocals"]["agree"]] == ["a"]
        assert [t for t, *_ in report["vocals"]["unknown"]] == ["c"]
        assert report["genre"]["disagree"] == [("a", "rock", "jazz")]
        assert report["energy"]["agree"] == [("a", "low", "low")]
        assert report["mood"] == {
            "agree": [("a", ["calm"], ["calm", "sad"])],
            "disagree": [("d", ["calm"], ["dark"])],
            "unknown": [("c", ["sad"], None)],   # no detected mood is not a miss
        }

    def test_rejects_labels_the_attributes_cannot_contain(self):
        with pytest.raises(ValueError, match="polka"):
            compare_with_labels(ATTRS, {"a": {"genre": "polka"}}, vocabulary=VOCAB)

    def test_rejects_tracks_missing_from_the_index(self):
        with pytest.raises(ValueError, match="ghost"):
            compare_with_labels(ATTRS, {"ghost": {"vocals": "vocal"}})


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
            "low energy, 10th percentile (measured) · tempo ~120 BPM (beat-tracker estimate)",
            "#2 of 2 by sound · estimated instrumental · "
            "medium energy, 50th percentile (measured) · tempo ~124 BPM (beat-tracker estimate)",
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
                                 "estimated calm · medium energy, 50th percentile (measured) · "
                                 "tempo ~124 BPM (beat-tracker estimate)"]

    def test_empty_list(self):
        reasons = list_reasons([])
        assert (reasons.summary, reasons.lines) == ("", [])


def with_words(evidence, *terms):
    return {**evidence, "sound_match": {"kind": "clap-text-audio", "terms": [
        {"term": t, "top_percent": p} for t, p in terms]}}


class TestWordAssociations:
    @pytest.mark.parametrize("query, expected", [
        ("calm piano at night", ["calm", "piano", "night"]),
        ("calm calm piano", ["calm", "piano"]),
        ("music without heavy vocals", []),
        ("jazz", []),
        ("sad acoustic guitar songs for a rainy day", ["sad", "acoustic", "guitar", "rainy"]),
        ("dark hip-hop beats", ["dark", "hip hop", "beats"]),
    ])
    def test_search_terms_are_the_content_words(self, query, expected):
        assert search_terms(query) == expected

    def test_percent_is_the_share_of_the_catalog_scoring_higher(self, catalog):
        out = sound_match(catalog, {"x": QUERY, "y": np.array([0, 1, 0, 0], dtype=np.float32)},
                          ["a", "c"])
        # x: a is best (0 higher); y: b and c beat a's 0.0, d ties it (not higher).
        assert out["a"]["terms"] == [{"term": "x", "top_percent": 0.0},
                                     {"term": "y", "top_percent": 50.0}]
        # c is beaten only by a on x and only by b on y; the tie keeps input order.
        assert out["c"]["terms"] == [{"term": "x", "top_percent": 25.0},
                                     {"term": "y", "top_percent": 25.0}]
        assert out["a"]["kind"] == "clap-text-audio"

    def test_associations_are_labelled_as_such_and_never_overclaim(self, catalog):
        ev = explained_search(catalog, QUERY, query_text="q", attributes=None, k=1).results[0].evidence
        assert short_reason(with_words(ev, ("piano", 0.4), ("calm", 18.6))) == (
            '#1 of 4 for "q" · word associations (audio model): "piano" top 1%, "calm" top 19%')

    def test_details_say_associations_are_not_the_full_query_score(self, catalog):
        ev = explained_search(catalog, QUERY, query_text="q", attributes=None, k=1).results[0].evidence
        assert summarize(with_words(ev, ("piano", 0.4), ("calm", 18.6)))[1] == (
            'Word associations (audio model, each word scored alone; not the full-query '
            'score): "piano" top 1% · "calm" top 19%')

    def test_no_associations_no_mention(self, catalog):
        ev = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=1).results[0].evidence
        assert "audio model" not in short_reason(ev)
        assert not any("Word associations" in line for line in summarize(ev))

    @pytest.mark.parametrize("percentile, text", [
        (0.01, "1st"), (0.02, "2nd"), (0.03, "3rd"), (0.11, "11th"), (0.12, "12th"),
        (0.13, "13th"), (0.21, "21st"), (0.5, "50th"), (1.0, "100th"),
    ])
    def test_energy_percentile_ordinals(self, catalog, percentile, text):
        ev = {"match": {"kind": "query", "query": "q", "rank": 1, "of": 4},
              "measured": {"kind": MEASURED_KIND,
                           "energy": {"band": energy_band(percentile), "percentile": percentile}}}
        assert f", {text} percentile (measured)" in short_reason(ev)

    def test_seed_energy_is_compared_in_numbers(self, catalog):
        d = explained_similar(catalog, "a", attributes=ATTRS, k=3).results[2].evidence
        assert d["match"]["seed_track_id"] == "a"
        assert short_reason(d).startswith("Both low energy (20th vs seed 10th percentile) · #3 of 3")

    def test_per_track_associations_stay_on_their_lines(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=None, k=3)
        evs = [with_words(r.evidence, ("piano", p)) for r, p in zip(out.results, (0.2, 7.0, 30.0))]
        reasons = list_reasons(evs)
        assert "piano" not in reasons.summary
        assert [line.split(" · ")[1] for line in reasons.lines] == [
            'word associations (audio model): "piano" top 1%',
            'word associations (audio model): "piano" top 7%',
            'word associations (audio model): "piano" top 30%']


class TestWeakMatches:
    """Cosines against QUERY: a 1.0, c 0.707, b 0.0, d -1.0; mean 0.177, std 0.770."""

    def test_results_not_clearly_above_the_catalog_mean_are_hidden_and_counted(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4, min_z=0.0)
        assert [r.track_id for r in out.results] == ["a", "c"]  # floor 0.177
        assert out.hidden_weak == 2
        strict = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4, min_z=1.0)
        assert [r.track_id for r in strict.results] == ["a"]  # floor 0.947

    def test_a_boost_never_rescues_a_weak_match(self, catalog):
        out = explained_search(catalog, QUERY, query_text="gym", attributes=ATTRS, k=4,
                               boosts=(Boost("energy", "high", 0.5),), min_z=1.0)
        # c (high energy) would rank first with the boost, but its cosine is below the floor.
        assert [r.track_id for r in out.results] == ["a"]

    def test_when_every_track_scores_the_same_nothing_is_hidden(self, catalog):
        flat = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)  # orthogonal to all four
        out = explained_search(catalog, flat, query_text="q", attributes=ATTRS, k=4, min_z=1.0)
        assert len(out.results) == 4 and out.hidden_weak == 0

    def test_weak_matches_can_be_kept_marked_and_named_in_the_reason(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4,
                               min_z=1.0, hide_weak=False)
        assert [r.track_id for r in out.results] == ["a", "c", "b", "d"]
        assert out.hidden_weak == 0
        assert [bool(r.evidence["match"].get("weak")) for r in out.results] == [
            False, True, True, True]
        assert '#2 of 4 for "q" (weak match)' in short_reason(out.results[1].evidence)
        assert ("Weak match: sounds no closer to the search than a typical track"
                in summarize(out.results[1].evidence))

    def test_off_by_default(self, catalog):
        out = explained_search(catalog, QUERY, query_text="q", attributes=ATTRS, k=4)
        assert len(out.results) == 4 and out.hidden_weak == 0
