"""Score meanings per mode at the service layer, over the 4-track fixture.

Against the query [1,0,0,0] the catalog ranks a (1.0) > c (0.707) > b (0.0) > d (-1.0).
No model weights are loaded: the encoder is the API tests' stub.
"""

from __future__ import annotations

import numpy as np
import pytest

from api.service import MAX_NEIGHBORHOOD, Recommender
from recommendation_engine.filters import AttributeFilters
from recommendation_engine.similarity import cosine_scores

from .test_api import StubEncoder
from .test_evidence import ATTRS

TOWARD_A = np.array([1, 0, 0, 0], dtype=np.float32)


@pytest.fixture
def rec(catalog):
    return Recommender(catalog, ATTRS, StubEncoder())


def cosines(catalog, vector):
    return dict(zip(catalog.track_ids, cosine_scores(vector, catalog.vectors)))


def test_mood_only_scores_are_query_cosines(rec, catalog):
    answer = rec.recommend(query="toward a", k=4)
    cos = cosines(catalog, TOWARD_A)
    assert answer.mode == "search"
    assert [r.track_id for r in answer.results] == ["a", "c", "b", "d"]
    for r in answer.results:
        assert r.score == pytest.approx(cos[r.track_id])
        assert r.similarities == {"query": pytest.approx(cos[r.track_id])}


def test_seed_only_scores_are_seed_cosines_and_exclude_the_seed(rec, catalog):
    answer = rec.recommend(seed_id="a", k=4)
    cos = cosines(catalog, catalog.vector_of("a"))
    assert answer.mode == "similar"
    assert [r.track_id for r in answer.results] == ["c", "b", "d"]
    for r in answer.results:
        assert r.score == pytest.approx(cos[r.track_id])
        assert r.similarities == {"seed": pytest.approx(cos[r.track_id])}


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


def test_search_results_carry_word_associations(rec):
    """StubEncoder: every text but "toward a" encodes to b's direction, so both words
    ("toward", "b") rank the catalog b > c > a = d."""
    answer = rec.recommend(query="toward a and b", k=4)
    expected = {"b": 0.0, "c": 25.0, "a": 50.0, "d": 50.0}
    for r in answer.results:
        terms = r.evidence["sound_match"]["terms"]
        assert [t["term"] for t in terms] == ["toward", "b"]
        assert all(t["top_percent"] == expected[r.track_id] for t in terms)
        assert "word associations (audio model)" in r.why


def test_seed_only_and_single_word_searches_have_no_word_associations(rec):
    assert all("sound_match" not in r.evidence for r in rec.recommend(seed_id="a").results)
    assert all("sound_match" not in r.evidence for r in rec.recommend(query="toward a").results)


def test_blend_results_carry_word_associations(rec):
    answer = rec.recommend(query="toward a and b", seed_id="a", k=3)
    assert all("sound_match" in r.evidence for r in answer.results)
