"""HTTP contract of the recommendation API, over the hand-checkable 4-track catalog.

Against the query [1,0,0,0] the catalog ranks a (1.0) > c (0.707) > b (0.0) > d (-1.0);
seeded from ``a`` it ranks c > b > d. Attributes are the hand-written ones from
``test_evidence``. No model weights are loaded: the encoder is a stub.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.service as service_module
from api.app import create_app
from api.service import Recommender
from recommendation_engine import diversity

from .conftest import SPACE_4D, make_catalog
from .test_evidence import ATTRS

RESULT_KEYS = {"providerId", "title", "artist", "album", "coverArtUrl", "providerUrl",
               "previewUrl", "source", "license", "why", "details", "score", "similarities", "evidence"}


class StubEncoder:
    """``"toward a"`` encodes to a's direction; any other text to b's."""

    space = SPACE_4D

    def embed_text(self, texts):
        return np.stack([
            np.array([1, 0, 0, 0] if t == "toward a" else [0, 1, 0, 0], dtype=np.float32)
            for t in texts
        ])


@pytest.fixture
def client(catalog):
    with TestClient(create_app(Recommender(catalog, ATTRS, StubEncoder()))) as test_client:
        yield test_client


def ids(response):
    return [r["providerId"] for r in response.json()["results"]]


class TestRecommendationsContract:
    def test_query_returns_ranked_results_in_the_frontend_shape(self, client):
        response = client.post("/recommendations", json={"query": "toward a", "k": 3})
        assert response.status_code == 200
        body = response.json()
        assert body["mode"] == "search"
        assert ids(response) == ["a", "c", "b"]
        assert set(body["results"][0]) == RESULT_KEYS
        assert body["results"][0]["similarities"] == {"query": 1.0}
        assert body["results"][0]["why"]
        assert body["queryId"] and body["elapsedMs"] >= 0

    def test_seed_by_id_excludes_the_seed(self, client):
        response = client.post("/recommendations", json={"seed": {"providerId": "a"}})
        assert response.json()["mode"] == "similar"
        assert ids(response) == ["c", "b", "d"]

    def test_seed_by_exact_title_resolves(self, client):
        response = client.post("/recommendations", json={"seed": {"title": "title a"}})
        assert ids(response) == ["c", "b", "d"]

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
        assert body["summary"].startswith(
            'The 2 songs that sound closest to Title d, ranked by how closely each '
            'sounds like "toward a"')
        assert body["results"][0]["why"].startswith("#1 for your words, #2 closest to the seed")

    def test_details_give_the_full_wording(self, client):
        first = client.post("/recommendations", json={"query": "toward a"}).json()["results"][0]
        assert first["details"][0] == 'Why: closest sound match to "toward a" (rank 1 of 4)'
        assert "Model estimates: vocal · jazz · calm, sad" in first["details"]

    def test_design_doc_routes_carry_a_summary_too(self, client):
        assert client.post("/search", json={"query": "toward a"}).json()["summary"]
        assert client.get("/similar/a").json()["summary"].startswith(
            "Ranked by how close each song sounds to Title a")

    @pytest.mark.parametrize("size", [0, 2001, "many"])
    def test_bad_neighbourhood_is_422(self, client, size):
        response = client.post("/recommendations", json={
            "query": "toward a", "seed": {"providerId": "d"}, "seed_neighborhood": size})
        assert response.status_code == 422

    def test_default_artist_cap_applies(self, catalog):
        crowded = dataclasses.replace(catalog, metadata={
            t: {**m, "artist": "Same Artist"} for t, m in catalog.metadata.items()})
        with TestClient(create_app(Recommender(crowded, ATTRS, StubEncoder()))) as c:
            assert len(c.post("/recommendations", json={"query": "toward a"}).json()["results"]) == 2
            uncapped = c.post("/recommendations", json={"query": "toward a", "max_per_artist": None})
            assert len(uncapped.json()["results"]) == 4

    def test_filters_hide_tracks_and_report_why(self, client):
        response = client.post("/recommendations", json={
            "query": "toward a", "filters": {"vocals": "instrumental", "genre": ""}})
        body = response.json()
        assert ids(response) == ["b", "d"]
        # a is vocal (mismatch); c's vocals estimate is unknown.
        assert body["hidden"] == {"mismatch": 1, "unknown": 1, "weak": 0}
        assert body["summary"].endswith("all 2: instrumental (model estimate)")
        assert all("nstrumental (model estimate)" not in r["why"] for r in body["results"])


class TestDiscoverPagePayload:
    """The exact body ``src/app/discover/page.js`` sends via ``/api/recommendations``.

    HTML selects and number inputs yield strings, so every filter key always arrives,
    "" means "any", and tempo bounds are numeric strings. The picker seed carries all
    three fields. Renaming a key or making ``Filters`` strict would break discovery.
    """

    EMPTY = {"vocals": "", "genre": "", "mood": "", "energy": "",
             "tempo_min": "", "tempo_max": ""}

    def test_all_blank_filters_mean_no_filter(self, client):
        response = client.post("/recommendations",
                                json={"query": "toward a", "seed": None, "filters": self.EMPTY, "k": 5})
        assert response.status_code == 200
        assert ids(response) == ["a", "c", "b", "d"]
        assert response.json()["hidden"] == {"mismatch": 0, "unknown": 0, "weak": 0}

    def test_picker_seed_with_title_and_artist(self, client):
        seed = {"providerId": "a", "title": "Title a", "artist": "Artist One"}
        response = client.post("/recommendations",
                               json={"query": "", "seed": seed, "filters": self.EMPTY, "k": 5})
        assert response.json()["mode"] == "similar"
        assert ids(response) == ["c", "b", "d"]

    def test_tempo_bounds_arrive_as_strings(self, client):
        filters = {**self.EMPTY, "tempo_min": "60", "tempo_max": "200"}
        numeric = {**self.EMPTY, "tempo_min": 60, "tempo_max": 200}
        as_text = client.post("/recommendations", json={"query": "toward a", "filters": filters, "k": 5})
        as_number = client.post("/recommendations", json={"query": "toward a", "filters": numeric, "k": 5})
        assert as_text.status_code == 200
        assert ids(as_text) == ids(as_number)
        assert as_text.json()["hidden"] == as_number.json()["hidden"]


class TestErrors:
    @pytest.mark.parametrize("payload", [
        {},
        {"query": "   "},
        {"query": "toward a", "k": 0},
        {"query": "toward a", "filters": {"vocals": "operatic"}},
        {"query": "toward a", "filters": {"tempo_min": 200, "tempo_max": 100}},
        {"query": "toward a", "filters": {"loudness": "high"}},
        {"query": "x" * 401},
    ])
    def test_bad_requests_are_422(self, client, payload):
        assert client.post("/recommendations", json=payload).status_code == 422

    @pytest.mark.parametrize("seed", [{"providerId": "zzz"}, {"title": "No Such Song"}])
    def test_unknown_seed_is_404(self, client, seed):
        assert client.post("/recommendations", json={"seed": seed}).status_code == 404

    def test_unknown_track_routes_are_404(self, client):
        assert client.get("/similar/zzz").status_code == 404
        assert client.get("/tracks/zzz").status_code == 404
        assert client.get("/audio/zzz").status_code == 404

    def test_missing_index_answers_503_with_the_reason(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INDEX_DIR", str(tmp_path / "absent"))
        with TestClient(create_app()) as c:
            response = c.get("/health")
        assert response.status_code == 503
        assert "build one first" in response.json()["detail"]


class TestDesignDocRoutes:
    def test_search_and_similar_match_the_product_endpoint(self, client):
        assert ids(client.post("/search", json={"query": "toward a", "k": 2})) == ["a", "c"]
        assert ids(client.get("/similar/a", params={"k": 2})) == ["c", "b"]
        filtered = client.get("/similar/a", params={"vocals": "instrumental"})
        assert ids(filtered) == ["b", "d"]

    def test_filter_options_count_catalog_estimates(self, client):
        options = client.get("/filters").json()
        vocals = {o["value"]: o["count"] for o in options["vocals"]}
        assert vocals == {"vocal": 1, "instrumental": 2}
        assert {"value": "jazz", "count": 2} in options["genre"]
        assert options["available"] is True

    def test_track_lookup_prefers_title_prefix_matches(self, client):
        found = client.get("/tracks", params={"q": "title c"}).json()["tracks"]
        assert [t["track_id"] for t in found] == ["c"]
        assert client.get("/tracks", params={"q": "artist one"}).json()["tracks"][0]["track_id"] == "a"

    def test_track_detail_has_estimates_but_no_server_path(self, client):
        info = client.get("/tracks/a").json()
        assert info["estimates"]["genre"] == "jazz"
        assert info["measured"]["tempo_bpm"] == 120.0
        assert "audio_path" not in info


class TestPreviews:
    def test_licensed_audio_is_served_and_linked(self, catalog, tmp_path):
        clip = tmp_path / "a.mp3"
        clip.write_bytes(b"ID3fake")
        metadata = dict(catalog.metadata)
        metadata["a"] = {**metadata["a"], "audio_path": str(clip), "license": "CC BY 4.0"}
        metadata["b"] = {**metadata["b"], "audio_path": str(clip), "license": None}
        rec = Recommender(dataclasses.replace(catalog, metadata=metadata), ATTRS, StubEncoder())
        with TestClient(create_app(rec)) as c:
            results = c.post("/recommendations", json={"query": "toward a", "k": 3}).json()["results"]
            by_id = {r["providerId"]: r for r in results}
            assert by_id["a"]["previewUrl"].endswith("/audio/a")
            assert by_id["b"]["previewUrl"] is None  # no license recorded -> no preview
            served = c.get("/audio/a")
            assert served.status_code == 200
            assert served.content == b"ID3fake"
            assert served.headers["content-type"] == "audio/mpeg"
            assert c.get("/audio/b").status_code == 404


class SpyRerank:
    def __init__(self):
        self.calls = []

    def __call__(self, catalog, ranked, *, k, lambda_):
        self.calls.append({"pool": [r.track_id for r in ranked], "k": k, "lambda": lambda_})
        return diversity.mmr_rerank(catalog, ranked, k=k, lambda_=lambda_)


def wide_catalog(n=12):
    """n tracks fanning away from [1,0,0,0], each by its own artist."""
    return make_catalog([
        (f"t{i:02d}", f"artist-{i}", [np.cos(i * 0.12), np.sin(i * 0.12), 0.0, 0.0])
        for i in range(n)
    ])


class Between:
    """Encodes every text halfway between the first two axes."""

    space = SPACE_4D

    def embed_text(self, texts):
        return np.array([[0.7071, 0.7071, 0.0, 0.0]] * len(texts), dtype=np.float32)


class TestRerankIsWired:
    @pytest.mark.parametrize("payload", [
        {"query": "toward a", "k": 3},
        {"seed": {"providerId": "t00"}, "k": 3},
        {"query": "toward a", "seed": {"providerId": "t05"}, "k": 3},
    ])
    def test_every_mode_reranks_a_pool_larger_than_k(self, monkeypatch, payload):
        spy = SpyRerank()
        monkeypatch.setattr(service_module, "mmr_rerank", spy)
        with TestClient(create_app(Recommender(wide_catalog(), None, StubEncoder()))) as c:
            response = c.post("/recommendations", json=payload)
        assert response.status_code == 200
        assert len(spy.calls) == 1
        assert spy.calls[0]["k"] == 3
        expected_pool = 11 if "seed" in payload else 12  # the seed is never a candidate
        assert len(spy.calls[0]["pool"]) == expected_pool
        assert ids(response)[0] == spy.calls[0]["pool"][0]  # best match stays first

    def test_pool_is_capped_at_the_candidate_pool(self, monkeypatch):
        spy = SpyRerank()
        monkeypatch.setattr(service_module, "mmr_rerank", spy)
        with TestClient(create_app(Recommender(wide_catalog(60), None, StubEncoder()))) as c:
            c.post("/recommendations", json={"query": "toward a", "k": 5, "max_per_artist": None})
        assert len(spy.calls[0]["pool"]) == service_module.CANDIDATE_POOL

    def test_near_copy_gives_way_to_a_distinct_match(self):
        catalog = make_catalog([
            ("a1", "artist-1", [1.0, 0.20, 0.0, 0.0]),
            ("a2", "artist-2", [1.0, 0.19, 0.0, 0.0]),
            ("b1", "artist-3", [0.15, 1.0, 0.0, 0.0]),
            ("f", "artist-4", [0.0, 0.0, 1.0, 0.0]),
        ])
        with TestClient(create_app(Recommender(catalog, None, Between()))) as c:
            body = c.post("/recommendations", json={"query": "x", "k": 3}).json()
        assert [r["providerId"] for r in body["results"]] == ["a1", "b1", "a2"]
        b1 = body["results"][1]
        assert b1["evidence"]["match"]["rank"] == 3          # similarity rank kept
        assert b1["evidence"]["diversity"]["position"] == 2
        assert b1["score"] == pytest.approx(b1["similarities"]["query"], abs=1e-4)

    def test_too_few_candidates_returns_what_exists(self, client):
        response = client.post("/recommendations", json={"query": "toward a", "k": 10})
        assert sorted(ids(response)) == ["a", "b", "c", "d"]
        only_one = client.post("/recommendations", json={
            "query": "toward a", "filters": {"genre": "rock"}, "k": 5})
        assert ids(only_one) == ["d"]

    def test_lambda_one_restores_plain_similarity_order(self):
        rec = Recommender(wide_catalog(), None, StubEncoder(), diversity=1.0)
        with TestClient(create_app(rec)) as c:
            response = c.post("/recommendations",
                              json={"query": "toward a", "k": 5, "max_per_artist": None})
        assert ids(response) == ["t00", "t01", "t02", "t03", "t04"]

    def test_asking_for_more_extends_the_same_list(self):
        """Show more re-asks with a larger k; the first page must not reshuffle."""
        with TestClient(create_app(Recommender(wide_catalog(30), None, Between()))) as c:
            first = ids(c.post("/recommendations", json={"query": "x", "k": 5, "max_per_artist": None}))
            more = ids(c.post("/recommendations", json={"query": "x", "k": 10, "max_per_artist": None}))
        assert more[:5] == first


def satisfies(track_id, filters, attrs):
    from recommendation_engine.filters import AttributeFilters, apply_filters
    return track_id in apply_filters([track_id], attrs, AttributeFilters(**filters)).passed


SEED_D = {"providerId": "d", "title": "Title d", "artist": "Artist Three"}


class TestFiltersThroughTheApi:
    EMPTY = TestDiscoverPagePayload.EMPTY

    @pytest.mark.parametrize("filters", [
        {"mood": "calm"}, {"energy": "low"}, {"tempo_min": "100", "tempo_max": "122"},
        {"mood": "calm", "energy": "medium"},
    ])
    @pytest.mark.parametrize("extra", [
        {"query": "toward a"}, {"seed": SEED_D}, {"query": "toward a", "seed": SEED_D},
    ])
    def test_every_result_satisfies_every_active_filter(self, client, filters, extra):
        payload = {**extra, "filters": {**self.EMPTY, **filters}, "k": 5}
        response = client.post("/recommendations", json=payload)
        assert response.status_code == 200
        numeric = {k: (float(v) if k.startswith("tempo") else v) for k, v in filters.items()}
        results = response.json()["results"]
        assert results, "each case leaves at least one matching track"
        for result in results:
            assert satisfies(result["providerId"], numeric, ATTRS)

    @pytest.mark.parametrize("tempo, status", [("30", 200), ("300", 200), ("29", 422), ("301", 422)])
    def test_tempo_limits_from_the_page(self, client, tempo, status):
        payload = {"query": "toward a", "filters": {**self.EMPTY, "tempo_min": tempo}, "k": 5}
        assert client.post("/recommendations", json=payload).status_code == status

    def test_filters_without_attributes_are_refused(self, catalog):
        with TestClient(create_app(Recommender(catalog, None, StubEncoder()))) as c:
            response = c.post("/recommendations",
                              json={"query": "toward a", "filters": {**self.EMPTY, "mood": "calm"}})
        assert response.status_code == 422
        assert "attributes" in response.json()["detail"]


class StubInterpreter:
    """Reads every search like "workout playlist": high energy, 120-160 BPM, and a
    sound in b's direction."""

    def interpret(self, query):
        from recommendation_engine.intents import Reading

        return Reading("high", (120.0, 160.0), np.array([0, 1, 0, 0], np.float32),
                       "workout playlist")


class TestQueryInterpretation:
    """The added sound points the blended query exactly at c (cosines: c 1.0, a 0.707,
    b 0.707, d -0.707). Energy bands: a low, b medium, c high, d low; tempos a 120,
    b 124, c unknown, d 90.
    """

    @pytest.fixture
    def serve(self, catalog):
        def make(attributes=ATTRS):
            return TestClient(create_app(Recommender(
                catalog, attributes, StubEncoder(), interpreter=StubInterpreter())))
        return make

    def test_a_reading_reorders_hides_nothing_and_says_so(self, serve):
        with serve() as c:
            body = c.post("/recommendations", json={"query": "toward a", "k": 4}).json()
        assert [r["providerId"] for r in body["results"]] == ["c", "a", "b", "d"]
        assert body["hidden"] == {"mismatch": 0, "unknown": 0, "weak": 0}
        assert body["results"][0]["similarities"] == {"query": 1.0}  # boost not in the cosine
        assert {(e["attribute"], e["status"]) for e in body["interpreted"]} == {
            ("energy", "applied"), ("tempo", "applied"), ("sound", "applied")}
        # The reading is shared by the whole list, so it is said once, in the summary.
        assert body["summary"] == (
            'Ranked by how closely each song sounds like "toward a", '
            'read as similar to "workout playlist"')
        assert body["results"][0]["why"] == (
            'Fits your search: high energy (measured) · #1 of 4 by sound · estimated jazz')

    def test_infer_false_sends_the_query_as_typed(self, serve):
        with serve() as c:
            response = c.post("/recommendations",
                              json={"query": "toward a", "infer": False, "k": 4})
        assert ids(response) == ["a", "c", "b", "d"]
        assert response.json()["interpreted"] == []

    def test_removing_one_chip_keeps_the_rest(self, serve):
        with serve() as c:
            body = c.post("/recommendations", json={
                "query": "toward a", "ignore_inferred": ["energy"], "k": 4}).json()
        assert {e["attribute"]: e["status"] for e in body["interpreted"]}["energy"] == "ignored"
        # c's own measured energy may still be listed; it is no longer a reason.
        assert "fits your search" not in body["results"][0]["why"].lower()

    def test_an_explicit_filter_beats_the_reading(self, serve):
        with serve() as c:
            response = c.post("/recommendations", json={
                "query": "toward a", "filters": {"energy": "low"}, "k": 4})
        assert set(ids(response)) == {"a", "d"}
        assert {e["attribute"]: e["status"]
                for e in response.json()["interpreted"]}["energy"] == "overridden"

    def test_a_blend_reports_boosts_as_unavailable_because_it_does_not_apply_them(self, serve):
        with serve() as c:
            body = c.post("/recommendations", json={
                "query": "toward a", "seed": {"providerId": "b"}, "k": 3}).json()
        assert body["mode"] == "blend"
        assert {e["attribute"]: e["status"] for e in body["interpreted"]} == {
            "energy": "unavailable", "tempo": "unavailable", "sound": "applied"}

    def test_unknown_part_to_ignore_is_422(self, serve):
        with serve() as c:
            response = c.post("/recommendations", json={
                "query": "gym", "ignore_inferred": ["mood"]})
        assert response.status_code == 422

    def test_missing_attributes_never_turn_a_search_into_an_error(self, serve):
        with serve(attributes=None) as c:
            response = c.post("/recommendations", json={"query": "toward a", "k": 4})
        assert response.status_code == 200 and len(ids(response)) == 4
        assert {e["attribute"]: e["status"] for e in response.json()["interpreted"]} == {
            "energy": "unavailable", "tempo": "unavailable", "sound": "applied"}

    def test_without_an_interpreter_nothing_is_inferred(self, client):
        response = client.post("/recommendations", json={"query": "music for the gym", "k": 4})
        assert len(ids(response)) == 4 and response.json()["interpreted"] == []


def test_weak_matches_are_hidden_from_text_search_and_counted(catalog):
    recommender = Recommender(catalog, ATTRS, StubEncoder(), min_match_z=1.0)
    with TestClient(create_app(recommender)) as c:
        body = c.post("/recommendations", json={"query": "toward a", "k": 4}).json()
    # Cosines a 1.0, c 0.707, b 0.0, d -1.0: only a clears mean + 1 std (0.947).
    assert [r["providerId"] for r in body["results"]] == ["a"]
    assert body["hidden"]["weak"] == 3


def test_show_weak_returns_weak_matches_marked_instead_of_hidden(catalog):
    recommender = Recommender(catalog, ATTRS, StubEncoder(), min_match_z=1.0)
    with TestClient(create_app(recommender)) as c:
        body = c.post("/recommendations",
                      json={"query": "toward a", "k": 4, "show_weak": True}).json()
    assert [r["providerId"] for r in body["results"]] == ["a", "c", "b", "d"]
    assert body["hidden"]["weak"] == 0
    assert [r["providerId"] for r in body["results"]
            if r["evidence"]["match"].get("weak")] == ["c", "b", "d"]


def test_weak_count_covers_the_top_k_not_the_rerank_pool():
    # Cosines fall from 1.0 (t00) to 0.25 (t11); floor mean + 0.5 std ~ 0.85 makes
    # t05-t11 weak. A plain top 7 would have shown two of them.
    recommender = Recommender(wide_catalog(12), None, StubEncoder(), min_match_z=0.5)
    with TestClient(create_app(recommender)) as c:
        body = c.post("/recommendations", json={
            "query": "toward a", "k": 7, "max_per_artist": None}).json()
    assert sorted(r["providerId"] for r in body["results"]) == ["t00", "t01", "t02", "t03", "t04"]
    assert body["hidden"]["weak"] == 2


def test_a_blend_ranks_the_seed_neighbourhood_by_the_interpreted_sound(catalog):
    """b's neighbourhood is a, c and d. Typed, "toward a" ranks a first; the reading
    points the query at c."""
    recommender = Recommender(catalog, ATTRS, StubEncoder(), interpreter=StubInterpreter())
    payload = {"query": "toward a", "seed": {"providerId": "b"}, "k": 3, "max_per_artist": None}
    with TestClient(create_app(recommender)) as c:
        read = c.post("/recommendations", json=payload).json()
        typed = c.post("/recommendations", json={**payload, "infer": False}).json()
    assert read["results"][0]["providerId"] == "c"
    assert typed["results"][0]["providerId"] == "a"
    assert read["results"][0]["evidence"]["match"]["similar_to"] == "workout playlist"
    assert 'read as similar to "workout playlist"' in read["summary"]
