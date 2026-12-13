"""gemma3:4b read in-process, and the fallback to the distilled reader.

No model weights: ``llm`` is a stand-in with llama-cpp-python's
``create_chat_completion`` shape, and CLAP is a hand-placed 4-d encoder.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from recommendation_engine import intent_llm
from recommendation_engine.intent_llm import FallbackReader, LlamaReader, load_reader
from recommendation_engine.intent_teacher import PROMPT, SCHEMA
from recommendation_engine.intents import Reading

GYM = {"energy": "high", "tempo_min": 120, "tempo_max": 160,
       "sound": "loud drums and a fast beat", "read_as": "workout music"}


class FakeLlama:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return {"choices": [{"message": {"content": content}}]}


def encode_sound(texts):
    return np.stack([np.array([0, 2.0, 0, 0], np.float32) for _ in texts])


class TestLlamaReader:
    def test_a_reply_becomes_a_reading_with_its_sound_in_clap_space(self):
        llm = FakeLlama(GYM)
        reading = LlamaReader(llm, encode_sound).interpret("music for the gym")
        assert (reading.energy, reading.tempo, reading.similar_to) == (
            "high", (120.0, 160.0), "workout music")
        assert reading.sound == pytest.approx([0, 1, 0, 0])  # unit length
        call = llm.calls[0]
        assert call["messages"] == [{"role": "system", "content": PROMPT},
                                    {"role": "user", "content": "music for the gym"}]
        assert call["response_format"] == {"type": "json_object", "schema": SCHEMA}
        assert (call["temperature"], call["seed"]) == (0, 0)

    def test_values_outside_the_engines_vocabulary_are_dropped(self):
        reply = {**GYM, "energy": "extreme", "tempo_min": 5, "tempo_max": 900,
                 "sound": None, "read_as": None}
        assert LlamaReader(FakeLlama(reply), encode_sound).interpret("x") == Reading()

    def test_a_sound_without_a_label_is_named_by_its_description(self):
        reading = LlamaReader(FakeLlama({**GYM, "read_as": " "}), encode_sound).interpret("x")
        assert reading.similar_to == "loud drums and a fast beat"

    def test_a_repeated_search_is_answered_from_the_cache(self):
        llm = FakeLlama(GYM)
        reader = LlamaReader(llm, encode_sound)
        first = reader.interpret("Music for  the gym")
        assert reader.interpret("music for the gym") is first
        assert len(llm.calls) == 1

    def test_the_cache_keeps_only_the_newest_searches(self, monkeypatch):
        monkeypatch.setattr(intent_llm, "CACHE_SIZE", 1)
        llm = FakeLlama(GYM, GYM, GYM)
        reader = LlamaReader(llm, encode_sound)
        reader.interpret("a"), reader.interpret("b"), reader.interpret("a")
        assert len(llm.calls) == 3

    def test_a_reply_that_is_not_json_raises(self):
        with pytest.raises(ValueError):
            LlamaReader(FakeLlama('{"energy": "hi'), encode_sound).interpret("x")


class Distilled:
    def __init__(self):
        self.queries = []

    def interpret(self, query):
        self.queries.append(query)
        return Reading("low")


def test_a_search_gemma_cannot_read_goes_to_the_distilled_reader():
    distilled = Distilled()
    reader = FallbackReader(LlamaReader(FakeLlama("not json", GYM), encode_sound), distilled)
    assert reader.interpret("first").energy == "low"
    assert reader.interpret("second").energy == "high"
    assert distilled.queries == ["first"]


class TestLoadReader:
    @pytest.fixture(autouse=True)
    def distilled(self, monkeypatch):
        reader = Distilled()
        monkeypatch.setattr(intent_llm.QueryInterpreter, "load",
                            classmethod(lambda cls, encode, space: reader))
        return reader

    def test_gemma_reads_with_the_distilled_reader_behind_it(self, distilled):
        gemma = LlamaReader(FakeLlama(GYM), encode_sound)
        reader, name = load_reader(encode_sound, "clap", load_llm=lambda encode: gemma)
        assert name == "gemma"
        assert (reader.primary, reader.fallback) == (gemma, distilled)

    def test_a_gemma_that_cannot_load_leaves_the_distilled_reader(self, distilled):
        def missing(encode):
            raise ImportError("No module named 'llama_cpp'")
        assert load_reader(encode_sound, "clap", load_llm=missing) == (distilled, "distilled")

    def test_the_distilled_reader_can_be_chosen_without_loading_gemma(self, distilled):
        def never(encode):
            raise AssertionError("gemma should not load")
        assert load_reader(encode_sound, "clap", reader="distilled", load_llm=never) == (
            distilled, "distilled")

    def test_an_unknown_reader_is_rejected(self):
        with pytest.raises(ValueError, match="gemma, distilled"):
            load_reader(encode_sound, "clap", reader="ollama")
