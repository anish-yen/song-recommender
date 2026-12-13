"""Read each search with gemma3:4b running in-process (llama-cpp-python); no Ollama.

The model and prompt that labelled ``intent_labels.json`` (``intent_teacher``) read
every search directly. On a test set written by a separate model (Dolphin 3) it read
96% of energy searches at the right level, where the distilled reader (``intents``)
read 68%, and it handled negations ("no slow songs") the distilled reader missed.
It costs ~5.7 s a search on a laptop CPU (measured with the prebuilt CPU wheel), so
readings are cached per search. The model file (~2.5 GB) downloads from Hugging Face
on the first start and is reused after that.

The distilled reader stays as the fallback: it answers when llama-cpp-python or the
model cannot be loaded, and for any search whose reply cannot be read
(``FallbackReader``), so a machine without the download still gets readings.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence

import numpy as np

from .intent_teacher import PROMPT, SCHEMA, parse
from .intents import QueryInterpreter, Reading

log = logging.getLogger(__name__)

#: Google's gemma-3-4b-it, 4-bit (Q4_K_M), converted by the llama.cpp project. Not a
#: gated repository, so no Hugging Face login is needed. Pinned for reproducibility.
MODEL_REPO = "ggml-org/gemma-3-4b-it-GGUF"
MODEL_FILE = "gemma-3-4b-it-Q4_K_M.gguf"
MODEL_REVISION = "d0976223747697cb51e056d85c532013931fe52e"
#: The prompt is ~330 tokens and a reply at most ``MAX_TOKENS``.
CONTEXT_TOKENS = 1024
MAX_TOKENS = 160
#: Searches whose reading is kept in memory; a repeat is answered without the model.
CACHE_SIZE = 4096

READERS = ("gemma", "distilled")


class LlamaReader:
    """gemma3:4b behind the same ``interpret`` interface as ``QueryInterpreter``.

    ``llm`` is a ``llama_cpp.Llama`` (or anything with its ``create_chat_completion``);
    ``encode_sound`` is the catalog's CLAP text encoder, used for the model's sound
    description. Replies are deterministic (temperature 0, fixed seed) and validated
    with ``intent_teacher.parse``, which drops anything outside the engine's vocabulary.
    """

    def __init__(self, llm, encode_sound: Callable[[Sequence[str]], np.ndarray]) -> None:
        self.llm = llm
        self.encode_sound = encode_sound
        self._lock = threading.Lock()  # llama.cpp contexts are not thread-safe
        self._cache: OrderedDict[str, Reading] = OrderedDict()

    @classmethod
    def load(cls, encode_sound: Callable[[Sequence[str]], np.ndarray], *,
             model_path: str | None = None, gpu_layers: int = -1) -> LlamaReader:
        """Load the model, downloading it once if needed. Raises if llama-cpp-python is
        not installed or the model cannot be fetched or loaded."""
        from llama_cpp import Llama

        if model_path is None:
            from huggingface_hub import hf_hub_download

            try:
                model_path = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION,
                                             local_files_only=True)
            except (OSError, ValueError):  # not cached yet (LocalEntryNotFoundError)
                log.warning("downloading %s (~2.5 GB, once) from %s", MODEL_FILE, MODEL_REPO)
                model_path = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
        # gpu_layers=-1 offloads every layer when the installed build has GPU support;
        # the prebuilt CPU wheel ignores it.
        llm = Llama(model_path=str(model_path), n_ctx=CONTEXT_TOKENS, n_gpu_layers=gpu_layers,
                    seed=0, verbose=False)
        return cls(llm, encode_sound)

    def interpret(self, query: str) -> Reading:
        key = " ".join(query.lower().split())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            reply = self.llm.create_chat_completion(
                messages=[{"role": "system", "content": PROMPT},
                          {"role": "user", "content": query}],
                response_format={"type": "json_object", "schema": SCHEMA},
                temperature=0, seed=0, max_tokens=MAX_TOKENS)
        raw = json.loads(reply["choices"][0]["message"]["content"])
        label = parse(raw)
        sound = similar_to = None
        if label["sound"]:
            vector = np.asarray(self.encode_sound([label["sound"]])[0], dtype=np.float32)
            sound = vector / np.linalg.norm(vector)
            read_as = raw.get("read_as")
            similar_to = read_as.strip() if isinstance(read_as, str) and read_as.strip() \
                else label["sound"]
        reading = Reading(label["energy"], tuple(label["tempo"]) if label["tempo"] else None,
                          sound, similar_to)
        with self._lock:
            self._cache[key] = reading
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        return reading


class FallbackReader:
    """``primary`` reads every search; ``fallback`` answers when it fails on one."""

    def __init__(self, primary, fallback) -> None:
        self.primary = primary
        self.fallback = fallback

    def interpret(self, query: str) -> Reading:
        try:
            return self.primary.interpret(query)
        # A reply that is not JSON or not the expected shape, or a llama.cpp error:
        # fall back rather than fail the search.
        except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
            log.warning("gemma could not read %r (%s); using the distilled reader", query, exc)
            return self.fallback.interpret(query)


def load_reader(encode_sound: Callable[[Sequence[str]], np.ndarray], sound_space: str, *,
                reader: str = "gemma", load_llm=LlamaReader.load):
    """The configured reader and its name: ``"gemma"`` (with the distilled reader as
    fallback) or ``"distilled"``, which is also what a failed gemma load gives."""
    if reader not in READERS:
        raise ValueError(f"unknown query reader {reader!r}; choose from {', '.join(READERS)}")
    distilled = QueryInterpreter.load(encode_sound, sound_space)
    if reader == "distilled":
        return distilled, "distilled"
    try:
        gemma = load_llm(encode_sound)
    # No llama-cpp-python wheel, no network for the first download, or a model file
    # llama.cpp cannot load.
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        log.warning("gemma3:4b unavailable (%s); searches use the distilled reader", exc)
        return distilled, "distilled"
    return FallbackReader(gemma, distilled), "gemma"
