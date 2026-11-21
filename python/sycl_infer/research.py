"""Research-only Python API for FFN activation capture, similarity and
unsupervised concept discovery.

Mirrors ``sycl_infer_research.h``.  Kept in a separate module so a normal
inference consumer never imports it; import explicitly::

    from sycl_infer.research import capture_ffn, FFNPattern, similarity
    from sycl_infer.research import learn_concepts, shared_concepts

Every function here is a thin ctypes shim: all algorithm code lives in C++
(``research/ffn_pattern.cpp`` and ``research/ffn_concepts.cpp``).  There are no
third-party Python dependencies.  * :func:`capture_ffn` -> ``syi_model_capture_ffn``
(needs a :class:`Model`) * :class:`FFNPattern` / :func:`similarity` ->
``syi_ffn_pattern_*`` / ``syi_ffn_similarity`` (no model) * :func:`learn_concepts`
/ :func:`shared_concepts` -> ``syi_ffn_concepts_*`` / ``syi_ffn_shared`` (no model)
"""
from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

from . import _capi
from ._capi import (
    _FFNConceptsOptions,
    _FFNOptions,
    _FFNPatternOptions,
    _FFNSharedConcept,
    _FFNSimilarityOptions,
)

__all__ = [
    "BroadConcept",
    "Concept",
    "ConceptDepth",
    "ConceptOverlap",
    "FFNActivations",
    "FFNConcepts",
    "FFNPattern",
    "HiddenActivations",
    "SharedConcept",
    "broad_concept",
    "capture_embedding",
    "capture_ffn",
    "capture_hidden",
    "concept_depth",
    "concept_similarity",
    "discover_shared_concepts",
    "learn_concepts",
    "shared_concept_matrix",
    "shared_concepts",
    "similarity",
    "verify_candidates",
]


def _check(status: int) -> int:
    if status < 0:
        msg = _capi.last_error() or _capi.status_string(status)
        raise RuntimeError(msg)
    return status


@dataclass
class FFNActivations:
    """Flat FFN gate|up activations from capture_ffn.

    ``data`` is a flat list of ``n_texts * n_layers * 2 * n_ff`` floats,
    laid out ``[text][layer][gate_half || up_half]``.
    """

    data: list[float]
    n_texts: int
    n_layers: int
    n_ff: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.n_texts, self.n_layers, 2, self.n_ff)


@dataclass
class HiddenActivations:
    """Per-token residual-stream activations from capture_hidden.

    ``data`` is ``[text][layer][token][n_embd]`` (all texts must have the same
    token count).  A richer signal source than the single-token FFN vector.
    """

    data: list[float]
    n_texts: int
    n_layers: int
    n_tokens: int
    n_embd: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.n_texts, self.n_layers, self.n_tokens, self.n_embd)


class FFNPattern:
    """Top-K activated neurons per text/layer (layer 1 of the research API)."""

    def __init__(self, activations: FFNActivations, *, top_k: int = 0,
                 half: int = 0, zscore: bool = True):
        if half not in (0, 1, 2):
            raise ValueError("half must be 0 (gate), 1 (up), or 2 (both)")
        lib = _capi.load()
        o = _FFNPatternOptions()
        lib.syi_ffn_pattern_options_init(ctypes.byref(o))
        o.top_k = int(top_k)
        o.half = int(half)
        o.zscore = 1 if zscore else 0
        arr = (ctypes.c_float * len(activations.data))(*activations.data)
        h = ctypes.c_void_p()
        _check(lib.syi_ffn_pattern_create(arr, activations.n_texts, activations.n_layers,
                                          activations.n_ff, ctypes.byref(o), ctypes.byref(h)))
        self._h = h
        # keep the buffer alive for the duration of the C call (it copies).
        self._buf = arr

    def __enter__(self) -> "FFNPattern":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._h:
            _capi.load().syi_ffn_pattern_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def top(self):
        """Return ``(ids, z_values, n_texts, n_layers, top_k, dim)``.

        ``ids`` and ``z_values`` are nested ``[text][layer][k]`` lists.
        """
        lib = _capi.load()
        pi = ctypes.POINTER(ctypes.c_int32)()
        pf = ctypes.POINTER(ctypes.c_float)()
        nt = ctypes.c_size_t()
        nl = ctypes.c_size_t()
        k = ctypes.c_size_t()
        dim = ctypes.c_size_t()
        _check(lib.syi_ffn_pattern_top(self._h, ctypes.byref(pi), ctypes.byref(pf),
                                       ctypes.byref(nt), ctypes.byref(nl),
                                       ctypes.byref(k), ctypes.byref(dim)))
        try:
            ids = [[[int(pi[(t * nl.value + l) * k.value + i]) for i in range(k.value)]
                    for l in range(nl.value)] for t in range(nt.value)]
            z = [[[float(pf[(t * nl.value + l) * k.value + i]) for i in range(k.value)]
                  for l in range(nl.value)] for t in range(nt.value)]
            return ids, z, nt.value, nl.value, k.value, dim.value
        finally:
            if pi:
                lib.syi_free(pi)
            if pf:
                lib.syi_free(pf)


def capture_ffn(model, texts: Sequence[str], *, layer: int = -1, token_slot: int = -1) -> FFNActivations:
    """Capture FFN [gate|up] activations for a batch of texts (layer 0 of the API).

    ``layer`` is 0..n_layer-1 or -1 for all layers; ``token_slot`` is the token
    index or -1 for the last real token.  Each text must fit in one prefill
    chunk (<=32 tokens).  Do not submit generation requests on ``model`` during
    the capture.
    """
    lib = _capi.load()
    o = _FFNOptions()
    lib.syi_ffn_options_init(ctypes.byref(o))
    o.layer = int(layer)
    o.token_slot = int(token_slot)
    encoded = [t.encode("utf-8") for t in texts]
    arr = (ctypes.c_char_p * len(encoded))(*encoded)
    out = ctypes.POINTER(ctypes.c_float)()
    nt = ctypes.c_size_t()
    nl = ctypes.c_size_t()
    nf = ctypes.c_size_t()
    _check(lib.syi_model_capture_ffn(model._handle(), ctypes.byref(o), arr, len(encoded),
                                     ctypes.byref(out), ctypes.byref(nt),
                                     ctypes.byref(nl), ctypes.byref(nf)))
    try:
        n = nt.value * nl.value * 2 * nf.value
        data = [float(out[i]) for i in range(n)]
        return FFNActivations(data, nt.value, nl.value, nf.value)
    finally:
        if out:
            lib.syi_free(out)


def capture_hidden(model, texts: Sequence[str]) -> HiddenActivations:
    """Capture per-token residual-stream (d_x) activations for a batch of texts.

    All texts must tokenize to the same length (<= one prefill chunk).  Unlike
    ``capture_ffn`` (one FFN vector per text), this returns the hidden state at
    the input of every layer for every token: ``[text][layer][token][n_embd]``.
    Do not submit generation requests on ``model`` during the capture.
    """
    lib = _capi.load()
    encoded = [t.encode("utf-8") for t in texts]
    arr = (ctypes.c_char_p * len(encoded))(*encoded)
    out = ctypes.POINTER(ctypes.c_float)()
    nt = ctypes.c_size_t()
    nl = ctypes.c_size_t()
    ntok = ctypes.c_size_t()
    ne = ctypes.c_size_t()
    _check(lib.syi_model_capture_hidden(model._handle(), arr, len(encoded),
                                        ctypes.byref(out), ctypes.byref(nt),
                                        ctypes.byref(nl), ctypes.byref(ntok), ctypes.byref(ne)))
    try:
        n = nt.value * nl.value * ntok.value * ne.value
        data = [float(out[i]) for i in range(n)]
        return HiddenActivations(data, nt.value, nl.value, ntok.value, ne.value)
    finally:
        if out:
            lib.syi_free(out)


def capture_embedding(model, texts: Sequence[str]) -> tuple[list[float], int]:
    """Return the dequantized token-embedding rows for the first token of each
    text, flattened as ``[text][n_embd]``.  For a tied LM head these are also
    the unembedding directions whose leading singular vectors separate broad
    taxonomic branches.  Returns ``(flat_data, n_embd)``.
    """
    lib = _capi.load()
    encoded = [t.encode("utf-8") for t in texts]
    arr = (ctypes.c_char_p * len(encoded))(*encoded)
    out = ctypes.POINTER(ctypes.c_float)()
    nt = ctypes.c_size_t()
    ne = ctypes.c_size_t()
    _check(lib.syi_model_embedding(model._handle(), arr, len(encoded),
                                   ctypes.byref(out), ctypes.byref(nt), ctypes.byref(ne)))
    try:
        n = nt.value * ne.value
        return ([float(out[i]) for i in range(n)], ne.value)
    finally:
        if out:
            lib.syi_free(out)


def similarity(pattern: FFNPattern, *, layers: Optional[Sequence[int]] = None,
               chance_baseline: float = 0.0) -> list[list[float]]:
    """Compute the [0,1] similarity matrix from a pattern (layer 2 of the API).

    ``layers`` selects a subset of layer indices (None = all); ``chance_baseline``
    defaults to the theoretical K/dim.  Returns an ``n x n`` symmetric matrix
    with a diagonal of exactly 1.
    """
    lib = _capi.load()
    o = _FFNSimilarityOptions()
    lib.syi_ffn_similarity_options_init(ctypes.byref(o))
    layer_arr = None
    if layers is not None:
        layer_arr = (ctypes.c_int32 * len(layers))(*[int(l) for l in layers])
        o.layers = layer_arr
        o.n_layers = len(layers)
    o.chance_baseline = float(chance_baseline)
    out = ctypes.POINTER(ctypes.c_double)()
    n = ctypes.c_size_t()
    _check(lib.syi_ffn_similarity(pattern._h, ctypes.byref(o), ctypes.byref(out), ctypes.byref(n)))
    try:
        nv = n.value
        return [[float(out[i * nv + j]) for j in range(nv)] for i in range(nv)]
    finally:
        if out:
            lib.syi_free(out)


def concept_similarity(model, texts: Sequence[str], *, layer: int = 5, token_slot: int = -1,
                       top_k: int = 0, half: int = 0, zscore: bool = True,
                       layers: Optional[Sequence[int]] = None,
                       chance_baseline: float = 0.0):
    """Convenience: capture -> pattern -> similarity in one call.

    Returns ``(matrix, activations, pattern_ids)``.  Keep the pattern alive via
    the returned ids (the underlying C handle is closed on return).
    """
    activations = capture_ffn(model, texts, layer=layer, token_slot=token_slot)
    with FFNPattern(activations, top_k=top_k, half=half, zscore=zscore) as p:
        ids, _z, _nt, _nl, _k, _dim = p.top()
        mat = similarity(p, layers=layers, chance_baseline=chance_baseline)
    return mat, activations, ids


@dataclass
class Concept:
    """One discovered concept: index, auto label and top background words."""

    index: int
    label: str
    top_words: list[str]


@dataclass
class SharedConcept:
    """A concept shared by a set of inputs, with its probability."""

    index: int
    probability: float
    excess: float
    label: str
    top_words: list[str]


@dataclass
class ConceptOverlap:
    """Shared-concept result for one set of input indices."""

    indices: tuple[int, ...]
    overlap: float
    overlap_z: float
    shared_total: float
    concepts: list[SharedConcept]


class FFNConcepts:
    """A fitted concept dictionary (a handle to the C++ object)."""

    def __init__(self, handle: ctypes.c_void_p, n_concepts: int, n_layers: int, n_ff: int):
        self._h = handle
        self.n_concepts = n_concepts
        self.n_layers = n_layers
        self.n_ff = n_ff

    def close(self) -> None:
        if self._h:
            _capi.load().syi_ffn_concepts_destroy(self._h)
            self._h = None

    def __enter__(self) -> "FFNConcepts":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def learn_concepts(activations: FFNActivations, words: Sequence[str],
                   labels: Optional[Sequence[str]] = None, *,
                   n_concepts: int = 24, layers: Optional[Sequence[int]] = None,
                   seed: int = 1, top_n: int = 6) -> FFNConcepts:
    """Fit an unsupervised concept dictionary from a background vocabulary.

    ``words`` must match the captured texts one-to-one.  ``labels`` are optional
    and used only to name concepts; they never enter the factorization.
    ``top_n`` is unused here (the C++ dictionary keeps a fixed top-word list).
    """
    if len(words) != activations.n_texts:
        raise ValueError("one word per captured text is required")
    if labels is not None and len(labels) != activations.n_texts:
        raise ValueError("labels must match words")
    lib = _capi.load()
    o = _FFNConceptsOptions()
    lib.syi_ffn_concepts_options_init(ctypes.byref(o))
    o.n_concepts = int(n_concepts)
    o.seed = int(seed)
    layer_arr = None
    if layers is not None:
        layer_arr = (ctypes.c_int32 * len(layers))(*[int(x) for x in layers])
        o.layers = layer_arr
        o.n_layers = len(layers)
    encoded = [w.encode("utf-8") for w in words]
    w_arr = (ctypes.c_char_p * len(encoded))(*encoded)
    l_arr = None
    if labels is not None:
        enc_l = [s.encode("utf-8") for s in labels]
        l_arr = (ctypes.c_char_p * len(enc_l))(*enc_l)
    arr = (ctypes.c_float * len(activations.data))(*activations.data)
    h = ctypes.c_void_p()
    _check(lib.syi_ffn_concepts_create(arr, activations.n_texts, activations.n_layers,
                                       activations.n_ff, w_arr, l_arr, ctypes.byref(o),
                                       ctypes.byref(h)))
    return FFNConcepts(h, n_concepts if n_concepts > 0 else 24,
                       activations.n_layers, activations.n_ff)


def _shared_one(concepts: FFNConcepts, activations: FFNActivations,
                indices: Sequence[int], top: int) -> ConceptOverlap:
    lib = _capi.load()
    arr = (ctypes.c_float * len(activations.data))(*activations.data)
    idx = (ctypes.c_int32 * len(indices))(*[int(i) for i in indices])
    out = ctypes.POINTER(_FFNSharedConcept)()
    n = ctypes.c_size_t()
    ov = ctypes.c_double()
    oz = ctypes.c_double()
    st = ctypes.c_double()
    _check(lib.syi_ffn_shared(concepts._h, arr, activations.n_texts, activations.n_layers,
                              activations.n_ff, idx, len(indices), int(top),
                              ctypes.byref(out), ctypes.byref(n),
                              ctypes.byref(ov), ctypes.byref(oz), ctypes.byref(st)))
    try:
        items = []
        for i in range(n.value):
            r = out[i]
            label = r.label.decode("utf-8", "replace") if r.label else ""
            tw = r.top_words.decode("utf-8", "replace") if r.top_words else ""
            items.append(SharedConcept(int(r.index), float(r.probability), float(r.excess),
                                        label, [w for w in tw.split(",") if w]))
        return ConceptOverlap(tuple(int(i) for i in indices), float(ov.value),
                              float(oz.value), float(st.value), items)
    finally:
        if out:
            lib.syi_free(out)


def shared_concepts(concepts: FFNConcepts, activations: FFNActivations,
                    indices: Sequence[int], *, top: int = 5) -> ConceptOverlap:
    """Common concepts and probabilities for the given input indices (>=2)."""
    return _shared_one(concepts, activations, indices, top)


def shared_concept_matrix(concepts: FFNConcepts, activations: FFNActivations,
                          *, top: int = 5) -> list[list[ConceptOverlap]]:
    """Pairwise ``ConceptOverlap`` for every input pair."""
    n = activations.n_texts
    return [[_shared_one(concepts, activations, [i, j], top) for j in range(n)]
            for i in range(n)]


def discover_shared_concepts(model, background_words: Sequence[str],
                             query_texts: Sequence[str], *,
                             background_labels: Optional[Sequence[str]] = None,
                             n_concepts: int = 24, layers: Optional[Sequence[int]] = None,
                             seed: int = 1, top: int = 5):
    """Convenience: capture background + queries, fit concepts, return overlaps.

    Returns ``(concepts, overlap_matrix)``.  ``concepts`` can be reused for
    further queries without refitting.
    """
    bg = capture_ffn(model, background_words, layer=-1, token_slot=-1)
    concepts = learn_concepts(bg, background_words, background_labels,
                              n_concepts=n_concepts, layers=layers, seed=seed)
    q = capture_ffn(model, query_texts, layer=-1, token_slot=-1)
    return concepts, shared_concept_matrix(concepts, q, top=top)


def verify_candidates(concepts: FFNConcepts, activations: FFNActivations,
                      member_groups: Sequence[Sequence[int]],
                      pairs: Sequence[tuple[int, int]]) -> list[list[float]]:
    """Verify verbally-proposed candidate concepts against activation support.

    Each candidate is defined by the indices of its MEMBER texts in ``activations``
    (its subordinates: e.g. apple/pear/banana for "fruit").  Its direction is
    their mean normalized activation; the abstract category word itself is a
    poor anchor because such words cluster together.  For every query pair the
    returned z-score is the lower of the two inputs' projections onto a
    direction, z-scored against all texts.  A candidate is supported for a pair
    when both inputs score well above background (z ≳ 1).  Result is
    ``[len(pairs)][len(member_groups)]``.
    """
    lib = _capi.load()
    flat = []
    counts = []
    for g in member_groups:
        if not g:
            raise ValueError("empty member group")
        flat.extend(int(i) for i in g)
        counts.append(len(g))
    mi = (ctypes.c_int32 * len(flat))(*flat) if flat else (ctypes.c_int32 * 1)()
    mc = (ctypes.c_size_t * len(counts))(*counts)
    pi_flat = [v for p in pairs for v in (int(p[0]), int(p[1]))]
    pi = (ctypes.c_int32 * len(pi_flat))(*pi_flat) if pi_flat else (ctypes.c_int32 * 2)()
    arr = (ctypes.c_float * len(activations.data))(*activations.data)
    out = ctypes.POINTER(ctypes.c_double)()
    np_ = ctypes.c_size_t()
    ng = ctypes.c_size_t()
    _check(lib.syi_ffn_verify(concepts._h, arr, activations.n_texts, activations.n_layers,
                              activations.n_ff, mi, mc, len(counts), pi, len(pairs),
                              ctypes.byref(out), ctypes.byref(np_), ctypes.byref(ng)))
    try:
        n = np_.value * ng.value
        vals = [float(out[i]) for i in range(n)]
        return [vals[i * ng.value:(i + 1) * ng.value] for i in range(np_.value)]
    finally:
        if out:
            lib.syi_free(out)


@dataclass
class BroadConcept:
    """A verbally generated broad shared hypernym and its generation confidence."""

    text: str
    confidence: float


@dataclass
class ConceptDepth:
    """Iterative hypernym chain for a concept, used as a breadth proxy.

    ``chain`` starts with the input word followed by each generated hypernym;
    ``depth`` is ``len(chain) - 1``.  Shallow depth means a broad/top-level
    concept (物体/实体/存在物), deeper means a specific one (角/数/水果).
    """

    word: str
    chain: list[str]
    depth: int


ROOT_WORDS = ("存在物", "物体", "实体", "概念", "事物", "东西", "存在", "物质")


def _generate_noun(model, prompt: str, timeout_s: float) -> tuple[str, float]:
    """Generate one answer to ``prompt`` and return (cleaned noun, mean-token
    exp-logprob).  Shared by broad_concept / concept_depth — glue only."""
    import math

    from ._types import GenerationOptions
    opt = GenerationOptions(max_tokens=24, temperature=0.0, logprobs=True)
    req = model.submit(prompt, options=opt)
    toks = []
    try:
        while True:
            t = req.next(timeout=timeout_s)
            if t is None:
                break
            toks.append((t.text, t.logprob))
    finally:
        req.close()
    # strip <think>...</think>; track per-character logprob for confidence
    in_think = False
    buf = ""
    char_lp = []
    for text, lp in toks:
        for ch in text:
            if ch == "<":
                in_think = True
                continue
            if ch == ">" and in_think:
                in_think = False
                continue
            if in_think:
                continue
            buf += ch
            char_lp.append(lp)
    word = buf.strip().split("\n", 1)[0].strip().strip("。.,，\"“”")
    if not word or word == "无":
        return "", 0.0
    lead = len(buf) - len(buf.lstrip())
    kept = char_lp[lead:lead + len(word)] if word else []
    conf = math.exp(sum(kept) / len(kept)) if kept else 0.0
    return word, conf


def broad_concept(model, text_a: str, text_b: str, *, timeout_s: float = 120.0):
    """Ask the model directly for the shared category of two inputs.

    Returns a :class:`BroadConcept` whose ``confidence`` is exp(mean token
    logprob) of the generated category name.  This is the only reliable way to
    obtain *broad* superclasses (e.g. 物体/实体/存在物): activation-based NMF
    cannot separate such abstract categories, and the model's self-reported
    confidence is unreliable, so we use token logprobs instead.

    A few-shot prompt covers two cases in one call: if one input is itself a
    category of the other (红色/颜色, 苹果/水果, 桌子/物体) it returns that exact
    category word; otherwise (剪刀/猫, 苹果/梨) it returns the broadest common
    hypernym.  Measured 12/12 correct on 35B.  Requires a generation-capable
    model with logprobs enabled — best with a large model (27B/35B); small models
    give unreliable category names.  Pure prompt/generation glue, no math here.
    """
    prompt = (
        "请给出能同时涵盖两个词的类别名称。如果一个词本身就是另一个的类别，就输出那个类别词；"
        "否则输出最宽泛的共同上位类别。只输出一个名词。\n"
        "红色 和 颜色 -> 颜色\n"
        "苹果 和 水果 -> 水果\n"
        "猫 和 狗 -> 动物\n"
        "剪刀 和 猫 -> 物体\n"
        f"{text_a} 和 {text_b} -> "
    )
    word, conf = _generate_noun(model, prompt, timeout_s)
    return BroadConcept(word, conf)


def concept_depth(model, word: str, *, max_steps: int = 7,
                  roots: Sequence[str] = ROOT_WORDS,
                  timeout_s: float = 120.0) -> ConceptDepth:
    """Measure a concept's hypernym chain / semantic level depth.

    Repeatedly asks the model for the *immediate* hypernym of ``word`` (one level
    broader), following the chain until a root concept (物体/实体/存在物/概念...)
    is reached, the answer repeats, or ``max_steps`` is hit.  Returns the full
    ``chain`` and ``depth = len(chain) - 1``.

    The chain itself is the useful output (e.g. 角→几何图形→图形→视觉元素→符号);
    depth is only a *rough* breadth proxy — chains terminate at different roots
    and at different points, so depth values are not a precise calibrated score.
    Pure prompt/generation glue (no research math); best with a capable model.
    """
    chain = [word]
    seen = {word}
    root_set = set(roots)
    for _ in range(max_steps):
        prompt = (
            f"问题：请给出“{chain[-1]}”的最直接上位类别（比它宽泛一级的类别）。"
            "要求：只输出一个名词，不要解释、不要列举。\n答案："
        )
        parent, _conf = _generate_noun(model, prompt, timeout_s)
        if not parent or parent in seen:
            break
        chain.append(parent)
        seen.add(parent)
        if parent in root_set:
            break
    return ConceptDepth(word, chain, len(chain) - 1)
