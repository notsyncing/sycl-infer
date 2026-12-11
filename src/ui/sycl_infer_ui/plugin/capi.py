"""The worker's C API, from a hook or Python tool.

A hook does not run next to a model - the engine lives in the worker behind
the router - so the UI hands the script that worker's C API plane in
``ctx.capi``.  This client speaks its JSON-RPC protocol (NDJSON over TCP) and
mirrors the Python binding (``sycl_infer``): tokenize/detokenize/render_chat,
generate/chat (blocking or streaming), batched generate, model info/stats, and
the research probes.  Nothing is loaded twice: the calls run on the model the
worker already has.

    from sycl_infer_ui.plugin import hook, main, capi

    @hook("before_request")
    def classify(req, ctx):
        w = capi.client(ctx)
        out = w.chat([{"role": "user", "content": "one word: the sentiment of " + req.messages[-1]["content"]}],
                     options={"max_tokens": 8, "temperature": 0})
        req.inject_system("sentiment: " + out.text.strip())

    if __name__ == "__main__":
        main()

Tensors travel as base64 float32 (little-endian): no third-party package,
numpy included, is needed.
"""

from __future__ import annotations

import array
import base64
import json
import socket
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Self
from urllib.parse import urlsplit

PROTOCOL_VERSION = 1


class CapiError(RuntimeError):
    """The plane refused a call (bad params, busy worker, unknown method...)."""


# --------------------------------------------------------------- wire types

def _pack_f32(values: Sequence[float]) -> str:
    a = array.array("f", values)
    if sys.byteorder != "little":
        a.byteswap()
    return base64.b64encode(a.tobytes()).decode("ascii")


def _pack_i32(values: Sequence[int]) -> str:
    a = array.array("i", values)
    if a.itemsize != 4:
        raise CapiError("int is not 32-bit on this platform")
    if sys.byteorder != "little":
        a.byteswap()
    return base64.b64encode(a.tobytes()).decode("ascii")


def _b64(raw: str) -> bytes:
    try:
        return base64.b64decode(raw)
    except ValueError as exc:
        raise CapiError("the server sent invalid base64") from exc


def _unpack_f32(text: str, count: int) -> list[float]:
    raw = _b64(text)
    if len(raw) != count * 4:
        raise CapiError(f"expected {count} float32 values, got {len(raw)} bytes")
    a = array.array("f")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tolist()


def _unpack_i32(text: str, count: int) -> list[int]:
    raw = _b64(text)
    if len(raw) != count * 4:
        raise CapiError(f"expected {count} int32 values, got {len(raw)} bytes")
    a = array.array("i")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tolist()


@dataclass
class ChatMessage:
    role: str
    content: str = ""
    name: str = ""
    tool_call_id: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        for key in ("name", "tool_call_id", "reasoning_content"):
            value = getattr(self, key)
            if value:
                out[key] = value
        if self.tool_calls:
            out["tool_calls"] = self.tool_calls
        return out


def _messages(msgs: Iterable[ChatMessage | dict[str, Any]]) -> list[dict[str, Any]]:
    return [m.to_wire() if isinstance(m, ChatMessage) else dict(m) for m in msgs]


@dataclass
class GenerationOptions:
    """The Python binding's options, with the same names and defaults."""

    max_tokens: int = 256
    ignore_eos: bool = False
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int = 0
    logprobs: bool = False
    top_logprobs: int = 0
    timeout_s: float | None = None
    logit_bias: dict[int, float] = field(default_factory=dict)
    stop: list[str] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "max_tokens": self.max_tokens, "ignore_eos": self.ignore_eos,
            "temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
            "min_p": self.min_p, "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n, "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty, "seed": self.seed,
            "logprobs": self.logprobs, "top_logprobs": self.top_logprobs,
        }
        if self.timeout_s is not None:
            out["timeout_s"] = self.timeout_s
        if self.logit_bias:
            out["logit_bias"] = {str(k): v for k, v in self.logit_bias.items()}
        if self.stop:
            out["stop"] = list(self.stop)
        return out


@dataclass
class Token:
    id: int
    text: str
    logprob: float = 0.0
    index: int = 0
    top: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Generation:
    text: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    timed_out: bool = False
    cancelled: bool = False
    error: str = ""
    tokens: list[Token] = field(default_factory=list)


@dataclass
class FFNActivations:
    """[text][layer][gate half | up half] FFN activations from a capture."""

    data: list[float]
    n_texts: int
    n_layers: int
    n_ff: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.n_texts, self.n_layers, 2, self.n_ff)

    def to_wire(self) -> dict[str, Any]:
        return {"data": _pack_f32(self.data), "n_texts": self.n_texts,
                "n_layers": self.n_layers, "n_ff": self.n_ff}

    @classmethod
    def from_wire(cls, j: dict[str, Any]) -> FFNActivations:
        n_texts, n_layers, n_ff = int(j["n_texts"]), int(j["n_layers"]), int(j["n_ff"])
        return cls(_unpack_f32(j["data"], n_texts * n_layers * 2 * n_ff),
                   n_texts, n_layers, n_ff)


@dataclass
class HiddenActivations:
    """[text][layer][token][n_embd] residual-stream activations."""

    data: list[float]
    n_texts: int
    n_layers: int
    n_tokens: int
    n_embd: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.n_texts, self.n_layers, self.n_tokens, self.n_embd)


@dataclass
class EmbeddingRows:
    """[text][n_embd] token-embedding rows of each input's first token."""

    data: list[float]
    n_texts: int
    n_embd: int


@dataclass
class FFNPattern:
    """Top-K activated neurons per text/layer."""

    ids: list[int]
    z: list[float]
    n_texts: int
    n_layers: int
    top_k: int
    dim: int

    def to_wire(self) -> dict[str, Any]:
        return {"ids": _pack_i32(self.ids), "z": _pack_f32(self.z),
                "n_texts": self.n_texts, "n_layers": self.n_layers,
                "top_k": self.top_k, "dim": self.dim}


@dataclass
class SharedConcept:
    index: int
    probability: float
    overlap: float
    overlap_z: float
    excess: float
    label: str = ""
    top_words: str = ""


@dataclass
class SharedConcepts:
    results: list[SharedConcept] = field(default_factory=list)
    n: int = 0
    overlap: float = 0.0
    overlap_z: float = 0.0
    shared_total: float = 0.0


# ------------------------------------------------------------------- client

class CapiClient:
    """One connection to a worker's C API plane.

    ``url`` is ``host:port`` or ``http://host:port`` (the scheme is ignored:
    the plane is a raw NDJSON socket, not HTTP).  The handshake happens on the
    first call; ``worker`` then carries the model geometry it reported.
    """

    def __init__(self, url: str, token: str = "", timeout_s: float = 120.0) -> None:
        parts = urlsplit(url if "://" in url else "//" + url)
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or 18083
        self.token = token
        self.timeout_s = float(timeout_s)
        self.worker: dict[str, Any] = {}
        self._sock: socket.socket | None = None
        self._buf = b""
        self._id = 0

    # -- lifecycle
    def __enter__(self) -> Self:
        self._ensure()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                self._buf = b""

    # -- transport
    def _ensure(self) -> None:
        if self._sock is not None:
            return
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except OSError as exc:
            raise CapiError(f"cannot reach the C API plane at {self.host}:{self.port}: {exc}") from exc
        self._sock.settimeout(self.timeout_s)
        params: dict[str, Any] = {"protocol": PROTOCOL_VERSION}
        if self.token:
            params["token"] = self.token
        self.worker = self._rpc("hello", params).get("worker", {})

    def _write(self, method: str, params: dict[str, Any] | None) -> int:
        if self._sock is None:
            raise CapiError("the C API connection is closed")
        self._id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params:
            req["params"] = params
        try:
            self._sock.sendall(json.dumps(req).encode() + b"\n")
        except OSError as exc:
            raise CapiError(f"C API plane I/O failed: {exc}") from exc
        return self._id

    def _read_frame(self) -> dict[str, Any]:
        if self._sock is None:
            raise CapiError("the C API connection is closed")
        try:
            while b"\n" not in self._buf:
                chunk = self._sock.recv(1 << 20)
                if not chunk:
                    raise CapiError("the C API connection closed")
                self._buf += chunk
        except OSError as exc:
            raise CapiError(f"C API plane I/O failed: {exc}") from exc
        line, self._buf = self._buf.split(b"\n", 1)
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CapiError(f"the C API plane sent invalid JSON: {exc}") from exc
        if "error" in reply:
            err = reply.get("error") or {}
            raise CapiError(f"{err.get('message', 'C API call failed')} "
                            f"(code {err.get('code', '?')})")
        return reply.get("result") or {}

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._write(method, params)
        return self._read_frame()

    def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._ensure()
        return self._rpc(method, params)

    # -- model
    def info(self) -> dict[str, Any]:
        """The worker's model geometry (also filled in by the handshake)."""
        return self._call("info")

    def stats(self) -> dict[str, Any]:
        """Live scheduler/KV/prefix-cache counters of the worker."""
        return self._call("stats")

    def tokenize(self, text: str, *, parse_special: bool = True) -> list[int]:
        return [int(x) for x in self._call("tokenize", {"text": text,
                                                       "parse_special": parse_special})["ids"]]

    def detokenize(self, ids: Sequence[int]) -> str:
        return str(self._call("detokenize", {"ids": [int(x) for x in ids]})["text"])

    def render_chat(self, messages: Iterable[ChatMessage | dict[str, Any]], *,
                    add_generation_prompt: bool = True,
                    enable_thinking: bool | None = None,
                    tools: Sequence[dict[str, Any]] | None = None) -> str:
        params: dict[str, Any] = {"messages": _messages(messages),
                                  "add_generation_prompt": add_generation_prompt}
        if enable_thinking is not None:
            params["enable_thinking"] = enable_thinking
        if tools:
            params["tools"] = list(tools)
        return str(self._call("render_chat", params)["text"])

    def _generation_params(self, options: GenerationOptions | dict[str, Any] | None,
                           stream: bool) -> dict[str, Any]:
        params: dict[str, Any] = {"stream": stream}
        if options is not None:
            params["options"] = (options.to_wire() if isinstance(options, GenerationOptions)
                                 else dict(options))
        return params

    def _run_generation(self, method: str, params: dict[str, Any],
                        on_token: Callable[[Token], None] | None) -> Generation:
        self._ensure()
        self._write(method, params)
        while True:
            result = self._read_frame()
            if "token" in result:
                t = result["token"]
                tok = Token(int(t["id"]), str(t.get("text", "")), float(t.get("logprob", 0.0)),
                            int(t.get("index", 0)), t.get("top", []))
                if on_token is not None:
                    on_token(tok)
                continue
            # A blocking call returns the generation itself; a stream's last
            # frame wraps it under "generation".
            g = result.get("generation", result)
            return Generation(
                text=str(g.get("text", "")), finish_reason=str(g.get("finish_reason", "")),
                prompt_tokens=int(g.get("prompt_tokens", 0)),
                completion_tokens=int(g.get("completion_tokens", 0)),
                timed_out=bool(g.get("timed_out", False)),
                cancelled=bool(g.get("cancelled", False)), error=str(g.get("error", "")),
                tokens=[Token(int(t["id"]), str(t.get("text", "")), float(t.get("logprob", 0.0)),
                              int(t.get("index", 0)), t.get("top", []))
                        for t in g.get("tokens", [])])

    def generate(self, prompt: str | Sequence[int], *,
                 options: GenerationOptions | dict[str, Any] | None = None,
                 on_token: Callable[[Token], None] | None = None) -> Generation:
        params = self._generation_params(options, on_token is not None)
        if isinstance(prompt, str):
            params["prompt"] = prompt
        else:
            params["tokens"] = [int(x) for x in prompt]
        return self._run_generation("generate", params, on_token)

    def chat(self, messages: Iterable[ChatMessage | dict[str, Any]], *,
             options: GenerationOptions | dict[str, Any] | None = None,
             enable_thinking: bool | None = None,
             tools: Sequence[dict[str, Any]] | None = None,
             on_token: Callable[[Token], None] | None = None) -> Generation:
        params = self._generation_params(options, on_token is not None)
        params["messages"] = _messages(messages)
        if enable_thinking is not None:
            params["enable_thinking"] = enable_thinking
        if tools:
            params["tools"] = list(tools)
        return self._run_generation("chat", params, on_token)

    def generate_batch(self, prompts: Sequence[str], *,
                       options: GenerationOptions | dict[str, Any] | None = None) -> list[Generation]:
        params: dict[str, Any] = {"prompts": list(prompts)}
        if options is not None:
            params["options"] = (options.to_wire() if isinstance(options, GenerationOptions)
                                 else dict(options))
        out = []
        for g in self._call("generate_batch", params) or []:
            out.append(Generation(
                text=str(g.get("text", "")), finish_reason=str(g.get("finish_reason", "")),
                prompt_tokens=int(g.get("prompt_tokens", 0)),
                completion_tokens=int(g.get("completion_tokens", 0)),
                timed_out=bool(g.get("timed_out", False)),
                cancelled=bool(g.get("cancelled", False)), error=str(g.get("error", ""))))
        return out

    # -- research
    def capture_ffn(self, texts: Sequence[str], *, layer: int = -1, token_slot: int = -1,
                    wait_ms: int = 0) -> FFNActivations:
        r = self._call("research.capture_ffn", {"texts": list(texts), "layer": layer,
                                                "token_slot": token_slot, "wait_ms": wait_ms})
        return FFNActivations.from_wire(r)

    def capture_hidden(self, texts: Sequence[str], *, wait_ms: int = 0) -> HiddenActivations:
        r = self._call("research.capture_hidden", {"texts": list(texts), "wait_ms": wait_ms})
        nt, nl, nk, ne = (int(r["n_texts"]), int(r["n_layers"]),
                          int(r["n_tokens"]), int(r["n_embd"]))
        return HiddenActivations(_unpack_f32(r["data"], nt * nl * nk * ne), nt, nl, nk, ne)

    def embedding(self, texts: Sequence[str]) -> EmbeddingRows:
        r = self._call("research.embedding", {"texts": list(texts)})
        nt, ne = int(r["n_texts"]), int(r["n_embd"])
        return EmbeddingRows(_unpack_f32(r["data"], nt * ne), nt, ne)

    def pattern(self, activations: FFNActivations, *, top_k: int = 0, half: int = 0,
                zscore: bool = True) -> FFNPattern:
        r = self._call("research.pattern_top", {"activations": activations.to_wire(),
                                                "options": {"top_k": top_k, "half": half,
                                                            "zscore": bool(zscore)}})
        nt, nl, tk = int(r["n_texts"]), int(r["n_layers"]), int(r["top_k"])
        n = nt * nl * tk
        return FFNPattern(_unpack_i32(r["ids"], n), _unpack_f32(r["z"], n),
                          nt, nl, tk, int(r["dim"]))

    def similarity(self, source: FFNPattern | FFNActivations, *,
                   layers: Sequence[int] | None = None,
                   chance_baseline: float = 0.0) -> list[list[float]]:
        params: dict[str, Any] = {"chance_baseline": float(chance_baseline)}
        if isinstance(source, FFNPattern):
            params["pattern"] = source.to_wire()
        elif isinstance(source, FFNActivations):
            params["activations"] = source.to_wire()
        else:
            raise TypeError("source must be an FFNPattern or FFNActivations")
        if layers:
            params["layers"] = [int(x) for x in layers]
        r = self._call("research.similarity", params)
        n = int(r["n"])
        flat = [float(x) for x in r["matrix"]]
        return [flat[i * n:(i + 1) * n] for i in range(n)]

    def shared_concepts(self, background: FFNActivations, words: Sequence[str],
                        query: FFNActivations, indices: Sequence[int], *,
                        labels: Sequence[str] | None = None, n_concepts: int = 24,
                        layers: Sequence[int] | None = None, seed: int = 0,
                        top: int = 8) -> SharedConcepts:
        concepts: dict[str, Any] = {"n_concepts": int(n_concepts), "seed": int(seed)}
        if layers:
            concepts["layers"] = [int(x) for x in layers]
        params: dict[str, Any] = {"background": background.to_wire(),
                                  "words": list(words), "concepts": concepts,
                                  "query": query.to_wire(),
                                  "indices": [int(x) for x in indices], "top": int(top)}
        if labels:
            params["labels"] = list(labels)
        r = self._call("research.shared_concepts", params)
        return SharedConcepts(
            results=[SharedConcept(**x) for x in r.get("results", [])],
            n=int(r.get("n", 0)), overlap=float(r.get("overlap", 0.0)),
            overlap_z=float(r.get("overlap_z", 0.0)),
            shared_total=float(r.get("shared_total", 0.0)))

    def verify_candidates(self, background: FFNActivations, words: Sequence[str],
                          query: FFNActivations, member_indices: Sequence[int],
                          member_counts: Sequence[int], pair_indices: Sequence[int], *,
                          labels: Sequence[str] | None = None, n_concepts: int = 24,
                          layers: Sequence[int] | None = None,
                          seed: int = 0) -> list[list[float]]:
        concepts: dict[str, Any] = {"n_concepts": int(n_concepts), "seed": int(seed)}
        if layers:
            concepts["layers"] = [int(x) for x in layers]
        params: dict[str, Any] = {"background": background.to_wire(),
                                  "words": list(words), "concepts": concepts,
                                  "query": query.to_wire(),
                                  "member_indices": [int(x) for x in member_indices],
                                  "member_counts": [int(x) for x in member_counts],
                                  "pair_indices": [int(x) for x in pair_indices]}
        if labels:
            params["labels"] = list(labels)
        r = self._call("research.verify_candidates", params)
        n_pairs, n_groups = int(r["n_pairs"]), int(r["n_groups"])
        flat = [float(x) for x in r["scores"]]
        return [flat[i * n_groups:(i + 1) * n_groups] for i in range(n_pairs)]


def client(ctx: Any) -> CapiClient:
    """The C API client for this hook's request.

    ``ctx`` is the hook context (``HookContext``): the UI put the worker's
    endpoint in ``ctx.capi``.
    """
    spec = getattr(ctx, "capi", None)
    if not spec:
        raise CapiError(
            "this request has no C API endpoint: configure 'capi' on the worker "
            "in the router config, or 'capi.url' in ui.json")
    return CapiClient(spec.get("url", ""), spec.get("token", ""),
                      spec.get("timeout_s", 120.0))
