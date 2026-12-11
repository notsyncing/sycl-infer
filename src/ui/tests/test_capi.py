"""The C API client hooks use to reach the worker's loaded model.

A fake C API plane (the same JSON-RPC NDJSON protocol as the worker's) keeps
this hermetic: what is tested is the UI's endpoint resolution, the client's
marshalling and the hook context, not the engine.
"""

import base64
import json
import socket
import struct
import threading

import pytest

from sycl_infer_ui.config import CapiConfig, CapiEndpoint, HookConfig, PluginConfig, RouterModel, UIConfig
from sycl_infer_ui.hooks import HookManager
from sycl_infer_ui.plugin import capi

N_TEXTS, N_LAYERS, N_FF = 2, 1, 2
ACT = [0.5, -1.0, 2.0, 3.0, 4.0, -2.0, 0.25, 8.0]  # [text][layer][2*n_ff]
IDS = [1, 3]
Z = [2.5, -0.5]
MATRIX = [1.0, 0.5, 0.5, 1.0]
GEN = {"text": " Paris", "finish_reason": "stop", "prompt_tokens": 5,
       "completion_tokens": 1, "timed_out": False, "cancelled": False}


def _b64_f32(values):
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()


def _b64_i32(values):
    return base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode()


class FakeCapi:
    """A minimal C API plane in a thread; records the requests it saw."""

    def __init__(self, token=""):
        self.token = token
        self.requests = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass

    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._conn, args=(conn,), daemon=True).start()

    def _conn(self, conn):
        f = conn.makefile("rwb")
        for line in f:
            req = json.loads(line)
            self.requests.append(req)
            base = {"jsonrpc": "2.0", "id": req["id"]}
            method = req["method"]
            if method == "hello":
                if self.token and req["params"].get("token") != self.token:
                    f.write(json.dumps({**base, "error": {"code": -32001,
                                                          "message": "bad or missing token"}}).encode() + b"\n")
                    f.flush()
                    continue
                reply = {**base, "result": {"protocol": 1,
                                            "worker": {"model_id": "fake", "n_layer": N_LAYERS,
                                                       "n_ff": N_FF}}}
            elif method == "info":
                reply = {**base, "result": {"model_id": "fake", "n_layer": N_LAYERS, "n_ff": N_FF}}
            elif method == "stats":
                reply = {**base, "result": {"inflight": 0, "waiting": 0}}
            elif method == "tokenize":
                reply = {**base, "result": {"ids": [1, 2, 3]}}
            elif method == "detokenize":
                reply = {**base, "result": {"text": "hi"}}
            elif method == "render_chat":
                reply = {**base, "result": {"text": "<chat>", "ids": [4, 5]}}
            elif method in ("generate", "chat"):
                if req["params"].get("stream"):
                    f.write(json.dumps({**base, "result": {"token": {"id": 7, "text": " Par",
                                                                     "logprob": -0.1,
                                                                     "index": 0}}}).encode() + b"\n")
                    f.write(json.dumps({**base, "result": {"token": {"id": 8, "text": "is",
                                                                     "logprob": -0.2,
                                                                     "index": 1}}}).encode() + b"\n")
                    # a stream's last frame wraps the summary
                    reply = {**base, "result": {"generation": GEN}}
                else:
                    # a blocking call returns the generation fields directly
                    reply = {**base, "result": GEN}
            elif method == "generate_batch":
                reply = {**base, "result": [GEN, {**GEN, "text": " Berlin"}]}
            elif method == "research.capture_ffn":
                reply = {**base, "result": {"data": _b64_f32(ACT), "n_texts": N_TEXTS,
                                            "n_layers": N_LAYERS, "n_ff": N_FF}}
            elif method == "research.capture_hidden":
                reply = {**base, "result": {"data": _b64_f32([1.0, 2.0]), "n_texts": 1,
                                            "n_layers": 1, "n_tokens": 1, "n_embd": 2}}
            elif method == "research.embedding":
                reply = {**base, "result": {"data": _b64_f32([1.0, 2.0, 3.0, 4.0]),
                                            "n_texts": 2, "n_embd": 2}}
            elif method == "research.pattern_top":
                reply = {**base, "result": {"ids": _b64_i32(IDS), "z": _b64_f32(Z),
                                            "n_texts": N_TEXTS, "n_layers": N_LAYERS,
                                            "top_k": 1, "dim": 2 * N_FF}}
            elif method == "research.similarity":
                reply = {**base, "result": {"n": 2, "matrix": MATRIX}}
            elif method == "research.shared_concepts":
                reply = {**base, "result": {"n": 1, "overlap": 0.25, "overlap_z": 1.5,
                                            "shared_total": 0.75,
                                            "results": [{"index": 2, "probability": 0.9,
                                                         "overlap": 0.25, "overlap_z": 1.5,
                                                         "excess": 0.75, "label": "fruit",
                                                         "top_words": "apple pear"}]}}
            elif method == "research.verify_candidates":
                reply = {**base, "result": {"n_pairs": 1, "n_groups": 2,
                                            "scores": [0.5, 1.5]}}
            else:
                reply = {**base, "error": {"code": -32601, "message": "unknown method"}}
            f.write(json.dumps(reply).encode() + b"\n")
            f.flush()


class Ctx:
    """What plugin code sees of a hook context."""

    def __init__(self, endpoint):
        self.capi = endpoint and {"url": endpoint.url, "token": endpoint.token,
                                  "timeout_s": endpoint.timeout_s, "model": "m"}


def test_client_roundtrip():
    srv = FakeCapi()
    try:
        with capi.CapiClient(srv.url()) as c:
            assert c.worker["model_id"] == "fake"
            assert c.info()["model_id"] == "fake"
            assert c.stats()["inflight"] == 0
            assert c.tokenize("hello") == [1, 2, 3]
            assert c.detokenize([1, 2]) == "hi"
            assert c.render_chat([{"role": "user", "content": "q"}]) == "<chat>"
            gen = c.generate("hi", options={"max_tokens": 4, "temperature": 0})
            assert gen.text == " Paris" and gen.completion_tokens == 1
            gen = c.chat([capi.ChatMessage(role="user", content="hi")])
            assert gen.finish_reason == "stop"
            tok = []
            gen = c.chat([{"role": "user", "content": "hi"}], on_token=tok.append)
            assert [t.text for t in tok] == [" Par", "is"]
            assert gen.text == " Paris"
            batch = c.generate_batch(["a", "b"])
            assert [g.text for g in batch] == [" Paris", " Berlin"]
            act = c.capture_ffn(["a", "b"], layer=0)
            assert (act.n_texts, act.n_layers, act.n_ff) == (N_TEXTS, N_LAYERS, N_FF)
            assert act.data == pytest.approx(ACT)
            pat = c.pattern(act, top_k=1)
            assert pat.ids == IDS and pat.z == pytest.approx(Z)
            assert pat.dim == 2 * N_FF
            sim = c.similarity(pat)
            assert sim[0] + sim[1] == pytest.approx(MATRIX)
            shared = c.shared_concepts(act, ["a", "b"], act, [0, 1], n_concepts=2, top=3)
            assert shared.n == 1 and shared.results[0].label == "fruit"
            assert shared.shared_total == pytest.approx(0.75)
            scores = c.verify_candidates(act, ["a", "b"], act, [0, 1], [2], [0, 1])
            assert scores[0] == pytest.approx([0.5, 1.5])
            hid = c.capture_hidden(["a"])
            assert (hid.n_layers, hid.n_tokens, hid.n_embd) == (1, 1, 2)
            emb = c.embedding(["a", "b"])
            assert emb.data == pytest.approx([1.0, 2.0, 3.0, 4.0])
    finally:
        srv.close()


def test_client_handshake_and_error():
    srv = FakeCapi(token="sekrit")
    try:
        c = capi.CapiClient(srv.url(), token="sekrit")
        assert c.info()["model_id"] == "fake"
        c.close()
        bad = capi.CapiClient(srv.url(), token="wrong")
        with pytest.raises(capi.CapiError, match="token"):
            bad.info()
        bad.close()
        # an RPC-level error surfaces as CapiError, not a crash
        c = capi.CapiClient(srv.url(), token="sekrit")
        with pytest.raises(capi.CapiError, match="unknown method"):
            c._call("nope")
        c.close()
    finally:
        srv.close()


def test_client_needs_an_endpoint():
    with pytest.raises(capi.CapiError, match="no C API endpoint"):
        capi.client(Ctx(None))


def test_client_from_context():
    srv = FakeCapi()
    try:
        c = capi.client(Ctx(CapiEndpoint(srv.url(), "", 5.0)))
        assert c.info()["model_id"] == "fake"
        c.close()
    finally:
        srv.close()


def test_capi_for_prefers_the_router_entry():
    cfg = UIConfig(capi=CapiConfig(url="http://127.0.0.1:9", token="d"))
    m = RouterModel(id="qwen", capi_host="bench-host", capi_port=18083, capi_token="t")
    cfg.router_models.append(m)
    ep = cfg.capi_for("qwen")
    assert ep.url == "http://bench-host:18083" and ep.token == "t"
    assert cfg.capi_for("other").url == "http://127.0.0.1:9"
    # a wildcard bind is reached on loopback
    m.capi_host = "0.0.0.0"
    assert cfg.capi_for("qwen").url == "http://127.0.0.1:18083"
    cfg.router_models.clear()
    cfg.capi = CapiConfig()
    assert cfg.capi_for("qwen") is None


HOOK = """
from sycl_infer_ui.plugin import hook, main, capi

@hook("before_request")
def probe(req, ctx):
    w = capi.client(ctx)
    text = w.chat([{"role": "user", "content": "q"}]).text.strip()
    sim = w.similarity(w.pattern(w.capture_ffn(["a", "b"], layer=0), top_k=1))
    req.inject_system("answer=%s sim=%.2f" % (text, sim[0][1]))

if __name__ == "__main__":
    main()
"""


async def test_hook_subprocess_uses_the_capi_plane(tmp_path):
    srv = FakeCapi()
    try:
        path = tmp_path / "probe.py"
        path.write_text(HOOK, encoding="utf-8")
        hm = HookManager([HookConfig(name="probe", path=str(path), timeout_ms=10000)],
                         plugin=PluginConfig(),
                         capi=lambda model: CapiEndpoint(srv.url(), "", 10.0))
        out = await hm.run_before_request({"messages": [{"role": "user", "content": "q"}]},
                                         request_id="r1", model="m",
                                         path="/v1/chat/completions", client="chat")
        assert out.short is None
        assert out.body["messages"][0] == {"role": "system", "content": "answer=Paris sim=0.50"}
    finally:
        srv.close()


async def test_hook_without_capi_endpoint_gets_none(tmp_path):
    path = tmp_path / "probe.py"
    path.write_text(HOOK, encoding="utf-8")
    hm = HookManager([HookConfig(name="probe", path=str(path), timeout_ms=10000)],
                     capi=lambda model: None)
    out = await hm.run_before_request({"messages": []}, request_id="r1", model="m",
                                     path="/v1/chat/completions", client="chat")
    assert out.short is None
    assert out.body["messages"] == []  # the hook failed, the request went on
