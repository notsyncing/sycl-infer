import time

import pytest

from sycl_infer_ui.metrics import InFlight, Metrics, RequestRecord


def rec(i, *, model="m", prompt=100, completion=10, cached=50, ttft=200.0, decode_s=0.5,
        status=200, age_s=0.0):
    return RequestRecord(
        id=f"r{i}", t0=time.time() - age_s, model=model, path="/v1/chat/completions",
        stream=True, status=status, prompt_tokens=prompt, completion_tokens=completion,
        cached_tokens=cached, ttft_ms=ttft, duration_ms=1000.0, decode_s=decode_s,
        decode_tps=((completion - 1) / decode_s) if decode_s else None,
        finish_reason="stop",
    )


def test_summary_rates_are_token_weighted():
    m = Metrics()
    m.record(rec(1, prompt=100, completion=11, ttft=200.0, decode_s=0.5))
    m.record(rec(2, prompt=900, completion=91, ttft=800.0, decode_s=2.0))
    s = m.summary()
    assert s["requests"] == 2
    assert s["prompt_tokens"] == 1000
    assert s["cached_tokens"] == 100
    assert s["cache_hit_rate"] == pytest.approx(0.1)
    assert s["avg_ttft_ms"] == pytest.approx(500.0)
    assert s["avg_prefill_tps"] == pytest.approx(1000 / 1.0)
    assert s["avg_decode_tps"] == pytest.approx((10 + 90) / 2.5)


def test_cache_hit_rate_is_null_without_prompt_tokens():
    m = Metrics()
    m.record(rec(1, prompt=0, completion=0, cached=0, ttft=None, decode_s=0.0))
    s = m.summary()
    assert s["cache_hit_rate"] is None
    assert s["avg_prefill_tps"] is None
    assert s["avg_decode_tps"] is None


def test_window_excludes_old_records():
    m = Metrics()
    m.record(rec(1, age_s=0))
    m.record(rec(2, age_s=120))
    assert m.summary(60)["requests"] == 1
    assert m.summary(None)["requests"] == 2


def test_per_model_and_series():
    m = Metrics()
    base = int(time.time() // 10) * 10
    r1 = rec(1, model="a", prompt=10)
    r1.t0 = base + 1
    r2 = rec(2, model="b", prompt=20)
    r2.t0 = base + 11
    m.record(r1)
    m.record(r2)
    pm = {x["model"]: x for x in m.per_model(300)}
    assert pm["a"]["prompt_tokens"] == 10
    assert pm["b"]["prompt_tokens"] == 20
    series = m.series(300, 10)
    assert sum(x["prompt_tokens"] for x in series) == 30
    assert len(series) == 2


def test_save_and_load_roundtrip(tmp_path):
    path = str(tmp_path / "metrics.json")
    m = Metrics()
    m.record(rec(1, model="a"))
    m.save(path)
    n = Metrics()
    assert n.load(path)
    assert n.summary()["requests"] == 1
    assert n.summary()["prompt_tokens"] == 100
    assert n.recent(5)[0]["model"] == "a"


def test_reset():
    m = Metrics()
    m.record(rec(1))
    m.reset()
    assert m.summary()["requests"] == 0
    assert m.recent() == []


def test_inflight_registry_counts_live_tokens():
    m = Metrics()
    m.begin(InFlight(id="r1", t0=time.time() - 1.0, model="m", path="/v1/chat/completions",
                     stream=True, client_ip="127.0.0.1"))
    m.token("r1", 2)
    rows = m.inflight()
    assert len(rows) == 1
    r = rows[0]
    assert r["id"] == "r1" and r["client_ip"] == "127.0.0.1"
    assert r["completion_tokens"] == 2
    assert r["elapsed_ms"] >= 1000.0
    assert r["first_token_ms"] is not None
    m.end("r1")
    assert m.inflight() == []
    # an id that is not live is a no-op, not an error
    m.token("gone")
    m.end("gone")


def test_client_ip_is_persisted(tmp_path):
    path = str(tmp_path / "metrics.json")
    m = Metrics()
    r = rec(1)
    r.client_ip = "10.1.2.3"
    r.forwarded_for = "198.51.100.7"
    m.record(r)
    m.save(path)
    n = Metrics()
    assert n.load(path)
    row = n.recent(1)[0]
    assert row["client_ip"] == "10.1.2.3"
    assert row["forwarded_for"] == "198.51.100.7"
