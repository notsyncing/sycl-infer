from sycl_infer_ui.snapshot import merge_inflight


def ui_row(rid, **kw):
    base = {"id": rid, "t0": 1.0, "elapsed_ms": 1500.0, "model": "m",
            "path": "/v1/chat/completions", "stream": True, "source": "api",
            "client_ip": "127.0.0.1", "forwarded_for": "", "completion_tokens": 5,
            "first_token_ms": None}
    base.update(kw)
    return base


def seq(tag, **kw):
    base = {"id": 3, "tag": tag, "slot": 0, "prompt_tokens": 100, "prefill_done": 40,
            "generated": 2, "cached": 10, "phase": "prefill", "age_ms": 1200.0,
            "worker": "w1", "model": "m"}
    base.update(kw)
    return base


def test_merge_attaches_worker_progress_by_tag():
    rows = merge_inflight([ui_row("ui-1")], [seq("ui-1")])
    assert len(rows) == 1
    r = rows[0]
    assert r["prompt_tokens"] == 100
    assert r["prefill_done"] == 40
    assert r["prefill_pct"] == 0.4
    assert r["phase"] == "prefill"
    # the SSE count (5) is ahead of the last worker poll (2): show the live one
    assert r["generated"] == 5
    assert r["cached_tokens"] == 10
    assert r["external"] is False
    assert r["worker"] == "w1"


def test_merge_aggregates_n_choices_without_double_counting_the_prompt():
    rows = merge_inflight(
        [ui_row("ui-1")],
        [seq("ui-1", id=1, prompt_tokens=100, prefill_done=100, generated=5, phase="decode"),
         seq("ui-1", id=2, prompt_tokens=100, prefill_done=50, generated=1, phase="prefill")])
    r = rows[0]
    assert r["prompt_tokens"] == 100
    assert r["prefill_pct"] == 0.75
    assert r["generated"] == 6
    assert r["phase"] == "prefill"
    assert r["worker_sequences"] == 2


def test_external_sequence_is_listed_without_an_ip():
    rows = merge_inflight([ui_row("ui-1")], [seq(""), seq("other-client")])
    assert len(rows) == 3
    ext = rows[1:]
    for r in ext:
        assert r["source"] == "worker"
        assert r["client_ip"] == ""
        assert r["external"] is True
    assert ext[0]["prefill_pct"] == 0.4


def test_unmatched_ui_request_stays_queued():
    rows = merge_inflight([ui_row("ui-2")], [])
    r = rows[0]
    assert r["phase"] == "pending"
    assert r["prompt_tokens"] == 0
    assert r["prefill_pct"] is None


def test_a_first_token_means_decode_without_a_worker_match():
    rows = merge_inflight([ui_row("ui-2", first_token_ms=100.0)], [])
    assert rows[0]["phase"] == "decode"


def test_passthrough_request_is_forwarding():
    rows = merge_inflight([ui_row("ui-3", path="/v1/models", stream=False)], [])
    assert rows[0]["phase"] == "forwarding"


class FakePoller:
    def __init__(self, rows):
        self.rows = rows

    def snapshot(self):
        return self.rows


def test_a_decoding_choice_does_not_hide_a_waiting_one():
    rows = merge_inflight(
        [ui_row("ui-1")],
        [seq("ui-1", id=1, prompt_tokens=100, prefill_done=100, phase="decode"),
         seq("ui-1", id=2, prompt_tokens=100, prefill_done=0, phase="waiting")])
    r = rows[0]
    # one choice decoded, the other has not prefilled: not 100%
    assert r["prefill_pct"] == 0.5


def test_an_unreachable_worker_does_not_keep_reporting_sequences():
    from sycl_infer_ui.metrics import Metrics
    from sycl_infer_ui.snapshot import Snapshot

    snap = Snapshot(None, FakePoller([
        {"id": "w1", "reachable": False, "report": {"sequences": [seq("")]}},
        {"id": "w2", "reachable": True, "report": {"sequences": [seq("")]}},
    ]), Metrics(), None, None)
    rows = snap.worker_sequences()
    assert [r["worker"] for r in rows] == ["w2"]
