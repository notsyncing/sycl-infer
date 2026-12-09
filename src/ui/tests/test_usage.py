import pytest

from sycl_infer_ui.usage import SSEFramer, StreamTap, is_usage_only_frame, parse_frame


def test_frame_split_across_chunks():
    f = SSEFramer()
    data = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
    assert f.feed(data[:9]) == []
    out = f.feed(data[9:])
    assert len(out) == 1
    assert out[0] == data


def test_crlf_and_multiple_frames():
    f = SSEFramer()
    out = f.feed(b'data: {"a":1}\r\n\r\ndata: {"b":2}\r\n\r\n')
    assert [parse_frame(x).data for x in out] == [{"a": 1}, {"b": 2}]


def test_done_and_comment_frames():
    assert parse_frame(b"data: [DONE]\n\n").done
    assert parse_frame(b": keep-alive\n\n").data is None


def test_usage_only_frame_detection():
    assert is_usage_only_frame({"usage": {"prompt_tokens": 1}, "choices": []})
    assert is_usage_only_frame({"usage": {"prompt_tokens": 1}})
    assert not is_usage_only_frame({"usage": {"prompt_tokens": 1}, "choices": [{"delta": {}}]})


def test_tap_timing_and_rates():
    tap = StreamTap()
    frames = [
        b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        (b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":11,'
         b'"prompt_tokens_details":{"cached_tokens":50}}}\n\n'),
        b"data: [DONE]\n\n",
    ]
    for raw in frames:
        tap.observe(parse_frame(raw))
    tap.first_token = tap.started + 0.2
    tap.last_token = tap.started + 0.7
    fin = tap.finalize()
    assert fin["ttft_ms"] == pytest.approx(200.0)
    assert fin["decode_tps"] == pytest.approx(10 / 0.5)
    assert fin["prefill_tps"] == pytest.approx(500.0)
    assert tap.usage == {"prompt": 100, "completion": 11, "cached": 50, "reasoning": 0}
    assert tap.finish_reason == "stop"
    assert tap.saw_done
