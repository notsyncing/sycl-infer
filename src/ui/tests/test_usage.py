import pytest

from sycl_infer_ui.usage import (
    MessageAccumulator,
    SSEFramer,
    StreamTap,
    choices_from_response,
    is_usage_only_frame,
    message_from_response,
    message_text,
    parse_frame,
)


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


def test_message_accumulator_merges_stream_fragments():
    acc = MessageAccumulator()
    for choice in [
        {"delta": {"reasoning_content": "think "}},
        {"delta": {"content": "he"}},
        {"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                  "function": {"name": "look", "arguments": "{\"q\":"}}]}},
        {"delta": {"content": "llo"}},
        {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}},
        {"delta": {}, "finish_reason": "tool_calls"},
    ]:
        acc.observe(choice)
    assert acc.text() == "think hello"
    assert acc.first().finish_reason == "tool_calls"
    assert acc.message() == {
        "role": "assistant", "content": "hello", "reasoning_content": "think ",
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "look", "arguments": "{\"q\":1}"}}],
    }


def test_message_accumulator_handles_legacy_shapes():
    acc = MessageAccumulator()
    acc.observe({"text": "plain"})
    acc.observe({"delta": {"function_call": {"name": "f", "arguments": "{}"}}})
    assert acc.text() == "plain"
    assert acc.message()["tool_calls"][0]["function"] == {"name": "f", "arguments": "{}"}


def test_message_from_response_shapes():
    msg = message_from_response({"choices": [{"message": {
        "content": "a", "reasoning": "r",
        "function_call": {"name": "f", "arguments": "{}"}}}]})
    assert msg["reasoning_content"] == "r"
    assert msg["tool_calls"][0]["function"]["name"] == "f"
    assert message_text(msg) == "ra"
    assert message_from_response({"choices": [{"text": "legacy"}]})["content"] == "legacy"
    assert message_from_response({"error": {}}) == {"role": "assistant", "content": ""}


def test_message_accumulator_keeps_parallel_tool_calls_apart():
    acc = MessageAccumulator()
    acc.observe({"delta": {"tool_calls": [
        {"index": 0, "id": "a", "function": {"name": "f", "arguments": "{\"x\":"}}]}})
    acc.observe({"delta": {"tool_calls": [
        {"index": 1, "id": "b", "function": {"name": "g", "arguments": "{}"}}]}})
    acc.observe({"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}})
    calls = acc.message()["tool_calls"]
    assert [c["id"] for c in calls] == ["a", "b"]
    assert calls[0]["function"]["arguments"] == "{\"x\":1}"
    assert calls[1]["function"]["name"] == "g"


def test_message_accumulator_keeps_choices_apart():
    acc = MessageAccumulator()
    acc.observe({"index": 0, "delta": {"content": "a"}})
    acc.observe({"index": 1, "delta": {"content": "b"}})
    acc.observe({"index": 0, "delta": {"content": "1"}, "finish_reason": "stop"})
    assert acc.message()["content"] == "a1"
    entries = acc.entries()
    assert [e["index"] for e in entries] == [0, 1]
    assert [e["message"]["content"] for e in entries] == ["a1", "b"]
    assert entries[0]["finish_reason"] == "stop"


def test_choices_from_response_keeps_every_choice():
    entries = choices_from_response({"choices": [
        {"index": 0, "message": {"content": "x"}, "finish_reason": "stop"},
        {"index": 1, "message": {"content": "y"}, "finish_reason": "length"},
    ]})
    assert [(e["index"], e["message"]["content"], e["finish_reason"]) for e in entries] == [
        (0, "x", "stop"), (1, "y", "length")]
