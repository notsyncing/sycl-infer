import pytest

from sycl_infer_ui import jsonc


def test_comments_are_stripped_but_urls_survive():
    text = """{
      // a line comment
      "url": "http://127.0.0.1:8080/v1", /* block */
      "path": "a//b",
      "quote": "he said \\"// not a comment\\""
    }"""
    doc = jsonc.loads(text)
    assert doc["url"] == "http://127.0.0.1:8080/v1"
    assert doc["path"] == "a//b"
    assert doc["quote"] == 'he said "// not a comment"'


def test_multiline_block_comment_keeps_line_count():
    text = '{\n"a": 1, /* one\ntwo */\n"b": 2\n}'
    assert jsonc.loads(text) == {"a": 1, "b": 2}


def test_unterminated_block_comment_is_an_error():
    with pytest.raises(jsonc.JsoncError):
        jsonc.loads('{"a": 1 /* nope')


def test_unterminated_string_is_an_error():
    with pytest.raises(jsonc.JsoncError):
        jsonc.loads('{"a": "x}')
