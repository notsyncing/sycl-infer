"""JSON with comments, the project's configuration dialect.

The C++ side parses it with nlohmann's ``ignore_comments``; Python's json has
no such switch, so this module strips comments while respecting strings and
escapes, then hands the result to the standard parser.

The string-awareness is the whole point: a URL such as ``http://host:8080``
inside a value contains ``//`` and must survive.  A naive regex would eat the
rest of that line.
"""

from __future__ import annotations

import json
from typing import Any


class JsoncError(ValueError):
    pass


def strip_comments(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escaped = False
    while i < n:
        c = text[i]
        if in_string:
            out.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            i += 1
            continue
        if c == '"':
            in_string = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                i += 2
                while i < n and text[i] not in "\r\n":
                    i += 1
                continue
            if nxt == "*":
                i += 2
                closed = False
                while i + 1 < n:
                    if text[i] == "*" and text[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    # Keep newlines so error line numbers stay meaningful.
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
                if not closed:
                    raise JsoncError("unterminated block comment")
                continue
        out.append(c)
        i += 1
    if in_string:
        raise JsoncError("unterminated string")
    return "".join(out)


def loads(text: str) -> Any:
    try:
        return json.loads(strip_comments(text))
    except json.JSONDecodeError as exc:
        raise JsoncError(str(exc)) from exc


def load_file(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return loads(f.read())
