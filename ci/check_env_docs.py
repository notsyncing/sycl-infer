#!/usr/bin/env python3
"""Env-documentation gate.

Every ``PF_*`` variable read in ``src/**/*.{cpp,h}`` must have a documented A/B
reference in ``docs/PERFORMANCE.md``, ``AGENTS.md`` or ``docs/design/*.md``.
A variable that has none is either a missing doc or an internal knob that is
intentionally not part of the documented tuning surface; the latter go in
``ci/env_docs_allowlist.txt`` with a reason.

Reads are recognised by the env helpers in ``src/common/env.h`` and by the
device-profile overrides in ``src/device/device_profile.h`` (both ultimately
call ``getenv``): ``env::flag/str/i32/f32``, ``SI_ENV_FLAG/SI_ENV_I32``,
``std::getenv``, ``si::dev::profile_flag/profile_int``.  Plain ``setenv``
writes and comments are not reads.

The allowlist is per name, never per prefix, and a stale row (a name no longer
read in ``src``) is an error, so it cannot rot into a blanket exemption.
Exit 0 with a summary, or 1 with one ``name: file:line`` line per violation.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"
ALLOWLIST = ROOT / "ci/env_docs_allowlist.txt"
DOC_FILES = [
    ROOT / "AGENTS.md",
    ROOT / "docs/PERFORMANCE.md",
    *sorted((ROOT / "docs/design").glob("*.md")),
]

NAME_RE = re.compile(r"PF_[A-Za-z0-9_]+")
# A helper call and its PF_* name literal sit on one line, but the name argument
# can be preceded by a nested call (e.g. dev_queue(cur_dev)), which a flat
# `[^()]` gap cannot cross.  Match only the helper's open paren, then walk the
# line with a depth counter to find the first PF_* string literal inside the
# call.  This is a small scanner, not a C++ parser: it stays deterministic,
# ignores parens inside string literals, and keeps the exact file:line of the
# call for reporting.
HELPER_RE = re.compile(
    r"\b(?:si::env::(?:flag|str|i32|f32)|env::(?:flag|str|i32|f32)"
    r"|SI_ENV_(?:FLAG|I32)|(?:std::)?getenv"
    r"|si::dev::profile_(?:flag|int|str))\s*\("
)
PF_LITERAL_RE = re.compile(r'"(PF_[A-Za-z0-9_]+)"')


def find_read_names(line: str) -> list[str]:
    """PF_* names passed as a literal to an env/profile helper on this line."""
    found: list[str] = []
    for m in HELPER_RE.finditer(line):
        depth, i = 1, m.end()
        while i < len(line):
            c = line[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            elif c == '"':
                j = i + 1
                while j < len(line) and line[j] != '"':
                    j += 2 if line[j] == "\\" else 1
                lit = PF_LITERAL_RE.fullmatch(line[i : j + 1])
                if lit:
                    found.append(lit.group(1))
                    break
                i = j
            i += 1
    return found


def strip_comments(text: str) -> str:
    """Blank out // and /* */ comments, preserving offsets and string literals."""
    out: list[str] = []
    i, n, state = 0, len(text), "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state, i = "line", i + 2
                out.append("  ")
                continue
            if c == "/" and nxt == "*":
                state, i = "block", i + 2
                out.append("  ")
                continue
            if c in ('"', "'"):
                state = "str" if c == '"' else "char"
            out.append(c)
            i += 1
        elif state == "line":
            out.append("\n" if c == "\n" else " ")
            if c == "\n":
                state = "code"
            i += 1
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:  # str / char literal: keep it verbatim so "//" inside it is safe
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if (state == "str" and c == '"') or (state == "char" and c == "'"):
                state = "code"
            i += 1
    return "".join(out)


def collect_reads() -> dict[str, list[str]]:
    """PF_* name -> sorted list of src-relative file:line read sites."""
    reads: dict[str, list[str]] = {}
    for path in sorted(SRC_ROOT.rglob("*")):
        if path.suffix not in (".cpp", ".h"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        text = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(text.splitlines(), 1):
            for name in find_read_names(line):
                site = f"{rel}:{lineno}"
                sites = reads.setdefault(name, [])
                if site not in sites:
                    sites.append(site)
    return reads


def documented_names() -> set[str]:
    names: set[str] = set()
    for path in DOC_FILES:
        if path.is_file():
            names.update(NAME_RE.findall(path.read_text(encoding="utf-8", errors="replace")))
    return names


def parse_allowlist() -> tuple[dict[str, str], list[str]]:
    rows: dict[str, str] = {}
    errors: list[str] = []
    if not ALLOWLIST.is_file():
        return rows, [f"missing allowlist: {ALLOWLIST.relative_to(ROOT).as_posix()}"]
    for ln, line in enumerate(ALLOWLIST.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, reason = line.partition("#")
        name = name.strip()
        if not NAME_RE.fullmatch(name):
            errors.append(f"allowlist:{ln}: expected a PF_* name, got {line!r}")
            continue
        if name in rows:
            errors.append(f"allowlist:{ln}: duplicate row for {name}")
            continue
        rows[name] = reason.strip() or "no reason given"
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print every undocumented name, allowlisted or not")
    args = ap.parse_args()

    reads = collect_reads()
    docs = documented_names()
    allow, errors = parse_allowlist()

    for name in sorted(allow):
        if name not in reads:
            errors.append(f"allowlist: {name}: stale row, not read in src/")
    for name in sorted(allow):
        if name in docs:
            errors.append(f"allowlist: {name}: now documented, drop the row")

    undocumented = sorted(set(reads) - docs)
    pending = [n for n in undocumented if n not in allow]
    for name in pending:
        errors.append(f"{name}: undocumented ({', '.join(reads[name])})")

    sites = sum(len(v) for v in reads.values())
    print(
        f"[env-docs] {len(reads)} PF_* vars ({sites} reads): "
        f"{len(reads) - len(undocumented)} documented, "
        f"{len(undocumented)} undocumented "
        f"({len(undocumented) - len(pending)} allowlisted, {len(pending)} missing)"
    )
    if args.list:
        for name in undocumented:
            state = f"allowlisted: {allow[name]}" if name in allow else "MISSING"
            print(f"  {name:30} {state:60} {', '.join(reads[name])}")
    if errors:
        print(f"[env-docs] FAIL ({len(errors)} issue(s))")
        for e in errors:
            print("  " + e)
        return 1
    print("[env-docs] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
