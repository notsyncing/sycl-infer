"""Process-lifetime shared state for Python hook scripts.

The store lives in the UI process's memory only: it is created with the app,
shared by every hook script, and dropped when the process exits - nothing is
written to disk.  A script never touches the live store: it receives a
snapshot in its protocol context and returns the mutations it made, which the
process applies after the script exits.  That keeps ``subprocess`` and
``in_process`` scripts behaviourally identical and makes one script's edits
atomic from every other script's point of view.
"""

from __future__ import annotations

import copy
import json
from typing import Any

# A snapshot travels in every hook payload, so the store is bounded like a
# request body instead of growing for the whole process lifetime.
MAX_SHARED_BYTES = 1_048_576


class SharedError(ValueError):
    pass


class SharedStore:
    """A JSON-valued key/value store owned by the UI process."""

    def __init__(self, max_bytes: int = MAX_SHARED_BYTES) -> None:
        self._data: dict[str, Any] = {}
        self.max_bytes = max_bytes

    def __len__(self) -> int:
        return len(self._data)

    def snapshot(self) -> dict[str, Any]:
        """A deep copy for one script, so it can never mutate the live store."""
        return copy.deepcopy(self._data)

    def apply(self, ops: Any) -> None:
        """Apply one script's mutations atomically.

        ``ops`` is the ordered list the script's ``ctx.shared`` recorded -
        ``{"op": "set", "key": k, "value": v}``, ``{"op": "delete", "key": k}``
        or ``{"op": "clear"}``.  Either every op is applied or none is: an
        invalid op or an over-limit result leaves the store unchanged.
        """
        if ops is None:
            return
        if not isinstance(ops, list):
            raise SharedError("shared mutations must be a list")
        data = copy.deepcopy(self._data)
        for op in ops:
            if not isinstance(op, dict):
                raise SharedError("a shared mutation must be an object")
            kind = op.get("op")
            if kind == "clear":
                data.clear()
                continue
            if kind not in ("set", "delete"):
                raise SharedError(f"unknown shared mutation {kind!r}")
            key = op.get("key")
            if not isinstance(key, str) or not key:
                raise SharedError(f"shared {kind} needs a non-empty string key")
            if kind == "set":
                if "value" not in op:
                    raise SharedError("a shared set needs a value")
                data[key] = op["value"]
            else:
                data.pop(key, None)
        size = len(json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"))
        if size > self.max_bytes:
            raise SharedError(
                f"shared state would be {size} bytes, over the {self.max_bytes} limit")
        self._data = data
