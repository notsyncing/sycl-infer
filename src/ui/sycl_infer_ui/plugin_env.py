"""The Python environment a hook or tool script runs in.

A plugin may import the project's own Python binding (``sycl_infer``) and use
it in the same request: tokenize, run a small model over injected context, or
drive the C ABI through ``Model``.  The UI locates that binding for the script
instead of making every script vendor or build it:

* the interpreter's own ``sycl_infer`` (a wheel install, or a checkout the
  operator put on ``PYTHONPATH``), otherwise
* the repository's ``python/`` directory in a source checkout.

The native engine library is resolved by the binding itself - its bundled
``_lib`` in a wheel, or ``SYCL_INFER_LIB`` for a development build - so both
that variable and ``LD_LIBRARY_PATH`` (the oneAPI runtime closure) are passed
to the child.  Neither is a credential.  Anything else a script needs goes
through the per-script ``env`` or the shared ``plugin.env``.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from .config import PluginConfig

# Passed to plugin children: the development engine library and the oneAPI
# runtime that satisfies its NEEDED entries.  A wheel needs neither (the
# binding loads its bundled ``_lib``), and neither carries a secret.
_NATIVE_ENV = ("SYCL_INFER_LIB", "LD_LIBRARY_PATH")


def sycl_infer_root() -> str | None:
    """The directory to put on PYTHONPATH so ``import sycl_infer`` works."""
    try:
        spec = importlib.util.find_spec("sycl_infer")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        locs = list(spec.submodule_search_locations)
        if locs:
            return str(Path(locs[0]).parent)
    # src/ui/sycl_infer_ui/plugin_env.py -> repository root.
    repo = Path(__file__).resolve().parents[3]
    candidate = repo / "python"
    if (candidate / "sycl_infer" / "__init__.py").is_file():
        return str(candidate)
    return None


def python_paths(plugin: PluginConfig | None = None) -> list[str]:
    """Import roots for a plugin: configured ones first, then the binding."""
    out: list[str] = []
    if plugin:
        out.extend(p for p in plugin.python_path if p)
    root = sycl_infer_root()
    if root:
        out.append(root)
    return list(dict.fromkeys(out))


def extra_env(plugin: PluginConfig | None = None) -> dict[str, str]:
    """Environment additions for a plugin child: native runtime, then config."""
    out: dict[str, str] = {}
    for key in _NATIVE_ENV:
        value = os.environ.get(key)
        if value:
            out[key] = value
    if plugin:
        out.update(plugin.env)
    return out
