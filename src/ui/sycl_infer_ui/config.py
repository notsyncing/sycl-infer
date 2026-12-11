"""UI configuration: ui.json (JSONC), environment variables and CLI flags.

Precedence is CLI > environment > file > defaults.  The router's own config is
read only for facts the UI cannot invent: the router's address, its bearer
token, and each worker's control-plane address/token.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from . import jsonc


class ConfigError(ValueError):
    pass


@dataclass
class RouterModel:
    id: str
    backend: str = "llm"
    remote: bool = False
    control_host: str = ""
    control_port: int = 0
    control_token: str = ""
    # The worker's C API plane: a separate JSON-RPC listener for the Python
    # binding's surface on the loaded model (not the control plane).
    capi_host: str = ""
    capi_port: int = 0
    capi_token: str = ""
    device_group: str = "default"
    vram_budget_mb: int = 0
    kv_cap_mb: int = -1
    max_slots: int = -1


@dataclass
class RouterConfigInfo:
    listen_host: str = ""
    listen_port: int = 0
    bearer_tokens: list[str] = field(default_factory=list)
    models: list[RouterModel] = field(default_factory=list)


@dataclass
class HookConfig:
    name: str
    path: str
    events: list[str] = field(default_factory=lambda: ["before_request"])
    mode: str = "subprocess"
    timeout_ms: int = 2000
    on_error: str = "continue"
    order: int = 100
    match_model: list[str] = field(default_factory=list)
    match_path: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    max_output_bytes: int = 1_048_576


@dataclass
class CurlConfig:
    enabled: bool = True
    approval: str = "ask"
    allow_private: bool = False


@dataclass
class BashConfig:
    enabled: bool = False
    approval: str = "ask"
    workdir: str = "/workspace"
    timeout_s: int = 30
    max_output_bytes: int = 262_144
    allowed_commands: list[str] = field(default_factory=list)
    deny_patterns: list[str] = field(default_factory=list)


@dataclass
class PythonToolConfig:
    name: str
    path: str
    mode: str = "subprocess"
    timeout_s: int = 30
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    max_output_bytes: int = 1_048_576


@dataclass
class CapiConfig:
    """Default C API plane endpoint for hooks (the router entry wins)."""
    url: str = ""
    token: str = ""
    timeout_s: float = 120.0


@dataclass
class CapiEndpoint:
    """One resolved C API plane endpoint handed to a hook."""
    url: str
    token: str = ""
    timeout_s: float = 120.0


@dataclass
class PluginConfig:
    """Extra import roots and environment shared by hooks and Python tools."""
    python_path: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class MCPServerConfig:
    name: str
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class UIConfig:
    listen_host: str = "127.0.0.1"
    listen_port: int = 9090

    router_url: str = "http://127.0.0.1:8080"
    router_token: str = ""
    router_config_path: str = ""
    request_timeout_s: int = 3600

    metrics_file: str = ""
    poll_ms: int = 1000
    v1_proxy: bool = True

    ui_token: str = ""
    allow_private_network: bool = False

    hooks: list[HookConfig] = field(default_factory=list)
    plugin: PluginConfig = field(default_factory=PluginConfig)
    capi: CapiConfig = field(default_factory=CapiConfig)
    curl: CurlConfig = field(default_factory=CurlConfig)
    bash: BashConfig = field(default_factory=BashConfig)
    python_tools: list[PythonToolConfig] = field(default_factory=list)

    mcp_enabled: bool = True
    mcp_startup_timeout_s: int = 30
    mcp_call_timeout_s: int = 60
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)

    web_root: str = ""

    router_models: list[RouterModel] = field(default_factory=list)
    router_models_error: str = ""

    def capi_for(self, model: str) -> CapiEndpoint | None:
        """The C API plane for `model`: its worker entry, else the default.

        A hook runs in this UI process (or its child), not next to the model, so
        a call has to travel to the worker that owns it.  The router config
        names that worker's C API listener; without it, `capi.url` in ui.json
        is the fallback.
        """
        for m in self.router_models:
            if m.id == model and m.capi_port > 0:
                host = m.capi_host or "127.0.0.1"
                if host in ("0.0.0.0", "::"):
                    host = "127.0.0.1"
                return CapiEndpoint(f"http://{host}:{m.capi_port}", m.capi_token,
                                    self.capi.timeout_s)
        if self.capi.url:
            return CapiEndpoint(self.capi.url, self.capi.token, self.capi.timeout_s)
        return None


def _expand(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in env:
                raise ConfigError(f"environment variable '{name}' referenced in the config is not set")
            return env[name]
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", repl, value)
    if isinstance(value, list):
        return [_expand(v, env) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v, env) for k, v in value.items()}
    return value


def _check_keys(obj: dict[str, Any], allowed: set[str], where: str) -> None:
    if not isinstance(obj, dict):
        raise ConfigError(f"{where} must be an object")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown field(s): {', '.join(unknown)}")


def parse_host_port(text: str, where: str) -> tuple[str, int]:
    if not isinstance(text, str) or ":" not in text:
        raise ConfigError(f"{where}: expected host:port, got {text!r}")
    host, _, port_s = text.rpartition(":")
    if not host:
        raise ConfigError(f"{where}: empty host")
    try:
        port = int(port_s)
    except ValueError as exc:
        raise ConfigError(f"{where}: '{port_s}' is not a port number") from exc
    if not (0 < port < 65536):
        raise ConfigError(f"{where}: port {port} out of range")
    return host, port


def read_secret_file(path: str, where: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().rstrip("\r\n")
    except OSError as exc:
        raise ConfigError(f"{where}: cannot read {path}: {exc.strerror or exc}") from exc


def _str_list(obj: dict[str, Any], key: str, where: str) -> list[str]:
    v = obj.get(key, [])
    if not isinstance(v, list) or any(not isinstance(x, str) for x in v):
        raise ConfigError(f"{where}.{key} must be an array of strings")
    return list(v)


def _str_map(obj: dict[str, Any], key: str, where: str) -> dict[str, str]:
    v = obj.get(key, {})
    if not isinstance(v, dict) or any(not isinstance(x, str) for x in v.values()):
        raise ConfigError(f"{where}.{key} must be an object of string -> string")
    return dict(v)


def _int(obj: dict[str, Any], key: str, default: int, where: str) -> int:
    v = obj.get(key, default)
    if not isinstance(v, int) or isinstance(v, bool):
        raise ConfigError(f"{where}.{key} must be an integer")
    return v


def _bool(obj: dict[str, Any], key: str, default: bool, where: str) -> bool:
    v = obj.get(key, default)
    if not isinstance(v, bool):
        raise ConfigError(f"{where}.{key} must be a boolean")
    return v


def _str(obj: dict[str, Any], key: str, default: str, where: str) -> str:
    v = obj.get(key, default)
    if not isinstance(v, str):
        raise ConfigError(f"{where}.{key} must be a string")
    return v


def _approval(obj: dict[str, Any], where: str) -> str:
    v = _str(obj, "approval", "ask", where)
    if v not in ("auto", "ask", "deny"):
        raise ConfigError(f"{where}.approval must be auto|ask|deny")
    return v


def load_router_config(path: str, env: dict[str, str] | None = None) -> RouterConfigInfo:
    env = env if env is not None else dict(os.environ)
    try:
        doc = _expand(jsonc.load_file(path), env)
    except (OSError, jsonc.JsoncError) as exc:
        raise ConfigError(f"router config {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ConfigError(f"router config {path}: the document must be an object")
    info = RouterConfigInfo()
    rsec = doc.get("router", {})
    if isinstance(rsec, dict):
        listen = rsec.get("listen", "")
        if isinstance(listen, str) and listen:
            info.listen_host, info.listen_port = parse_host_port(listen, "router.listen")
        auth = rsec.get("auth", {})
        toks: Any = rsec.get("bearer_tokens", [])
        if isinstance(auth, dict) and "bearer_tokens" in auth:
            toks = auth["bearer_tokens"]
        if isinstance(toks, list):
            info.bearer_tokens = [t for t in toks if isinstance(t, str)]
    for m in doc.get("models", []) or []:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str):
            continue
        rm = RouterModel(id=m["id"])
        rm.backend = m.get("backend", "llm") if isinstance(m.get("backend", "llm"), str) else "llm"
        rm.remote = isinstance(m.get("remote"), dict) and bool(m["remote"])
        ctl = m.get("control", "")
        if isinstance(ctl, str) and ctl:
            rm.control_host, rm.control_port = parse_host_port(ctl, f"models[{rm.id}].control")
        tok = m.get("control_token", "")
        if isinstance(tok, str):
            rm.control_token = tok
        tok_file = m.get("control_token_file", "")
        if isinstance(tok_file, str) and tok_file:
            rm.control_token = read_secret_file(tok_file, f"models[{rm.id}].control_token_file")
        res = m.get("capi", "")
        if isinstance(res, str) and res:
            rm.capi_host, rm.capi_port = parse_host_port(res, f"models[{rm.id}].capi")
        rtok = m.get("capi_token", "")
        if isinstance(rtok, str):
            rm.capi_token = rtok
        rtok_file = m.get("capi_token_file", "")
        if isinstance(rtok_file, str) and rtok_file:
            rm.capi_token = read_secret_file(rtok_file, f"models[{rm.id}].capi_token_file")
        dev = m.get("device", {})
        if isinstance(dev, dict) and isinstance(dev.get("group"), str):
            rm.device_group = dev["group"]
        mem = m.get("memory", {})
        if isinstance(mem, dict):
            rm.vram_budget_mb = int(mem.get("vram_budget_mb", 0) or 0)
            rm.kv_cap_mb = int(mem.get("kv_cap_mb", -1) or -1)
            rm.max_slots = int(mem.get("max_slots", -1) or -1)
        info.models.append(rm)
    return info


def _parse_capi(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"url", "token", "token_file", "timeout_s"}, where)
    cfg.capi.url = _str(obj, "url", cfg.capi.url, where)
    cfg.capi.token = _str(obj, "token", cfg.capi.token, where)
    if "token_file" in obj:
        cfg.capi.token = read_secret_file(_str(obj, "token_file", "", where), f"{where}.token_file")
    if "timeout_s" in obj:
        v = obj["timeout_s"]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
            raise ConfigError(f"{where}.timeout_s must be a positive number")
        cfg.capi.timeout_s = float(v)


def _parse_plugin(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"python_path", "env"}, where)
    cfg.plugin.python_path = _str_list(obj, "python_path", where)
    cfg.plugin.env = _str_map(obj, "env", where)


def _parse_hooks(obj: dict[str, Any], where: str) -> list[HookConfig]:
    _check_keys(obj, {"scripts"}, where)
    out: list[HookConfig] = []
    scripts = obj.get("scripts", [])
    if not isinstance(scripts, list):
        raise ConfigError(f"{where}.scripts must be an array")
    seen: set[str] = set()
    for i, s in enumerate(scripts):
        w = f"{where}.scripts[{i}]"
        _check_keys(s, {"name", "path", "events", "mode", "timeout_ms", "on_error", "order",
                        "match", "env", "cwd", "max_output_bytes"}, w)
        name = _str(s, "name", "", w)
        path = _str(s, "path", "", w)
        if not name or not path:
            raise ConfigError(f"{w}: name and path are required")
        if name in seen:
            raise ConfigError(f"{w}: duplicate hook name '{name}'")
        seen.add(name)
        h = HookConfig(name=name, path=path)
        h.events = _str_list(s, "events", w) or ["before_request"]
        for ev in h.events:
            if ev not in ("before_request", "after_response"):
                raise ConfigError(f"{w}.events: unknown event '{ev}'")
        h.mode = _str(s, "mode", h.mode, w)
        if h.mode not in ("subprocess", "in_process"):
            raise ConfigError(f"{w}.mode must be subprocess|in_process")
        h.timeout_ms = _int(s, "timeout_ms", h.timeout_ms, w)
        h.on_error = _str(s, "on_error", h.on_error, w)
        if h.on_error not in ("continue", "reject"):
            raise ConfigError(f"{w}.on_error must be continue|reject")
        h.order = _int(s, "order", h.order, w)
        match = s.get("match", {})
        if match:
            _check_keys(match, {"model", "path"}, f"{w}.match")
            h.match_model = _str_list(match, "model", f"{w}.match")
            h.match_path = _str_list(match, "path", f"{w}.match")
        h.env = _str_map(s, "env", w)
        h.cwd = s.get("cwd") or None
        h.max_output_bytes = _int(s, "max_output_bytes", h.max_output_bytes, w)
        if h.timeout_ms <= 0:
            raise ConfigError(f"{w}.timeout_ms must be positive")
        out.append(h)
    out.sort(key=lambda x: (x.order, x.name))
    return out


def _parse_router(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"url", "token", "token_file", "config", "timeout_s"}, where)
    if "url" in obj:
        cfg.router_url = _str(obj, "url", cfg.router_url, where)
    if "token" in obj:
        cfg.router_token = _str(obj, "token", cfg.router_token, where)
    if "token_file" in obj:
        cfg.router_token = read_secret_file(_str(obj, "token_file", "", where), f"{where}.token_file")
    if "config" in obj:
        cfg.router_config_path = _str(obj, "config", cfg.router_config_path, where)
    cfg.request_timeout_s = _int(obj, "timeout_s", cfg.request_timeout_s, where)


def _parse_metrics(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"file", "poll_ms"}, where)
    cfg.metrics_file = _str(obj, "file", cfg.metrics_file, where)
    cfg.poll_ms = _int(obj, "poll_ms", cfg.poll_ms, where)
    if cfg.poll_ms < 100:
        raise ConfigError(f"{where}.poll_ms must be >= 100")


def _parse_security(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"ui_token", "ui_token_file", "allow_private_network"}, where)
    if "ui_token" in obj:
        cfg.ui_token = _str(obj, "ui_token", cfg.ui_token, where)
    if "ui_token_file" in obj:
        cfg.ui_token = read_secret_file(_str(obj, "ui_token_file", "", where), f"{where}.ui_token_file")
    cfg.allow_private_network = _bool(obj, "allow_private_network", cfg.allow_private_network, where)


def _parse_tools(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"builtin", "python"}, where)
    b = obj.get("builtin", {})
    if b:
        _check_keys(b, {"curl", "bash"}, f"{where}.builtin")
        if "curl" in b:
            w = f"{where}.builtin.curl"
            _check_keys(b["curl"], {"enabled", "approval", "allow_private"}, w)
            cfg.curl.enabled = _bool(b["curl"], "enabled", cfg.curl.enabled, w)
            cfg.curl.approval = _approval(b["curl"], w)
            cfg.curl.allow_private = _bool(b["curl"], "allow_private", cfg.curl.allow_private, w)
        if "bash" in b:
            w = f"{where}.builtin.bash"
            _check_keys(b["bash"], {"enabled", "approval", "workdir", "timeout_s",
                                    "max_output_bytes", "allowed_commands", "deny_patterns"}, w)
            cfg.bash.enabled = _bool(b["bash"], "enabled", cfg.bash.enabled, w)
            cfg.bash.approval = _approval(b["bash"], w)
            cfg.bash.workdir = _str(b["bash"], "workdir", cfg.bash.workdir, w)
            cfg.bash.timeout_s = _int(b["bash"], "timeout_s", cfg.bash.timeout_s, w)
            cfg.bash.max_output_bytes = _int(b["bash"], "max_output_bytes", cfg.bash.max_output_bytes, w)
            cfg.bash.allowed_commands = _str_list(b["bash"], "allowed_commands", w)
            cfg.bash.deny_patterns = _str_list(b["bash"], "deny_patterns", w)
            if cfg.bash.timeout_s <= 0 or cfg.bash.timeout_s > 300:
                raise ConfigError(f"{w}.timeout_s must be in 1..300")
    py = obj.get("python", [])
    if not isinstance(py, list):
        raise ConfigError(f"{where}.python must be an array")
    for i, p in enumerate(py):
        w = f"{where}.python[{i}]"
        _check_keys(p, {"name", "path", "mode", "timeout_s", "env", "cwd", "max_output_bytes"}, w)
        t = PythonToolConfig(name=_str(p, "name", "", w), path=_str(p, "path", "", w))
        if not t.name or not t.path:
            raise ConfigError(f"{w}: name and path are required")
        t.mode = _str(p, "mode", t.mode, w)
        if t.mode not in ("subprocess", "in_process"):
            raise ConfigError(f"{w}.mode must be subprocess|in_process")
        t.timeout_s = _int(p, "timeout_s", t.timeout_s, w)
        t.env = _str_map(p, "env", w)
        t.cwd = p.get("cwd") or None
        t.max_output_bytes = _int(p, "max_output_bytes", t.max_output_bytes, w)
        cfg.python_tools.append(t)


def _parse_mcp(cfg: UIConfig, obj: dict[str, Any], where: str) -> None:
    _check_keys(obj, {"enabled", "startup_timeout_s", "call_timeout_s", "servers"}, where)
    cfg.mcp_enabled = _bool(obj, "enabled", cfg.mcp_enabled, where)
    cfg.mcp_startup_timeout_s = _int(obj, "startup_timeout_s", cfg.mcp_startup_timeout_s, where)
    cfg.mcp_call_timeout_s = _int(obj, "call_timeout_s", cfg.mcp_call_timeout_s, where)
    servers = obj.get("servers", {})
    if not isinstance(servers, dict):
        raise ConfigError(f"{where}.servers must be an object")
    for name, s in servers.items():
        w = f"{where}.servers.{name}"
        if not isinstance(s, dict):
            raise ConfigError(f"{w} must be an object")
        _check_keys(s, {"transport", "command", "args", "env", "cwd", "url", "headers"}, w)
        sv = MCPServerConfig(name=name)
        sv.transport = _str(s, "transport", "stdio", w)
        if sv.transport not in ("stdio", "streamable_http"):
            raise ConfigError(f"{w}.transport must be stdio|streamable_http")
        sv.command = _str(s, "command", "", w)
        sv.args = _str_list(s, "args", w)
        sv.env = _str_map(s, "env", w)
        sv.cwd = s.get("cwd") or None
        sv.url = _str(s, "url", "", w)
        sv.headers = _str_map(s, "headers", w)
        if sv.transport == "stdio" and not sv.command:
            raise ConfigError(f"{w}: stdio needs 'command'")
        if sv.transport == "streamable_http" and not sv.url:
            raise ConfigError(f"{w}: streamable_http needs 'url'")
        cfg.mcp_servers.append(sv)


def load_config(cli: dict[str, Any] | None = None, env: dict[str, str] | None = None) -> UIConfig:
    cli = cli or {}
    env = env if env is not None else dict(os.environ)
    cfg = UIConfig()

    path = cli.get("config") or env.get("SYCL_INFER_UI_CONFIG") or ""
    doc: dict[str, Any] = {}
    if path:
        try:
            raw = jsonc.load_file(path)
        except OSError as exc:
            raise ConfigError(f"cannot read config {path}: {exc.strerror or exc}") from exc
        except jsonc.JsoncError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: the document must be an object")
        doc = _expand(raw, env)
        _check_keys(doc, {"listen", "router", "metrics", "gateway", "security", "hooks",
                          "plugin", "capi", "tools", "mcp", "web"}, path)

    if "listen" in doc:
        cfg.listen_host, cfg.listen_port = parse_host_port(doc["listen"], "listen")
    if "router" in doc:
        _parse_router(cfg, doc["router"], "router")
    if "metrics" in doc:
        _parse_metrics(cfg, doc["metrics"], "metrics")
    if "gateway" in doc:
        _check_keys(doc["gateway"], {"v1_proxy"}, "gateway")
        cfg.v1_proxy = _bool(doc["gateway"], "v1_proxy", cfg.v1_proxy, "gateway")
    if "security" in doc:
        _parse_security(cfg, doc["security"], "security")
    if "hooks" in doc:
        cfg.hooks = _parse_hooks(doc["hooks"], "hooks")
    if "plugin" in doc:
        _parse_plugin(cfg, doc["plugin"], "plugin")
    if "capi" in doc:
        _parse_capi(cfg, doc["capi"], "capi")
    if "tools" in doc:
        _parse_tools(cfg, doc["tools"], "tools")
    if "mcp" in doc:
        _parse_mcp(cfg, doc["mcp"], "mcp")
    if "web" in doc:
        _check_keys(doc["web"], {"root"}, "web")
        cfg.web_root = _str(doc["web"], "root", cfg.web_root, "web")

    # Environment overrides.
    if env.get("SYCL_INFER_ROUTER_URL"):
        cfg.router_url = env["SYCL_INFER_ROUTER_URL"]
    if env.get("SYCL_INFER_ROUTER_TOKEN"):
        cfg.router_token = env["SYCL_INFER_ROUTER_TOKEN"]
    if env.get("SYCL_INFER_ROUTER_TOKEN_FILE"):
        cfg.router_token = read_secret_file(env["SYCL_INFER_ROUTER_TOKEN_FILE"], "SYCL_INFER_ROUTER_TOKEN_FILE")
    if env.get("SYCL_INFER_ROUTER_CONFIG"):
        cfg.router_config_path = env["SYCL_INFER_ROUTER_CONFIG"]
    if env.get("SYCL_INFER_UI_LISTEN"):
        cfg.listen_host, cfg.listen_port = parse_host_port(env["SYCL_INFER_UI_LISTEN"], "SYCL_INFER_UI_LISTEN")
    if env.get("SYCL_INFER_UI_TOKEN_FILE"):
        cfg.ui_token = read_secret_file(env["SYCL_INFER_UI_TOKEN_FILE"], "SYCL_INFER_UI_TOKEN_FILE")
    if env.get("SYCL_INFER_UI_METRICS_FILE"):
        cfg.metrics_file = env["SYCL_INFER_UI_METRICS_FILE"]
    if env.get("SYCL_INFER_UI_WEB_ROOT"):
        cfg.web_root = env["SYCL_INFER_UI_WEB_ROOT"]

    # CLI overrides.
    if cli.get("router"):
        cfg.router_url = cli["router"]
    if cli.get("router_token_file"):
        cfg.router_token = read_secret_file(cli["router_token_file"], "--router-token-file")
    if cli.get("router_config"):
        cfg.router_config_path = cli["router_config"]
    if cli.get("listen"):
        cfg.listen_host, cfg.listen_port = parse_host_port(cli["listen"], "--listen")
    if cli.get("ui_token_file"):
        cfg.ui_token = read_secret_file(cli["ui_token_file"], "--ui-token-file")
    if cli.get("metrics_file"):
        cfg.metrics_file = cli["metrics_file"]
    if cli.get("web_root"):
        cfg.web_root = cli["web_root"]
    if cli.get("poll_ms") is not None:
        cfg.poll_ms = int(cli["poll_ms"])
    if cli.get("no_v1_proxy"):
        cfg.v1_proxy = False

    if not cfg.router_url.startswith(("http://", "https://")):
        raise ConfigError(f"router url must start with http:// or https://: {cfg.router_url!r}")
    cfg.router_url = cfg.router_url.rstrip("/")

    # The router's config supplies what only it knows: its address when the UI
    # was not told one, its bearer token, and the workers' control planes.
    if cfg.router_config_path:
        try:
            info = load_router_config(cfg.router_config_path, env)
        except ConfigError as exc:
            cfg.router_models_error = str(exc)
            info = None
        if info is not None:
            cfg.router_models = info.models
            if cli.get("router") is None and not env.get("SYCL_INFER_ROUTER_URL") \
                    and "url" not in (doc.get("router") or {}):
                host = info.listen_host if info.listen_host not in ("", "0.0.0.0", "::") else "127.0.0.1"
                if info.listen_port:
                    cfg.router_url = f"http://{host}:{info.listen_port}"
            if not cfg.router_token and info.bearer_tokens:
                cfg.router_token = info.bearer_tokens[0]

    if cfg.poll_ms < 100:
        raise ConfigError("poll_ms must be >= 100")
    return cfg
