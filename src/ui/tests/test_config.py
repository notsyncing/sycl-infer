import pytest

from sycl_infer_ui.config import ConfigError, load_config, parse_host_port


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_defaults():
    cfg = load_config({}, env={})
    assert cfg.listen_host == "127.0.0.1"
    assert cfg.listen_port == 9090
    assert cfg.router_url == "http://127.0.0.1:8080"
    assert cfg.poll_ms == 1000
    assert cfg.v1_proxy is True
    assert cfg.bash.enabled is False
    assert cfg.curl.approval == "ask"


def test_file_env_and_cli_precedence(tmp_path):
    ui = tmp_path / "ui.json"
    write(ui, """{
      // comments are allowed
      "listen": "127.0.0.1:9191",
      "router": {"url": "http://127.0.0.1:8080"},
      "metrics": {"poll_ms": 500},
      "tools": {"builtin": {"curl": {"approval": "auto"}}}
    }""")
    cfg = load_config({"config": str(ui)}, env={})
    assert cfg.listen_port == 9191
    assert cfg.poll_ms == 500
    assert cfg.curl.approval == "auto"

    cfg = load_config(
        {"config": str(ui), "router": "http://127.0.0.1:9999", "poll_ms": 250},
        env={"SYCL_INFER_ROUTER_URL": "http://127.0.0.1:7777"},
    )
    assert cfg.router_url == "http://127.0.0.1:9999"  # CLI beats env
    assert cfg.poll_ms == 250


def test_env_overrides_file(tmp_path):
    ui = tmp_path / "ui.json"
    write(ui, '{"router": {"url": "http://127.0.0.1:8080"}}')
    cfg = load_config({"config": str(ui)}, env={"SYCL_INFER_ROUTER_URL": "http://127.0.0.1:7777"})
    assert cfg.router_url == "http://127.0.0.1:7777"


def test_environment_expansion_and_missing_variable(tmp_path):
    ui = tmp_path / "ui.json"
    write(ui, '{"router": {"token": "${MY_TOKEN}"}}')
    cfg = load_config({"config": str(ui)}, env={"MY_TOKEN": "secret-value"})
    assert cfg.router_token == "secret-value"
    with pytest.raises(ConfigError, match="MY_TOKEN"):
        load_config({"config": str(ui)}, env={})


def test_unknown_field_is_rejected(tmp_path):
    ui = tmp_path / "ui.json"
    write(ui, '{"listen": "127.0.0.1:9090", "typo": true}')
    with pytest.raises(ConfigError, match="typo"):
        load_config({"config": str(ui)}, env={})


def test_plugin_section(tmp_path):
    ui = tmp_path / "ui.json"
    write(ui, """{
      "plugin": {
        "python_path": ["/opt/sycl-infer/python"],
        "env": {"SYCL_INFER_LIB": "/opt/sycl-infer/lib/libsycl_infer.so.1"}
      }
    }""")
    cfg = load_config({"config": str(ui)}, env={})
    assert cfg.plugin.python_path == ["/opt/sycl-infer/python"]
    assert cfg.plugin.env["SYCL_INFER_LIB"].endswith(".so.1")
    assert load_config({}, env={}).plugin.python_path == []
    write(ui, '{"plugin": {"pythonpath": []}}')
    with pytest.raises(ConfigError, match="pythonpath"):
        load_config({"config": str(ui)}, env={})


def test_capi_section(tmp_path):
    ui = tmp_path / "ui.json"
    write(ui, '{"capi": {"url": "http://127.0.0.1:18083", "timeout_s": 30}}')
    cfg = load_config({"config": str(ui)}, env={})
    assert cfg.capi.url == "http://127.0.0.1:18083"
    assert cfg.capi.timeout_s == 30
    assert load_config({}, env={}).capi.url == ""
    write(ui, '{"capi": {"timeout_s": 0}}')
    with pytest.raises(ConfigError, match="timeout_s"):
        load_config({"config": str(ui)}, env={})
    write(ui, '{"capi": {"urll": "x"}}')
    with pytest.raises(ConfigError, match="urll"):
        load_config({"config": str(ui)}, env={})


def test_router_config_supplies_address_token_and_workers(tmp_path, monkeypatch):
    token = tmp_path / "control-token"
    token.write_text("ctl-secret\n", encoding="utf-8")
    router = tmp_path / "router.json"
    write(router, """{
      "router": {"listen": "0.0.0.0:8080", "auth": {"bearer_tokens": ["api-secret"]}},
      "models": [{
        "id": "small",
        "control": "127.0.0.1:18082",
        "control_token_file": "TOKEN_PATH",
        "device": {"group": "gpu.0"},
        "memory": {"vram_budget_mb": 4096, "kv_cap_mb": 2048, "max_slots": 8}
      }]
    }""".replace("TOKEN_PATH", str(token)))
    cfg = load_config({"router_config": str(router)}, env={})
    assert cfg.router_url == "http://127.0.0.1:8080"
    assert cfg.router_token == "api-secret"
    assert len(cfg.router_models) == 1
    w = cfg.router_models[0]
    assert (w.id, w.control_host, w.control_port, w.control_token) == (
        "small", "127.0.0.1", 18082, "ctl-secret")
    assert w.device_group == "gpu.0"
    assert w.vram_budget_mb == 4096


def test_parse_host_port():
    assert parse_host_port("127.0.0.1:9090", "x") == ("127.0.0.1", 9090)
    with pytest.raises(ConfigError):
        parse_host_port("nope", "x")
    with pytest.raises(ConfigError):
        parse_host_port("host:0", "x")
