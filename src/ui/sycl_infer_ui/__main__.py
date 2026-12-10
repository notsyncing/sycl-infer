"""CLI entry point: ``python -m sycl_infer_ui``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from .app import create_app
from .config import ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sycl-infer-ui",
        description="Web dashboard and chat UI for sycl-infer-router.",
    )
    p.add_argument("--config", help="ui.json (JSON with comments)")
    p.add_argument("--router", help="router base URL (default http://127.0.0.1:8080)")
    p.add_argument("--listen", help="UI listen address, host:port (default 127.0.0.1:9090)")
    p.add_argument("--router-config", help="the router's own config, for worker control-plane stats")
    p.add_argument("--router-token-file", help="file holding the router bearer token")
    p.add_argument("--ui-token-file", help="file holding the token that protects this UI")
    p.add_argument("--web-root", help="serve the frontend from this directory (development)")
    p.add_argument("--metrics-file", help="persist the metrics ledger here")
    p.add_argument("--poll-ms", type=int, help="router/worker poll period (default 1000)")
    p.add_argument("--no-v1-proxy", action="store_true",
                   help="do not expose /v1/* (the UI's own chat still works)")
    p.add_argument("--check", action="store_true", help="validate the configuration and exit")
    p.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.log_level != "debug":
        # The router poll is 1 Hz; httpx's per-request INFO line would drown
        # the log in one-second noise.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        cfg = load_config(vars(args))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        print(f"config ok: listen {cfg.listen_host}:{cfg.listen_port}, router {cfg.router_url}")
        print(f"  workers with control plane: {sum(1 for m in cfg.router_models if m.control_port)}")
        print(f"  hooks: {len(cfg.hooks)}, mcp servers: {len(cfg.mcp_servers)}, "
              f"python tools: {len(cfg.python_tools)}")
        if cfg.router_models_error:
            print(f"  router config warning: {cfg.router_models_error}")
        web = Path(cfg.web_root) if cfg.web_root else Path(__file__).resolve().parent / "web"
        if not (web / "index.html").is_file():
            print("  web build warning: index.html is missing "
                  "(run 'npm install && npm run build' in src/ui/frontend)")
        return 0

    if cfg.listen_host not in ("127.0.0.1", "::1", "localhost") and not cfg.ui_token:
        print("[ui] warning: listening on a non-loopback address without a UI token; "
              "the UI can read worker accounting and run configured tools", file=sys.stderr)

    app = create_app(cfg)
    print(f"[ui] http://{cfg.listen_host}:{cfg.listen_port}  router={cfg.router_url}")
    uvicorn.run(app, host=cfg.listen_host, port=cfg.listen_port,
                log_level=args.log_level, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
