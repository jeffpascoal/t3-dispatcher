from __future__ import annotations

import argparse
import logging
import secrets
import sys

import uvicorn

from .auth import hash_token
from .config import Settings
from .server import create_http_app


def _cmd_serve() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = Settings.from_env()
    app = create_http_app(settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1,::1",
    )
    return 0


def _cmd_mint_token(client_id: str) -> int:
    if (
        not client_id
        or client_id.startswith("#")
        or ":" in client_id
        or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in client_id)
    ):
        print(
            "client_id must be a single token without spaces, control characters, "
            "colons, or a leading '#'",
            file=sys.stderr,
        )
        return 2
    token = secrets.token_urlsafe(32)
    digest = hash_token(token)
    print(f"# Store ONLY the hash line below in your mode-0600 tokens file:")
    print(f"{client_id}:{digest}")
    print(f"# Deliver this raw bearer token privately to the client (shown once):")
    print(token)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="t3-dispatcher",
        description="Agnostic MCP bridge for dispatching projects and threads to T3 Code.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("serve", help="Run the HTTP MCP server (default).")
    mint = sub.add_parser(
        "mint-token",
        help=(
            "Generate a random static bearer token (printed to stdout; redirect "
            "or write to a mode-0600 file) and its SHA-256 entry."
        ),
        description=(
            "Generate a random static bearer token and its SHA-256 entry. "
            "WARNING: the raw bearer token is printed to stdout once; redirect "
            "or write it directly to a mode-0600 file and avoid leaving it in "
            "terminal scrollback or shell history."
        ),
    )
    mint.add_argument("client_id", help="Logical client identifier (e.g. automation-bot).")

    args = parser.parse_args(argv)
    if args.command == "mint-token":
        return _cmd_mint_token(args.client_id)
    return _cmd_serve()


if __name__ == "__main__":
    raise SystemExit(main())
