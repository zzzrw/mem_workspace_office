"""Command-line entry point: ``python -m trace_viewer --run ...``."""
from __future__ import annotations

import argparse
import errno
import sys
from pathlib import Path

from .server import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only server-side viewer for mem-demo runs")
    parser.add_argument("--run", required=True, type=Path, help="run directory to inspect")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: loopback only)")
    parser.add_argument("--port", default=8767, type=int, help="TCP port (default: 8767)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        server = create_server(args.run, host=args.host, port=args.port)
    except ValueError as exc:
        print(f"trace-viewer: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(f"trace-viewer: port {args.port} is already in use; choose another --port", file=sys.stderr)
        else:
            print(f"trace-viewer: cannot start server: {exc}", file=sys.stderr)
        return 2

    host, port = server.server_address[:2]
    print(f"Trace viewer: http://{host}:{port}", flush=True)
    print(f"Run: {args.run}", flush=True)
    print("Local access: ssh -L 8767:127.0.0.1:8767 direct180", flush=True)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: viewer contains private API diagnostics and is not loopback-only.", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nTrace viewer stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
