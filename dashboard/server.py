"""Local stdlib dashboard: python -m dashboard.server [--port 8765].

Only the generated report is served. POST /kill-switch latches a root-level
marker; it never clears one. POST /regenerate refreshes the report. There is
no exchange integration or live-mode toggle in this research application.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

from dashboard.generate import ROOT, generate


def latch_kill_switch(root):
    """Idempotent latch: preserve the original incident timestamp/content."""
    path = Path(root) / "kill_switch"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps({"latched_at": datetime.now(timezone.utc).isoformat(),
                                     "source": "dashboard", "reset": "manual review required"}) + "\n")
    except FileExistsError:
        pass
    return path


def make_handler(root=ROOT):
    root = Path(root).resolve()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "QuantDashboard/1"

        def respond(self, status, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; "
                             "form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            # Explicit localhost binding + Host check also rejects DNS rebinding.
            port = self.server.server_address[1]
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self.valid_host():
                self.respond(403, {"error": "Localhost Host required"})
                return
            if self.path not in ("/", "/index.html"):
                self.respond(404, {"error": "Not found"})
                return
            try:
                document = (root / "dashboard/index.html").read_bytes()
            except OSError:
                self.respond(503, {"error": "Report unavailable; regenerate the dashboard"})
                return
            self.respond(200, document, "text/html; charset=utf-8")

        def do_POST(self):
            if not self.valid_host():
                self.respond(403, {"error": "Localhost Host required"})
                return
            origin = self.headers.get("Origin")
            expected_origin = "http://" + self.headers["Host"]
            if (self.headers.get("X-Dashboard-Request") != "1"
                    or (origin is not None and origin != expected_origin)
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self.respond(403, {"error": "Same-origin dashboard request required"})
                return
            if self.path not in ("/kill-switch", "/regenerate"):
                self.respond(404, {"error": "Not found"})
                return
            # These actions take no body; do not leave unread payloads or allow
            # unbounded client reads. A new connection is used after each POST.
            self.close_connection = True
            if self.headers.get("Transfer-Encoding"):
                self.respond(400, {"error": "Request body not supported"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length != 0:
                self.respond(400, {"error": "Expected an empty POST"})
                return
            with lock:
                latched = False
                try:
                    if self.path == "/kill-switch":
                        latch_kill_switch(root)
                        latched = True
                    generate(root)
                except (OSError, ValueError, KeyError, csv.Error) as exc:
                    # Once latched, a report failure must not obscure the stop.
                    if latched:
                        self.respond(200, {"latched": True, "regenerated": False,
                                     "message": "Kill switch latched; report regeneration failed. Check input files."})
                    else:
                        self.log_error("Action failed: %s", exc)
                        self.respond(500, {"error": "Action failed; check input files and server logs"})
                    return
            self.respond(200, {"latched": latched, "regenerated": True,
                              "message": "Kill switch latched" if latched else "Report regenerated"})

    return Handler


def make_server(root=ROOT, port=8765):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(root))
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    generate(args.root)
    with make_server(args.root, args.port) as server:
        print(f"Dashboard: http://127.0.0.1:{server.server_address[1]} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
