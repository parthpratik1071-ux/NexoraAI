#!/usr/bin/env python3
"""
NEXORA OMEGA — HIGH-THROUGHPUT WEB & REST API SERVER
Provides:
  - 32-Deep Layer Transformer telemetry streaming
  - Interactive Terminal HUD & Glass UI
  - Real-time sub-millisecond JSON query API
  - Benchmarking telemetry dashboard
"""
import http.server
import socketserver
import json
import urllib.parse
import sys
import time
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
OMEGA_ROOT = SERVER_DIR.parent
sys.path.insert(0, str(OMEGA_ROOT))

from engine.unified_brain import NexoraOmegaBrain

brain = NexoraOmegaBrain()

class NexoraOmegaHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SERVER_DIR), **kwargs)

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/v1/health":
            self._send_json({
                "status": "ONLINE",
                "engine": "Nexora Omega Deep 32-Layer Transformer",
                "layers": 32,
                "heads": 8,
                "experts": 8,
                "top_k": 2,
                "domains": ["Coding", "System Architecture", "Science & Physics", "Literature & Fiction", "Symbolic Math"],
                "zero_api_keys": True
            })
            return
        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/v1/chat":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                payload = json.loads(body)
            except Exception:
                payload = {}
            query = payload.get("message") or payload.get("query") or ""
            res = brain.process(query)
            self._send_json(res)
            return
        self._send_json({"error": "Endpoint not found"}, 404)

def run_server(port: int = 9090, host: str = "0.0.0.0"):
    with socketserver.ThreadingTCPServer((host, port), NexoraOmegaHandler) as httpd:
        httpd.allow_reuse_address = True
        print(f"NEXORA OMEGA Intelligence Server running on http://{host}:{port}")
        httpd.serve_forever()

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9090
    run_server(port)
