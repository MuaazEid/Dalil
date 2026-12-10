"""Small web UI for Dalil: standard library only, one page, RTL-aware.

    dalil serve                      # http://127.0.0.1:8000
    dalil --backend extractive serve # offline demo, no model needed
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from .engine import Engine
from .pipeline import AnswerResult

PAGE = (Path(__file__).parent / "ui.html")


def result_payload(res: AnswerResult) -> dict:
    data = res.to_dict()
    for payload, src in zip(data["sources"], res.sources):
        payload["text"] = src.text
        payload["doc_id"] = src.chunk.doc_id
    return data


def make_handler(engine_factory: Callable[[], Engine], examples: list[str]):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Dalil"

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/info":
                with engine_factory() as eng:
                    info = {**eng.stats(), "model": getattr(eng.chat, "name", ""),
                            "examples": examples}
                self._json(200, info)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/ask":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(min(length, 20000)) or b"{}")
                question = str(body.get("question", "")).strip()
                if not question:
                    return self._json(400, {"error": "question is required"})
                with engine_factory() as eng:
                    res = eng.ask(question)
                self._json(200, result_payload(res))
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # model/network failures should reach the UI, not crash it
                self._json(502, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def serve(engine_factory: Callable[[], Engine], host: str = "127.0.0.1", port: int = 8000,
          examples: list[str] | None = None) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(engine_factory, examples or []))
    return httpd
