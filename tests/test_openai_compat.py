import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dalil.cli import build_parser, _chat
from dalil.generate import GenerationError, OpenAICompatChat

SEEN = {}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN["auth"] = self.headers.get("Authorization")
        SEEN["path"] = self.path
        SEEN["body"] = body
        if body["model"] == "bad":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"nope"}')
            return
        out = {"choices": [{"message": {"content": "<think>x</think>The metro has six lines [S1]."}}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_chat_roundtrip_and_auth(server):
    c = OpenAICompatChat("m", server, api_key="k123")
    assert c.chat("sys", "usr") == "The metro has six lines [S1]."
    assert SEEN["path"] == "/v1/chat/completions"
    assert SEEN["auth"] == "Bearer k123"
    assert SEEN["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_client_error_is_not_retried(server):
    with pytest.raises(GenerationError, match="401"):
        OpenAICompatChat("bad", server, retries=3).chat("s", "u")


def test_cli_requires_key_for_hosted_backend(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    args = build_parser().parse_args(["--backend", "groq", "stats"])
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        _chat(args)


def test_cli_local_backend_needs_model():
    args = build_parser().parse_args(["--backend", "local", "stats"])
    with pytest.raises(ValueError, match="--model"):
        _chat(args)
    args = build_parser().parse_args(["--backend", "local", "--model", "q", "stats"])
    assert _chat(args).model == "q"
