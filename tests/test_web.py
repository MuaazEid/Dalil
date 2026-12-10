import json
import threading
import urllib.error
import urllib.request

import pytest

from dalil import Engine
from dalil.web import serve


class LyingChat:
    name = "liar"

    def chat(self, system, user):
        return "The Riyadh Metro has seven lines [S1]."


@pytest.fixture
def base(tmp_path, request):
    chat = getattr(request, "param", None)
    db = tmp_path / "w.db"
    with Engine(db, embedder="hashing", backend="extractive") as e:
        e.add_text("metro", "The Riyadh Metro has six lines and 85 stations. It opened in 2024.",
                   title="Riyadh Metro")

    def factory():
        return Engine(db, embedder="hashing", backend="extractive", chat=chat)

    httpd = serve(factory, "127.0.0.1", 0, ["example?"])
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def test_page_and_info(base):
    html = urllib.request.urlopen(base + "/?q=hello").read().decode()
    assert "دليل" in html and "/api/ask" in html
    info = json.load(urllib.request.urlopen(base + "/api/info"))
    assert info["chunks"] >= 1 and info["examples"] == ["example?"]


def test_answered_with_source_text(base):
    code, d = post(base + "/api/ask", {"question": "How many lines does the Riyadh Metro have?"})
    assert code == 200 and d["status"] == "answered"
    assert "six lines" in d["sources"][0]["text"]


def test_abstains_off_topic(base):
    code, d = post(base + "/api/ask", {"question": "What is the capital of France?"})
    assert code == 200 and d["status"] == "insufficient"


@pytest.mark.parametrize("base", [LyingChat()], indirect=True)
def test_wrong_number_is_rejected(base):
    code, d = post(base + "/api/ask", {"question": "How many lines does the Riyadh Metro have?"})
    assert d["status"] == "ungrounded"
    assert d["grounding"]["sentences"][0]["numbers_ok"] is False


def test_empty_question_is_400(base):
    code, d = post(base + "/api/ask", {"question": "  "})
    assert code == 400


class MixedChat:
    name = "mixed"

    def chat(self, system, user):
        return "The Riyadh Metro has seven lines [S1]. The Riyadh Metro has six lines and 85 stations [S1]."


def test_one_wrong_sentence_withholds_the_whole_answer(tmp_path):
    from dalil.pipeline import Status
    with Engine(tmp_path / "m.db", embedder="hashing", chat=MixedChat()) as e:
        e.add_text("metro", "The Riyadh Metro has six lines and 85 stations. It opened in 2024.",
                   title="Riyadh Metro")
        res = e.ask("How many lines does the Riyadh Metro have?")
    assert res.status is Status.UNGROUNDED
    assert "number" in res.reason or "sentence" in res.reason
