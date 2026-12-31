"""The local adapter, tested over a real loopback HTTP server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hexapla.config import Config
from hexapla.sut_contract import load_sut_contract


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, "body": body, "authorization": self.headers.get("Authorization")})
            reply = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "The Easybeats"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen
    httpd.shutdown()
    httpd.server_close()


def _load(**fields):
    candidate = {"name": "small", "type": "local", "model": "tiny:1b"} | fields
    [sut] = load_sut_contract({"candidates": [candidate]}, Config(api_key="hosted-secret"))
    return sut


def test_local_model_answers(server):
    url, seen = server
    result = _load(base_url=url).call("Who?", temperature=0.0)
    assert result.response == "The Easybeats"
    assert result.raw["usage"]["completion_tokens"] == 3
    assert seen[0]["path"] == "/v1/chat/completions"
    assert seen[0]["body"]["model"] == "tiny:1b"
    assert seen[0]["body"]["messages"] == [{"role": "user", "content": "Who?"}]


def test_local_model_is_free_and_raises_no_price_warning(server, caplog):
    assert _load(base_url=server[0]).call("Who?").cost_usd == 0.0
    assert "pricing" not in caplog.text


def test_hosted_api_key_is_not_sent_to_the_local_server(server):
    url, seen = server
    _load(base_url=url).call("Who?")
    assert "hosted-secret" not in seen[0]["authorization"]


def test_metadata_says_where_the_model_ran(server):
    assert _load(base_url=server[0]).metadata == {"backend": "local", "model": "tiny:1b", "base_url": server[0], "reasoning": "model default"}


def test_default_address_is_ollama_on_this_machine():
    assert _load().metadata["base_url"] == "http://127.0.0.1:11434/v1"


@pytest.mark.parametrize("url", ["http://localhost:8080/v1", "http://127.0.0.1:1234/v1", "http://[::1]:8080/v1"])
def test_loopback_addresses_are_accepted(url):
    assert _load(base_url=url)


@pytest.mark.parametrize(
    "url",
    ["https://openrouter.ai/api/v1", "http://192.168.1.5:11434/v1", "http://localhost.example.com/v1", "http://127.0.0.1@example.com/v1", "nonsense"],
)
def test_a_local_candidate_cannot_point_at_another_machine(url):
    with pytest.raises(ValueError, match="this machine"):
        _load(base_url=url)


@pytest.mark.parametrize("model", ["big-model:cloud", "big-model:120b-cloud"])
def test_a_model_the_local_server_forwards_to_a_cloud_is_rejected(model):
    with pytest.raises(ValueError, match="cloud"):
        _load(model=model)


def test_local_candidate_needs_a_model():
    with pytest.raises(ValueError, match="model"):
        load_sut_contract({"candidates": [{"name": "small", "type": "local"}]}, Config())
