"""bm_common.service_token against a local stub of Keycloak's token endpoint (no Docker needed)."""

from __future__ import annotations

import json
import threading
import urllib.parse
from base64 import b64decode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bm_common import service_token as st
from bm_common.settings import get_settings


class Stub:
    """Token endpoint: checks Basic auth and the grant, grants the scopes in `allowed`."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.allowed = {"forecast:read"}
        self.secret = "s3cret"
        self.expires_in = 300
        self.status = None   # force an HTTP error status
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def do_POST(self):
                form = dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode()))
                user, _, password = b64decode(self.headers["Authorization"].split()[1]).decode().partition(":")
                stub.requests.append({"form": form, "user": urllib.parse.unquote(user)})
                if stub.status:
                    return self._send(stub.status, {"error": "server_error"})
                if form.get("grant_type") != "client_credentials" or urllib.parse.unquote(password) != stub.secret:
                    return self._send(401, {"error": "unauthorized_client"})
                asked = form.get("scope", "").split()
                granted = [s for s in asked if s in stub.allowed]
                self._send(200, {"access_token": f"tok-{len(stub.requests)}", "expires_in": stub.expires_in,
                                 "token_type": "Bearer", "scope": " ".join(["profile", *granted])})

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/token"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.server.shutdown()


def test_token_is_fetched_with_client_credentials_and_cached(stub):
    client = st.ClientCredentials(stub.url, "bm-test", "s3cret")
    assert client.token("forecast:read") == "tok-1"
    assert client.token("forecast:read") == "tok-1"            # cached
    assert stub.requests == [{"form": {"grant_type": "client_credentials", "scope": "forecast:read"},
                              "user": "bm-test"}]
    client.invalidate()
    assert client.token("forecast:read") == "tok-2"


def test_token_is_renewed_before_it_expires(stub):
    stub.expires_in = st.EXPIRY_MARGIN_S - 1                   # already inside the renewal margin
    client = st.ClientCredentials(stub.url, "bm-test", "s3cret")
    assert client.token("forecast:read") == "tok-1"
    assert client.token("forecast:read") == "tok-2"


def test_refusals_raise_token_error_without_leaking_the_secret(stub):
    with pytest.raises(st.TokenError, match="HTTP 401 \\(unauthorized_client\\)") as err:
        st.ClientCredentials(stub.url, "bm-test", "wrong-secret").token("forecast:read")
    assert "wrong-secret" not in str(err.value)
    assert "wrong-secret" not in repr(st.ClientCredentials(stub.url, "bm-test", "wrong-secret"))
    with pytest.raises(st.TokenError, match="not granted scope\\(s\\): ml:train"):
        st.ClientCredentials(stub.url, "bm-test", "s3cret").token("forecast:read", "ml:train")
    stub.status = 503
    with pytest.raises(st.TokenError, match="HTTP 503"):
        st.ClientCredentials(stub.url, "bm-test", "s3cret").token("forecast:read")
    with pytest.raises(st.TokenError, match="unreachable"):
        st.ClientCredentials("http://127.0.0.1:9/token", "bm-test", "s3cret", timeout_s=2).token("forecast:read")


def test_service_token_is_none_without_a_configured_client(stub, monkeypatch):
    monkeypatch.setattr(st, "_default", None)
    for var in ("BM_CLIENT_ID", "BM_CLIENT_SECRET"):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    try:
        assert st.service_token("forecast:read") is None
        monkeypatch.setenv("BM_CLIENT_ID", "bm-test")
        monkeypatch.setenv("BM_CLIENT_SECRET", "s3cret")
        monkeypatch.setenv("BM_TOKEN_URL", stub.url)
        get_settings.cache_clear()
        assert st.service_token("forecast:read") == "tok-1"
    finally:
        monkeypatch.setattr(st, "_default", None)
        get_settings.cache_clear()


def test_a_non_json_answer_is_reported_as_such(stub, monkeypatch):
    client = st.ClientCredentials(stub.url, "bm-test", "s3cret")
    monkeypatch.setattr(st.urllib.request, "urlopen", lambda *a, **k: __import__("io").BytesIO(b"<html>proxy</html>"))
    with pytest.raises(st.TokenError, match="not JSON"):
        client.token("forecast:read")
