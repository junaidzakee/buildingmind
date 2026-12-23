"""Service-account tokens for calls to other BuildingMind services (ARCHITECTURE section 10).

A service that calls another one gets a Keycloak access token with the OAuth2 client-credentials
grant, as its own confidential client (BM_CLIENT_ID / BM_CLIENT_SECRET, created by
infrastructure/scripts/create-service-clients.sh), asking only for the scopes the call needs.
Tokens are cached per scope set until shortly before they expire.

    token = service_token("forecast:read")   # None when no client is configured
    headers = {"Authorization": f"Bearer {token}"}

The verifying side is bm_common.auth. Standard library only (urllib), so bm_common gains no
HTTP-client dependency.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from base64 import b64encode

from bm_common.settings import get_settings

# Renew this many seconds before expiry, so a token never expires in flight.
EXPIRY_MARGIN_S = 30.0


class TokenError(RuntimeError):
    """Keycloak did not issue a token (unreachable, wrong secret, scope not allowed)."""


class ClientCredentials:
    """Client-credentials token source for one client; thread-safe, caches per scope set."""

    def __init__(self, token_url: str, client_id: str, client_secret: str, timeout_s: float = 10.0) -> None:
        self.token_url = token_url
        self.client_id = client_id
        self._secret = client_secret
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, ...], tuple[str, float]] = {}

    def __repr__(self) -> str:  # never shows the secret
        return f"ClientCredentials(token_url={self.token_url!r}, client_id={self.client_id!r})"

    def token(self, *scopes: str) -> str:
        key = tuple(sorted(set(scopes)))
        with self._lock:
            cached = self._cache.get(key)
            if cached and cached[1] - EXPIRY_MARGIN_S > time.monotonic():
                return cached[0]
            access, expires_in = self._fetch(key)
            self._cache[key] = (access, time.monotonic() + expires_in)
            return access

    def invalidate(self) -> None:
        """Drops cached tokens, e.g. after the called service answered 401."""
        with self._lock:
            self._cache.clear()

    def _fetch(self, scopes: tuple[str, ...]) -> tuple[str, float]:
        form = {"grant_type": "client_credentials"}
        if scopes:
            form["scope"] = " ".join(scopes)
        basic = b64encode(f"{urllib.parse.quote(self.client_id, safe='')}:"
                          f"{urllib.parse.quote(self._secret, safe='')}".encode()).decode()
        request = urllib.request.Request(
            self.token_url, data=urllib.parse.urlencode(form).encode(), method="POST",
            headers={"Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded",
                     "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310 (configured URL)
                raw = response.read()
        except urllib.error.HTTPError as exc:
            reason = ""
            try:
                reason = json.loads(exc.read()).get("error", "")
            except (ValueError, AttributeError):
                pass
            raise TokenError(f"token endpoint answered HTTP {exc.code}{f' ({reason})' if reason else ''}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TokenError(f"token endpoint unreachable ({type(exc).__name__})") from None
        try:
            body = json.loads(raw)
        except ValueError:
            raise TokenError("token endpoint returned a response that is not JSON") from None
        access = body.get("access_token") if isinstance(body, dict) else None
        if not access:
            raise TokenError("token endpoint returned no access_token")
        granted = set(str(body.get("scope", "")).split())
        missing = [s for s in scopes if s not in granted]
        if missing:
            raise TokenError(f"client {self.client_id} was not granted scope(s): {', '.join(missing)}")
        try:
            expires_in = float(body.get("expires_in", 60))
        except (TypeError, ValueError):
            expires_in = 60.0
        return access, expires_in


_default: ClientCredentials | None = None
_default_lock = threading.Lock()


def default_client() -> ClientCredentials | None:
    """This service's client from settings, or None when BM_CLIENT_ID / BM_CLIENT_SECRET are unset."""
    global _default
    settings = get_settings()
    if not settings.client_id or not settings.client_secret:
        return None
    with _default_lock:
        if _default is None:
            _default = ClientCredentials(settings.token_url, settings.client_id, settings.client_secret)
        return _default


def service_token(*scopes: str) -> str | None:
    """A bearer token with the given scopes for this service, or None when no client is configured.

    Raises TokenError when a client is configured but Keycloak does not issue the token.
    """
    client = default_client()
    return None if client is None else client.token(*scopes)
