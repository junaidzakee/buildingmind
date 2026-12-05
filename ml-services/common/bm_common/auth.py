"""Service-to-service JWT verification (Keycloak client-credentials tokens).

Use as a FastAPI dependency: `Depends(require_scopes("ingest:run"))`. Tokens must be
signed by the realm key (JWKS), carry the configured issuer, and list every required
scope in the space-separated `scope` claim.
"""

from __future__ import annotations

from functools import lru_cache

import jwt
from fastapi import Request

from bm_common.problems import ApiError
from bm_common.settings import ServiceSettings, get_settings


@lru_cache
def _jwks_client(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(url, cache_keys=True, lifespan=300)


def verify(token: str, settings: ServiceSettings) -> dict:
    try:
        key = _jwks_client(settings.jwt_jwks_url).get_signing_key_from_jwt(token)
        options = {"require": ["exp", "iat", "iss"], "verify_aud": settings.jwt_audience is not None}
        return jwt.decode(token, key.key, algorithms=["RS256"], issuer=settings.jwt_issuer,
                          audience=settings.jwt_audience, options=options)
    except jwt.PyJWKClientError as exc:
        raise ApiError("UNAUTHORIZED", "Cannot verify token signature") from exc
    except jwt.InvalidTokenError as exc:
        raise ApiError("UNAUTHORIZED", f"Invalid token: {exc}") from exc


def require_scopes(*scopes: str):
    """FastAPI dependency factory; returns the token claims (empty dict when auth is disabled)."""

    def dependency(request: Request) -> dict:
        settings = get_settings()
        if not settings.auth_enabled:
            return {}
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            raise ApiError("UNAUTHORIZED", "Missing bearer token")
        claims = verify(header[7:].strip(), settings)
        granted = set(str(claims.get("scope", "")).split())
        missing = [s for s in scopes if s not in granted]
        if missing:
            raise ApiError("FORBIDDEN", f"Token lacks scope(s): {', '.join(missing)}")
        return claims

    return dependency
