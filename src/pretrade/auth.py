"""Transport-specific verification; never derive ownership from request payloads."""
from __future__ import annotations

import hashlib
import json
import time
import math
from dataclasses import dataclass

import jwt

from .domain import CheckError


@dataclass(frozen=True)
class Principal:
    user_id: str


def principal_from_claims(claims, *, issuer, audience, now=None):
    """For already signature-verified claims only (JWT verifier or Streamlit OIDC)."""
    now = time.time() if now is None else now
    aud = claims.get("aud")
    aud = aud if isinstance(aud, list) else [aud]
    try:
        valid = (claims.get("iss") == issuer and audience in aud
                 and isinstance(claims.get("sub"), str) and bool(claims["sub"])
                 and type(claims.get("exp")) in (int, float) and math.isfinite(claims["exp"]) and claims["exp"] > now
                 and type(claims.get("iat")) in (int, float) and math.isfinite(claims["iat"]) and claims["iat"] <= now
                 and type(claims.get("nbf", 0)) in (int, float) and math.isfinite(claims.get("nbf", 0)) and claims.get("nbf", 0) <= now)
    except TypeError:
        valid = False
    if not valid:
        raise CheckError("unauthorized", "Valid unexpired identity required", status=401)
    identity = json.dumps([issuer, claims["sub"]], separators=(",", ":"))
    return Principal(hashlib.sha256(identity.encode()).hexdigest())


class JWTVerifier:
    def __init__(self, issuer, audience, jwks_url):
        if not issuer or not audience or not jwks_url.startswith("https://"):
            raise ValueError("OIDC issuer, audience and HTTPS JWKS URL required")
        self.issuer, self.audience = issuer, audience
        self.keys = jwt.PyJWKClient(jwks_url, timeout=5, lifespan=300)

    def verify(self, token):
        try:
            key = self.keys.get_signing_key_from_jwt(token)
            claims = jwt.decode(token, key.key, algorithms=["RS256", "ES256"],
                                issuer=self.issuer, audience=self.audience,
                                options={"require": ["iss", "aud", "sub", "exp", "iat"]})
            return principal_from_claims(claims, issuer=self.issuer, audience=self.audience)
        except (jwt.PyJWTError, ValueError, TypeError, OverflowError) as exc:
            raise CheckError("unauthorized", "Token verification failed", status=401) from exc
