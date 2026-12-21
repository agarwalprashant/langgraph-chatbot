"""Auth0 access-token verification for the FastAPI service."""

import os
from functools import lru_cache
from typing import Annotated
from urllib.parse import urlsplit

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


bearer = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _jwks_client(issuer: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{issuer}.well-known/jwks.json", timeout=5)


def current_subject(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    issuer = os.environ.get("AUTH0_ISSUER_URL", "").strip().rstrip("/") + "/"
    audience = os.environ.get("AUTH0_AUDIENCE", "").strip()
    issuer_url = urlsplit(issuer)
    if issuer_url.scheme != "https" or not issuer_url.hostname or not audience:
        raise HTTPException(status_code=503, detail="Authentication is not configured")

    token = credentials.credentials
    try:
        key = _jwks_client(issuer).get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            audience=audience,
            issuer=issuer,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject.strip():
            raise jwt.InvalidTokenError("Missing token subject")
    except jwt.PyJWKClientConnectionError as error:
        raise HTTPException(
            status_code=503, detail="Authentication provider is unavailable"
        ) from error
    except jwt.PyJWTError as error:
        raise HTTPException(
            status_code=401,
            detail="Invalid access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    return subject
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
