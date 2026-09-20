"""Authentication and RBAC module for AI Clinical Triage.

Supports production Keycloak OIDC (RS256 via JWKS) and offline/demo
signed JWT tokens (HS256) with role-based access control.
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient
from pydantic import BaseModel, Field

logger = logging.getLogger("clinical_triage.auth")

KEYCLOAK_SERVER_URL = os.getenv("KEYCLOAK_SERVER_URL", "http://localhost:8080")
KEYCLOAK_REALM = os.getenv("KEYCLOAK_REALM", "clinical-triage")
KEYCLOAK_CLIENT_ID = os.getenv("KEYCLOAK_CLIENT_ID", "ai-clinical-triage")
JWT_DEV_SECRET = os.getenv("JWT_DEV_SECRET")
ENABLE_DEV_TOKEN = os.getenv("ENABLE_DEV_TOKEN", "false").lower() == "true"

security = HTTPBearer(auto_error=False)

DEMO_USERS: Dict[str, Dict[str, Any]] = {
    "nurse_schmidt": {
        "sub": "usr-nurse-001",
        "username": "nurse_schmidt",
        "display_name": "Maria Schmidt (Nurse)",
        "email": "maria.schmidt@klinikum-muenchen.de",
        "roles": ["nurse"],
    },
    "dr_weber": {
        "sub": "usr-physician-002",
        "username": "dr_weber",
        "display_name": "Dr. Klaus Weber (Physician)",
        "email": "klaus.weber@klinikum-muenchen.de",
        "roles": ["physician"],
    },
    "admin_hosp": {
        "sub": "usr-admin-003",
        "username": "admin_hosp",
        "display_name": "Dr. Admin Hospital (Chief ED)",
        "email": "admin.ed@klinikum-muenchen.de",
        "roles": ["admin", "physician"],
    },
}


class AuthUser(BaseModel):
    """Authenticated clinician identity model."""

    sub: str
    username: str
    roles: List[str] = Field(default_factory=list)
    display_name: Optional[str] = None
    email: Optional[str] = None


def create_dev_token(username: str, expires_delta_seconds: int = 86400) -> str:
    """Generate a signed HMAC-SHA256 demo token for local testing and offline demos."""
    if not ENABLE_DEV_TOKEN:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Development tokens are disabled.")
    if not JWT_DEV_SECRET:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="JWT_DEV_SECRET is not configured.")
    user_data = DEMO_USERS.get(username)
    if not user_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{username}' not found in demo user directory.",
        )

    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_data["sub"],
        "preferred_username": user_data["username"],
        "username": user_data["username"],
        "name": user_data["display_name"],
        "email": user_data["email"],
        "roles": user_data["roles"],
        "realm_access": {"roles": user_data["roles"]},
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=expires_delta_seconds)).timestamp()),
        "iss": "clinical-triage-dev-issuer",
    }
    return jwt.encode(payload, JWT_DEV_SECRET, algorithm="HS256")


def decode_token(token: str) -> AuthUser:
    """Decode and validate either an offline dev token or a Keycloak RS256 token."""
    # 1. Attempt HS256 dev token decode
    try:
        if not JWT_DEV_SECRET:
            raise jwt.InvalidTokenError("Development token authentication is disabled")
        payload = jwt.decode(
            token,
            JWT_DEV_SECRET,
            algorithms=["HS256"],
            options={"verify_exp": True},
        )
        roles = payload.get("roles") or payload.get("realm_access", {}).get("roles", [])
        return AuthUser(
            sub=payload.get("sub", "unknown"),
            username=payload.get("preferred_username") or payload.get("username", "unknown"),
            roles=roles,
            display_name=payload.get("name"),
            email=payload.get("email"),
        )
    except jwt.InvalidTokenError:
        pass

    # 2. Attempt Keycloak OIDC RS256 decode via JWKS
    try:
        jwks_url = f"{KEYCLOAK_SERVER_URL.rstrip('/')}/realms/{KEYCLOAK_REALM}/protocol/openid-connect/certs"
        jwks_client = PyJWKClient(jwks_url, cache_keys=True, max_cached_keys=10)
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            options={"verify_exp": True, "verify_aud": False},
        )
        realm_roles = payload.get("realm_access", {}).get("roles", [])
        client_roles = (
            payload.get("resource_access", {})
            .get(KEYCLOAK_CLIENT_ID, {})
            .get("roles", [])
        )
        combined_roles = list(set(realm_roles + client_roles))
        return AuthUser(
            sub=payload.get("sub", "unknown"),
            username=payload.get("preferred_username") or payload.get("username", "unknown"),
            roles=combined_roles,
            display_name=payload.get("name"),
            email=payload.get("email"),
        )
    except Exception as exc:
        logger.warning(f"Keycloak token validation failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid, expired, or untrusted authorization token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> AuthUser:
    """FastAPI dependency resolving the authenticated AuthUser."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_token(credentials.credentials)


async def get_current_user_optional(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[AuthUser]:
    """FastAPI dependency resolving AuthUser if bearer token is present, else None."""
    if credentials is None or not credentials.credentials:
        return None
    try:
        return decode_token(credentials.credentials)
    except HTTPException:
        return None


def require_roles(*allowed_roles: str):
    """FastAPI dependency factory enforcing RBAC permissions."""

    async def role_checker(user: AuthUser = Depends(get_current_user)) -> AuthUser:
        if not any(role in user.roles for role in allowed_roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: clinician lacks required role(s): {list(allowed_roles)}.",
            )
        return user

    return role_checker


class DevTokenRequest(BaseModel):
    """Payload for requesting local development / offline demo JWTs."""

    username: str = Field(description="Target persona: nurse_schmidt, dr_weber, admin_hosp")


auth_router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@auth_router.post("/dev-token")
def issue_dev_token(payload: DevTokenRequest):
    """Issues a signed JWT token for the requested demo clinician persona."""
    token = create_dev_token(payload.username)
    user_info = DEMO_USERS[payload.username]
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user_info,
    }


@auth_router.get("/personas")
def get_personas():
    """Lists available demo personas for instant UI switcher testing."""
    return {
        "personas": [
            {
                "username": k,
                "display_name": v["display_name"],
                "roles": v["roles"],
                "email": v["email"],
            }
            for k, v in DEMO_USERS.items()
        ]
    }


@auth_router.get("/me")
def get_current_user_profile(user: AuthUser = Depends(get_current_user)):
    """Returns profile details of the authenticated clinician."""
    return user
