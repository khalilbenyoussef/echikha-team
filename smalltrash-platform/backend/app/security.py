"""Passwords (argon2id), JWT access tokens, opaque refresh tokens, claim codes and drone secrets."""
from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from functools import lru_cache

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from .config import get_settings

_ph = PasswordHasher()   # argon2id, library defaults (64 MiB, t=3, p=4)
ALGO = "HS256"
# a hash to verify against when the user does not exist, so a login takes the same time either way
_DUMMY_HASH = _ph.hash("not-a-real-password")

MIN_PASSWORD_LEN = 10


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    try:
        return _ph.verify(password_hash or _DUMMY_HASH, password) and password_hash is not None
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    try:
        return _ph.check_needs_rehash(password_hash)
    except InvalidHashError:
        return False


def password_problem(password: str) -> str | None:
    if len(password) < MIN_PASSWORD_LEN:
        return f"the password must have at least {MIN_PASSWORD_LEN} characters"
    kinds = (any(c.islower() for c in password), any(c.isupper() for c in password),
             any(c.isdigit() for c in password), any(not c.isalnum() for c in password))
    if sum(kinds) < 2:
        return "mix at least two of: lower case, upper case, digits, symbols"
    return None


# ------------------------------------------------------------------ JWT access tokens
@lru_cache
def _secret() -> str:
    return get_settings().jwt_secret or secrets.token_urlsafe(48)


def create_access_token(user_id: uuid.UUID, role: str) -> tuple[str, int]:
    ttl = get_settings().access_token_ttl_s
    now = int(time.time())
    token = jwt.encode({"sub": str(user_id), "role": role, "typ": "access", "iat": now, "exp": now + ttl},
                       _secret(), algorithm=ALGO)
    return token, ttl


def decode_access_token(token: str) -> dict | None:
    try:
        claims = jwt.decode(token, _secret(), algorithms=[ALGO], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        return None
    return claims if claims.get("typ") == "access" else None


# ------------------------------------------------------------------ opaque secrets
def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_refresh_token() -> str:
    return secrets.token_urlsafe(32)


_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"   # no 0/O, 1/I/L


def new_claim_code() -> str:
    """8 characters (~39 bits) as XXXX-XXXX: printed on the drone's box, single use, rate-limited."""
    raw = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(8))
    return f"{raw[:4]}-{raw[4:]}"


def normalise_claim_code(code: str) -> str:
    c = "".join(ch for ch in code.upper() if ch.isalnum())
    return f"{c[:4]}-{c[4:]}" if len(c) == 8 else c


def new_drone_secret() -> str:
    return secrets.token_urlsafe(24)


def new_temp_password() -> str:
    return secrets.token_urlsafe(9) + "7a"
