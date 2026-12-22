import hashlib
import hmac
import logging
import os
import secrets
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Cookie, Depends, HTTPException
from sqlalchemy.orm import Session

from .db import User, get_db

COOKIE = "medidt_session"
LIFETIME = timedelta(hours=12)
SECRET = os.getenv("JWT_SECRET")
if not SECRET:
    SECRET = secrets.token_hex(32)
    logging.getLogger(__name__).warning("JWT_SECRET is not set: sign-ins will not survive a restart")


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


# Checked when the email is unknown, so both failures take the same time.
_DUMMY = hash_password(secrets.token_hex(8))


def verify_password(password: str, stored: str | None) -> bool:
    salt, digest = (stored or _DUMMY).split("$")
    matches = hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)).hex(), digest)
    return matches and stored is not None


def make_token(user: User) -> str:
    return jwt.encode({"sub": str(user.id), "exp": datetime.now(UTC) + LIFETIME}, SECRET, "HS256")


def current_user(token: str | None = Cookie(None, alias=COOKIE), db: Session = Depends(get_db)) -> User:
    try:
        user = db.get(User, int(jwt.decode(token or "", SECRET, ["HS256"])["sub"]))
    except jwt.InvalidTokenError:
        user = None
    if user is None:
        raise HTTPException(401, "Please sign in.")
    return user
