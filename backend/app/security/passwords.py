"""Password hashing helpers for evaluator authentication.

Deployment should set AUTOACE_AUTH_PASSWORD_HASH (bcrypt). Plaintext
AUTOACE_AUTH_PASSWORD is accepted only outside production for local trials.
"""

from __future__ import annotations

import secrets

import bcrypt

DEFAULT_SESSION_SECRET = "autoace-dev-session-secret-change-me"
DEFAULT_DEV_PASSWORD = "changeme"


def hash_password(password: str, *, rounds: int = 12) -> str:
    """Return a bcrypt hash string suitable for AUTOACE_AUTH_PASSWORD_HASH."""
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=rounds))
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def constant_time_equal(left: str, right: str) -> bool:
    """Compare strings without leaking length via early return alone."""
    left_b = left.encode("utf-8")
    right_b = right.encode("utf-8")
    if len(left_b) != len(right_b):
        secrets.compare_digest(left_b, left_b)
        return False
    return secrets.compare_digest(left_b, right_b)
