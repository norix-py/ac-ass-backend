"""Cookie session helpers for evaluator login."""

from __future__ import annotations

import hashlib
import hmac
import time

from fastapi import Depends, Request, Response

from app.security.passwords import constant_time_equal
from app.config.settings import Settings, get_settings
from app.exceptions import AppError

SESSION_COOKIE = "autoace_session"


def _sign(payload: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def create_session_value(username: str, *, settings: Settings) -> str:
    issued = int(time.time())
    body = f"{username}|{issued}"
    return f"{body}|{_sign(body, settings.session_secret)}"


def parse_session_value(token: str | None, *, settings: Settings) -> str | None:
    if not token:
        return None
    parts = token.split("|")
    if len(parts) != 3:
        return None
    username, issued_raw, signature = parts
    body = f"{username}|{issued_raw}"
    expected = _sign(body, settings.session_secret)
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        issued = int(issued_raw)
    except ValueError:
        return None
    if time.time() - issued > settings.session_max_age_seconds:
        return None
    if not constant_time_equal(username, settings.auth_username):
        return None
    return username


def _cookie_secure(settings: Settings) -> bool:
    if settings.cookie_secure is not None:
        return settings.cookie_secure
    return settings.app_env == "production"


def set_session_cookie(response: Response, username: str, *, settings: Settings) -> None:
    response.set_cookie(
        key=SESSION_COOKIE,
        value=create_session_value(username, settings=settings),
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(settings),
        max_age=settings.session_max_age_seconds,
        path="/",
    )


def clear_session_cookie(response: Response, *, settings: Settings) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(settings),
    )


def get_current_username(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> str:
    token = request.cookies.get(SESSION_COOKIE)
    username = parse_session_value(token, settings=settings)
    if not username:
        raise AppError("Authentication required.", status_code=401, code="unauthorized")
    return username


def try_current_username(request: Request, settings: Settings) -> str | None:
    return parse_session_value(request.cookies.get(SESSION_COOKIE), settings=settings)
