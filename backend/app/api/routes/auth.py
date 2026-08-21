"""Evaluator authentication endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from app.api.auth_session import (
    clear_session_cookie,
    set_session_cookie,
    try_current_username,
)
from app.config.settings import Settings, get_settings
from app.exceptions import AppError
from app.security.passwords import constant_time_equal, verify_password

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


@router.post("/login")
def login(
    body: LoginRequest,
    response: Response,
    settings: Settings = Depends(get_settings),
) -> dict:
    user_ok = constant_time_equal(body.username, settings.auth_username)
    pass_ok = verify_password(body.password, settings.resolved_password_hash)
    if not (user_ok and pass_ok):
        raise AppError("Invalid username or password.", status_code=401, code="invalid_credentials")
    set_session_cookie(response, settings.auth_username, settings=settings)
    return {"username": settings.auth_username, "authenticated": True}


@router.post("/logout")
def logout(response: Response, settings: Settings = Depends(get_settings)) -> dict:
    clear_session_cookie(response, settings=settings)
    return {"authenticated": False}


@router.get("/me")
def me(request: Request, settings: Settings = Depends(get_settings)) -> dict:
    username = try_current_username(request, settings)
    if not username:
        raise AppError("Authentication required.", status_code=401, code="unauthorized")
    return {"username": username, "authenticated": True}


@router.get("/session")
def session_check(request: Request, settings: Settings = Depends(get_settings)) -> dict:
    username = try_current_username(request, settings)
    return {
        "authenticated": username is not None,
        "username": username,
    }
