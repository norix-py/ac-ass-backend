from typing import Any


class AppError(Exception):
    """Application error converted into a structured HTTP response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str = "app_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details or {}


class NotImplementedFeatureError(AppError):
    def __init__(self, message: str = "This feature is not implemented yet.") -> None:
        super().__init__(message, status_code=501, code="not_implemented")
