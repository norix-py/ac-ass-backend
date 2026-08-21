"""Batch and per-file lifecycle statuses."""

from __future__ import annotations

from enum import Enum


class BatchLifecycleStatus(str, Enum):
    UPLOADED = "uploaded"
    VALIDATING = "validating"
    READY = "ready"
    PROCESSING = "processing"
    COMPLETED = "completed"
    COMPLETED_WITH_ERRORS = "completed_with_errors"
    FAILED = "failed"


class BatchFileProcessStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
