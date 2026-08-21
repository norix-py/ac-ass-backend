"""Best-effort hardware inventory for benchmark reports."""

from __future__ import annotations

import os
import platform
from typing import Any


def detect_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_device_name": None,
        "torch_version": None,
    }
    try:
        import torch

        info["torch_version"] = getattr(torch, "__version__", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_device_count"] = int(torch.cuda.device_count())
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    return info
