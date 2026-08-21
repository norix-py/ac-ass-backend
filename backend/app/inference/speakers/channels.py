"""Detect whether stereo channels are independent participant streams."""

from __future__ import annotations

import numpy as np

from app.inference.speakers.models import ChannelSeparationInfo


def analyze_channel_independence(
    multichannel: np.ndarray | None,
    *,
    corr_max: float = 0.35,
    exclusive_min: float = 0.12,
    activity_threshold: float = 0.02,
) -> ChannelSeparationInfo:
    """
    Decide whether channels can be treated as separate speakers.

    Identical/duplicated stereo (common after downmix encoding) must NOT be
    treated as two participants.
    """
    if multichannel is None:
        return ChannelSeparationInfo(channels=1, independent_enough=False, method="mono")
    data = np.asarray(multichannel, dtype=np.float32)
    if data.ndim == 1:
        return ChannelSeparationInfo(channels=1, independent_enough=False, method="mono")
    if data.shape[1] < 2:
        return ChannelSeparationInfo(channels=1, independent_enough=False, method="mono")

    a = data[:, 0]
    b = data[:, 1]
    a0 = a - float(a.mean())
    b0 = b - float(b.mean())
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12)
    corr = float(np.dot(a0, b0) / denom) if denom > 0 else 1.0

    ta = np.abs(a) > activity_threshold
    tb = np.abs(b) > activity_threshold
    exclusive_a = float(np.mean(ta & ~tb)) if ta.size else 0.0
    exclusive_b = float(np.mean(~ta & tb)) if tb.size else 0.0
    independent = bool(abs(corr) <= corr_max and (exclusive_a >= exclusive_min or exclusive_b >= exclusive_min))

    return ChannelSeparationInfo(
        channels=int(data.shape[1]),
        channel_correlation=corr,
        exclusive_activity_a=exclusive_a,
        exclusive_activity_b=exclusive_b,
        independent_enough=independent,
        method="stereo_independent" if independent else "stereo_duplicated",
    )
