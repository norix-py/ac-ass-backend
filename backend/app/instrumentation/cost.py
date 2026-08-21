"""Configurable compute cost model for self-hosted inference.

Costs are estimates derived from measured throughput and operator-supplied
hourly rates. Vendor list prices and utilization assumptions are explicit —
these are not invoiced line items.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


COST_CEILING_USD_PER_AUDIO_MINUTE = 0.003


@dataclass(frozen=True)
class CostAssumptions:
    """Self-hosted cost inputs. Keep vendor assumptions explicit in docs."""

    machine_usd_per_hour: float = 0.08
    """Blended CPU VM hourly cost (example: small cloud 2–4 vCPU). Estimate only."""

    gpu_usd_per_hour: float = 0.45
    """Optional GPU instance hourly cost when CUDA stages run. Estimate only."""

    utilization: float = 1.0
    """Fraction of billed capacity attributed to this workload (0–1+)."""

    vendor_note: str = (
        "Estimates use operator-supplied hourly rates, not a cloud invoice. "
        "Default machine rate approximates a modest shared CPU VM (~$0.05–$0.12/hr class)."
    )

    def effective_hourly_rate(self, *, used_gpu: bool) -> float:
        base = self.gpu_usd_per_hour if used_gpu else self.machine_usd_per_hour
        return max(0.0, float(base) * float(self.utilization))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CostEstimate:
    used_gpu: bool
    wall_seconds: float
    audio_minutes: float
    real_time_factor: float
    effective_usd_per_hour: float
    estimated_clip_cost_usd: float
    estimated_cost_per_audio_minute_usd: float
    audio_minutes_per_wall_hour: float
    under_ceiling: bool
    ceiling_usd_per_audio_minute: float = COST_CEILING_USD_PER_AUDIO_MINUTE
    method: str = "wall_time_share_of_hourly_rate"
    is_estimate: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_cost_usd(cpu_seconds: float, instance_usd_per_hour: float) -> float:
    """Legacy helper: allocate hourly rate by wall/CPU seconds."""
    if cpu_seconds < 0:
        raise ValueError("cpu_seconds must be >= 0")
    return (cpu_seconds / 3600.0) * instance_usd_per_hour


def cost_from_measurement(
    *,
    wall_ms: float,
    audio_duration_seconds: float,
    assumptions: CostAssumptions,
    used_gpu: bool = False,
    ceiling: float = COST_CEILING_USD_PER_AUDIO_MINUTE,
) -> CostEstimate:
    """
    estimated_cost_usd = (wall_seconds / 3600) * effective_hourly_rate
    estimated_cost_per_audio_minute = estimated_cost_usd / audio_minutes

    Equivalently via throughput:
      audio_minutes_per_wall_hour = 60 / RTF
      cost_per_min = effective_hourly_rate / audio_minutes_per_wall_hour
    """
    wall_s = max(float(wall_ms) / 1000.0, 0.0)
    audio_s = max(float(audio_duration_seconds), 1e-9)
    audio_min = audio_s / 60.0
    rtf = wall_s / audio_s
    hourly = assumptions.effective_hourly_rate(used_gpu=used_gpu)
    clip_cost = (wall_s / 3600.0) * hourly
    per_min = clip_cost / max(audio_min, 1e-12)
    throughput = 60.0 / max(rtf, 1e-12)
    return CostEstimate(
        used_gpu=used_gpu,
        wall_seconds=round(wall_s, 6),
        audio_minutes=round(audio_min, 6),
        real_time_factor=round(rtf, 6),
        effective_usd_per_hour=round(hourly, 6),
        estimated_clip_cost_usd=round(clip_cost, 10),
        estimated_cost_per_audio_minute_usd=round(per_min, 10),
        audio_minutes_per_wall_hour=round(throughput, 4),
        under_ceiling=per_min <= ceiling,
        ceiling_usd_per_audio_minute=ceiling,
    )


def cost_from_throughput(
    *,
    machine_usd_per_hour: float,
    measured_audio_minutes_per_wall_hour: float,
    utilization: float = 1.0,
    used_gpu: bool = False,
    gpu_usd_per_hour: float = 0.45,
    ceiling: float = COST_CEILING_USD_PER_AUDIO_MINUTE,
) -> CostEstimate:
    assumptions = CostAssumptions(
        machine_usd_per_hour=machine_usd_per_hour,
        gpu_usd_per_hour=gpu_usd_per_hour,
        utilization=utilization,
    )
    hourly = assumptions.effective_hourly_rate(used_gpu=used_gpu)
    per_min = hourly / max(float(measured_audio_minutes_per_wall_hour), 1e-12)
    rtf = 60.0 / max(float(measured_audio_minutes_per_wall_hour), 1e-12)
    return CostEstimate(
        used_gpu=used_gpu,
        wall_seconds=0.0,
        audio_minutes=1.0,
        real_time_factor=round(rtf, 6),
        effective_usd_per_hour=round(hourly, 6),
        estimated_clip_cost_usd=round(per_min, 10),
        estimated_cost_per_audio_minute_usd=round(per_min, 10),
        audio_minutes_per_wall_hour=round(float(measured_audio_minutes_per_wall_hour), 4),
        under_ceiling=per_min <= ceiling,
        ceiling_usd_per_audio_minute=ceiling,
        method="throughput_share_of_hourly_rate",
    )
