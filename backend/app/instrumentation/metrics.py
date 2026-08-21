"""Latency and approximate compute-cost instrumentation."""

from app.instrumentation.cost import (
    COST_CEILING_USD_PER_AUDIO_MINUTE,
    CostAssumptions,
    CostEstimate,
    cost_from_measurement,
    cost_from_throughput,
    estimate_cost_usd,
)
from app.instrumentation.hardware import detect_hardware
from app.instrumentation.timing import PipelineTimings, TimedSection

from dataclasses import dataclass, field
from time import perf_counter


@dataclass
class StageTimer:
    name: str
    started_at: float = field(default_factory=perf_counter)
    elapsed_ms: float | None = None

    def stop(self) -> float:
        self.elapsed_ms = (perf_counter() - self.started_at) * 1000.0
        return self.elapsed_ms


__all__ = [
    "COST_CEILING_USD_PER_AUDIO_MINUTE",
    "CostAssumptions",
    "CostEstimate",
    "PipelineTimings",
    "StageTimer",
    "TimedSection",
    "cost_from_measurement",
    "cost_from_throughput",
    "detect_hardware",
    "estimate_cost_usd",
]
