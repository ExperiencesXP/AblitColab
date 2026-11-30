"""Monotonic wall-clock runtime budget and compute-unit accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any, Callable


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ComputeUnitTracker:
    """Tracks operator-observed Colab compute unit balance and rate."""

    initial_balance: float | None = None
    final_balance: float | None = None
    displayed_rate_per_hour: float | None = None

    @property
    def observed_delta(self) -> float | None:
        if self.initial_balance is None or self.final_balance is None:
            return None
        return round(self.initial_balance - self.final_balance, 4)

    def accepted_results_per_cu(self, accepted_results: int) -> float | str:
        delta = self.observed_delta
        if delta is None or delta <= 0:
            return "unavailable"
        return round(accepted_results / delta, 4)

    def to_dict(self, *, accepted_results: int | None = None) -> dict[str, Any]:
        delta = self.observed_delta
        data: dict[str, Any] = {
            "initial_balance": (
                self.initial_balance if self.initial_balance is not None else "unavailable"
            ),
            "final_balance": (
                self.final_balance if self.final_balance is not None else "unavailable"
            ),
            "displayed_rate_per_hour": (
                self.displayed_rate_per_hour
                if self.displayed_rate_per_hour is not None
                else "unavailable"
            ),
            "observed_delta": delta if delta is not None else "unavailable",
        }
        if accepted_results is not None:
            data["accepted_results"] = accepted_results
            data["accepted_results_per_compute_unit"] = self.accepted_results_per_cu(
                accepted_results
            )
        return data


@dataclass
class RuntimeBudget:
    """Monotonic deadline tracker started on notebook/process entry."""

    total_budget_seconds: float = 7200.0
    cleanup_reserve_seconds: float = 300.0
    drain_seconds: float = 30.0
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    started_at_utc: str = field(default_factory=utc_now_iso)
    started_monotonic: float = field(init=False)

    def __post_init__(self) -> None:
        if self.total_budget_seconds <= 0:
            raise ValueError("total_budget_seconds must be positive")
        if self.cleanup_reserve_seconds < 0:
            raise ValueError("cleanup_reserve_seconds must be non-negative")
        if self.cleanup_reserve_seconds >= self.total_budget_seconds:
            raise ValueError("cleanup_reserve_seconds must be smaller than total_budget_seconds")
        if self.drain_seconds <= 0:
            raise ValueError("drain_seconds must be positive")
        self.started_monotonic = self.clock()

    @property
    def total_deadline_monotonic(self) -> float:
        return self.started_monotonic + self.total_budget_seconds

    @property
    def work_deadline_monotonic(self) -> float:
        return self.total_deadline_monotonic - self.cleanup_reserve_seconds

    def elapsed_seconds(self) -> float:
        return max(0.0, self.clock() - self.started_monotonic)

    def remaining_total_seconds(self) -> float:
        return max(0.0, self.total_deadline_monotonic - self.clock())

    def remaining_work_seconds(self) -> float:
        return max(0.0, self.work_deadline_monotonic - self.clock())

    def work_deadline_expired(self) -> bool:
        return self.clock() >= self.work_deadline_monotonic

    def total_deadline_expired(self) -> bool:
        return self.clock() >= self.total_deadline_monotonic

    def bound_work_timeout(self, requested_seconds: float, *, minimum_seconds: float = 0.0) -> float:
        """Bound a download/startup/generation timeout by the remaining work budget."""
        rem = self.remaining_work_seconds()
        if rem <= 0.0:
            return 0.0
        bounded = min(requested_seconds, rem)
        return max(minimum_seconds, bounded) if bounded >= minimum_seconds else bounded

    def bound_cleanup_timeout(self, requested_seconds: float) -> float:
        """Bound cleanup operations by the remaining total budget (never exceeding cleanup reserve)."""
        rem = self.remaining_total_seconds()
        cap = min(self.cleanup_reserve_seconds, rem) if rem > 0.0 else 0.0
        return max(0.0, min(requested_seconds, cap))

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at_utc": self.started_at_utc,
            "total_budget_seconds": self.total_budget_seconds,
            "cleanup_reserve_seconds": self.cleanup_reserve_seconds,
            "drain_seconds": self.drain_seconds,
            "elapsed_seconds": round(self.elapsed_seconds(), 3),
            "remaining_work_seconds": round(self.remaining_work_seconds(), 3),
            "remaining_total_seconds": round(self.remaining_total_seconds(), 3),
            "work_deadline_expired": self.work_deadline_expired(),
        }
