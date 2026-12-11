"""Reference time for everything that depends on "now".

All time-dependent code takes a `Clock` instead of calling `datetime.now()`.
Production uses `SystemClock`; simulation and tests use `FixedClock`.
Instants are always timezone-aware UTC; convert to Eastern Time (the MLB
schedule's local time) only at the edges, with `to_et` / `today_et`.
"""

from datetime import UTC, date, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


class Clock(Protocol):
    def now(self) -> datetime:
        """The current instant, timezone-aware, in UTC."""
        ...


class SystemClock:
    """The real wall clock."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class FixedClock:
    """A clock frozen at a given instant (for simulation and tests)."""

    def __init__(self, at: datetime) -> None:
        self._at = _require_aware(at).astimezone(UTC)

    def now(self) -> datetime:
        return self._at


def to_et(instant: datetime) -> datetime:
    """The same instant as New York wall time (EST/EDT handled)."""
    return _require_aware(instant).astimezone(ET)


def today_et(clock: Clock) -> date:
    """The calendar date in New York right now: the MLB "game day"."""
    return to_et(clock.now()).date()


def _require_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"datetime must carry a timezone, got naive {dt!r}")
    return dt
