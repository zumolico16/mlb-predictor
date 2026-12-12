from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from mlb_predictor.clock import FixedClock, SystemClock, to_et, today_et


def test_fixed_clock_returns_the_instant_it_was_given():
    at = datetime(2026, 7, 4, 17, 5, tzinfo=UTC)
    assert FixedClock(at).now() == at


def test_fixed_clock_reports_utc_even_when_given_another_zone():
    # 13:05 EDT (UTC-4) on 4 July 2026 is 17:05 UTC.
    at = datetime(2026, 7, 4, 13, 5, tzinfo=ZoneInfo("America/New_York"))
    now = FixedClock(at).now()
    assert now.utcoffset() == timedelta(0)
    assert now.replace(tzinfo=None) == datetime(2026, 7, 4, 17, 5)


def test_fixed_clock_rejects_naive_datetimes():
    with pytest.raises(ValueError, match="timezone"):
        FixedClock(datetime(2026, 7, 4, 17, 5))


def test_system_clock_returns_the_current_utc_instant():
    before = datetime.now(UTC)
    now = SystemClock().now()
    after = datetime.now(UTC)
    assert now.utcoffset() == timedelta(0)
    assert before <= now <= after


@pytest.mark.parametrize(
    ("utc", "expected_et"),
    [
        # Summer: EDT is UTC-4.
        (datetime(2026, 7, 4, 17, 5, tzinfo=UTC), datetime(2026, 7, 4, 13, 5)),
        # Winter: EST is UTC-5.
        (datetime(2026, 12, 11, 15, 0, tzinfo=UTC), datetime(2026, 12, 11, 10, 0)),
        # DST starts 8 March 2026: 06:59 UTC is 01:59 EST, 07:00 UTC is 03:00 EDT.
        (datetime(2026, 3, 8, 6, 59, tzinfo=UTC), datetime(2026, 3, 8, 1, 59)),
        (datetime(2026, 3, 8, 7, 0, tzinfo=UTC), datetime(2026, 3, 8, 3, 0)),
    ],
)
def test_to_et_gives_new_york_wall_time(utc, expected_et):
    et = to_et(utc)
    assert et.replace(tzinfo=None) == expected_et
    assert et.tzinfo == ZoneInfo("America/New_York")


def test_to_et_rejects_naive_datetimes():
    with pytest.raises(ValueError, match="timezone"):
        to_et(datetime(2026, 7, 4, 17, 5))


def test_today_et_is_still_yesterday_late_at_night_utc():
    # A 22:30 EDT finish on 4 July is already 5 July in UTC.
    clock = FixedClock(datetime(2026, 7, 5, 2, 30, tzinfo=UTC))
    assert today_et(clock) == date(2026, 7, 4)
