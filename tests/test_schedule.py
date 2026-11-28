"""Tests for the schedule module (spec sections 3 and 4)."""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from custom_components.smart_circadian_lighting.schedule import (
    BrightnessSchedule,
    ColorSettings,
    CurveShape,
    Cycle,
    Period,
    SunTimes,
    resolve_color_time,
    sun_times_for,
)

TZ = ZoneInfo("America/Chicago")


def t(s: str) -> time:
    return time.fromisoformat(s)


def at(day: str, clock: str) -> datetime:
    return datetime.combine(date.fromisoformat(day), t(clock), tzinfo=TZ)


JUNE_CYCLE = Cycle(t("05:15"), t("06:00"), t("19:30"), t("21:00"))
JUNE_SUN = SunTimes(t("05:35"), t("12:50"), t("20:05"))
BRIGHT = BrightnessSchedule(JUNE_CYCLE, day_brightness=255, night_brightness=25)


def test_cycle_order_validation():
    """B1: cyclic order is required; crossing midnight and zero-length ramps are allowed."""
    assert JUNE_CYCLE.is_valid()
    assert Cycle(t("06:00"), t("06:00"), t("22:00"), t("01:00")).is_valid()
    assert not Cycle(t("06:00"), t("05:00"), t("22:00"), t("23:00")).is_valid()
    assert not Cycle(t("06:00"), t("07:00"), t("23:00"), t("22:00")).is_valid()


@pytest.mark.parametrize(
    ("clock", "period"),
    [
        ("05:14:59", Period.NIGHT),
        ("05:15", Period.MORNING),
        ("06:00", Period.DAY),
        ("19:29:59", Period.DAY),
        ("19:30", Period.EVENING),
        ("21:00", Period.NIGHT),
        ("00:00", Period.NIGHT),
    ],
)
def test_periods(clock, period):
    """B2, B3: night/morning/day/evening boundaries; start inclusive, end exclusive."""
    assert BRIGHT.period_at(t(clock)) is period
    assert period.is_ramp == (period in (Period.MORNING, Period.EVENING))


def test_steady_brightness():
    """B2: night and day brightness."""
    assert BRIGHT.brightness_at(t("03:00")) == 25
    assert BRIGHT.brightness_at(t("12:00")) == 255
    assert BRIGHT.brightness_at(t("23:59")) == 25


def test_ramps_are_linear():
    """B3: morning night→day, evening day→night, linear."""
    assert BRIGHT.brightness_at(t("05:15")) == 25
    assert BRIGHT.brightness_at(t("05:37:30")) == 140  # halfway
    assert BRIGHT.brightness_at(t("20:15")) == 140  # halfway through 19:30–21:00


def test_ramp_crossing_midnight():
    """B1, B3: a ramp that crosses midnight interpolates across it."""
    s = BrightnessSchedule(Cycle(t("06:00"), t("07:00"), t("23:00"), t("01:00")), 200, 0)
    assert s.period_at(t("00:00")) is Period.EVENING
    assert s.brightness_at(t("00:00")) == 100
    assert s.period_at(t("01:00")) is Period.NIGHT


def test_zero_length_ramp_is_instant():
    """B1: a zero-length ramp is an instant switch."""
    s = BrightnessSchedule(Cycle(t("06:00"), t("06:00"), t("22:00"), t("22:00")), 200, 10)
    assert s.brightness_at(t("05:59:59")) == 10
    assert s.brightness_at(t("06:00")) == 200
    assert s.brightness_at(t("22:00")) == 10
    assert all(s.period_at(t(c)) is not Period.MORNING for c in ("05:59:59", "06:00"))


def test_step_targets_sixty_seconds_ahead():
    """B4: a step targets the schedule value 60 s ahead, ending exactly at the end value."""
    assert BRIGHT.step_target(t("05:15")) == BRIGHT.brightness_at(t("05:16"))
    assert BRIGHT.step_target(t("05:59")) == 255
    assert BRIGHT.step_target(t("20:59:30")) == 25


def test_next_boundary():
    """B5: steady periods wake only at the next ramp start/end, including across midnight."""
    assert BRIGHT.next_boundary(at("2026-06-21", "12:00")) == at("2026-06-21", "19:30")
    assert BRIGHT.next_boundary(at("2026-06-21", "19:30")) == at("2026-06-21", "21:00")
    assert BRIGHT.next_boundary(at("2026-06-21", "22:00")) == at("2026-06-22", "05:15")


# --- Color ------------------------------------------------------------------------------


JUNE_COLOR = ColorSettings().for_day(JUNE_CYCLE, JUNE_SUN)


def test_june_worked_example():
    """C1-C5 worked example: 06:00 2700 K, 5000 K at 12:50, 2700 K at 19:30, 1800 K by 21:00."""
    k = JUNE_COLOR.kelvin_at
    assert k(t("06:00")) == 2700
    assert 2700 < k(t("09:00")) < 5000
    assert k(t("12:50")) == 5000
    assert 2700 < k(t("16:00")) < 5000
    assert k(t("19:30")) == 2700
    assert 1800 < k(t("20:15")) < 2700
    assert k(t("21:00")) == 1800


def test_night_and_ramps():
    """C1-C3: night color; ramps are linear night↔sunrise/sunset color."""
    k = JUNE_COLOR.kelvin_at
    assert k(t("02:00")) == 1800
    assert k(t("05:37:30")) == 2250
    assert k(t("20:15")) == 2250


def test_hold_between_ramp_and_sun():
    """C4, C5: before sunrise (ramp ended early) and after sunset (ramp starts late), hold."""
    sun = SunTimes(t("07:00"), t("12:30"), t("18:00"))
    c = ColorSettings().for_day(JUNE_CYCLE, sun)
    assert c.kelvin_at(t("06:30")) == 2700
    assert not c.in_sun_curve(t("06:30"))
    assert c.in_sun_curve(t("07:00"))
    assert c.kelvin_at(t("12:30")) == 5000
    assert c.kelvin_at(t("18:00")) == 2700
    assert c.kelvin_at(t("19:00")) == 2700
    assert not c.in_sun_curve(t("19:00"))


def test_curve_shapes():
    """C4: cosine eases (slow at ends), linear does not."""
    lin = ColorSettings(curve=CurveShape.LINEAR).for_day(JUNE_CYCLE, JUNE_SUN)
    cos = JUNE_COLOR
    quarter = t("07:42:30")  # 25% of 06:00→12:50
    assert lin.kelvin_at(quarter) == round(2700 + 0.25 * 2300)
    assert cos.kelvin_at(quarter) < lin.kelvin_at(quarter)


def test_noon_clamped_into_day_window():
    """C6: solar noon outside the day window is clamped into it."""
    cycle = Cycle(t("05:00"), t("13:30"), t("19:30"), t("21:00"))
    c = ColorSettings().for_day(cycle, JUNE_SUN)
    assert c.kelvin_at(t("13:30")) == 5000  # noon clamped to window start
    assert 2700 < c.kelvin_at(t("16:30")) < 5000


def test_resolve_color_times():
    """C2: color times are sync, fixed, or sun-relative with an offset."""
    b = t("05:15")
    assert resolve_color_time("sync", b, JUNE_SUN) == b
    assert resolve_color_time(None, b, JUNE_SUN) == b
    assert resolve_color_time("06:30:00", b, JUNE_SUN) == t("06:30")
    assert resolve_color_time(t("06:30"), b, JUNE_SUN) == t("06:30")
    assert resolve_color_time("sunrise", b, JUNE_SUN) == t("05:35")
    assert resolve_color_time("sunrise + 00:30:00", b, JUNE_SUN) == t("06:05")
    assert resolve_color_time("sunset - 01:00:00", b, JUNE_SUN) == t("19:05")
    with pytest.raises(ValueError):
        resolve_color_time("sunset ~ 01:00", b, JUNE_SUN)
    with pytest.raises(ValueError):
        resolve_color_time("nope", b, JUNE_SUN)


def test_sun_relative_color_ramp():
    """C2, C3: a sun-relative evening color ramp runs on its own times."""
    s = ColorSettings(evening_start="sunset - 00:30:00", evening_end="sunset + 00:30:00")
    c = s.for_day(JUNE_CYCLE, JUNE_SUN)
    assert c.period_at(t("19:35")) is Period.EVENING
    assert c.kelvin_at(t("20:05")) == 2250
    assert c.kelvin_at(t("20:35")) == 1800


def test_color_step_and_boundaries():
    """C8: color steps ride 60 s ahead; the 5-minute curve has its own start/end boundaries."""
    assert JUNE_COLOR.step_target(t("20:59")) == 1800
    sun = SunTimes(t("07:00"), t("12:30"), t("18:00"))
    c = ColorSettings().for_day(JUNE_CYCLE, sun)
    assert c.next_boundary(at("2026-06-21", "06:10")) == at("2026-06-21", "07:00")
    assert c.next_boundary(at("2026-06-21", "12:00")) == at("2026-06-21", "18:00")
    assert c.next_boundary(at("2026-06-21", "18:00")) == at("2026-06-21", "19:30")


async def test_sun_times_for_location(hass):
    """C7: sun times come from the HA location for the given day."""
    hass.config.latitude, hass.config.longitude = 34.8, -87.7
    await hass.config.async_set_time_zone("America/Chicago")
    june = sun_times_for(hass, date(2026, 6, 21))
    dec = sun_times_for(hass, date(2026, 12, 21))
    assert june is not None and dec is not None
    assert june.sunrise < june.solar_noon < june.sunset
    assert dec.sunrise > june.sunrise and dec.sunset < june.sunset
