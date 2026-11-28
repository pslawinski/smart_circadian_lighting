"""Brightness and color temperature schedule (spec sections 3 and 4).

Pure functions over wall-clock times. Nothing here touches Home Assistant state; the only HA
import is the sun helper used by `sun_times_for`. Callers resolve sun times once per day (C7)
and pass them in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING

from homeassistant.util import dt as dt_util

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

DAY_SECONDS = 24 * 3600
STEP_SECONDS = 60  # B4: ramp step interval and look-ahead
COLOR_CURVE_UPDATE_SECONDS = 300  # C8

SYNC = "sync"


class Period(StrEnum):
    """Where a time falls in the daily cycle."""

    NIGHT = "night"
    MORNING = "morning"  # ramp
    DAY = "day"
    EVENING = "evening"  # ramp

    @property
    def is_ramp(self) -> bool:
        return self in (Period.MORNING, Period.EVENING)


class CurveShape(StrEnum):
    """Shape of the daytime color curve (C4)."""

    COSINE = "cosine"
    LINEAR = "linear"


def _sec(t: time) -> int:
    return t.hour * 3600 + t.minute * 60 + t.second


def _add(t: time, seconds: float) -> time:
    s = int(_sec(t) + seconds) % DAY_SECONDS
    return time(s // 3600, (s // 60) % 60, s % 60)


@dataclass(frozen=True)
class Cycle:
    """Four cyclic times (B1). Any may cross midnight; equal adjacent times are zero-length."""

    morning_start: time
    morning_end: time
    evening_start: time
    evening_end: time

    def offsets(self) -> tuple[int, int, int]:
        """Offsets of morning end, evening start, evening end from morning start (monotonic)."""
        ms, me, es, ee = (
            _sec(self.morning_start),
            _sec(self.morning_end),
            _sec(self.evening_start),
            _sec(self.evening_end),
        )
        me_off = (me - ms) % DAY_SECONDS
        es_off = me_off + (es - me) % DAY_SECONDS
        ee_off = es_off + (ee - es) % DAY_SECONDS
        return me_off, es_off, ee_off

    def is_valid(self) -> bool:
        """True if the times are in cyclic order within one day (B1)."""
        return self.offsets()[2] <= DAY_SECONDS

    def locate(self, t: time) -> tuple[Period, float]:
        """Period at `t` and progress through it (0..1; ramps only, else 0)."""
        me_off, es_off, ee_off = self.offsets()
        off = (_sec(t) - _sec(self.morning_start)) % DAY_SECONDS
        if off < me_off:
            return Period.MORNING, off / me_off
        if off < es_off:
            return Period.DAY, 0.0
        if off < ee_off:
            return Period.EVENING, (off - es_off) / (ee_off - es_off)
        return Period.NIGHT, 0.0

    def times(self) -> tuple[time, time, time, time]:
        return self.morning_start, self.morning_end, self.evening_start, self.evening_end


def _next_after(now: datetime, candidates: list[time]) -> datetime:
    """Earliest wall-clock occurrence of any candidate strictly after `now`."""
    tz = now.tzinfo
    best: datetime | None = None
    for day in (now.date(), now.date() + timedelta(days=1)):
        for t in candidates:
            at = datetime.combine(day, t, tzinfo=tz)
            if at > now and (best is None or at < best):
                best = at
    assert best is not None
    return best


# --- Brightness (B1-B5) -------------------------------------------------------------------


@dataclass(frozen=True)
class BrightnessSchedule:
    """Brightness schedule for one group. Brightness on the 0-255 scale."""

    cycle: Cycle
    day_brightness: int
    night_brightness: int

    def period_at(self, t: time) -> Period:
        return self.cycle.locate(t)[0]

    def brightness_at(self, t: time) -> int:
        """Schedule brightness at `t` (B2, B3)."""
        period, progress = self.cycle.locate(t)
        day, night = self.day_brightness, self.night_brightness
        match period:
            case Period.DAY:
                return day
            case Period.NIGHT:
                return night
            case Period.MORNING:
                return round(night + (day - night) * progress)
            case Period.EVENING:
                return round(day + (night - day) * progress)

    def step_target(self, t: time) -> int:
        """Target for a ramp step sent at `t`: the schedule value 60 s ahead (B4)."""
        return self.brightness_at(_add(t, STEP_SECONDS))

    def next_boundary(self, now: datetime) -> datetime:
        """Next ramp start or end after `now` (B5: steady periods send only at boundaries)."""
        return _next_after(now, list(self.cycle.times()))


# --- Color temperature (C1-C8) ------------------------------------------------------------


@dataclass(frozen=True)
class SunTimes:
    """Local wall-clock sun events for one day."""

    sunrise: time
    solar_noon: time
    sunset: time


def sun_times_for(hass: HomeAssistant, day: date) -> SunTimes | None:
    """Sun events for `day` at the HA location (C7: call daily and on startup/reload).

    Returns None when the sun does not rise or set that day.
    """
    from homeassistant.helpers.sun import get_astral_event_date

    events = [get_astral_event_date(hass, e, day) for e in ("sunrise", "noon", "sunset")]
    if any(e is None for e in events):
        return None
    sunrise, noon, sunset = (dt_util.as_local(e).time().replace(microsecond=0) for e in events)
    return SunTimes(sunrise, noon, sunset)


def resolve_color_time(spec: str | time | None, brightness_time: time, sun: SunTimes) -> time:
    """Resolve a color ramp time setting (C2).

    `spec` is "sync"/None (use the brightness time), a fixed time ("HH:MM[:SS]" or `time`),
    or sun-relative: "sunrise", "sunset", optionally followed by "+ HH:MM:SS" / "- HH:MM:SS".
    """
    if spec is None or spec == SYNC:
        return brightness_time
    if isinstance(spec, time):
        return spec
    parts = spec.split()
    if parts[0] in ("sunrise", "sunset"):
        base = sun.sunrise if parts[0] == "sunrise" else sun.sunset
        if len(parts) == 1:
            return base
        if len(parts) != 3 or parts[1] not in "+-":
            raise ValueError(f"Invalid sun-relative time: {spec!r}")
        offset = dt_util.parse_duration(parts[2])
        if offset is None:
            raise ValueError(f"Invalid offset in {spec!r}")
        seconds = offset.total_seconds()
        return _add(base, -seconds if parts[1] == "-" else seconds)
    parsed = dt_util.parse_time(spec)
    if parsed is None:
        raise ValueError(f"Invalid time: {spec!r}")
    return parsed


@dataclass(frozen=True)
class ColorSettings:
    """Per-group color settings as configured (times unresolved)."""

    night_kelvin: int = 1800
    sun_kelvin: int = 2700  # sunrise/sunset color
    midday_kelvin: int = 5000
    curve: CurveShape = CurveShape.COSINE
    morning_start: str | time | None = SYNC
    morning_end: str | time | None = SYNC
    evening_start: str | time | None = SYNC
    evening_end: str | time | None = SYNC

    def for_day(self, brightness: Cycle, sun: SunTimes) -> ColorSchedule:
        """Resolve times against the brightness cycle and today's sun (C2, C7)."""
        cycle = Cycle(
            resolve_color_time(self.morning_start, brightness.morning_start, sun),
            resolve_color_time(self.morning_end, brightness.morning_end, sun),
            resolve_color_time(self.evening_start, brightness.evening_start, sun),
            resolve_color_time(self.evening_end, brightness.evening_end, sun),
        )
        return ColorSchedule(self, cycle, sun)


def _signed(x: int) -> int:
    """Map a 0..DAY offset to (-DAY/2, DAY/2]."""
    return ((x + DAY_SECONDS // 2) % DAY_SECONDS) - DAY_SECONDS // 2


@dataclass(frozen=True)
class ColorSchedule:
    """Color schedule for one group on one day."""

    settings: ColorSettings
    cycle: Cycle
    sun: SunTimes

    def _curve_points(self) -> tuple[int, int, int, int]:
        """Day-window length, effective sunrise, noon, effective sunset as offsets (C4, C6)."""
        me_off, es_off, _ee = self.cycle.offsets()
        window = es_off - me_off
        base = _sec(self.cycle.morning_end)
        half = window // 2

        def rel(x: time) -> int:
            # Offset from window start, taking the occurrence nearest the window's middle.
            return _signed(_sec(x) - base - half) + half

        sr = max(rel(self.sun.sunrise), 0)
        ss = min(rel(self.sun.sunset), window)
        noon = min(max(rel(self.sun.solar_noon), sr), ss)
        return window, sr, noon, ss

    def _day_offset(self, t: time) -> int:
        return (_sec(t) - _sec(self.cycle.morning_end)) % DAY_SECONDS

    def period_at(self, t: time) -> Period:
        return self.cycle.locate(t)[0]

    def in_sun_curve(self, t: time) -> bool:
        """True while the daytime sun curve is moving (C8: update every 5 minutes)."""
        if self.period_at(t) is not Period.DAY:
            return False
        _w, sr, _noon, ss = self._curve_points()
        return sr <= self._day_offset(t) < ss

    def kelvin_at(self, t: time) -> int:
        """Schedule color temperature at `t` (C1-C6)."""
        s = self.settings
        period, progress = self.cycle.locate(t)
        match period:
            case Period.NIGHT:
                return s.night_kelvin
            case Period.MORNING:
                return round(s.night_kelvin + (s.sun_kelvin - s.night_kelvin) * progress)
            case Period.EVENING:
                return round(s.sun_kelvin + (s.night_kelvin - s.sun_kelvin) * progress)
        _w, sr, noon, ss = self._curve_points()
        off = self._day_offset(t)
        if off < sr or off >= ss:
            return s.sun_kelvin  # C5 hold
        if off < noon:
            return self._ease(s.sun_kelvin, s.midday_kelvin, (off - sr) / (noon - sr))
        return self._ease(s.midday_kelvin, s.sun_kelvin, (off - noon) / (ss - noon))

    def _ease(self, start: int, end: int, progress: float) -> int:
        if self.settings.curve is CurveShape.COSINE:
            progress = 0.5 * (1 - math.cos(math.pi * progress))
        return round(start + (end - start) * progress)

    def step_target(self, t: time) -> int:
        """Color for a ramp step sent at `t`: the value 60 s ahead (C8 rides with B4)."""
        return self.kelvin_at(_add(t, STEP_SECONDS))

    def next_boundary(self, now: datetime) -> datetime:
        """Next color ramp start/end or sun-curve start/end after `now`."""
        _w, sr, _noon, ss = self._curve_points()
        me = self.cycle.morning_end
        return _next_after(now, [*self.cycle.times(), _add(me, sr), _add(me, ss)])
