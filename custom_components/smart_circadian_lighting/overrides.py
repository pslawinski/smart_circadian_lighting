"""Per-light override engine (spec section 5, with D2, D6–D8).

Pure state machine, one per light. The HA layer feeds it light reports and timer ticks, and
executes the commands it returns through the light's adapter. It never reads HA state itself
(O3: the reported value is the value judged).

All brightness values are on HA's 0–255 scale. `tolerance` is the adapter's (D5), `threshold`
the group's override threshold converted to 0–255.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from .schedule import STEP_SECONDS, Period

FADE_GRACE = timedelta(seconds=10)  # O2: late Z-Wave reports
NON_CT_MODES = frozenset({"hs", "rgb", "rgbw", "rgbww", "xy"})  # O19
NO_EFFECT = (None, "off", "none", "None")


class Power(StrEnum):
    ON = "on"
    OFF = "off"
    OFFLINE = "offline"  # D6: unavailable or unknown


@dataclass(frozen=True)
class Report:
    """A light's state as HA reports it."""

    power: Power
    brightness: int | None = None
    kelvin: int | None = None
    color_mode: str | None = None
    effect: str | None = None


@dataclass(frozen=True)
class Target:
    """What the schedule wants now. During a ramp `brightness` is the step target (B4).

    `kelvin` is None when color is disabled for the light.
    """

    period: Period
    brightness: int
    kelvin: int | None = None


@dataclass(frozen=True)
class SetLevel:
    """`adapter.async_set_level(brightness, kelvin, transition)`; None parts are not sent."""

    brightness: int | None
    kelvin: int | None
    transition: float = 0


@dataclass(frozen=True)
class Preload:
    """`adapter.async_preload(brightness)` (D8; the adapter dedupes and rate-limits, D3)."""

    brightness: int


Command = SetLevel | Preload


class Hold(StrEnum):
    SOFT = "soft"  # O6
    HARD = "hard"  # O5


class Verdict(StrEnum):
    HARD = "hard"  # O5
    SOFT = "soft"  # O6
    TRACK = "track"  # O7


@dataclass
class OverrideState:
    """The part of a light's state that is persisted (section 7)."""

    hold: Hold | None = None
    held: int | None = None  # soft hold level
    hold_since: datetime | None = None
    color_since: datetime | None = None  # color override (O19)
    commanded: int | None = None  # last brightness sent (O1, D7)
    commanded_kelvin: int | None = None
    last_level: int | None = None  # last reported brightness (D2, D7)
    manual_since: datetime | None = None  # a level chosen at night or at turn-on (O9, D2)
    # O2: the reading when the last command was sent, until the light reports another one.
    unmoved: int | None = None
    unmoved_kelvin: int | None = None


@dataclass
class _Fade:
    start: int
    end: int
    until: datetime  # fade end plus grace (O2)

    def covers(self, value: int, margin: int, now: datetime) -> bool:
        lo, hi = sorted((self.start, self.end))
        return now <= self.until and lo - margin <= value <= hi + margin


def judge(reported: int, target: int, direction: Period, threshold: int) -> Verdict:
    """O5–O7 for a ramp going in `direction` (morning up, evening down)."""
    ahead = reported - target if direction is Period.MORNING else target - reported
    if ahead > threshold:
        return Verdict.SOFT  # O6
    if -ahead > threshold:
        return Verdict.HARD  # O5
    return Verdict.TRACK  # O7


@dataclass
class OverrideEngine:
    tolerance: int
    threshold: int
    color_threshold: int = 300
    supports_preload: bool = False
    supports_transition: bool = True
    state: OverrideState = field(default_factory=OverrideState)
    disabled: bool = False  # O18: no new overrides detected
    _power: Power = Power.OFFLINE
    _period: Period | None = None
    _fade: _Fade | None = None
    _kelvin_fade: _Fade | None = None
    # D9: what the light last accepted, and the level/color a lost command left it at.
    _confirmed: int | None = None
    _confirmed_kelvin: int | None = None
    _stuck_at: int | None = None
    _stuck_at_kelvin: int | None = None
    # D7: overrides cleared while the light was offline; it goes to target when it is back.
    _due_brightness: bool = False
    _due_color: bool = False
    preload_level: int | None = None  # what a preloaded switch comes on at (D2)
    settling: bool = False  # on at an unfamiliar level; `settle` decides (D2)
    _came_on_from: int | None = None  # its level before it was turned off (D2)
    _off_before: bool = False  # was off when it went offline (D7)

    # --- inputs ---------------------------------------------------------------------------

    def start(self, period: Period) -> None:
        """Begin in `period` with the restored state (B1: the next boundary is seen as one)."""
        self._period = period
        self._confirmed = self.state.commanded
        self._confirmed_kelvin = self.state.commanded_kelvin

    def limit_kelvin(self, low: int, high: int) -> None:
        """C9: judge against what the bulb can do, also for a command saved before C9."""
        st = self.state
        if st.commanded_kelvin is not None:
            st.commanded_kelvin = min(max(st.commanded_kelvin, low), high)
        if self._confirmed_kelvin is not None:
            self._confirmed_kelvin = min(max(self._confirmed_kelvin, low), high)

    def delivered(self, cmd: SetLevel) -> None:
        """D9: the light accepted `cmd`."""
        st = self.state
        if cmd.brightness is not None:
            self._confirmed = cmd.brightness
            if st.commanded == cmd.brightness:
                self._stuck_at = None
        if cmd.kelvin is not None:
            self._confirmed_kelvin = cmd.kelvin
            if st.commanded_kelvin == cmd.kelvin:
                self._stuck_at_kelvin = None

    def lost(self, cmd: SetLevel) -> None:
        """D9: `cmd` failed. Forget it, unless a newer command has replaced it."""
        st = self.state
        if cmd.brightness is not None and st.commanded == cmd.brightness:
            self._stuck_at = self._fade.start if self._fade else None
            st.commanded = self._confirmed
        if cmd.kelvin is not None and st.commanded_kelvin == cmd.kelvin:
            self._stuck_at_kelvin = self._kelvin_fade.start if self._kelvin_fade else None
            st.commanded_kelvin = self._confirmed_kelvin

    def retry(self, now: datetime, report: Report, target: Target) -> list[Command]:
        """D9: send the target again after a lost command, unless a person changed the light."""
        if report.power is not Power.ON:
            return []  # turn-on (D2) or reconnect (D7) brings it to target
        self._judge_color(now, report, target)
        brightness = self._stuck_at is not None and self._ours(now, report.brightness)
        color = self._stuck_at_kelvin is not None
        if not brightness:
            self._stuck_at = None  # a person took over; their next change is judged as usual
        return self._resync(now, report, target, brightness=brightness, color=color)

    def on_report(self, now: datetime, report: Report, target: Target) -> list[Command]:
        """A state change of the light entity."""
        prev, self._power = self._power, report.power
        if report.power is Power.OFFLINE:
            if prev is not Power.OFFLINE:
                self._off_before = prev is Power.OFF
            self.settling = False
            return []  # D6: no commands, override state unchanged
        if report.power is Power.OFF:
            self._turned_off()
            self.state.unmoved = self.state.unmoved_kelvin = None
            return self._preload(target)
        self._moved(report)
        last = self.state.last_level
        if report.brightness is not None:
            self.state.last_level = report.brightness
        if prev is Power.OFF:
            return self._turned_on(now, report, target, last)
        if prev is Power.OFFLINE:
            return self._reconnected(now, report, target, last)
        self._judge_color(now, report, target)
        if self.settling:
            # On its way up, or already at a level it would have come on at plainly (D2).
            return self.settle(now, report, target) if self._plain(report, target) else []
        self._judge_brightness(now, report, target.period, target)
        return []

    def on_tick(self, now: datetime, report: Report, target: Target) -> list[Command]:
        """A timer: ramp step (B4), period boundary (B5) or color update (C8)."""
        prev_period, self._period = self._period, target.period
        if report.power is Power.OFFLINE or self.settling:
            return []
        if target.period.is_ramp:
            direction: Period | None = target.period
        elif prev_period is not None and prev_period.is_ramp:
            direction = prev_period  # the send at ramp end (B5)
        else:
            direction = None
        st = self.state
        caught_up = (
            direction is not None
            and st.hold is Hold.SOFT
            and self._caught_up(target.brightness, direction)
        )
        if caught_up:
            self._release()  # O14 (also while off: preload follows the target again)
        if report.power is Power.OFF:
            return self._preload(target)
        boundary = prev_period is not None and prev_period != target.period
        brightness = None
        if direction is not None:
            # O4: judge an unjudged change before sending, so a step never undoes it. Right
            # after O14 the light is at the held level, which the person chose: not a change.
            self._judge_color(now, report, target)
            if not caught_up:
                joining = boundary and direction is Period.MORNING and target.period.is_ramp
                self._judge_brightness(now, report, direction, target, joining=joining)
                st.manual_since = None  # judged: a hold or the ramp takes over
            if st.hold is None and not self._is_commanded(target.brightness):
                brightness = target.brightness
        elif boundary and st.hold is None and self._ours(now, report.brightness):
            # Instant switch (zero-length ramp): owner decision, lights that still match the
            # last command follow; anything else is left alone (O9).
            brightness = target.brightness
        else:
            self._judge_color(now, report, target)
            if boundary:  # left alone by an instant switch into the night
                self._judge_brightness(now, report, target.period, target)
        kelvin = None
        if (
            target.kelvin is not None
            and st.color_since is None
            and target.kelvin != st.commanded_kelvin
        ):
            kelvin = target.kelvin
        if brightness is None and kelvin is None:
            return []
        transition = STEP_SECONDS if self.supports_transition else 0
        if boundary and not target.period.is_ramp:
            transition = 0
        return [self._send(now, report, brightness, kelvin, transition)]

    def clear(self, now: datetime, report: Report, target: Target) -> list[Command]:
        """O17 Clear Override button, and Force Update (Q4): clear and set target, no fade."""
        self._release()
        self.state.color_since = None
        return self._resync(now, report, target, brightness=True, color=True)

    def expire(
        self, cutoff: datetime, now: datetime, report: Report, target: Target
    ) -> list[Command]:
        """O16: clear overrides that started before `cutoff` (clear time, or at startup)."""
        st = self.state
        brightness = st.hold is not None and st.hold_since is not None and st.hold_since < cutoff
        if st.manual_since is not None and st.manual_since < cutoff:
            brightness = True  # O9, D2
        color = st.color_since is not None and st.color_since < cutoff
        if brightness:
            self._release()
        if color:
            st.color_since = None
        if not (brightness or color):
            return []
        return self._resync(now, report, target, brightness=brightness, color=color)

    def resume(self, now: datetime, report: Report, target: Target) -> list[Command]:
        """S4: circadian control turned back on. An on light is treated as a turn-on (D2)."""
        self._power = report.power
        self._period = target.period
        if report.power is Power.ON:
            self.state.last_level = report.brightness
            return self._resync(now, report, target, brightness=True, color=True)
        if report.power is Power.OFF:
            return self._preload(target)
        return []

    def settle(self, now: datetime, report: Report, target: Target) -> list[Command]:
        """D2: the level a light was turned on at has held still: chosen, or a plain turn-on?"""
        if not self.settling:
            return []
        self.settling = False
        if report.power is not Power.ON:
            return []
        if not self._plain(report, target):
            self._judge_brightness(now, report, target.period, target)
            if not target.period.is_ramp:
                self.state.manual_since = now
                return []
        return self._resync(now, report, target, brightness=True, color=False)

    # --- transitions ----------------------------------------------------------------------

    def _turned_off(self) -> None:
        if self.state.hold is Hold.HARD:
            self._release()  # O15 (O11: back to schedule on next turn-on)
        self.state.color_since = None  # O20
        self._fade = self._kelvin_fade = None
        self._stuck_at = self._stuck_at_kelvin = None
        self._due_brightness = self._due_color = False
        self.state.manual_since = None
        self.settling = False

    def _plain(self, report: Report, target: Target) -> bool:
        """D2: a level the light would have come on at without anyone choosing one."""
        st, value = self.state, report.brightness
        if value is None or self._came_on_from is None:
            return True
        if abs(value - target.brightness) <= self.threshold:
            return True
        known = (self._came_on_from, st.commanded, self.preload_level)
        return any(k is not None and abs(value - k) <= self.tolerance for k in known)

    def _turned_on(
        self, now: datetime, report: Report, target: Target, last: int | None
    ) -> list[Command]:
        """D2: set to target with no fade, unless held (O12 survives off/on) or chosen."""
        self._came_on_from = last
        if self.state.hold is None and not self.disabled and not self._plain(report, target):
            self.settling = True
        return self._resync(now, report, target, brightness=not self.settling, color=True)

    def _reconnected(
        self, now: datetime, report: Report, target: Target, last: int | None
    ) -> list[Command]:
        """D7: resync a level that is ours or that nobody chose; judge one that was there before."""
        st, value = self.state, report.brightness
        moved = self._off_before or (
            last is not None and value is not None and abs(value - last) > self.tolerance
        )
        self._off_before = False
        ours = self._due_brightness or self._ours(now, value) or (moved and st.hold is None)
        if not self._due_color and not moved:
            self._judge_color(now, report, target)
        self._due_brightness = self._due_color = False
        if moved and st.hold is not None:
            if st.hold is Hold.SOFT and st.held and not self._near(value, st.held):
                kelvin = target.kelvin if st.color_since is None else None
                return [self._send(now, report, st.held, kelvin, 0)]
        elif not ours:
            self._judge_brightness(now, report, target.period, target)
        return self._resync(now, report, target, brightness=ours, color=True)

    # --- judging --------------------------------------------------------------------------

    def _moved(self, report: Report) -> None:
        """O2: a light that reports another value is following, or was changed."""
        st = self.state
        if report.brightness is not None and report.brightness != st.unmoved:
            st.unmoved = None
        if report.kelvin is not None and report.kelvin != st.unmoved_kelvin:
            st.unmoved_kelvin = None

    def _near(self, value: int | None, level: int) -> bool:
        return value is not None and abs(value - level) <= self.tolerance

    def _judge_brightness(
        self,
        now: datetime,
        report: Report,
        direction: Period,
        target: Target,
        *,
        joining: bool = False,
    ) -> None:
        st, value = self.state, report.brightness
        if value is None or st.hold is Hold.HARD:
            return
        if st.hold is Hold.SOFT:
            if abs(value - (st.held or 0)) <= self.tolerance:
                return  # not a new change
            if not direction.is_ramp:
                st.held, st.hold_since = value, now  # refining a hold in a steady period
                return
        elif self._ours(now, value):
            return  # O1, O2
        elif not direction.is_ramp:
            if self._near(value, target.brightness):
                st.manual_since = None
            elif direction is Period.NIGHT and not self.disabled and st.manual_since is None:
                st.manual_since = now  # O9: left alone until the clear time
            return
        if self.disabled:
            return  # O18
        match judge(value, target.brightness, direction, self.threshold):  # O5–O8
            case Verdict.HARD if joining:
                self._release()  # O10: dimmed at night, joins the morning ramp
            case Verdict.HARD:
                st.hold, st.held, st.hold_since = Hold.HARD, None, now
            case Verdict.SOFT:
                st.hold, st.held, st.hold_since = Hold.SOFT, value, now
            case Verdict.TRACK:
                self._release()

    def _judge_color(self, now: datetime, report: Report, target: Target) -> None:
        """O19, judged separately from brightness (O1)."""
        st = self.state
        if self.disabled or st.color_since is not None or target.kelvin is None:
            return
        if st.commanded_kelvin is None:
            return  # nothing of ours to compare against yet
        if report.color_mode in NON_CT_MODES or report.effect not in NO_EFFECT:
            st.color_since = now
            return
        k = report.kelvin
        if k is None or abs(k - st.commanded_kelvin) <= self.color_threshold:
            return
        if k == st.unmoved_kelvin:
            return  # O2
        if self._kelvin_fade and self._kelvin_fade.covers(k, self.color_threshold, now):
            return
        stuck = self._stuck_at_kelvin
        if stuck is not None and abs(k - stuck) <= self.color_threshold:
            return  # D9
        st.color_since = now

    def _ours(self, now: datetime, value: int | None) -> bool:
        """O1, O2: within tolerance of the last command, or inside a running fade.

        D9: so is the level a lost command should have changed.
        """
        if value is None:
            return False
        if value == self.state.unmoved:
            return True
        if self._stuck_at is not None and abs(value - self._stuck_at) <= self.tolerance:
            return True
        if self.state.commanded is None:
            return False
        if abs(value - self.state.commanded) <= self.tolerance:
            return True
        return self._fade is not None and self._fade.covers(value, self.tolerance, now)

    def _is_commanded(self, brightness: int) -> bool:
        """B4: a step within tolerance of the last command is skipped."""
        c = self.state.commanded
        return c is not None and abs(brightness - c) <= self.tolerance

    def _caught_up(self, target: int, direction: Period) -> bool:
        held = self.state.held or 0
        return target >= held if direction is Period.MORNING else target <= held

    # --- output ---------------------------------------------------------------------------

    def _release(self) -> None:
        st = self.state
        st.hold = st.held = st.hold_since = None

    def _preload(self, target: Target) -> list[Command]:
        if not self.supports_preload:
            return []
        st = self.state
        return [Preload(st.held if st.hold is Hold.SOFT and st.held else target.brightness)]

    def _resync(
        self, now: datetime, report: Report, target: Target, *, brightness: bool, color: bool
    ) -> list[Command]:
        """Send the target with no fade (D2, D7, O16, O17), respecting holds (O11–O13)."""
        if report.power is Power.OFFLINE:
            self._due_brightness |= brightness
            self._due_color |= color
            return []
        if report.power is Power.OFF:
            return self._preload(target)
        st = self.state
        b = target.brightness if brightness and st.hold is None else None
        k = target.kelvin if color and st.color_since is None else None
        if b is None and k is None:
            return []
        return [self._send(now, report, b, k, 0)]

    def _send(
        self,
        now: datetime,
        report: Report,
        brightness: int | None,
        kelvin: int | None,
        transition: float,
    ) -> SetLevel:
        st = self.state
        until = now + timedelta(seconds=transition) + FADE_GRACE
        if brightness is not None:
            start = report.brightness if report.brightness is not None else st.commanded
            self._fade = _Fade(start if start is not None else brightness, brightness, until)
            st.commanded = brightness
            st.unmoved = report.brightness
            st.manual_since = None
            self.settling = False
        if kelvin is not None:
            start = report.kelvin if report.kelvin is not None else st.commanded_kelvin
            self._kelvin_fade = _Fade(start if start is not None else kelvin, kelvin, until)
            st.commanded_kelvin = kelvin
            st.unmoved_kelvin = report.kelvin
        return SetLevel(brightness, kelvin, transition)
