"""HA wiring for one group: listeners, timers, persistence (P1–P4, N1, N2).

Feeds each light's `OverrideEngine` with state reports and timer ticks and runs the commands it
returns through the light's adapter. Entities (step 09) call the public methods here.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from typing import Any

from homeassistant.components.light import (
    ATTR_BRIGHTNESS,
    ATTR_COLOR_MODE,
    ATTR_COLOR_TEMP_KELVIN,
    ATTR_EFFECT,
    ATTR_MAX_COLOR_TEMP_KELVIN,
    ATTR_MIN_COLOR_TEMP_KELVIN,
    LightEntityFeature,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_SUPPORTED_FEATURES, STATE_ON
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, State, callback
from homeassistant.helpers.event import async_track_point_in_time, async_track_state_change_event
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util
from homeassistant.util.async_ import create_eager_task

from . import const as c
from .devices import PRELOAD_MIN_INTERVAL, LightAdapter, create_adapter, is_offline
from .overrides import (
    Command,
    Hold,
    OverrideEngine,
    OverrideState,
    Power,
    Preload,
    Report,
    Target,
)
from .schedule import (
    COLOR_CURVE_UPDATE_SECONDS,
    STEP_SECONDS,
    BrightnessSchedule,
    ColorSchedule,
    ColorSettings,
    CurveShape,
    Cycle,
    _next_after,
    sun_times_for,
)

_LOGGER = logging.getLogger(__name__)

COMMAND_TIMEOUT = 20  # seconds (D9)
MAX_PARALLEL = 4  # lights commanded at once per group; the rest wait (G10)
RETRY_FIRST = 30  # seconds until a lost command is retried, doubled each time (D9)
RETRY_MAX = 900
SETTLE_SECONDS = 3  # a turn-on level must hold still this long to count as chosen (D2)


def _pct(value: float) -> int:
    """Percent to HA's 0–255 scale."""
    return round(float(value) * 255 / 100)


def _time(value: Any) -> time:
    parsed = value if isinstance(value, time) else dt_util.parse_time(str(value))
    if parsed is None:
        raise ValueError(f"Invalid time: {value!r}")
    return parsed


@dataclass(frozen=True)
class GroupConfig:
    lights: tuple[str, ...]
    brightness: BrightnessSchedule
    threshold: int  # 0–255
    color_threshold: int  # kelvin
    clear_times: tuple[time, time]  # O16
    color: ColorSettings | None  # None: color disabled for the group

    @classmethod
    def from_entry(cls, entry: ConfigEntry) -> GroupConfig:
        return cls.from_conf({**entry.data, **entry.options})

    @classmethod
    def from_conf(cls, stored: Mapping[str, Any]) -> GroupConfig:
        """Build from stored config keys (S2); unknown legacy keys are ignored."""
        conf: Mapping[str, Any] = {**c.DEFAULTS, **stored}
        cycle = Cycle(
            *(
                _time(conf[k])
                for k in (
                    c.CONF_MORNING_START_TIME,
                    c.CONF_MORNING_END_TIME,
                    c.CONF_EVENING_START_TIME,
                    c.CONF_EVENING_END_TIME,
                )
            )
        )
        color = None
        if conf[c.CONF_COLOR_TEMP_ENABLED]:
            color = ColorSettings(
                night_kelvin=int(conf[c.CONF_NIGHT_COLOR_TEMP_KELVIN]),
                sun_kelvin=int(conf[c.CONF_SUNRISE_SUNSET_COLOR_TEMP_KELVIN]),
                midday_kelvin=int(conf[c.CONF_MIDDAY_COLOR_TEMP_KELVIN]),
                curve=CurveShape(conf[c.CONF_COLOR_CURVE_TYPE]),
                morning_start=conf.get(c.CONF_COLOR_MORNING_START_TIME) or "sync",
                morning_end=conf.get(c.CONF_COLOR_MORNING_END_TIME) or "sync",
                evening_start=conf.get(c.CONF_COLOR_EVENING_START_TIME) or "sync",
                evening_end=conf.get(c.CONF_COLOR_EVENING_END_TIME) or "sync",
            )
        return cls(
            lights=tuple(conf.get(c.CONF_LIGHTS) or ()),
            brightness=BrightnessSchedule(
                cycle, _pct(conf[c.CONF_DAY_BRIGHTNESS]), _pct(conf[c.CONF_NIGHT_BRIGHTNESS])
            ),
            threshold=_pct(conf[c.CONF_MANUAL_OVERRIDE_THRESHOLD]),
            color_threshold=int(conf[c.CONF_COLOR_TEMP_MANUAL_OVERRIDE_THRESHOLD]),
            clear_times=(
                _time(conf[c.CONF_MORNING_OVERRIDE_CLEAR_TIME]),
                _time(conf[c.CONF_EVENING_OVERRIDE_CLEAR_TIME]),
            ),
            color=color,
        )


def report_from(state: State | None) -> Report:
    """A light entity's state as the engine sees it (O3: the reported value is judged)."""
    if is_offline(state):
        return Report(Power.OFFLINE)
    assert state is not None
    if state.state != STATE_ON:
        return Report(Power.OFF)
    a = state.attributes
    return Report(
        Power.ON,
        brightness=a.get(ATTR_BRIGHTNESS),
        kelvin=a.get(ATTR_COLOR_TEMP_KELVIN),
        color_mode=a.get(ATTR_COLOR_MODE),
        effect=a.get(ATTR_EFFECT),
    )


def last_before(now: datetime, times: tuple[time, ...]) -> datetime:
    """Most recent wall-clock occurrence of any of `times` at or before `now` (O16, P4)."""
    tz = now.tzinfo
    best: datetime | None = None
    for day in (now.date() - timedelta(days=1), now.date()):
        for t in times:
            at = datetime.combine(day, t, tzinfo=tz)
            if at <= now and (best is None or at > best):
                best = at
    assert best is not None
    return best


def _dt(value: str | None) -> datetime | None:
    return dt_util.parse_datetime(value) if value else None


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


class Light:
    """One light in a group: its adapter, engine and per-light switch (S4)."""

    def __init__(self, entity_id: str, adapter: LightAdapter, engine: OverrideEngine) -> None:
        self.entity_id = entity_id
        self.adapter = adapter
        self.engine = engine
        self.enabled = True  # Circadian Control switch (S4)
        self.cancel_retry: Callable[[], None] | None = None  # preload (D3)
        self.cancel_resend: Callable[[], None] | None = None  # lost command (D9)
        self.cancel_settle: Callable[[], None] | None = None  # chosen level? (D2)
        self.failures = 0  # commands lost in a row
        self.lock = asyncio.Lock()  # one command at a time, in order

    def dump(self) -> dict[str, Any]:
        st = self.engine.state
        return {
            "hold": st.hold,
            "held": st.held,
            "hold_since": _iso(st.hold_since),
            "color_since": _iso(st.color_since),
            "commanded": st.commanded,
            "commanded_kelvin": st.commanded_kelvin,
            "last_level": st.last_level,
            "manual_since": _iso(st.manual_since),
            "unmoved": st.unmoved,
            "unmoved_kelvin": st.unmoved_kelvin,
            "preloaded": self.adapter.preloaded,
            "enabled": self.enabled,
        }

    def restore(self, data: Mapping[str, Any]) -> None:
        self.engine.state = OverrideState(
            hold=Hold(data["hold"]) if data.get("hold") else None,
            held=data.get("held"),
            hold_since=_dt(data.get("hold_since")),
            color_since=_dt(data.get("color_since")),
            commanded=data.get("commanded"),
            commanded_kelvin=data.get("commanded_kelvin"),
            last_level=data.get("last_level"),
            manual_since=_dt(data.get("manual_since")),
            unmoved=data.get("unmoved"),
            unmoved_kelvin=data.get("unmoved_kelvin"),
        )
        self.adapter.preloaded = data.get("preloaded")
        self.enabled = data.get("enabled", True)


class GroupController:
    """Runtime for one config entry."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.config = GroupConfig.from_entry(entry)
        self.lights: dict[str, Light] = {}
        self.overrides_disabled = False  # O18 group switch
        self._store: Store[dict[str, Any]] = Store(
            hass, c.STORE_VERSION, f"{c.DOMAIN}.{entry.entry_id}"
        )
        self._color_day: tuple[date, ColorSchedule | None] | None = None
        self._next_clear: datetime | None = None
        self._unsubs: list[Callable[[], None]] = []
        self._cancel_tick: Callable[[], None] | None = None
        self._listeners: list[Callable[[], None]] = []
        self._slots = asyncio.Semaphore(MAX_PARALLEL)
        self._stopped = False

    # --- lifecycle ------------------------------------------------------------------------

    async def async_start(self) -> None:
        saved = await self._store.async_load() or {}
        self.overrides_disabled = bool(saved.get("overrides_disabled", False))
        saved_lights = saved.get("lights", {})
        cfg = self.config
        for eid in cfg.lights:
            adapter = create_adapter(self.hass, eid, clock=lambda: dt_util.utcnow().timestamp())
            engine = OverrideEngine(
                tolerance=adapter.tolerance,
                threshold=cfg.threshold,
                color_threshold=cfg.color_threshold,
                supports_preload=adapter.supports_preload,
                disabled=self.overrides_disabled,
            )
            light = self.lights[eid] = Light(eid, adapter, engine)
            if eid in saved_lights:
                light.restore(saved_lights[eid])
            if adapter.preload_is_level:
                adapter.preloaded = None  # D4: it may have been on since
        if set(saved_lights) - set(self.lights):
            self._save()  # P3: removed lights' state is dropped

        now = dt_util.now()
        cutoff = last_before(now, cfg.clear_times)  # P4
        todo: list[tuple[Light, list[Command]]] = []
        for light in self.lights.values():
            light.engine.start(self.target(now).period)
            if not light.enabled:
                continue
            report, target = self._inputs(light, now)
            cmds = light.engine.on_report(now, report, target)
            cmds += light.engine.expire(cutoff, now, report, target)
            todo.append((light, cmds))
        self._save()

        if self.lights:
            self._unsubs.append(
                async_track_state_change_event(self.hass, list(self.lights), self._on_state)
            )
        self._next_clear = _next_after(now, list(cfg.clear_times))
        self._schedule_tick(now)
        self._background(self._run_all(todo), "start")

    async def async_stop(self) -> None:
        self._stopped = True
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        if self._cancel_tick:
            self._cancel_tick()
            self._cancel_tick = None
        for light in self.lights.values():
            if light.cancel_retry:
                light.cancel_retry()
                light.cancel_retry = None
            self._cancel_resend(light)
            self._cancel_settle(light)
        await self._store.async_save(self._dump())

    # --- public (entities) ----------------------------------------------------------------

    @callback
    def add_listener(self, update: Callable[[], None]) -> Callable[[], None]:
        """Call `update` whenever state or targets may have changed (entities refresh)."""
        self._listeners.append(update)
        return lambda: self._listeners.remove(update)

    async def async_clear(self, entity_id: str | None = None) -> None:
        """O17 Clear Override / Force Update (one light, or the whole group)."""
        now = dt_util.now()
        todo = []
        for light in self._select(entity_id):
            if light.enabled:
                report, target = self._inputs(light, now)
                todo.append((light, light.engine.clear(now, report, target)))
        self._save()
        await self._run_all(todo)

    def set_overrides_disabled(self, disabled: bool) -> None:
        """O18 group switch."""
        self.overrides_disabled = disabled
        for light in self.lights.values():
            light.engine.disabled = disabled
        self._save()

    async def async_set_enabled(self, entity_id: str, enabled: bool) -> None:
        """S4 Circadian Control switch."""
        light = self.lights[entity_id]
        if light.enabled == enabled:
            return
        light.enabled = enabled
        if enabled:
            now = dt_util.now()
            report, target = self._inputs(light, now)
            await self._run(light, light.engine.resume(now, report, target))
        self._save()

    def target(self, now: datetime | None = None) -> Target:
        """The group's target now (B4: step target during ramps)."""
        now = now or dt_util.now()
        t = now.time()
        bs = self.config.brightness
        period = bs.period_at(t)
        brightness = bs.step_target(t) if period.is_ramp else bs.brightness_at(t)
        kelvin = None
        cs = self._color_schedule(now)
        if cs is not None:
            kelvin = cs.step_target(t) if cs.period_at(t).is_ramp else cs.kelvin_at(t)
        return Target(period, brightness, kelvin)

    def color_schedule(self, now: datetime) -> ColorSchedule | None:
        """Today's resolved color schedule, or None (color off, or polar day)."""
        return self._color_schedule(now)

    # --- inputs ---------------------------------------------------------------------------

    def _select(self, entity_id: str | None) -> list[Light]:
        return list(self.lights.values()) if entity_id is None else [self.lights[entity_id]]

    def _color_schedule(self, now: datetime) -> ColorSchedule | None:
        """C7: resolved once per local day against that day's sun times."""
        if self.config.color is None:
            return None
        day = now.date()
        if self._color_day is None or self._color_day[0] != day:
            sun = sun_times_for(self.hass, day)  # None on polar days: owner decision, no color
            cs = self.config.color.for_day(self.config.brightness.cycle, sun) if sun else None
            self._color_day = (day, cs)
        return self._color_day[1]

    def _inputs(self, light: Light, now: datetime) -> tuple[Report, Target]:
        state = self.hass.states.get(light.entity_id)
        target = self.target(now)
        light.engine.preload_level = light.adapter.preload_level
        if state is not None:
            features = state.attributes.get(ATTR_SUPPORTED_FEATURES) or 0
            light.engine.supports_transition = bool(features & LightEntityFeature.TRANSITION)
            low = state.attributes.get(ATTR_MIN_COLOR_TEMP_KELVIN)
            high = state.attributes.get(ATTR_MAX_COLOR_TEMP_KELVIN)
            if target.kelvin is not None and low and high:  # C9
                target = replace(target, kelvin=min(max(target.kelvin, low), high))
                light.engine.limit_kelvin(low, high)
        return report_from(state), target

    @callback
    def _on_state(self, event: Event[EventStateChangedData]) -> None:
        light = self.lights.get(event.data["entity_id"])
        if light is None:
            return
        now = dt_util.now()
        report, target = self._inputs(light, now)
        if light.adapter.preload_is_level and report.power is Power.ON:
            light.adapter.preloaded = None  # D4
        if not light.enabled:
            return
        cmds = light.engine.on_report(now, report, target)
        _LOGGER.debug("%s reported %s -> %s", light.entity_id, report, cmds)
        self._cancel_settle(light)
        if light.engine.settling:
            self._schedule_settle(light, now)
        self._save()
        if cmds:
            self._background(self._run(light, cmds), light.entity_id)

    # --- timers (N2: wall-clock points in time) -------------------------------------------

    def _schedule_tick(self, now: datetime) -> None:
        t = now.time()
        bs = self.config.brightness
        cands = [bs.next_boundary(now), _next_after(now, [time(0, 0)])]  # midnight: C7
        if self._next_clear is not None:
            cands.append(self._next_clear)
        ramp = bs.period_at(t).is_ramp
        cs = self._color_schedule(now)
        if cs is not None:
            cands.append(cs.next_boundary(now))
            ramp = ramp or cs.period_at(t).is_ramp
            if cs.in_sun_curve(t):
                cands.append(now + timedelta(seconds=COLOR_CURVE_UPDATE_SECONDS))  # C8
        if ramp:
            cands.append(now + timedelta(seconds=STEP_SECONDS))  # B4
        self._cancel_tick = async_track_point_in_time(self.hass, self._async_tick, min(cands))

    @callback
    def _async_tick(self, _fired: datetime) -> None:
        """Re-arm first (D9): nothing a light does may stop the group's timer."""
        self._cancel_tick = None
        now = dt_util.now()
        cutoff = None
        if self._next_clear is not None and now >= self._next_clear:
            cutoff = self._next_clear
            self._next_clear = _next_after(now, list(self.config.clear_times))
        self._schedule_tick(now)
        self._background(self._tick_lights(cutoff), "tick")

    async def _tick_lights(self, cutoff: datetime | None) -> None:
        async def step(light: Light) -> None:
            async with self._slots:
                if self._stopped or not light.enabled:
                    return
                now = dt_util.now()  # judged when its turn comes, right before sending (O4)
                report, target = self._inputs(light, now)
                cmds: list[Command] = []
                if cutoff is not None:
                    cmds += light.engine.expire(cutoff, now, report, target)  # O16
                cmds += light.engine.on_tick(now, report, target)
                await self._run(light, cmds)

        await asyncio.gather(*(create_eager_task(step(x)) for x in self.lights.values()))
        self._save()

    def _schedule_preload_retry(self, light: Light) -> None:
        """D3: a preload skipped by the rate limit is retried once the limit allows."""
        if light.cancel_retry is not None or self._stopped:
            return

        async def retry(_fired: datetime) -> None:
            light.cancel_retry = None
            now = dt_util.now()
            report, target = self._inputs(light, now)
            if light.enabled and report.power is Power.OFF:
                await self._run(light, light.engine.on_tick(now, report, target))
                self._save()

        at = dt_util.now() + timedelta(seconds=PRELOAD_MIN_INTERVAL + 1)
        light.cancel_retry = async_track_point_in_time(self.hass, retry, at)

    def _schedule_settle(self, light: Light, now: datetime) -> None:
        """D2: decide on an unfamiliar turn-on level once it has held still."""

        @callback
        def settle(_fired: datetime) -> None:
            light.cancel_settle = None
            if not light.enabled:
                return
            now = dt_util.now()
            report, target = self._inputs(light, now)
            cmds = light.engine.settle(now, report, target)
            self._background(self._run(light, cmds), light.entity_id)
            self._save()

        at = now + timedelta(seconds=SETTLE_SECONDS)
        light.cancel_settle = async_track_point_in_time(self.hass, settle, at)

    def _cancel_settle(self, light: Light) -> None:
        if light.cancel_settle is not None:
            light.cancel_settle()
            light.cancel_settle = None

    def _schedule_resend(self, light: Light) -> None:
        """D9: try a lost command again, less and less often while the light keeps failing."""
        self._cancel_resend(light)
        if self._stopped:
            return

        @callback
        def resend(_fired: datetime) -> None:
            light.cancel_resend = None
            if not light.enabled:
                return
            now = dt_util.now()
            report, target = self._inputs(light, now)
            cmds = light.engine.retry(now, report, target)
            self._background(self._run(light, cmds), light.entity_id)
            self._save()

        delay = min(RETRY_FIRST * 2 ** min(light.failures - 1, 10), RETRY_MAX)
        at = dt_util.now() + timedelta(seconds=delay)
        light.cancel_resend = async_track_point_in_time(self.hass, resend, at)

    def _cancel_resend(self, light: Light) -> None:
        if light.cancel_resend is not None:
            light.cancel_resend()
            light.cancel_resend = None

    # --- output ---------------------------------------------------------------------------

    def _background(self, work: Coroutine[Any, Any, None], name: str) -> None:
        """Run `work` without blocking the caller; HA cancels it when the entry unloads."""
        self.entry.async_create_background_task(self.hass, work, f"{c.DOMAIN} {name}")

    async def _run_all(self, todo: list[tuple[Light, list[Command]]]) -> None:
        async def one(light: Light, cmds: list[Command]) -> None:
            async with self._slots:
                await self._run(light, cmds)

        await asyncio.gather(*(create_eager_task(one(*item)) for item in todo))

    async def _run(self, light: Light, cmds: list[Command]) -> None:
        async with light.lock:
            for cmd in cmds:
                try:
                    async with asyncio.timeout(COMMAND_TIMEOUT):
                        await self._send(light, cmd)
                except asyncio.CancelledError as err:
                    # Ours (unload), or the device library dropping a command in flight (D9)?
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        raise
                    self._failed(light, cmd, err)
                except Exception as err:
                    self._failed(light, cmd, err)

    async def _send(self, light: Light, cmd: Command) -> None:
        if isinstance(cmd, Preload):
            written = await light.adapter.async_preload(cmd.brightness)
            if not written and light.adapter.preload_pending(cmd.brightness):
                self._schedule_preload_retry(light)
            return
        await light.adapter.async_set_level(cmd.brightness, cmd.kelvin, cmd.transition)
        light.engine.delivered(cmd)
        light.failures = 0
        self._cancel_resend(light)

    def _failed(self, light: Light, cmd: Command, err: BaseException) -> None:
        """D9: a command was lost. Warn about the first one only (N3)."""
        if isinstance(cmd, Preload):
            _LOGGER.debug("%s: %s lost: %r", light.entity_id, cmd, err)
            self._schedule_preload_retry(light)
            return
        light.failures += 1
        level = logging.WARNING if light.failures == 1 else logging.DEBUG
        _LOGGER.log(level, "%s: %s failed, will retry: %r", light.entity_id, cmd, err)
        light.engine.lost(cmd)
        self._schedule_resend(light)

    def _dump(self) -> dict[str, Any]:
        return {
            "overrides_disabled": self.overrides_disabled,
            "lights": {eid: light.dump() for eid, light in self.lights.items()},
        }

    def _save(self) -> None:
        """P2: one delayed write of the whole group's in-memory state."""
        self._store.async_delay_save(self._dump, c.SAVE_DELAY)
        for update in list(self._listeners):
            update()
