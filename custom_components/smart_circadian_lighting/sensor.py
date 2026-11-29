"""Target brightness and mode per light (S4); brightness/color graphs per group (S5)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time, timedelta

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity
from homeassistant.const import PERCENTAGE, UnitOfTemperature
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from . import CircadianConfigEntry
from . import const as c
from .entity import GroupEntity, LightEntity
from .schedule import Period

MODE_OVERRIDE = "override"
MODE_DISABLED = "disabled"


def _pct(level: int) -> int:
    return round(level * 100 / 255)


async def async_setup_entry(
    hass: HomeAssistant, entry: CircadianConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    ctl = entry.runtime_data
    entities: list[SensorEntity] = [BrightnessGraph(ctl)]
    if ctl.config.color is not None:
        entities.append(ColorGraph(ctl))
    for eid in ctl.lights:
        entities += [TargetBrightness(ctl, eid), ModeSensor(ctl, eid)]
    add(entities)


class TargetBrightness(LightEntity, SensorEntity):
    """The schedule's brightness for the light now (step target during ramps, B4)."""

    _attr_icon = "mdi:brightness-6"
    _attr_native_unit_of_measurement = PERCENTAGE

    def __init__(self, controller, light_id: str) -> None:
        super().__init__(controller, light_id, c.UID_TARGET, "Target Brightness")

    @property
    def native_value(self) -> int:
        return _pct(self.controller.target().brightness)


class ModeSensor(LightEntity, SensorEntity):
    """disabled (switch off), override (held), else the schedule period."""

    _attr_icon = "mdi:theme-light-dark"
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = [MODE_DISABLED, MODE_OVERRIDE, *(p.value for p in Period)]

    def __init__(self, controller, light_id: str) -> None:
        super().__init__(controller, light_id, c.UID_MODE, "Circadian Mode")

    @property
    def native_value(self) -> str:
        light = self.light
        if not light.enabled:
            return MODE_DISABLED
        st = light.engine.state
        if st.hold is not None or st.color_since is not None:
            return MODE_OVERRIDE
        return self.controller.target().period.value


def day_curve(day: date, value_at: Callable[[time], int]) -> list[tuple[str, int]]:
    """One day's curve as (ISO local time, value): every change, at most a minute apart,
    plus a point each half hour and at the day's last second."""
    start = datetime.combine(day, time(0, 0), dt_util.get_default_time_zone())
    points: list[tuple[str, int]] = []
    last: int | None = None
    for minute in range(24 * 60):
        at = start + timedelta(minutes=minute)
        value = value_at(at.time())
        if value != last or minute % 30 == 0:
            points.append((at.isoformat(), value))
            last = value
    end = start + timedelta(days=1) - timedelta(seconds=1)
    points.append((end.isoformat(), value_at(end.time())))
    return points


class _Graph(GroupEntity, SensorEntity):
    """State: the group's value now. Attribute `_graph_key`: today's curve (dashboard, S3)."""

    _attr_icon = "mdi:chart-line"
    _graph_key: str
    _object_id: str

    def __init__(self, controller, suffix: str, name: str) -> None:
        super().__init__(controller, suffix, name)
        self.entity_id = f"sensor.{self._object_id}_{controller.entry.entry_id.lower()}"
        self._attr_name = name
        self._day: date | None = None
        self._attr_extra_state_attributes = {}

    def _curve(self, day: date) -> list[tuple[str, int]]:
        raise NotImplementedError

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self._refresh()

    @callback
    def _handle_update(self) -> None:
        self._refresh()
        self.async_write_ha_state()

    def _refresh(self) -> None:
        today = dt_util.now().date()
        if today != self._day:  # C7: midnight tick
            self._day = today
            self._attr_extra_state_attributes = {self._graph_key: self._curve(today)}


class BrightnessGraph(_Graph):
    _attr_native_unit_of_measurement = PERCENTAGE
    _graph_key = "daily_brightness_graph"
    _unrecorded_attributes = frozenset({"daily_brightness_graph"})
    _object_id = "circadian_brightness_graph"

    def __init__(self, controller) -> None:
        super().__init__(controller, c.UID_BRIGHTNESS_GRAPH, "Circadian Brightness Graph")

    def _curve(self, day: date) -> list[tuple[str, int]]:
        return day_curve(day, self.controller.config.brightness.brightness_at)

    @property
    def native_value(self) -> int:
        return _pct(self.controller.target().brightness)


class ColorGraph(_Graph):
    _attr_native_unit_of_measurement = UnitOfTemperature.KELVIN
    _graph_key = "daily_color_temp_graph"
    _unrecorded_attributes = frozenset({"daily_color_temp_graph"})
    _object_id = "circadian_color_temp_graph"

    def __init__(self, controller) -> None:
        super().__init__(controller, c.UID_COLOR_GRAPH, "Circadian Color Temp Graph")

    def _curve(self, day: date) -> list[tuple[str, int]]:
        now = datetime.combine(day, time(12, 0), dt_util.get_default_time_zone())
        cs = self.controller.color_schedule(now)
        return day_curve(day, cs.kelvin_at) if cs else []

    @property
    def native_value(self) -> int | None:
        return self.controller.target().kelvin
