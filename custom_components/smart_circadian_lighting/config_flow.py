"""Config and options flow (S1, S2).

Stored keys are the legacy ones in `const.py`, so existing groups load unchanged. Each color ramp
time is shown as a type (sync / fixed / sunrise / sunset) plus a fixed time or an offset in
minutes, and stored as one `color_<p>_time` spec for `resolve_color_time` (C2).
"""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlowWithReload,
)
from homeassistant.const import CONF_NAME
from homeassistant.core import callback
from homeassistant.helpers import selector as sel
from homeassistant.util import dt as dt_util

from . import const as c
from .controller import GroupConfig
from .schedule import CurveShape

DEFAULT_NAME = "Smart Circadian Lighting"


def _pct_slider(lo: int, hi: int, step: int = 1) -> sel.NumberSelector:
    return sel.NumberSelector(
        sel.NumberSelectorConfig(min=lo, max=hi, step=step, mode=sel.NumberSelectorMode.SLIDER)
    )


def _kelvin() -> sel.NumberSelector:
    return sel.NumberSelector(
        sel.NumberSelectorConfig(
            min=1000, max=10000, step=50, unit_of_measurement="K", mode=sel.NumberSelectorMode.BOX
        )
    )


def _main_schema(conf: dict[str, Any]) -> vol.Schema:
    def req(key: str) -> vol.Required:
        return vol.Required(key, default=conf.get(key, c.DEFAULTS.get(key)))

    return vol.Schema(
        {
            vol.Required(c.CONF_LIGHTS, default=conf.get(c.CONF_LIGHTS, [])): sel.EntitySelector(
                sel.EntitySelectorConfig(domain="light", multiple=True)
            ),
            req(c.CONF_MORNING_START_TIME): sel.TimeSelector(),
            req(c.CONF_MORNING_END_TIME): sel.TimeSelector(),
            req(c.CONF_EVENING_START_TIME): sel.TimeSelector(),
            req(c.CONF_EVENING_END_TIME): sel.TimeSelector(),
            req(c.CONF_NIGHT_BRIGHTNESS): _pct_slider(1, 100),
            req(c.CONF_DAY_BRIGHTNESS): _pct_slider(1, 100),
            req(c.CONF_MANUAL_OVERRIDE_THRESHOLD): _pct_slider(2, 20),
            req(c.CONF_MORNING_OVERRIDE_CLEAR_TIME): sel.TimeSelector(),
            req(c.CONF_EVENING_OVERRIDE_CLEAR_TIME): sel.TimeSelector(),
            req(c.CONF_COLOR_TEMP_ENABLED): sel.BooleanSelector(),
        }
    )


def _split_time(spec: str | None) -> tuple[str, str | None, int]:
    """Stored `color_<p>_time` spec → (type, fixed time, offset minutes) for the form."""
    if not spec or spec == c.COLOR_TIME_SYNC:
        return c.COLOR_TIME_SYNC, None, 0
    parts = spec.split()
    if parts[0] in (c.COLOR_TIME_SUNRISE, c.COLOR_TIME_SUNSET):
        minutes = 0
        if len(parts) == 3 and (d := dt_util.parse_duration(parts[2])) is not None:
            minutes = round(d.total_seconds() / 60) * (-1 if parts[1] == "-" else 1)
        return parts[0], None, minutes
    return c.COLOR_TIME_FIXED, spec, 0


def _join_time(kind: str, fixed: str | None, minutes: float | None) -> str:
    """Form fields → stored spec. Raises ValueError for a fixed type with no time."""
    if kind == c.COLOR_TIME_FIXED:
        if not fixed:
            raise ValueError("fixed time missing")
        return fixed
    if kind in (c.COLOR_TIME_SUNRISE, c.COLOR_TIME_SUNSET):
        m = round(minutes or 0)
        if m == 0:
            return kind
        return f"{kind} {'-' if m < 0 else '+'} {abs(m) // 60:02}:{abs(m) % 60:02}:00"
    return c.COLOR_TIME_SYNC


def _color_schema(conf: dict[str, Any]) -> vol.Schema:
    def req(key: str) -> vol.Required:
        return vol.Required(key, default=conf.get(key, c.DEFAULTS.get(key)))

    fields: dict[Any, Any] = {
        req(c.CONF_NIGHT_COLOR_TEMP_KELVIN): _kelvin(),
        req(c.CONF_SUNRISE_SUNSET_COLOR_TEMP_KELVIN): _kelvin(),
        req(c.CONF_MIDDAY_COLOR_TEMP_KELVIN): _kelvin(),
        req(c.CONF_COLOR_CURVE_TYPE): sel.SelectSelector(
            sel.SelectSelectorConfig(options=[s.value for s in CurveShape], translation_key="curve")
        ),
        req(c.CONF_COLOR_TEMP_MANUAL_OVERRIDE_THRESHOLD): _pct_slider(50, 1000, 10),
    }
    kinds = [c.COLOR_TIME_SYNC, c.COLOR_TIME_FIXED, c.COLOR_TIME_SUNRISE, c.COLOR_TIME_SUNSET]
    for p in c.COLOR_TIME_PREFIXES:
        kind, fixed, minutes = _split_time(conf.get(f"color_{p}_time"))
        fields[vol.Required(f"color_{p}_type", default=kind)] = sel.SelectSelector(
            sel.SelectSelectorConfig(options=kinds, translation_key="color_time")
        )
        key = vol.Optional(f"color_{p}_fixed_time")
        if fixed:
            key = vol.Optional(f"color_{p}_fixed_time", description={"suggested_value": fixed})
        fields[key] = sel.TimeSelector()
        fields[vol.Optional(f"color_{p}_sun_offset", default=minutes)] = sel.NumberSelector(
            sel.NumberSelectorConfig(
                min=-240, max=240, step=1, unit_of_measurement="min",
                mode=sel.NumberSelectorMode.BOX,
            )
        )  # fmt: skip
    return vol.Schema(fields)


def _fold_color_times(conf: dict[str, Any], user_input: dict[str, Any]) -> dict[str, str]:
    """Move the color-time form fields out of `user_input` into `conf`; return form errors."""
    errors: dict[str, str] = {}
    for p in c.COLOR_TIME_PREFIXES:
        kind = user_input.pop(f"color_{p}_type", c.COLOR_TIME_SYNC)
        fixed = user_input.pop(f"color_{p}_fixed_time", None)
        minutes = user_input.pop(f"color_{p}_sun_offset", 0)
        try:
            conf[f"color_{p}_time"] = _join_time(kind, fixed, minutes)
        except ValueError:
            errors[f"color_{p}_fixed_time"] = "fixed_time_required"
    return errors


def _validate_main(conf: dict[str, Any]) -> dict[str, str]:
    try:
        cfg = GroupConfig.from_conf(conf)
    except ValueError:
        return {"base": "invalid_time"}
    if not cfg.brightness.cycle.is_valid():
        return {"base": "times_out_of_order"}  # B1
    if not cfg.lights:
        return {c.CONF_LIGHTS: "no_lights"}
    return {}


class _Steps:
    """Shared two-step form: main settings, then color settings when color is enabled."""

    conf: dict[str, Any]

    async def _main(self, step_id: str, user_input: dict[str, Any] | None, extra=None):
        errors: dict[str, str] = {}
        if user_input is not None:
            self.conf.update(user_input)
            errors = _validate_main(self.conf)
            if not errors:
                if self.conf.get(c.CONF_COLOR_TEMP_ENABLED):
                    return self.async_show_form(
                        step_id="color", data_schema=_color_schema(self.conf)
                    )
                return self._finish()
        schema = _main_schema(self.conf)
        if extra:
            schema = schema.extend(extra)
        return self.async_show_form(step_id=step_id, data_schema=schema, errors=errors)

    async def async_step_color(self, user_input: dict[str, Any] | None = None):
        errors: dict[str, str] = {}
        if user_input is not None:
            user_input = dict(user_input)
            errors = _fold_color_times(self.conf, user_input)
            self.conf.update(user_input)
            if not errors:
                return self._finish()
        return self.async_show_form(
            step_id="color", data_schema=_color_schema(self.conf), errors=errors
        )


class SmartCircadianConfigFlow(_Steps, ConfigFlow, domain=c.DOMAIN):
    """Create a light group."""

    VERSION = 1

    def __init__(self) -> None:
        self.conf = {}
        self._title = DEFAULT_NAME

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        if user_input is not None:
            user_input = dict(user_input)
            self._title = user_input.pop(CONF_NAME, DEFAULT_NAME)
        return await self._main(
            "user", user_input, {vol.Required(CONF_NAME, default=self._title): sel.TextSelector()}
        )

    def _finish(self) -> ConfigFlowResult:
        return self.async_create_entry(title=self._title, data=self.conf)

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> SmartCircadianOptionsFlow:
        return SmartCircadianOptionsFlow(config_entry)


class SmartCircadianOptionsFlow(_Steps, OptionsFlowWithReload):
    """The group's Configure dialog (S1): saves options and reloads the entry."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        self.conf = {**config_entry.data, **config_entry.options}

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        return await self._main("init", user_input)

    def _finish(self) -> ConfigFlowResult:
        return self.async_create_entry(data=self.conf)
