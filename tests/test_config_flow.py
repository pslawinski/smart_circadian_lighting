"""Config and options flow (S1, S2, C2 time specs)."""

from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.smart_circadian_lighting import config_flow as cf
from custom_components.smart_circadian_lighting.const import DOMAIN

MAIN = {
    "lights": ["light.bulb"],
    "morning_start_time": "05:15:00",
    "morning_end_time": "06:00:00",
    "evening_start_time": "20:00:00",
    "evening_end_time": "21:30:00",
    "night_brightness": 10,
    "day_brightness": 100,
    "manual_override_threshold": 5,
    "morning_override_clear_time": "08:00:00",
    "evening_override_clear_time": "02:00:00",
    "color_temp_enabled": False,
}
COLOR = {
    "night_color_temp_kelvin": 1800,
    "sunrise_sunset_color_temp_kelvin": 2700,
    "midday_color_temp_kelvin": 5000,
    "color_curve_type": "cosine",
    "color_morning_start_type": "sync",
    "color_morning_end_type": "sunrise",
    "color_morning_end_sun_offset": 45,
    "color_evening_start_type": "fixed",
    "color_evening_start_fixed_time": "19:00:00",
    "color_evening_end_type": "sunset",
    "color_evening_end_sun_offset": -90,
}


async def _user(hass, data):
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    return await hass.config_entries.flow.async_configure(result["flow_id"], data)


async def test_create_without_color(hass: HomeAssistant) -> None:
    """New group stores the legacy keys (S2) and loads. Rules: S1, S2."""
    result = await _user(hass, {"name": "Upstairs", **MAIN})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Upstairs"
    assert result["data"] == MAIN
    await hass.async_block_till_done()
    assert hass.config_entries.async_entries(DOMAIN)[0].runtime_data.config.lights == (
        "light.bulb",
    )


async def test_create_with_color_times(hass: HomeAssistant) -> None:
    """Color ramp times are stored as one spec per time (C2, S2). Rules: C2, S2."""
    result = await _user(hass, {"name": "Bulbs", **MAIN, "color_temp_enabled": True})
    assert result["step_id"] == "color"
    result = await hass.config_entries.flow.async_configure(result["flow_id"], COLOR)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    data = result["data"]
    assert data["color_morning_start_time"] == "sync"
    assert data["color_morning_end_time"] == "sunrise + 00:45:00"
    assert data["color_evening_start_time"] == "19:00:00"
    assert data["color_evening_end_time"] == "sunset - 01:30:00"
    assert not any(k.endswith(("_type", "_fixed_time", "_sun_offset")) and k != "color_curve_type"
                   for k in data)  # fmt: skip


async def test_form_errors(hass: HomeAssistant) -> None:
    """Out-of-order ramp times (B1) and a fixed time without a time are rejected. Rules: B1, C2."""
    bad = {**MAIN, "morning_end_time": "21:00:00", "evening_start_time": "06:00:00"}
    result = await _user(hass, {"name": "x", **bad})
    assert result["errors"] == {"base": "times_out_of_order"}
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"name": "x", **MAIN, "color_temp_enabled": True}
    )
    color = {**COLOR}
    del color["color_evening_start_fixed_time"]
    result = await hass.config_entries.flow.async_configure(result["flow_id"], color)
    assert result["errors"] == {"color_evening_start_fixed_time": "fixed_time_required"}


def test_time_spec_round_trip() -> None:
    """Stored specs prefill the form and fold back unchanged. Rules: C2, S2."""
    for spec in ("sync", "sunrise", "sunset - 00:30:00", "sunrise + 01:05:00", "18:45:00"):
        kind, fixed, minutes = cf._split_time(spec)
        assert cf._join_time(kind, fixed, minutes) == spec
    assert cf._split_time(None) == ("sync", None, 0)


async def test_options_edit_applies_without_recreating(hass: HomeAssistant, calls) -> None:
    """Configure dialog saves options and reloads the same entry; lights added/removed add/remove
    their entities. Legacy keys in data are ignored. Rules: S1, S2."""
    legacy = {**MAIN, "lights": ["light.a"], "morning_start_brightness": 10.0,
              "color_temp_manual_override_threshold": 300,
              "evening_end_brightness": 10.0}  # fmt: skip
    entry = MockConfigEntry(domain=DOMAIN, data=legacy, title="Smart Circadian Lighting")
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    reg = er.async_get(hass)
    assert reg.async_get_entity_id("switch", DOMAIN, f"{DOMAIN}_light.a_circadian_control")
    first = entry.runtime_data

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["step_id"] == "init"
    new = {**MAIN, "lights": ["light.b"], "manual_override_threshold": 10}
    result = await hass.config_entries.options.async_configure(result["flow_id"], new)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    assert hass.config_entries.async_entries(DOMAIN) == [entry]
    assert entry.runtime_data is not first  # reloaded
    assert entry.runtime_data.config.lights == ("light.b",)
    assert entry.runtime_data.config.threshold == round(10 * 255 / 100)
    assert not reg.async_get_entity_id("switch", DOMAIN, f"{DOMAIN}_light.a_circadian_control")
    assert reg.async_get_entity_id("switch", DOMAIN, f"{DOMAIN}_light.b_circadian_control")
