"""Entities: IDs kept from the legacy integration (S3), per-light (S4) and per-group (S5)."""

from datetime import datetime

from homeassistant.const import STATE_OFF, STATE_ON
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.smart_circadian_lighting.const import DOMAIN

EID = "01M21Y4CSQAAR7SHXMQC83R3H5"
BULB = "light.bulb"
ATTRS = {"supported_color_modes": ["brightness"], "color_mode": "brightness"}


def local(hh: int, mm: int) -> datetime:
    return datetime(2026, 6, 10, hh, mm, tzinfo=dt_util.get_default_time_zone())


async def _setup(hass, **data) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, entry_id=EID, title="Smart Circadian Lighting",
        data={"lights": [BULB], **data},
    )  # fmt: skip
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def test_legacy_entity_ids_kept_and_legacy_only_removed(hass: HomeAssistant) -> None:
    """Registry entries from the legacy integration keep their entity IDs; its per-light light
    and test-cycle entities are removed. Rules: S3, S4."""
    hass.states.async_set(BULB, STATE_OFF, ATTRS)
    reg = er.async_get(hass)
    entry = MockConfigEntry(domain=DOMAIN, entry_id=EID, data={"lights": [BULB]})
    entry.add_to_hass(hass)
    scl = "smart_circadian_lighting"
    legacy = {
        ("button", f"{EID}_clear_override_all"): f"{scl}_clear_manual_override_all_2",
        ("button", f"{EID}_force_update_all"): f"{scl}_force_circadian_update_all_2",
        ("sensor", f"{scl}_{EID}_circadian_brightness_graph"):
            f"circadian_brightness_graph_{EID.lower()}",
        ("switch", f"{EID}_disable_manual_overrides"): f"{scl}_disable_manual_overrides_2",
        ("binary_sensor", f"{DOMAIN}_{BULB}_override_sensor"): "bulb_manual_override",
        ("sensor", f"{DOMAIN}_{BULB}_target_brightness"): "bulb_circadian_target_brightness",
        ("sensor", f"{DOMAIN}_{BULB}_circadian_mode"): "bulb_circadian_circadian_mode",
        ("button", f"{DOMAIN}_{BULB}_clear_override"): "bulb_clear_manual_override",
        ("button", f"{DOMAIN}_{BULB}_force_update"): "bulb_force_circadian_update",
    }  # fmt: skip
    for (domain, uid), object_id in legacy.items():
        reg.async_get_or_create(domain, DOMAIN, uid, suggested_object_id=object_id,
                                config_entry=entry)  # fmt: skip
    stale = [
        reg.async_get_or_create("light", DOMAIN, f"{DOMAIN}_{BULB}", config_entry=entry),
        reg.async_get_or_create("button", DOMAIN, f"{EID}_run_test_cycle_all", config_entry=entry),
        reg.async_get_or_create("sensor", DOMAIN, f"{DOMAIN}_{EID}_global_brightness",
                                config_entry=entry),
    ]  # fmt: skip

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    for (domain, uid), object_id in legacy.items():
        assert reg.async_get_entity_id(domain, DOMAIN, uid) == f"{domain}.{object_id}"
        assert hass.states.get(f"{domain}.{object_id}") is not None
    for ent in stale:
        assert reg.async_get(ent.entity_id) is None
    assert hass.states.get("switch.bulb_circadian_control").state == STATE_ON  # new (S4)
    # the automations' button works
    await hass.services.async_call(
        "button", "press",
        {"entity_id": "button.smart_circadian_lighting_force_circadian_update_all_2"},
        blocking=True,
    )  # fmt: skip


async def test_per_light_entities_on_light_device(hass: HomeAssistant) -> None:
    """Per-light entities sit on the light's own device. Rules: S4."""
    other = MockConfigEntry(domain="test")
    other.add_to_hass(hass)
    dev = dr.async_get(hass).async_get_or_create(
        config_entry_id=other.entry_id, identifiers={("test", "bulb")}, name="Hall Bulb"
    )
    er.async_get(hass).async_get_or_create(
        "light", "test", "bulb", suggested_object_id="bulb", device_id=dev.id, config_entry=other
    )
    hass.states.async_set(BULB, STATE_OFF, ATTRS)
    await _setup(hass)
    ent = er.async_get(hass).async_get("switch.hall_bulb_circadian_control")
    assert ent is not None and ent.device_id == dev.id


async def test_override_mode_and_switches(hass: HomeAssistant, freezer, calls) -> None:
    """Override sensor attributes, mode sensor, Circadian Control and Disable switches,
    Clear button. Rules: S4, S5, O17, O18."""
    freezer.move_to(local(12, 0))
    hass.states.async_set(BULB, STATE_OFF, ATTRS)
    await _setup(hass)
    assert hass.states.get("sensor.bulb_target_brightness").state == "100"
    assert hass.states.get("sensor.bulb_circadian_mode").state == "day"

    freezer.move_to(local(20, 30))  # evening ramp
    hass.states.async_set(BULB, STATE_ON, {**ATTRS, "brightness": 255})
    await hass.async_block_till_done()
    assert hass.states.get("binary_sensor.bulb_manual_override").state == STATE_OFF
    hass.states.async_set(BULB, STATE_ON, {**ATTRS, "brightness": 100})  # manual dim (O6)
    await hass.async_block_till_done()
    ov = hass.states.get("binary_sensor.bulb_manual_override")
    assert ov.state == STATE_ON
    want = {"kind": "soft", "held_level": 39, "since": local(20, 30).isoformat()}
    assert {k: ov.attributes[k] for k in want} == want
    assert hass.states.get("sensor.bulb_circadian_mode").state == "override"

    await hass.services.async_call(
        "button", "press", {"entity_id": "button.bulb_clear_manual_override"}, blocking=True
    )
    await hass.async_block_till_done()
    assert hass.states.get("binary_sensor.bulb_manual_override").state == STATE_OFF
    assert calls[-1].data["brightness"] == 176

    await hass.services.async_call(
        "switch", "turn_off", {"entity_id": "switch.bulb_circadian_control"}, blocking=True
    )
    assert hass.states.get("switch.bulb_circadian_control").state == STATE_OFF
    assert hass.states.get("sensor.bulb_circadian_mode").state == "disabled"

    sw = "switch.smart_circadian_lighting_disable_manual_overrides"
    await hass.services.async_call("switch", "turn_on", {"entity_id": sw}, blocking=True)
    assert hass.states.get(sw).state == STATE_ON


async def test_graph_sensors(hass: HomeAssistant, freezer) -> None:
    """Brightness graph always; color graph only for color groups; dashboard attribute shape
    [ISO time, value]. Rules: S3, S5."""
    freezer.move_to(local(12, 0))
    hass.states.async_set(BULB, STATE_OFF, ATTRS)
    await _setup(hass, color_temp_enabled=True)
    g = hass.states.get(f"sensor.circadian_brightness_graph_{EID.lower()}")
    pts = g.attributes["daily_brightness_graph"]
    assert pts[0] == (local(0, 0).isoformat(), 26)
    assert (local(12, 0).isoformat(), 255) in pts
    assert g.state == "100"
    cg = hass.states.get(f"sensor.circadian_color_temp_graph_{EID.lower()}")
    assert cg is not None and len(cg.attributes["daily_color_temp_graph"]) > 48


async def test_no_color_graph_without_color(hass: HomeAssistant) -> None:
    """Rules: S5."""
    hass.states.async_set(BULB, STATE_OFF, ATTRS)
    await _setup(hass)
    assert hass.states.get(f"sensor.circadian_color_temp_graph_{EID.lower()}") is None
