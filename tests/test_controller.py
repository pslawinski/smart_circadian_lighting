"""End-to-end tests of the HA wiring (step 08) through a real hass instance.

Lights are state-machine entities whose `light.turn_on` service is faked to update their
state, as a real light would. Default schedule: morning 05:15–06:00, evening 20:00–21:30,
day 100 % (255), night 10 % (26), threshold 5 % (13), clear times 08:00 and 02:00.
"""

from datetime import datetime

import pytest
from homeassistant.const import STATE_OFF, STATE_ON
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.smart_circadian_lighting.const import DOMAIN
from custom_components.smart_circadian_lighting.controller import GroupController
from custom_components.smart_circadian_lighting.devices import ZWAVE_SCALE

BULB = "light.bulb"
ZEN = "light.zen77"
KEY = f"{DOMAIN}.grp1"
BULB_ATTRS = {
    "supported_color_modes": ["color_temp"],
    "color_mode": "color_temp",
    "supported_features": 32,  # transition
}


def local(day: int, hh: int, mm: int, ss: int = 0, month: int = 6) -> datetime:
    return datetime(2026, month, day, hh, mm, ss, tzinfo=dt_util.get_default_time_zone())


@pytest.fixture
def calls(hass: HomeAssistant) -> list[ServiceCall]:
    """Fake `light.turn_on`: records the call and updates the light's state."""
    recorded: list[ServiceCall] = []

    async def turn_on(call: ServiceCall) -> None:
        recorded.append(call)
        eid = call.data["entity_id"]
        attrs = dict(hass.states.get(eid).attributes)
        for key in ("brightness", "color_temp_kelvin"):
            if key in call.data:
                attrs[key] = call.data[key]
        hass.states.async_set(eid, STATE_ON, attrs)

    hass.services.async_register("light", "turn_on", turn_on)
    return recorded


@pytest.fixture
def polls(hass: HomeAssistant) -> list[ServiceCall]:
    return async_mock_service(hass, "homeassistant", "update_entity")


def set_bulb(hass, state=STATE_ON, brightness=None, eid=BULB, **extra):
    attrs = {**BULB_ATTRS, **extra}
    if brightness is not None:
        attrs["brightness"] = brightness
    hass.states.async_set(eid, state, attrs)


async def setup(hass, lights=(BULB,), **options) -> GroupController:
    entry = MockConfigEntry(
        domain=DOMAIN, entry_id="grp1", data={"lights": list(lights), **options}
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry.runtime_data


async def advance(hass, freezer, to: datetime) -> None:
    freezer.move_to(to)
    async_fire_time_changed(hass, to)
    await hass.async_block_till_done()


def saved(hass_storage) -> dict:
    return hass_storage[KEY]["data"]


def stored(lights: dict, overrides_disabled=False) -> dict:
    return {
        "version": 1,
        "key": KEY,
        "data": {"overrides_disabled": overrides_disabled, "lights": lights},
    }


async def test_turn_on_and_ramp_steps(hass, freezer, calls, polls):
    """D2 turn-on sets the step target with no fade; B4 a step every 60 s with a 60 s fade;
    B5 nothing in steady periods; N1 no forced polls; N2 timers on the wall clock."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_OFF)
    await setup(hass)

    set_bulb(hass, STATE_ON, brightness=255)
    await hass.async_block_till_done()
    first = calls[-1].data
    assert first["brightness"] == 176 and first["transition"] == 0  # value at 20:31

    await advance(hass, freezer, local(10, 20, 31))
    step = calls[-1].data
    assert step["brightness"] == 174 and step["transition"] == 60  # value at 20:32

    await advance(hass, freezer, local(10, 21, 30))  # ramp end
    assert calls[-1].data["brightness"] == 26
    n = len(calls)
    await advance(hass, freezer, local(10, 21, 31))
    await advance(hass, freezer, local(10, 23, 0))
    assert len(calls) == n  # B5
    assert polls == []  # N1


async def test_override_persisted_with_delay(hass, freezer, calls, hass_storage):
    """P1, P2: an override is saved (kind, level, since) after a short delay."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_OFF)
    await setup(hass)
    set_bulb(hass, STATE_ON, brightness=255)
    await hass.async_block_till_done()

    set_bulb(hass, STATE_ON, brightness=100)  # evening, well below target: soft hold (O6)
    await hass.async_block_till_done()
    assert KEY not in hass_storage  # in memory first

    await advance(hass, freezer, local(10, 20, 30, 5))
    light = saved(hass_storage)["lights"][BULB]
    assert light["hold"] == "soft" and light["held"] == 100
    assert dt_util.parse_datetime(light["hold_since"]) == local(10, 20, 30)
    assert light["commanded"] == 176 and light["enabled"] is True


async def test_two_lights_do_not_overwrite_each_other(hass, freezer, calls, hass_storage):
    """P2: changes on two lights within one save delay are both saved."""
    other = "light.other"
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_ON, brightness=176)
    set_bulb(hass, STATE_ON, brightness=176, eid=other)
    await setup(hass, lights=(BULB, other))
    await advance(hass, freezer, local(10, 20, 30, 1))  # flush the startup save

    set_bulb(hass, STATE_ON, brightness=100)  # soft hold
    set_bulb(hass, STATE_ON, brightness=250, eid=other)  # hard override (O5)
    await hass.async_block_till_done()
    await advance(hass, freezer, local(10, 20, 30, 10))
    lights = saved(hass_storage)["lights"]
    assert lights[BULB]["hold"] == "soft" and lights[other]["hold"] == "hard"


async def test_restore_keeps_live_overrides_and_clears_expired(hass, freezer, calls, hass_storage):
    """P1 restore, P4 overrides older than the last clear time (08:00) are cleared at load,
    O16 and the light is resynced; P3 a light no longer in the group is dropped."""
    freezer.move_to(local(10, 12, 0))
    other = "light.other"
    hass_storage[KEY] = stored(
        {
            BULB: {"hold": "hard", "hold_since": local(10, 7, 0).isoformat(), "commanded": 255},
            other: {"hold": "hard", "hold_since": local(10, 9, 0).isoformat(), "commanded": 255},
            "light.removed": {"hold": "soft", "held": 50},
        }
    )
    set_bulb(hass, STATE_ON, brightness=100)
    set_bulb(hass, STATE_ON, brightness=100, eid=other)
    ctl = await setup(hass, lights=(BULB, other))

    assert ctl.lights[BULB].engine.state.hold is None
    assert ctl.lights[other].engine.state.hold == "hard"
    sent = {c.data["entity_id"]: c.data for c in calls}
    assert sent[BULB]["brightness"] == 255 and sent[BULB]["transition"] == 0
    assert other not in sent

    await advance(hass, freezer, local(10, 12, 0, 5))
    lights = saved(hass_storage)["lights"]
    assert set(lights) == {BULB, other}
    assert lights[BULB]["hold"] is None and lights[other]["hold"] == "hard"


async def test_clear_time_tick_clears_overrides(hass, freezer, calls):
    """O16: at the 02:00 clear time a hard override clears and the light goes to target."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_ON, brightness=176)
    ctl = await setup(hass)
    set_bulb(hass, STATE_ON, brightness=250)  # hard override (O5)
    await hass.async_block_till_done()
    assert ctl.lights[BULB].engine.state.hold == "hard"

    await advance(hass, freezer, local(10, 21, 31))
    assert hass.states.get(BULB).attributes["brightness"] == 250  # held through the ramp
    await advance(hass, freezer, local(11, 2, 0))
    assert ctl.lights[BULB].engine.state.hold is None
    assert calls[-1].data["brightness"] == 26 and calls[-1].data["transition"] == 0


async def test_clear_time_across_dst_is_wall_clock(hass, freezer, calls):
    """N2: on the fall-back night the 02:00 clear happens at 02:00 local, not an hour early."""
    freezer.move_to(local(1, 0, 30, month=11))  # 2026-11-01 00:30 PDT
    set_bulb(hass, STATE_ON, brightness=26)
    ctl = await setup(hass)
    set_bulb(hass, STATE_ON, brightness=120)  # night: not judged (O9); give it a hold directly
    await hass.async_block_till_done()
    ctl.lights[BULB].engine.state.hold = "hard"
    ctl.lights[BULB].engine.state.hold_since = dt_util.now()

    utc = dt_util.UTC
    await advance(hass, freezer, datetime(2026, 11, 1, 9, 30, tzinfo=utc))  # 01:30 PST (2nd)
    assert ctl.lights[BULB].engine.state.hold == "hard"
    await advance(hass, freezer, datetime(2026, 11, 1, 10, 0, 1, tzinfo=utc))  # 02:00 PST
    assert ctl.lights[BULB].engine.state.hold is None


async def test_disable_overrides_switch(hass, freezer, calls, hass_storage):
    """O18: with the group switch on, no new override is detected; P1 the switch is saved."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_ON, brightness=176)
    ctl = await setup(hass)
    ctl.set_overrides_disabled(True)
    set_bulb(hass, STATE_ON, brightness=250)
    await hass.async_block_till_done()
    assert ctl.lights[BULB].engine.state.hold is None

    await advance(hass, freezer, local(10, 20, 31))
    assert calls[-1].data["brightness"] == 174  # still tracking the ramp
    assert saved(hass_storage)["overrides_disabled"] is True


async def test_clear_button_and_force_update(hass, freezer, calls):
    """O17: Clear (one light) and Force Update (group) clear and set target with no fade."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_ON, brightness=176)
    ctl = await setup(hass)
    set_bulb(hass, STATE_ON, brightness=250)
    await hass.async_block_till_done()

    await ctl.async_clear(BULB)
    assert ctl.lights[BULB].engine.state.hold is None
    assert calls[-1].data["brightness"] == 176 and calls[-1].data["transition"] == 0

    set_bulb(hass, STATE_ON, brightness=250)
    await hass.async_block_till_done()
    await ctl.async_clear()
    assert calls[-1].data["brightness"] == 176


async def test_circadian_control_switch(hass, freezer, calls, hass_storage):
    """S4 (controller side), P1: while off the light gets no commands and nothing is
    detected; turning it back on is a turn-on (D2). The flag is saved."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, STATE_ON, brightness=176)
    ctl = await setup(hass)
    await ctl.async_set_enabled(BULB, False)
    set_bulb(hass, STATE_ON, brightness=250)
    await hass.async_block_till_done()
    n = len(calls)
    await advance(hass, freezer, local(10, 20, 31))
    assert len(calls) == n and ctl.lights[BULB].engine.state.hold is None
    assert saved(hass_storage)["lights"][BULB]["enabled"] is False

    await ctl.async_set_enabled(BULB, True)
    assert calls[-1].data["brightness"] == 174 and calls[-1].data["transition"] == 0


async def test_color_curve_update_is_color_only(hass, freezer, calls):
    """C8: during the day curve color is sent every 5 minutes without brightness (B5)."""
    freezer.move_to(local(10, 10, 0))
    set_bulb(hass, STATE_ON, brightness=255, color_temp_kelvin=4000)
    await setup(hass, color_temp_enabled=True)
    assert "brightness" not in calls[-1].data  # D7 resync: color only, level not ours
    first = calls[-1].data["color_temp_kelvin"]

    await advance(hass, freezer, local(10, 10, 5))
    assert "brightness" not in calls[-1].data
    assert calls[-1].data["color_temp_kelvin"] != first


def register_zooz(hass) -> None:
    entry = MockConfigEntry(domain="zwave_js")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("zwave_js", ZEN)},
        manufacturer="Zooz",
        model="ZEN77",
    )
    er.async_get(hass).async_get_or_create(
        "light",
        "zwave_js",
        ZEN,
        suggested_object_id="zen77",
        config_entry=entry,
        device_id=device.id,
    )


async def test_rate_limited_preload_is_retried(hass, freezer, calls, hass_storage):
    """D3, D8, O16: a preload skipped by the rate limit right before a long steady stretch is
    retried once the limit allows; P1 the last preload is saved."""
    register_zooz(hass)
    params = async_mock_service(hass, "zwave_js", "set_config_parameter")
    freezer.move_to(local(11, 1, 59, 30))
    hass_storage[KEY] = stored(
        {ZEN: {"hold": "soft", "held": 200, "hold_since": local(10, 21, 0).isoformat()}}
    )
    hass.states.async_set(ZEN, STATE_OFF, {"supported_color_modes": ["brightness"]})
    await setup(hass, lights=(ZEN,))
    assert [p.data["value"] for p in params] == [ZWAVE_SCALE.to_native(200)]  # O12 pinned

    await advance(hass, freezer, local(11, 2, 0))  # clear time: preload should drop to night
    assert len(params) == 1  # rate-limited (30 s after the last write)
    await advance(hass, freezer, local(11, 2, 1, 5))
    assert params[-1].data["value"] == ZWAVE_SCALE.to_native(26)
    await advance(hass, freezer, local(11, 2, 1, 10))
    assert saved(hass_storage)["lights"][ZEN]["preloaded"] == ZWAVE_SCALE.to_native(26)
