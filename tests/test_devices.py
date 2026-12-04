"""Tests for device adapters (spec section 6). Only service/device calls are faked."""

import asyncio
import json
import struct
from types import SimpleNamespace

import pytest
from homeassistant.const import CONF_HOST, STATE_OFF, STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_mock_service

from custom_components.smart_circadian_lighting import devices
from custom_components.smart_circadian_lighting.devices import (
    BULB_SCALE,
    KASA_SCALE,
    MATTER_SCALE,
    ZWAVE_SCALE,
    KasaAdapter,
    LightAdapter,
    Scale,
    ZoozAdapter,
    create_adapter,
    is_offline,
)

COLOR_ATTRS = {"supported_color_modes": ["color_temp", "brightness"]}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def register(hass, platform, manufacturer, model, entity_id="light.x", data=None):
    entry = MockConfigEntry(domain=platform, data=data or {})
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(platform, entity_id)},
        manufacturer=manufacturer,
        model=model,
    )
    er.async_get(hass).async_get_or_create(
        "light",
        platform,
        entity_id,
        suggested_object_id=entity_id.split(".")[1],
        config_entry=entry,
        device_id=device.id,
    )
    return entry


# --- adapter choice (D1, D3, D4) ---


async def test_bulbs_and_unknown_models_get_no_preload(hass):
    """D1, D3: bulbs and non-allowlisted Z-Wave models use the plain adapter."""
    register(hass, "matter", "Signify", "Hue", "light.bulb")
    register(hass, "tplink", "TP-Link", "KL125", "light.kl125")
    register(hass, "zwave_js", "Zooz", "ZEN30", "light.zen30")
    register(hass, "zwave_js", "Leviton", "ZEN77", "light.fake_zen")
    for eid in ("light.bulb", "light.kl125", "light.zen30", "light.fake_zen", "light.template"):
        adapter = create_adapter(hass, eid)
        assert type(adapter) is LightAdapter
        assert not adapter.supports_preload


async def test_allowlisted_zooz_and_kasa_hs220(hass):
    """D3, D4: ZEN77/ZEN72 by manufacturer+model, HS220 (any region suffix) via TP-Link."""
    register(hass, "zwave_js", "Zooz", "ZEN77", "light.zen77")
    register(hass, "zwave_js", "Zooz", "ZEN72", "light.zen72")
    register(hass, "tplink", "TP-Link", "HS220(US)", "light.hs220")
    assert isinstance(create_adapter(hass, "light.zen77"), ZoozAdapter)
    assert isinstance(create_adapter(hass, "light.zen72"), ZoozAdapter)
    assert isinstance(create_adapter(hass, "light.hs220"), KasaAdapter)


# --- tolerance (D5) ---


def test_tolerance_is_worst_round_trip():
    """D5: tolerance comes from each native scale, matching a brute-force round trip."""
    cases = ((BULB_SCALE, 0), (MATTER_SCALE, 1), (ZWAVE_SCALE, 2), (KASA_SCALE, 2))
    for scale, expected in cases:
        worst = max(abs(scale.to_ha(scale.to_native(b)) - b) for b in range(1, 256))
        assert scale.tolerance == worst == expected
    assert Scale(1, 10).tolerance > KASA_SCALE.tolerance  # computed, not hard-coded


def test_scale_matches_ha_conversions():
    """D5: conversions follow HA's Z-Wave (round, min 1) and TP-Link (round) math."""
    assert ZWAVE_SCALE.to_native(1) == 1
    assert ZWAVE_SCALE.to_native(255) == 99
    assert ZWAVE_SCALE.to_ha(99) == 255
    assert KASA_SCALE.to_native(128) == 50
    assert KASA_SCALE.to_ha(50) == 128
    assert ZWAVE_SCALE.to_native(0) == 0
    assert MATTER_SCALE.to_native(255) == 254  # HA renormalizes 0-255 onto Matter's 1-254
    assert MATTER_SCALE.to_ha(254) == 255


async def test_bulb_tolerance_per_platform(hass):
    """D5: Matter bulbs use their 1-254 scale; other bulbs (template, KL125) stay 0-255."""
    register(hass, "matter", "Signify", "Hue", "light.bulb")
    register(hass, "tplink", "TP-Link", "KL125", "light.kl125")
    assert create_adapter(hass, "light.bulb").tolerance == 1
    assert create_adapter(hass, "light.kl125").tolerance == 0
    assert create_adapter(hass, "light.template").tolerance == 0


async def test_matches_within_tolerance(hass):
    """O1, D7: a reported level within tolerance of the last command is ours."""
    zooz = ZoozAdapter(hass, "light.zen77")
    assert zooz.matches(130, 128)
    assert not zooz.matches(131, 128)
    bulb = LightAdapter(hass, "light.bulb")
    assert bulb.matches(128, 128)
    assert not bulb.matches(129, 128)


# --- offline (D6) ---


@pytest.mark.parametrize("state", [STATE_UNAVAILABLE, STATE_UNKNOWN])
async def test_offline_lights_get_no_commands(hass, state):
    """D6: unavailable/unknown lights get neither level commands nor preloads."""
    turn_on = async_mock_service(hass, "light", "turn_on")
    params = async_mock_service(hass, "zwave_js", "set_config_parameter")
    hass.states.async_set("light.zen77", state)
    assert is_offline(hass.states.get("light.zen77"))
    assert is_offline(None)
    adapter = ZoozAdapter(hass, "light.zen77")
    assert not await adapter.async_set_level(100)
    assert not await adapter.async_preload(100)
    assert turn_on == [] and params == []


# --- turn-on / level (D2, D8) ---


async def test_bulb_turn_on_sets_brightness_and_color_without_fade(hass):
    """D2: target brightness plus color for color bulbs, transition 0."""
    calls = async_mock_service(hass, "light", "turn_on")
    hass.states.async_set("light.bulb", STATE_ON, {**COLOR_ATTRS, "brightness": 255})
    adapter = LightAdapter(hass, "light.bulb")
    assert await adapter.async_set_level(80, kelvin=2700)
    assert calls[0].data == {
        "entity_id": "light.bulb",
        "brightness": 80,
        "transition": 0,
        "color_temp_kelvin": 2700,
    }


async def test_color_omitted_when_not_given_or_unsupported(hass):
    """D2: no color when the caller passes none (color override) or the bulb can't do it."""
    calls = async_mock_service(hass, "light", "turn_on")
    hass.states.async_set("light.bulb", STATE_ON, COLOR_ATTRS)
    hass.states.async_set("light.dim", STATE_ON, {"supported_color_modes": ["brightness"]})
    await LightAdapter(hass, "light.bulb").async_set_level(80)
    await LightAdapter(hass, "light.dim").async_set_level(80, kelvin=2700)
    assert all("color_temp_kelvin" not in c.data for c in calls)


async def test_preloaded_switch_turn_on_noop_when_level_matches(hass):
    """D2: a switch already at the target's native level gets no command."""
    calls = async_mock_service(hass, "light", "turn_on")
    adapter = ZoozAdapter(hass, "light.zen77")
    hass.states.async_set("light.zen77", STATE_ON, {"brightness": ZWAVE_SCALE.to_ha(40)})
    assert not await adapter.async_set_level(ZWAVE_SCALE.to_ha(40) + 1)  # same native value
    assert calls == []
    assert await adapter.async_set_level(ZWAVE_SCALE.to_ha(45))
    assert len(calls) == 1


async def test_off_lights_get_no_turn_on(hass):
    """D8: an off light gets no light.turn_on (no ramp steps, no color updates)."""
    calls = async_mock_service(hass, "light", "turn_on")
    hass.states.async_set("light.bulb", STATE_OFF, COLOR_ATTRS)
    assert not await LightAdapter(hass, "light.bulb").async_set_level(80, kelvin=2700)
    assert calls == []


# --- Z-Wave preload (D3, D8) ---


async def test_zooz_preload_writes_parameter_18(hass):
    """D3: preload writes parameter 18 in 1-99 while off."""
    params = async_mock_service(hass, "zwave_js", "set_config_parameter")
    hass.states.async_set("light.zen77", STATE_OFF)
    adapter = ZoozAdapter(hass, "light.zen77", clock=Clock())
    assert await adapter.async_preload(128)
    assert params[0].data == {"entity_id": "light.zen77", "parameter": 18, "value": 50}


async def test_preload_low_brightness_never_writes_zero(hass):
    """D3: 0 means "previous brightness" on parameter 18, so the floor is 1."""
    params = async_mock_service(hass, "zwave_js", "set_config_parameter")
    hass.states.async_set("light.zen77", STATE_OFF)
    assert await ZoozAdapter(hass, "light.zen77").async_preload(0)
    assert params[0].data["value"] == 1


async def test_preload_only_on_native_change_and_once_per_minute(hass):
    """D3: written only when the device-scale value changes, at most once per minute."""
    params = async_mock_service(hass, "zwave_js", "set_config_parameter")
    hass.states.async_set("light.zen77", STATE_OFF)
    clock = Clock()
    adapter = ZoozAdapter(hass, "light.zen77", clock=clock)
    assert await adapter.async_preload(ZWAVE_SCALE.to_ha(40))
    clock.now += 120
    assert not await adapter.async_preload(ZWAVE_SCALE.to_ha(40) + 1)  # same native
    assert not await adapter.async_preload(ZWAVE_SCALE.to_ha(40))
    assert len(params) == 1
    assert await adapter.async_preload(ZWAVE_SCALE.to_ha(41))
    clock.now += 59
    assert not await adapter.async_preload(ZWAVE_SCALE.to_ha(42))  # rate limited
    clock.now += 1
    assert await adapter.async_preload(ZWAVE_SCALE.to_ha(42))  # retry goes through
    assert [c.data["value"] for c in params] == [40, 41, 42]


async def test_preload_only_while_off(hass):
    """D8: no preload while on (Kasa would change the live level)."""
    params = async_mock_service(hass, "zwave_js", "set_config_parameter")
    hass.states.async_set("light.zen77", STATE_ON, {"brightness": 100})
    assert not await ZoozAdapter(hass, "light.zen77").async_preload(128)
    assert params == []


async def test_bulbs_never_preload(hass):
    """D1: bulbs have no preload."""
    hass.states.async_set("light.bulb", STATE_OFF)
    assert not await LightAdapter(hass, "light.bulb").async_preload(128)


async def test_failed_preload_is_retried(hass):
    """D3: a failed write is not recorded, so the next call tries again."""
    calls = []

    async def flaky(call):
        calls.append(call)
        if len(calls) == 1:
            raise RuntimeError("node dead")

    hass.services.async_register("zwave_js", "set_config_parameter", flaky)
    hass.states.async_set("light.zen77", STATE_OFF)
    adapter = ZoozAdapter(hass, "light.zen77", clock=Clock())
    assert not await adapter.async_preload(128)
    assert await adapter.async_preload(128)
    assert len(calls) == 2


# --- Kasa preload (D4) ---


class FakeKasaDevice:
    def __init__(self) -> None:
        self.queries = []

    async def _query_helper(self, target, cmd, arg):
        self.queries.append((target, cmd, arg))
        return {}


def kasa_entry(hass, device=None, host="10.0.0.5"):
    entry = register(hass, "tplink", "TP-Link", "HS220", "light.hs220", data={CONF_HOST: host})
    if device is not None:
        entry.runtime_data = SimpleNamespace(parent_coordinator=SimpleNamespace(device=device))
    return entry


async def test_kasa_preload_uses_tplink_connection(hass):
    """D4: raw smartlife.iot.dimmer/set_brightness through TP-Link's device connection."""
    device = FakeKasaDevice()
    kasa_entry(hass, device)
    hass.states.async_set("light.hs220", STATE_OFF)
    adapter = create_adapter(hass, "light.hs220", clock=Clock())
    assert await adapter.async_preload(128)
    assert device.queries == [("smartlife.iot.dimmer", "set_brightness", {"brightness": 50})]


async def test_kasa_preload_falls_back_to_legacy_command(hass, monkeypatch):
    """D4: without the private method, send the legacy Kasa command to the entry's host."""
    sent = []

    async def fake_send(host, request):
        sent.append((host, request))
        return {}

    monkeypatch.setattr(devices, "async_kasa_legacy_send", fake_send)
    kasa_entry(hass, SimpleNamespace())
    hass.states.async_set("light.hs220", STATE_OFF)
    assert await create_adapter(hass, "light.hs220").async_preload(255)
    assert sent == [("10.0.0.5", {"smartlife.iot.dimmer": {"set_brightness": {"brightness": 100}}})]


async def test_kasa_on_level_uses_set_brightness_never_turn_on(hass):
    """D4, D8: an on HS220's level goes through set_brightness; light.turn_on is never called.

    HA's turn_on with a transition sends set_dimmer_transition, which powers the switch on, so a
    stale "on" state would turn an off light back on.
    """
    calls = async_mock_service(hass, "light", "turn_on")
    device = FakeKasaDevice()
    kasa_entry(hass, device)
    hass.states.async_set("light.hs220", STATE_ON, {"brightness": 255})
    adapter = create_adapter(hass, "light.hs220")
    assert await adapter.async_set_level(128, kelvin=2700, transition=60)
    assert device.queries == [("smartlife.iot.dimmer", "set_brightness", {"brightness": 50})]
    assert calls == []


async def test_kasa_on_level_noop_when_native_matches_and_none_while_off(hass):
    """D2, D8: same native level sends nothing; an off HS220 gets no level command."""
    device = FakeKasaDevice()
    kasa_entry(hass, device)
    adapter = create_adapter(hass, "light.hs220")
    hass.states.async_set("light.hs220", STATE_ON, {"brightness": KASA_SCALE.to_ha(50)})
    assert not await adapter.async_set_level(KASA_SCALE.to_ha(50))
    assert not await adapter.async_set_level(None, kelvin=2700)
    hass.states.async_set("light.hs220", STATE_OFF)
    assert not await adapter.async_set_level(200)
    assert device.queries == []


async def test_kasa_smart_dim_entities_use_kasa_scale(hass):
    """D5: kasa_smart_dim entities (HS220 1-100 scale) get Kasa tolerance, no preload."""
    register(hass, "kasa_smart_dim", "TP-Link", "HS220", "light.off_dim")
    adapter = create_adapter(hass, "light.off_dim")
    assert type(adapter) is LightAdapter
    assert adapter.scale == KASA_SCALE and not adapter.supports_preload


async def test_kasa_legacy_protocol_round_trip(monkeypatch):
    """D4: the fallback speaks the length-prefixed autokey-XOR protocol on port 9999."""
    reply = devices._kasa_xor(b'{"smartlife.iot.dimmer":{"set_brightness":{"err_code":0}}}')
    reader = asyncio.StreamReader()
    reader.feed_data(struct.pack(">I", len(reply)) + reply)
    written = bytearray()
    opened = []

    class Writer:
        def write(self, data):
            written.extend(data)

        async def drain(self):
            pass

        def close(self):
            pass

    async def fake_open(host, port):
        opened.append((host, port))
        return reader, Writer()

    monkeypatch.setattr(devices.asyncio, "open_connection", fake_open)
    request = {"smartlife.iot.dimmer": {"set_brightness": {"brightness": 7}}}
    result = await devices.async_kasa_legacy_send("10.0.0.5", request)
    (n,) = struct.unpack(">I", written[:4])
    assert opened == [("10.0.0.5", 9999)]
    assert json.loads(devices._kasa_xor(bytes(written[4 : 4 + n]), decrypt=True)) == request
    assert result["smartlife.iot.dimmer"]["set_brightness"]["err_code"] == 0


async def test_color_only_command(hass):
    """O13: brightness=None sends color only; nothing at all if the bulb has no color temp."""
    calls = async_mock_service(hass, "light", "turn_on")
    hass.states.async_set("light.bulb", STATE_ON, COLOR_ATTRS)
    hass.states.async_set("light.dim", STATE_ON, {"supported_color_modes": ["brightness"]})
    assert await LightAdapter(hass, "light.bulb").async_set_level(None, kelvin=3000)
    assert not await LightAdapter(hass, "light.dim").async_set_level(None, kelvin=3000)
    assert calls[0].data == {"entity_id": "light.bulb", "transition": 0, "color_temp_kelvin": 3000}
    assert len(calls) == 1
