"""Failure handling through a real hass instance: lost, hung and cancelled commands, reloads,
and lights that are offline or limited. Schedule defaults are those of `test_controller`."""

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from tests.test_controller import BULB, KEY, advance, local, set_bulb, setup, stored
from tests.test_devices import FakeKasaDevice, register

OTHER = "light.other"
HS220 = "light.hs220"


class Lights:
    """Fake `light.turn_on` whose lights can fail, hang, or be limited in color range."""

    def __init__(self, hass) -> None:
        self.hass = hass
        self.calls = []
        self.errors = {}  # entity_id -> exception to raise
        self.hang = {}  # entity_id -> Event to wait for before answering
        self.min_kelvin = 0
        hass.services.async_register("light", "turn_on", self._turn_on)

    async def _turn_on(self, call) -> None:
        self.calls.append(call)
        eid = call.data["entity_id"]
        if eid in self.errors:
            raise self.errors[eid]
        if eid in self.hang:
            await self.hang[eid].wait()
        attrs = dict(self.hass.states.get(eid).attributes)
        if "brightness" in call.data:
            attrs["brightness"] = call.data["brightness"]
        if "color_temp_kelvin" in call.data:
            attrs["color_temp_kelvin"] = max(self.min_kelvin, call.data["color_temp_kelvin"])
        self.hass.states.async_set(eid, STATE_ON, attrs)

    def level(self, eid=BULB):
        return self.hass.states.get(eid).attributes["brightness"]

    def sent(self, eid):
        return [c.data for c in self.calls if c.data["entity_id"] == eid]


@pytest.fixture
def lights(hass) -> Lights:
    return Lights(hass)


async def tick(hass, freezer, to) -> None:
    """`advance` for when a command may be hanging (block_till_done would wait for it)."""
    freezer.move_to(to)
    async_fire_time_changed(hass, to)
    for _ in range(50):
        await asyncio.sleep(0)


async def walk(hass, freezer, start, end) -> None:
    while start <= end:
        await advance(hass, freezer, start)
        start += timedelta(seconds=60)


async def test_cancelled_command_does_not_stop_the_timer(hass, freezer, lights):
    """D9, B4: zwave-js cancels in-flight commands when its connection drops; the ramp goes on."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, brightness=176)
    await setup(hass)
    lights.errors[BULB] = asyncio.CancelledError()
    await advance(hass, freezer, local(10, 20, 31))
    del lights.errors[BULB]
    await walk(hass, freezer, local(10, 20, 32), local(10, 21, 30))
    assert lights.level() == 26


async def test_hung_command_does_not_stall_other_lights(hass, freezer, lights):
    """D9, B4: a light that never answers costs only itself; the rest keep stepping."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, brightness=176)
    set_bulb(hass, brightness=176, eid=OTHER)
    await setup(hass, lights=(BULB, OTHER))
    lights.hang[BULB] = asyncio.Event()
    before = len(lights.sent(OTHER))
    for minute in range(31, 36):
        await tick(hass, freezer, local(10, 20, minute))
    assert len(lights.sent(OTHER)) - before == 5


async def test_hung_command_times_out_and_light_recovers(hass, freezer, lights):
    """D9: a command without an answer is given up, and a later step reaches the light."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, brightness=176)
    await setup(hass)
    lights.hang[BULB] = asyncio.Event()
    await tick(hass, freezer, local(10, 20, 31))
    await tick(hass, freezer, local(10, 20, 31, 25))
    del lights.hang[BULB]
    await advance(hass, freezer, local(10, 20, 33))
    assert lights.level() == 168  # schedule value at 20:34, the step target at 20:33


async def test_unload_during_a_step_leaves_nothing_running(hass, freezer, lights):
    """S1, G8: a reload while a command is in flight must not leave the old controller ticking."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, brightness=176)
    await setup(hass)
    lights.hang[BULB] = asyncio.Event()
    await tick(hass, freezer, local(10, 20, 31))
    assert await hass.config_entries.async_unload("grp1")
    lights.hang.pop(BULB).set()
    await hass.async_block_till_done()
    n = len(lights.calls)
    await walk(hass, freezer, local(10, 20, 32), local(10, 20, 36))
    assert len(lights.calls) == n


async def test_failed_turn_on_command_is_retried_in_steady_period(hass, freezer, lights):
    """D9, D2, G1: a lost night turn-on command does not leave the light bright until morning."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, STATE_OFF)
    await setup(hass)
    lights.errors[BULB] = RuntimeError("no answer")
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    del lights.errors[BULB]
    await advance(hass, freezer, local(10, 23, 1))
    assert lights.level() == 26


async def test_failed_turn_on_command_during_ramp_is_not_an_override(hass, freezer, lights):
    """D9, G6: the level left behind by our own lost command is not a person's choice."""
    freezer.move_to(local(10, 20, 30, 1))
    set_bulb(hass, STATE_OFF)
    ctl = await setup(hass)
    lights.errors[BULB] = RuntimeError("no answer")
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    await advance(hass, freezer, local(10, 20, 31, 1))
    assert ctl.lights[BULB].engine.state.hold is None
    del lights.errors[BULB]
    await advance(hass, freezer, local(10, 20, 32, 1))
    assert lights.level() == 171


async def test_retry_leaves_a_persons_change_alone(hass, freezer, lights):
    """D9, O9: if the light was changed by hand after the lost command, the retry does nothing."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, STATE_OFF)
    await setup(hass)
    lights.errors[BULB] = RuntimeError("no answer")
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    del lights.errors[BULB]
    freezer.move_to(local(10, 23, 0, 20))
    set_bulb(hass, brightness=120)
    await advance(hass, freezer, local(10, 23, 5))
    assert lights.level() == 120


async def test_failing_light_backs_off_and_logs_once(hass, freezer, lights, caplog):
    """D9, N3, G10: a light that keeps failing is retried ever more rarely and warned about once."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, STATE_OFF)
    await setup(hass)
    lights.errors[BULB] = RuntimeError("no answer")
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    await walk(hass, freezer, local(10, 23, 1), local(10, 23, 59))
    assert 3 <= len(lights.calls) <= 10
    ours = [r for r in caplog.records if "smart_circadian_lighting.controller" in r.name]
    assert len([r for r in ours if r.levelname == "WARNING"]) == 1


async def test_commands_lost_before_going_offline_are_not_an_override(hass, freezer, lights):
    """D7, D9, G6: a light that died mid-ramp comes back at its last real level and is resynced."""
    freezer.move_to(local(10, 20, 10))
    set_bulb(hass, brightness=227)
    ctl = await setup(hass)
    await advance(hass, freezer, local(10, 20, 11))
    level = lights.level()
    lights.errors[BULB] = RuntimeError("node dead")
    await walk(hass, freezer, local(10, 20, 12), local(10, 20, 14))
    set_bulb(hass, STATE_UNAVAILABLE)
    await advance(hass, freezer, local(10, 20, 40))
    del lights.errors[BULB]
    set_bulb(hass, brightness=level)
    await hass.async_block_till_done()
    assert ctl.lights[BULB].engine.state.hold is None
    assert lights.level() == 151


async def test_override_expired_while_offline_resyncs_on_reconnect(
    hass, freezer, lights, hass_storage
):
    """O16, P4, D7: restart past a clear time with the light not up yet; it returns to target."""
    freezer.move_to(local(11, 2, 30))
    hold = {"hold": "hard", "hold_since": local(10, 21, 0).isoformat(), "commanded": 100}
    hass_storage[KEY] = stored({BULB: hold})
    set_bulb(hass, STATE_UNAVAILABLE)
    await setup(hass)
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    assert lights.level() == 26


async def test_instant_switch_after_restart(hass, freezer, lights, hass_storage):
    """B1, G8: a zero-length ramp is not skipped because HA restarted since the last boundary."""
    freezer.move_to(local(10, 12, 0))
    hass_storage[KEY] = stored({BULB: {"commanded": 255}})
    set_bulb(hass, brightness=255)
    await setup(hass, evening_start_time="22:00:00", evening_end_time="22:00:00")
    await advance(hass, freezer, local(10, 22, 0))
    assert lights.level() == 26


@pytest.mark.parametrize("saved_kelvin", [None, 1800])
async def test_color_is_kept_within_the_bulbs_range(
    hass, freezer, lights, hass_storage, saved_kelvin
):
    """C9, G6: a bulb that stops at 2500 K is asked for 2500 K, so night is no color override;
    also right after an upgrade, when the saved command is still the out-of-range one."""
    lights.min_kelvin = 2500
    freezer.move_to(local(10, 23, 0))
    hass_storage[KEY] = stored({BULB: {"commanded": 26, "commanded_kelvin": saved_kelvin}})
    limits = {"min_color_temp_kelvin": 2500, "max_color_temp_kelvin": 6500}
    set_bulb(hass, brightness=26, color_temp_kelvin=2500, **limits)
    ctl = await setup(hass, color_temp_enabled=True)
    await advance(hass, freezer, local(11, 0, 0))
    await walk(hass, freezer, local(11, 5, 15), local(11, 6, 0))
    assert ctl.lights[BULB].engine.state.color_since is None
    assert lights.sent(BULB)[0]["color_temp_kelvin"] == 2500
    assert hass.states.get(BULB).attributes["color_temp_kelvin"] == 2700


async def test_hs220_preload_rewritten_after_being_on(hass, freezer):
    """D4, D8, G1: on an HS220 the preload is the live level, so any time on makes it stale."""
    entry = register(hass, "tplink", "TP-Link", "HS220(US)", HS220, data={"host": "x"})
    device = FakeKasaDevice()
    entry.runtime_data = SimpleNamespace(parent_coordinator=SimpleNamespace(device=device))
    attrs = {"supported_color_modes": ["brightness"]}
    freezer.move_to(local(10, 22, 0))
    hass.states.async_set(HS220, STATE_OFF, attrs)
    await setup(hass, lights=(HS220,))
    hass.states.async_set(HS220, STATE_ON, {**attrs, "brightness": 26})
    await hass.async_block_till_done()
    hass.states.async_set(HS220, STATE_ON, {**attrs, "brightness": 255})
    await hass.async_block_till_done()
    device.queries.clear()
    freezer.move_to(local(10, 22, 45))
    hass.states.async_set(HS220, STATE_OFF, attrs)
    await hass.async_block_till_done()
    assert [q[2] for q in device.queries] == [{"brightness": 10}]


async def test_failed_instant_switch_is_retried(hass, freezer, lights, hass_storage):
    """D9, B1: a lost command at a zero-length ramp does not leave the light at day level."""
    freezer.move_to(local(10, 12, 0))
    hass_storage[KEY] = stored({BULB: {"commanded": 255}})
    set_bulb(hass, brightness=255)
    await setup(hass, evening_start_time="22:00:00", evening_end_time="22:00:00")
    lights.errors[BULB] = RuntimeError("no answer")
    await advance(hass, freezer, local(10, 22, 0))
    del lights.errors[BULB]
    await advance(hass, freezer, local(10, 22, 1))
    assert lights.level() == 26


async def test_lost_command_is_forgotten_once_a_person_takes_over(hass, freezer, lights):
    """D9, O10: after a person's change, the old level is their choice if they pick it again."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, STATE_OFF)
    ctl = await setup(hass)
    lights.errors[BULB] = RuntimeError("no answer")
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    del lights.errors[BULB]
    freezer.move_to(local(10, 23, 0, 20))
    set_bulb(hass, brightness=120)
    await advance(hass, freezer, local(10, 23, 5))
    set_bulb(hass, brightness=255)
    await advance(hass, freezer, local(11, 5, 15))
    assert ctl.lights[BULB].engine.state.hold == "soft"
