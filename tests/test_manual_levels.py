"""Levels people choose, and levels nobody chose (owner decisions of 2026-12-31), through a real
hass instance. Schedule defaults are those of `test_controller` (night 26, day 255)."""

import pytest
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_mock_service

from tests.test_controller import (
    BULB,
    KEY,
    ZEN,
    advance,
    local,
    register_zooz,
    saved,
    set_bulb,
    setup,
    stored,
)


def level(hass, eid=BULB):
    return hass.states.get(eid).attributes["brightness"]


def hold(ctl, eid=BULB):
    return ctl.lights[eid].engine.state.hold


async def report(hass, state=STATE_ON, brightness=None, eid=BULB):
    set_bulb(hass, state, brightness=brightness, eid=eid)
    await hass.async_block_till_done()


async def used_bulb(hass, freezer, at, last=26):
    """A group whose bulb was last on at `last` and is now off."""
    freezer.move_to(at)
    set_bulb(hass, STATE_ON, brightness=last)
    ctl = await setup(hass)
    await report(hass, STATE_OFF)
    return ctl


# --- D2: turned on at a chosen level ---


async def test_chosen_turn_on_level_is_kept_until_clear_time(hass, freezer, calls):
    """D2, O16: "set the lamp to 80 %" at 23:00 stays at 80 % and resets at 02:00."""
    await used_bulb(hass, freezer, local(10, 23, 0))
    await report(hass, brightness=204)
    await advance(hass, freezer, local(10, 23, 0, 4))
    await advance(hass, freezer, local(11, 1, 59))
    assert level(hass) == 204
    await advance(hass, freezer, local(11, 2, 0))
    assert level(hass) == 26


async def test_chosen_level_ends_at_turn_off(hass, freezer, calls):
    """D2: off and plainly on again at the same level goes back to the schedule."""
    await used_bulb(hass, freezer, local(10, 23, 0))
    await report(hass, brightness=204)
    await advance(hass, freezer, local(10, 23, 0, 4))
    await report(hass, STATE_OFF)
    await report(hass, brightness=204)
    assert level(hass) == 26


async def test_plain_turn_on_goes_to_target_at_once(hass, freezer, calls):
    """D2, G1: a bulb that comes on at its previous level is not waited for."""
    await used_bulb(hass, freezer, local(10, 23, 0), last=140)
    await report(hass, brightness=140)
    assert level(hass) == 26


async def test_first_turn_on_goes_to_target(hass, freezer, calls):
    """D2: with no earlier level to compare with, a turn-on follows the schedule."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, STATE_OFF)
    await setup(hass)
    await report(hass, brightness=204)
    assert level(hass) == 26


async def test_levels_on_the_way_up_are_not_a_choice(hass, freezer, calls):
    """D2, G6: a light reporting 60, 100, then its previous 140 was turned on plainly."""
    await used_bulb(hass, freezer, local(10, 23, 0), last=140)
    for second, value in ((0, 60), (2, 100), (4, 140)):
        await advance(hass, freezer, local(10, 23, 0, second))
        await report(hass, brightness=value)
    await advance(hass, freezer, local(10, 23, 0, 8))
    assert level(hass) == 26


@pytest.mark.parametrize(("chosen", "kind"), [(250, "hard"), (60, "soft")])
async def test_chosen_level_during_a_ramp_is_judged(hass, freezer, calls, chosen, kind):
    """D2, O5, O6: during the evening ramp a chosen level becomes the matching override."""
    ctl = await used_bulb(hass, freezer, local(10, 20, 30), last=176)
    await report(hass, brightness=chosen)
    await advance(hass, freezer, local(10, 20, 30, 4))
    await advance(hass, freezer, local(10, 20, 31))
    assert hold(ctl) == kind and level(hass) == chosen


async def test_step_while_settling_does_not_overwrite_the_choice(hass, freezer, calls):
    """D2, O4: a ramp step due within the 3 s waits for the verdict."""
    ctl = await used_bulb(hass, freezer, local(10, 20, 30, 59), last=176)
    await report(hass, brightness=60)
    await advance(hass, freezer, local(10, 20, 31, 59))
    assert hold(ctl) == "soft" and level(hass) == 60


async def test_chosen_level_ignored_when_overrides_are_disabled(hass, freezer, calls):
    """O18: with the group switch on, every turn-on goes to the schedule."""
    ctl = await used_bulb(hass, freezer, local(10, 23, 0))
    ctl.set_overrides_disabled(True)
    await report(hass, brightness=204)
    assert level(hass) == 26


async def test_switch_coming_on_at_its_preload_is_a_plain_turn_on(hass, freezer, calls):
    """D2, D3: a preload that lags the target (rate limit) is not a chosen level."""
    register_zooz(hass)
    async_mock_service(hass, "zwave_js", "set_config_parameter")
    freezer.move_to(local(10, 12, 0))
    await report(hass, brightness=255, eid=ZEN)
    ctl = await setup(hass, lights=(ZEN,))
    await report(hass, STATE_OFF, eid=ZEN)
    ctl.lights[ZEN].adapter.preloaded = 50  # 129 on HA's scale
    await report(hass, brightness=129, eid=ZEN)
    assert level(hass, ZEN) == 255


# --- O9, O16: changes at night ---


async def test_night_change_resets_at_clear_time(hass, freezer, calls):
    """O9, O16: brightened at 23:00 (after the ramp), back to night level at 02:00."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, brightness=26)
    await setup(hass)
    freezer.move_to(local(10, 23, 10))
    await report(hass, brightness=200)
    await advance(hass, freezer, local(11, 1, 59))
    assert level(hass) == 200
    await advance(hass, freezer, local(11, 2, 0))
    assert level(hass) == 26


async def test_night_change_survives_a_restart(hass, freezer, calls, hass_storage):
    """O9, P1, G8: after a restart the change is still there, and still resets at 02:00."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, brightness=26)
    await setup(hass)
    freezer.move_to(local(10, 23, 10))
    await report(hass, brightness=200)
    assert await hass.config_entries.async_reload("grp1")
    await hass.async_block_till_done()
    since = saved(hass_storage)["lights"][BULB]["manual_since"]
    assert dt_util.parse_datetime(since) == local(10, 23, 10)
    assert level(hass) == 200
    await advance(hass, freezer, local(11, 2, 0))
    assert level(hass) == 26


async def test_day_change_is_not_reset_at_clear_time(hass, freezer, calls):
    """O9: dimmed at 07:30 by day, 08:00 does not touch it."""
    freezer.move_to(local(10, 7, 0))
    set_bulb(hass, brightness=255)
    await setup(hass)
    freezer.move_to(local(10, 7, 30))
    await report(hass, brightness=80)
    await advance(hass, freezer, local(10, 8, 0))
    assert level(hass) == 80


# --- D7: back from an outage ---


@pytest.mark.parametrize("minute", [(23, 30), (20, 50)])
async def test_bulb_back_at_power_up_level_goes_to_target(hass, freezer, calls, minute):
    """D7, G6: full brightness after an outage is nobody's choice, at night or in a ramp."""
    freezer.move_to(local(10, 20, 30))
    set_bulb(hass, brightness=176)
    ctl = await setup(hass)
    await advance(hass, freezer, local(10, 20, 31))
    await report(hass, STATE_UNAVAILABLE)
    await advance(hass, freezer, local(10, *minute))
    await report(hass, brightness=255)
    assert hold(ctl) is None
    assert level(hass) == ctl.target().brightness


async def test_light_back_on_after_being_off_goes_to_target(hass, freezer, calls):
    """D7, D2: off, unavailable, on at the previous level is a turn-on."""
    freezer.move_to(local(10, 23, 0))
    set_bulb(hass, brightness=200)
    await setup(hass)
    await report(hass, STATE_OFF)
    await report(hass, STATE_UNAVAILABLE)
    await report(hass, brightness=200)
    assert level(hass) == 26


async def test_manual_level_survives_a_short_dropout(hass, freezer, calls):
    """D7, O9, G8: back at the same level as before, a day change is left alone."""
    freezer.move_to(local(10, 12, 0))
    set_bulb(hass, brightness=255)
    await setup(hass)
    freezer.move_to(local(10, 12, 30))
    await report(hass, brightness=80)
    await report(hass, STATE_UNAVAILABLE)
    await report(hass, brightness=80)
    assert level(hass) == 80


async def test_soft_hold_gets_its_level_back(hass, freezer, calls, hass_storage):
    """D7, O12: a light held at 60 that powers up at 255 returns to 60, still held."""
    freezer.move_to(local(10, 20, 30))
    since = local(10, 20, 0).isoformat()
    data = {"hold": "soft", "held": 60, "hold_since": since, "commanded": 255, "last_level": 60}
    hass_storage[KEY] = stored({BULB: data})
    set_bulb(hass, brightness=60)
    ctl = await setup(hass)
    await report(hass, STATE_UNAVAILABLE)
    await report(hass, brightness=255)
    await advance(hass, freezer, local(10, 20, 31))
    assert level(hass) == 60 and hold(ctl) == "soft"


# --- O10: below night level at the morning ramp ---


async def test_dimmed_night_light_joins_the_morning_ramp(hass, freezer, calls):
    """O10: dimmed to 4 % at 03:00, it rises with the ramp from 05:15, with a fade."""
    freezer.move_to(local(10, 2, 30))
    set_bulb(hass, brightness=26)
    ctl = await setup(hass)
    freezer.move_to(local(10, 3, 0))
    await report(hass, brightness=10)
    await advance(hass, freezer, local(10, 5, 15))
    assert hold(ctl) is None and calls[-1].data["transition"] == 60
    assert level(hass) == 31
    await report(hass, brightness=5)  # dimmed during the ramp: still O5
    assert hold(ctl) == "hard"
