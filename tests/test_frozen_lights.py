"""Lights that accept commands but whose reading never changes (frozen), and the real changes
that must still be told apart from them. Schedule defaults are those of `test_controller`."""

from datetime import timedelta

import pytest
from homeassistant.const import STATE_UNAVAILABLE
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.smart_circadian_lighting.overrides import Hold
from tests.test_controller import BULB, advance, local, set_bulb, setup

COLOR = {"color_temp_enabled": True, "night_color_temp_kelvin": 1800}


@pytest.fixture
def sent(hass):
    """Accepts every command; the light's state stays as it is."""
    return async_mock_service(hass, "light", "turn_on")


async def walk(hass, freezer, start, end, check=None) -> None:
    while start < end:
        start += timedelta(minutes=1)
        await advance(hass, freezer, start)
        if check:
            check(start)


def no_override(ctl):
    def check(at) -> None:
        st = ctl.lights[BULB].engine.state
        assert (st.hold, st.color_since) == (None, None), at

    return check


async def test_frozen_color_is_not_an_override(hass, freezer, sent):
    """O1, O19, O16: stuck at night color all morning, also after the 08:00 clear."""
    freezer.move_to(local(11, 3, 0))
    set_bulb(hass, brightness=26, color_temp_kelvin=1801)
    ctl = await setup(hass, **COLOR)
    await walk(hass, freezer, local(11, 5, 14), local(11, 9, 15), no_override(ctl))
    assert sent[-1].data["color_temp_kelvin"] > 2700  # still being sent the day curve


async def test_frozen_level_is_not_an_override(hass, freezer, sent):
    """O1, O5: stuck at 100 % through a slow evening ramp, with minutes between steps."""
    freezer.move_to(local(10, 12, 0))
    set_bulb(hass, brightness=255)
    ctl = await setup(hass, evening_start_time="18:00:00", evening_end_time="23:00:00")
    await walk(hass, freezer, local(10, 17, 59), local(10, 23, 5), no_override(ctl))
    assert sent[-1].data["brightness"] == 26


async def test_frozen_light_back_after_a_restart(hass, freezer, sent):
    """O1, D7, P1: HA restarts, then the light comes back with the same old reading."""
    freezer.move_to(local(11, 3, 0))
    set_bulb(hass, brightness=26, color_temp_kelvin=1801)
    ctl = await setup(hass, **COLOR)
    await walk(hass, freezer, local(11, 5, 14), local(11, 9, 15))
    hass.states.async_set(BULB, STATE_UNAVAILABLE)
    await hass.config_entries.async_reload(ctl.entry.entry_id)
    await hass.async_block_till_done()
    ctl = ctl.entry.runtime_data
    set_bulb(hass, brightness=26, color_temp_kelvin=1801)
    await hass.async_block_till_done()
    no_override(ctl)("back")
    assert sent[-1].data["brightness"] == 255


async def test_color_change_after_the_light_followed_is_an_override(hass, freezer, sent):
    """O19: once the light has followed a command, its earlier color is a person's choice."""
    freezer.move_to(local(11, 3, 0))
    set_bulb(hass, brightness=26, color_temp_kelvin=1801)
    ctl = await setup(hass, **COLOR)
    await walk(hass, freezer, local(11, 5, 14), local(11, 9, 0))
    followed = sent[-1].data["color_temp_kelvin"]
    set_bulb(hass, brightness=255, color_temp_kelvin=followed)
    await hass.async_block_till_done()
    await walk(hass, freezer, local(11, 9, 0), local(11, 9, 6), no_override(ctl))
    set_bulb(hass, brightness=255, color_temp_kelvin=1801)
    await hass.async_block_till_done()
    assert ctl.lights[BULB].engine.state.color_since is not None


async def test_level_change_after_the_light_followed_is_an_override(hass, freezer, sent):
    """O5: in the evening ramp, back up to the level it had before the last step is hard."""
    freezer.move_to(local(10, 12, 0))
    set_bulb(hass, brightness=255)
    ctl = await setup(hass)
    await walk(hass, freezer, local(10, 19, 59), local(10, 20, 45))
    set_bulb(hass, brightness=sent[-1].data["brightness"])
    await hass.async_block_till_done()
    await advance(hass, freezer, local(10, 20, 46))  # the next step starts from there
    set_bulb(hass, brightness=255)
    await hass.async_block_till_done()
    assert ctl.lights[BULB].engine.state.hold is Hold.HARD
