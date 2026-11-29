"""Shared fixtures."""

import pytest
from homeassistant.const import STATE_ON
from homeassistant.core import HomeAssistant, ServiceCall
from pytest_homeassistant_custom_component.common import async_mock_service


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    """Let HA load integrations from custom_components/."""
    return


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
