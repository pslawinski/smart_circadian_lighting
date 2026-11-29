"""Smart Circadian Lighting integration."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .controller import GroupController

type CircadianConfigEntry = ConfigEntry[GroupController]


async def async_setup_entry(hass: HomeAssistant, entry: CircadianConfigEntry) -> bool:
    """Set up one light group from a config entry."""
    controller = GroupController(hass, entry)
    await controller.async_start()
    entry.runtime_data = controller
    return True


async def async_unload_entry(hass: HomeAssistant, entry: CircadianConfigEntry) -> bool:
    """Unload a config entry."""
    await entry.runtime_data.async_stop()
    return True
