"""Smart Circadian Lighting integration."""

from __future__ import annotations

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .const import PLATFORMS
from .controller import GroupController

_LOGGER = logging.getLogger(__name__)

type CircadianConfigEntry = ConfigEntry[GroupController]


async def async_setup_entry(hass: HomeAssistant, entry: CircadianConfigEntry) -> bool:
    """Set up one light group from a config entry."""
    from .entity import expected_uids

    controller = GroupController(hass, entry)
    await controller.async_start()
    entry.runtime_data = controller

    # S1/S4: drop entities of removed lights and legacy-only entities (per-light `light`,
    # test-cycle buttons, global brightness sensor). Entities we keep keep their IDs (S3).
    reg = er.async_get(hass)
    keep = expected_uids(entry, controller)
    for ent in er.async_entries_for_config_entry(reg, entry.entry_id):
        if ent.unique_id not in keep:
            _LOGGER.info("Removing stale entity %s", ent.entity_id)
            reg.async_remove(ent.entity_id)

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: CircadianConfigEntry) -> bool:
    """Unload a config entry."""
    ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if ok:
        await entry.runtime_data.async_stop()
    return ok
