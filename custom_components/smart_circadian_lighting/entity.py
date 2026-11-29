"""Entity base classes and unique IDs (S3–S5)."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import callback
from homeassistant.helpers.device import async_entity_id_to_device
from homeassistant.helpers.entity import Entity

from . import const as c
from .controller import GroupController


def light_uid(light_id: str, suffix: str) -> str:
    """Per-light unique ID, as the legacy integration built it (S3)."""
    return f"{c.DOMAIN}_{light_id}_{suffix}"


def group_uid(entry: ConfigEntry, suffix: str) -> str:
    """Per-group unique ID (S3). The graph sensors carried the domain prefix; the rest didn't."""
    if suffix in (c.UID_BRIGHTNESS_GRAPH, c.UID_COLOR_GRAPH):
        return f"{c.DOMAIN}_{entry.entry_id}_{suffix}"
    return f"{entry.entry_id}_{suffix}"


def expected_uids(entry: ConfigEntry, controller: GroupController) -> set[str]:
    """Unique IDs this entry should have now (S1: lights added/removed add/remove entities)."""
    uids = {
        group_uid(entry, s)
        for s in (c.UID_CLEAR_ALL, c.UID_FORCE_ALL, c.UID_DISABLE, c.UID_BRIGHTNESS_GRAPH)
    }
    if controller.config.color is not None:
        uids.add(group_uid(entry, c.UID_COLOR_GRAPH))
    for eid in controller.config.lights:
        for s in (c.UID_OVERRIDE, c.UID_TARGET, c.UID_MODE, c.UID_CLEAR, c.UID_FORCE,
                  c.UID_CONTROL):  # fmt: skip
            uids.add(light_uid(eid, s))
    return uids


class CircadianEntity(Entity):
    """Refreshes whenever the controller reports a change."""

    _attr_should_poll = False

    def __init__(self, controller: GroupController) -> None:
        self.controller = controller

    async def async_added_to_hass(self) -> None:
        self.async_on_remove(self.controller.add_listener(self._handle_update))

    @callback
    def _handle_update(self) -> None:
        self.async_write_ha_state()


class LightEntity(CircadianEntity):
    """An entity for one light in the group, shown on that light's device (S4)."""

    def __init__(self, controller: GroupController, light_id: str, suffix: str, name: str) -> None:
        super().__init__(controller)
        self.light_id = light_id
        self._attr_unique_id = light_uid(light_id, suffix)
        device = async_entity_id_to_device(controller.hass, light_id)
        if device is not None:
            self.device_entry = device
            self._attr_has_entity_name = True
            self._attr_name = name
        else:
            state = controller.hass.states.get(light_id)
            base = state.name if state else light_id.split(".", 1)[1].replace("_", " ").title()
            self._attr_name = f"{base} {name}"

    @property
    def light(self):
        return self.controller.lights[self.light_id]


class GroupEntity(CircadianEntity):
    """An entity for the whole group (S5)."""

    def __init__(self, controller: GroupController, suffix: str, name: str) -> None:
        super().__init__(controller)
        self._attr_unique_id = group_uid(controller.entry, suffix)
        self._attr_name = f"{controller.entry.title} {name}"
