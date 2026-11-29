"""Clear Override / Force Update buttons, per light (S4) and per group (S5). Both are O17."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import CircadianConfigEntry
from . import const as c
from .entity import GroupEntity, LightEntity


async def async_setup_entry(
    hass: HomeAssistant, entry: CircadianConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    ctl = entry.runtime_data
    entities: list[ButtonEntity] = [
        GroupButton(ctl, c.UID_CLEAR_ALL, "Clear Manual Override All", "mdi:restore"),
        GroupButton(ctl, c.UID_FORCE_ALL, "Force Circadian Update All", "mdi:refresh"),
    ]
    for eid in ctl.lights:
        entities.append(LightButton(ctl, eid, c.UID_CLEAR, "Clear Manual Override", "mdi:restore"))
        entities.append(LightButton(ctl, eid, c.UID_FORCE, "Force Circadian Update", "mdi:refresh"))
    add(entities)


class LightButton(LightEntity, ButtonEntity):
    def __init__(self, controller, light_id: str, suffix: str, name: str, icon: str) -> None:
        super().__init__(controller, light_id, suffix, name)
        self._attr_icon = icon

    async def async_press(self) -> None:
        await self.controller.async_clear(self.light_id)


class GroupButton(GroupEntity, ButtonEntity):
    def __init__(self, controller, suffix: str, name: str, icon: str) -> None:
        super().__init__(controller, suffix, name)
        self._attr_icon = icon

    async def async_press(self) -> None:
        await self.controller.async_clear()
