"""Circadian Control switch per light (S4) and Disable Manual Overrides per group (S5, O18)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.switch import SwitchEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import CircadianConfigEntry
from . import const as c
from .entity import GroupEntity, LightEntity


async def async_setup_entry(
    hass: HomeAssistant, entry: CircadianConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    ctl = entry.runtime_data
    entities: list[SwitchEntity] = [DisableOverridesSwitch(ctl)]
    entities += [CircadianControlSwitch(ctl, eid) for eid in ctl.lights]
    add(entities)


class CircadianControlSwitch(LightEntity, SwitchEntity):
    _attr_icon = "mdi:theme-light-dark"

    def __init__(self, controller, light_id: str) -> None:
        super().__init__(controller, light_id, c.UID_CONTROL, "Circadian Control")

    @property
    def is_on(self) -> bool:
        return self.light.enabled

    async def async_turn_on(self, **kwargs: Any) -> None:
        await self.controller.async_set_enabled(self.light_id, True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        await self.controller.async_set_enabled(self.light_id, False)


class DisableOverridesSwitch(GroupEntity, SwitchEntity):
    _attr_icon = "mdi:hand-back-right-off"

    def __init__(self, controller) -> None:
        super().__init__(controller, c.UID_DISABLE, "Disable Manual Overrides")

    @property
    def is_on(self) -> bool:
        return self.controller.overrides_disabled

    async def async_turn_on(self, **kwargs: Any) -> None:
        self.controller.set_overrides_disabled(True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        self.controller.set_overrides_disabled(False)
