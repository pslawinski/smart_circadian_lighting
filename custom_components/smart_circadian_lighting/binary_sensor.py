"""Per-light Manual Override binary sensor (S4)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import CircadianConfigEntry
from . import const as c
from .entity import LightEntity


async def async_setup_entry(
    hass: HomeAssistant, entry: CircadianConfigEntry, add: AddConfigEntryEntitiesCallback
) -> None:
    ctl = entry.runtime_data
    add(OverrideSensor(ctl, eid) for eid in ctl.lights)


class OverrideSensor(LightEntity, BinarySensorEntity):
    """On while the light holds a brightness or color override."""

    _attr_icon = "mdi:hand-back-right"

    def __init__(self, controller, light_id: str) -> None:
        super().__init__(controller, light_id, c.UID_OVERRIDE, "Manual Override")

    @property
    def is_on(self) -> bool:
        st = self.light.engine.state
        return st.hold is not None or st.color_since is not None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """kind: soft/hard/color (None when clear); held level in %; since: ISO time."""
        st = self.light.engine.state
        kind = st.hold.value if st.hold else ("color" if st.color_since else None)
        since = st.hold_since or st.color_since
        return {
            "kind": kind,
            "held_level": round(st.held * 100 / 255) if st.held is not None else None,
            "since": since.isoformat() if since else None,
        }
