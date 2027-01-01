"""Per-light device adapters (spec section 6).

An adapter knows a light's native brightness scale (D5), how to set its level (D2) and, for
switches that support it, how to preload the level used at the next turn-on (D3, D4, D8).
Deciding *when* to send is the override engine's job; adapters only refuse commands the spec
forbids outright (offline lights, D6; on/off rules, D8).
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from homeassistant.components.light import (
    ATTR_BRIGHTNESS,
    ATTR_COLOR_TEMP_KELVIN,
    ATTR_SUPPORTED_COLOR_MODES,
    ATTR_TRANSITION,
    ColorMode,
)
from homeassistant.const import (
    ATTR_ENTITY_ID,
    CONF_HOST,
    STATE_OFF,
    STATE_ON,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

_LOGGER = logging.getLogger(__name__)

PRELOAD_MIN_INTERVAL = 60.0  # D3: at most one preload write per minute per light

# D3 / Q3: checked against the Z-Wave JS device files (0x027a zen77.json, zen72.json).
# Parameter 18 is 0-99 on both, 0 meaning "previous brightness", so writes use 1-99. A single
# tap uses it only when parameter 25 (single-tap upper paddle behavior) is 1.
ZWAVE_ALLOWLIST = {("Zooz", "ZEN77"), ("Zooz", "ZEN72")}
ZWAVE_PRELOAD_PARAMETER = 18

KASA_MODEL_PREFIX = "HS220"
KASA_PORT = 9999


@dataclass(frozen=True)
class Scale:
    """A light's native brightness scale and HA's conversions to and from it (D5)."""

    native_min: int
    native_max: int
    affine: bool = False  # maps 0-255 onto native_min..native_max (Matter) instead of 0..max

    def to_native(self, brightness: int) -> int:
        """HA 0-255 to native, the way HA's integration converts it (0 stays off)."""
        if brightness <= 0:
            return 0
        if self.affine:
            span = self.native_max - self.native_min
            return round(span * brightness / 255 + self.native_min)
        if self.native_max == 255:
            return brightness
        return max(self.native_min, round(brightness * self.native_max / 255))

    def to_ha(self, native: int) -> int:
        """Native to HA 0-255, the way HA's integration reports it."""
        if self.affine:
            return round(255 * (native - self.native_min) / (self.native_max - self.native_min))
        if self.native_max == 255:
            return native
        return round(native * 255 / self.native_max)

    @property
    def tolerance(self) -> int:
        """Worst round-trip error from HA's scale to native and back (D5)."""
        return max(abs(self.to_ha(self.to_native(b)) - b) for b in range(1, 256))


BULB_SCALE = Scale(0, 255)
MATTER_SCALE = Scale(1, 254, affine=True)  # HA's Matter default level range
ZWAVE_SCALE = Scale(1, 99)
KASA_SCALE = Scale(1, 100)


def is_offline(state: State | None) -> bool:
    """D6: unavailable or unknown (or missing) means offline."""
    return state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN)


class LightAdapter:
    """D1: a light without preload. Base for the switch adapters."""

    scale = BULB_SCALE
    supports_preload = False
    preload_is_level = False  # the preload shares the live level, so being on overwrites it

    def __init__(
        self,
        hass: HomeAssistant,
        entity_id: str,
        clock: Callable[[], float] = time.monotonic,
        scale: Scale | None = None,
    ) -> None:
        if scale is not None:
            self.scale = scale
        self.hass = hass
        self.entity_id = entity_id
        self._clock = clock
        self._preloaded: int | None = None  # last native value written
        self._preloaded_at: float | None = None

    @property
    def tolerance(self) -> int:
        return self.scale.tolerance

    @property
    def preloaded(self) -> int | None:
        """Last preload written, native scale (P1: persisted)."""
        return self._preloaded

    @preloaded.setter
    def preloaded(self, native: int | None) -> None:
        self._preloaded = native

    @property
    def preload_level(self) -> int | None:
        """The level (0-255) the light comes on at by itself, if preloaded (D2)."""
        return None if self._preloaded is None else self.scale.to_ha(self._preloaded)

    def preload_pending(self, brightness: int) -> bool:
        """True if a preload of `brightness` would change the native value (D3 retry)."""
        if not self.supports_preload:
            return False
        return max(self.scale.native_min, self.scale.to_native(brightness)) != self._preloaded

    def matches(self, reported: int, commanded: int) -> bool:
        """O1 / D7: a reported brightness within tolerance of the commanded one is ours."""
        return abs(reported - commanded) <= self.tolerance

    def _state(self) -> State | None:
        return self.hass.states.get(self.entity_id)

    async def async_set_level(
        self, brightness: int | None, kelvin: int | None = None, transition: float = 0
    ) -> bool:
        """Set an on light's brightness and/or color temp (if given and supported).

        Returns True if a command was sent. Off or offline lights get nothing (D6, D8). For
        preloaded switches, a reported level already equal on the native scale is a no-op (D2).
        `brightness=None` sends color only (O13: color follows its schedule under a brightness
        override).
        """
        state = self._state()
        if is_offline(state) or state.state != STATE_ON:
            return False
        data: dict[str, Any] = {ATTR_ENTITY_ID: self.entity_id, ATTR_TRANSITION: transition}
        if brightness is not None:
            data[ATTR_BRIGHTNESS] = brightness
        if kelvin is not None and ColorMode.COLOR_TEMP in (
            state.attributes.get(ATTR_SUPPORTED_COLOR_MODES) or ()
        ):
            data[ATTR_COLOR_TEMP_KELVIN] = kelvin
        elif brightness is None:
            return False
        elif self.supports_preload:
            reported = state.attributes.get(ATTR_BRIGHTNESS)
            if reported is not None and self.scale.to_native(reported) == self.scale.to_native(
                brightness
            ):
                return False
        await self.hass.services.async_call("light", "turn_on", data, blocking=True)
        return True

    async def async_preload(self, brightness: int) -> bool:
        """D3/D4/D8: write the next turn-on level while the light is off.

        Written only when the native value changes, at most once per minute. Returns True if
        written; a skipped write should be retried by the caller on its next target update.
        """
        if not self.supports_preload:
            return False
        state = self._state()
        if is_offline(state) or state.state != STATE_OFF:
            return False
        native = max(self.scale.native_min, self.scale.to_native(brightness))
        if native == self._preloaded:
            return False
        now = self._clock()
        if self._preloaded_at is not None and now - self._preloaded_at < PRELOAD_MIN_INTERVAL:
            return False
        try:
            await self._async_write_preload(native)
        except Exception:
            _LOGGER.warning("Preload of %s to %s failed", self.entity_id, native, exc_info=True)
            return False
        self._preloaded = native
        self._preloaded_at = now
        return True

    async def _async_write_preload(self, native: int) -> None:
        raise NotImplementedError


class ZoozAdapter(LightAdapter):
    """D3: Zooz ZEN77/ZEN72, preloaded through config parameter 18."""

    scale = ZWAVE_SCALE
    supports_preload = True

    async def _async_write_preload(self, native: int) -> None:
        await self.hass.services.async_call(
            "zwave_js",
            "set_config_parameter",
            {
                ATTR_ENTITY_ID: self.entity_id,
                "parameter": ZWAVE_PRELOAD_PARAMETER,
                "value": native,
            },
            blocking=True,
        )


class KasaAdapter(LightAdapter):
    """D4: Kasa HS220 through HA's TP-Link integration.

    Every level write, on or off, uses `smartlife.iot.dimmer set_brightness`, which never
    changes the switch's power state. HA's `light.turn_on` is never used: it powers the light
    on, and with a transition it sends `set_dimmer_transition`, which also turns it on.
    """

    scale = KASA_SCALE
    supports_preload = True
    preload_is_level = True

    def __init__(self, hass: HomeAssistant, entity_id: str, config_entry_id: str, **kw) -> None:
        super().__init__(hass, entity_id, **kw)
        self._config_entry_id = config_entry_id

    async def async_set_level(
        self, brightness: int | None, kelvin: int | None = None, transition: float = 0
    ) -> bool:
        """Set an on dimmer's level without touching power (no color, no transition)."""
        if brightness is None:
            return False
        state = self._state()
        if is_offline(state) or state.state != STATE_ON:
            return False
        native = max(self.scale.native_min, self.scale.to_native(brightness))
        reported = state.attributes.get(ATTR_BRIGHTNESS)
        if reported is not None and self.scale.to_native(reported) == native:
            return False
        await self._async_set_brightness(native)
        return True

    async def _async_write_preload(self, native: int) -> None:
        await self._async_set_brightness(native)

    async def _async_set_brightness(self, native: int) -> None:
        entry = self.hass.config_entries.async_get_entry(self._config_entry_id)
        if entry is None:
            raise RuntimeError(f"TP-Link entry for {self.entity_id} is gone")
        args = {"brightness": native}
        coordinator = getattr(getattr(entry, "runtime_data", None), "parent_coordinator", None)
        device = getattr(coordinator, "device", None)
        query = getattr(device, "_query_helper", None)
        if query is not None:
            await query("smartlife.iot.dimmer", "set_brightness", args)
            if hasattr(coordinator, "async_request_refresh"):
                await coordinator.async_request_refresh()
            return
        _LOGGER.debug("TP-Link device connection unavailable; using legacy Kasa command")
        await async_kasa_legacy_send(
            entry.data[CONF_HOST], {"smartlife.iot.dimmer": {"set_brightness": args}}
        )


def _kasa_xor(data: bytes, decrypt: bool = False) -> bytes:
    key = 171
    out = bytearray()
    for b in data:
        c = key ^ b
        key = b if decrypt else c
        out.append(c)
    return bytes(out)


async def async_kasa_legacy_send(host: str, request: dict, timeout: float = 5) -> dict:
    """D4 fallback: the legacy Kasa TCP protocol (length-prefixed autokey XOR on port 9999)."""
    payload = _kasa_xor(json.dumps(request).encode())
    async with asyncio.timeout(timeout):
        reader, writer = await asyncio.open_connection(host, KASA_PORT)
        try:
            writer.write(struct.pack(">I", len(payload)) + payload)
            await writer.drain()
            (length,) = struct.unpack(">I", await reader.readexactly(4))
            reply = await reader.readexactly(length)
        finally:
            writer.close()
    return json.loads(_kasa_xor(reply, decrypt=True))


def create_adapter(hass: HomeAssistant, entity_id: str, **kw) -> LightAdapter:
    """Choose the adapter from the entity's platform and device model."""
    entry = er.async_get(hass).async_get(entity_id)
    device = None
    if entry is not None and entry.device_id is not None:
        device = dr.async_get(hass).async_get(entry.device_id)
    if entry is None or device is None:
        return LightAdapter(hass, entity_id, **kw)
    if entry.platform == "zwave_js" and (device.manufacturer, device.model) in ZWAVE_ALLOWLIST:
        return ZoozAdapter(hass, entity_id, **kw)
    if (
        entry.platform == "tplink"
        and (device.model or "").startswith(KASA_MODEL_PREFIX)
        and entry.config_entry_id is not None
    ):
        return KasaAdapter(hass, entity_id, entry.config_entry_id, **kw)
    if entry.platform == "kasa_smart_dim":
        # Its entities set level with `set_brightness` only (never power) on a 1-100 scale.
        return LightAdapter(hass, entity_id, scale=KASA_SCALE, **kw)
    if entry.platform == "matter":
        return LightAdapter(hass, entity_id, scale=MATTER_SCALE, **kw)
    return LightAdapter(hass, entity_id, **kw)
