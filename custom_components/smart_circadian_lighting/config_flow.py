"""Config flow (stub; the real flow is step 09)."""

from homeassistant.config_entries import ConfigFlow

from .const import DOMAIN


class SmartCircadianConfigFlow(ConfigFlow, domain=DOMAIN):
    """Placeholder so HA can load config entries for this domain."""

    VERSION = 1
