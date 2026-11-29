"""Constants for Smart Circadian Lighting (config keys as stored by existing groups, S2)."""

DOMAIN = "smart_circadian_lighting"

CONF_LIGHTS = "lights"
CONF_MORNING_START_TIME = "morning_start_time"
CONF_MORNING_END_TIME = "morning_end_time"
CONF_EVENING_START_TIME = "evening_start_time"
CONF_EVENING_END_TIME = "evening_end_time"
CONF_NIGHT_BRIGHTNESS = "night_brightness"  # percent
CONF_DAY_BRIGHTNESS = "day_brightness"  # percent
CONF_MANUAL_OVERRIDE_THRESHOLD = "manual_override_threshold"  # percent
CONF_COLOR_TEMP_MANUAL_OVERRIDE_THRESHOLD = "color_temp_manual_override_threshold"  # kelvin
CONF_MORNING_OVERRIDE_CLEAR_TIME = "morning_override_clear_time"
CONF_EVENING_OVERRIDE_CLEAR_TIME = "evening_override_clear_time"
CONF_COLOR_TEMP_ENABLED = "color_temp_enabled"
CONF_NIGHT_COLOR_TEMP_KELVIN = "night_color_temp_kelvin"
CONF_MIDDAY_COLOR_TEMP_KELVIN = "midday_color_temp_kelvin"
CONF_SUNRISE_SUNSET_COLOR_TEMP_KELVIN = "sunrise_sunset_color_temp_kelvin"
CONF_COLOR_CURVE_TYPE = "color_curve_type"
CONF_COLOR_MORNING_START_TIME = "color_morning_start_time"
CONF_COLOR_MORNING_END_TIME = "color_morning_end_time"
CONF_COLOR_EVENING_START_TIME = "color_evening_start_time"
CONF_COLOR_EVENING_END_TIME = "color_evening_end_time"

DEFAULTS = {
    CONF_MORNING_START_TIME: "05:15:00",
    CONF_MORNING_END_TIME: "06:00:00",
    CONF_EVENING_START_TIME: "20:00:00",
    CONF_EVENING_END_TIME: "21:30:00",
    CONF_NIGHT_BRIGHTNESS: 10,
    CONF_DAY_BRIGHTNESS: 100,
    CONF_MANUAL_OVERRIDE_THRESHOLD: 5,
    CONF_COLOR_TEMP_MANUAL_OVERRIDE_THRESHOLD: 300,
    CONF_MORNING_OVERRIDE_CLEAR_TIME: "08:00:00",
    CONF_EVENING_OVERRIDE_CLEAR_TIME: "02:00:00",
    CONF_COLOR_TEMP_ENABLED: False,
    CONF_NIGHT_COLOR_TEMP_KELVIN: 1800,
    CONF_MIDDAY_COLOR_TEMP_KELVIN: 5000,
    CONF_SUNRISE_SUNSET_COLOR_TEMP_KELVIN: 2700,
    CONF_COLOR_CURVE_TYPE: "cosine",
}

STORE_VERSION = 1
SAVE_DELAY = 2  # seconds (P2)

# Config flow form fields for one color ramp time; they are folded into `color_<p>_time` (S2).
COLOR_TIME_PREFIXES = ("morning_start", "morning_end", "evening_start", "evening_end")
COLOR_TIME_SYNC = "sync"
COLOR_TIME_FIXED = "fixed"
COLOR_TIME_SUNRISE = "sunrise"
COLOR_TIME_SUNSET = "sunset"

# Entity unique-ID suffixes (S3: unchanged from the legacy integration).
UID_OVERRIDE = "override_sensor"
UID_TARGET = "target_brightness"
UID_MODE = "circadian_mode"
UID_CLEAR = "clear_override"
UID_FORCE = "force_update"
UID_CONTROL = "circadian_control"  # new (S4)
UID_CLEAR_ALL = "clear_override_all"
UID_FORCE_ALL = "force_update_all"
UID_DISABLE = "disable_manual_overrides"
UID_BRIGHTNESS_GRAPH = "circadian_brightness_graph"
UID_COLOR_GRAPH = "circadian_color_temp_graph"
PLATFORMS = ("binary_sensor", "button", "sensor", "switch")
