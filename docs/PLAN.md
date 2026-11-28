# Rewrite plan

One step per session. Keep this file short: done steps collapse to one line.
Spec: `docs/SPEC.md`. Legacy code: branch `legacy`.

## Done
- 01 Spec, session rules, legacy branch/tag (branch and tag pushed once a GitHub login exists).

## Next

### 02 Spec review (owner + Claude, no code)
Owner marks up `docs/SPEC.md`; resolve section 10 (open questions). Read the whole spec this time.
Done when the spec status line says "approved".

### 03 Hotfix legacy settings save (optional, on branch `legacy`)
One line in `config_flow.py`, options step: `async_abort_entry_with_options(...)` →
`async_create_entry(data=...)`. Tag `legacy-fix-1`. Owner copies it to `/Volumes/config` and
restarts. Lets groups be edited while the rewrite happens.

### 04 Dev environment and skeleton
`uv` project on Python 3.13, `pytest-homeassistant-custom-component` matching HA 2026.11.
Delete the legacy tests. Minimal integration that loads one config entry in a real `hass`
fixture, plus one passing test. Fix CI so lint/test failures fail the build.

### 05 Schedule module (B1–B5, C1–C8)
Pure functions: brightness target, color target, ramp/steady mode, next ramp boundary.
No HA imports beyond `dt_util`/sun. Tests include the June worked example from the spec.
Legacy math to borrow: `circadian_logic.py` (`get_progress`, `get_transition_times`) and
`color_temp_logic.py` (`interpolate_temp`, `_parse_time`).

### 06 Device adapters (D1–D7)
Bulb, ZEN77 (parameter 18), Kasa HS220 (raw command through TP-Link's connection), tolerance
per scale. Tests fake only the service/device calls.

### 07 Override engine (O1–O20)
Pure per-light state machine: inputs are reports, ticks, clear events; outputs are commands.
Tests cover every O rule, including the legacy failures (O1 OR-bug, O4 overwrite race).

### 08 HA wiring and persistence (P1–P4, N1, N2)
Entities, timers, state listener, store. End-to-end tests through the real state machine.

### 09 Config flow, migration, entities (S1–S5)
Options edit without re-creating; existing three groups load; entity IDs from S3 preserved.

### 10 Deploy and verify on the real house
Copy to `/Volumes/config`, owner restarts, watch one evening ramp. Then retire `kasa_smart_dim`.
