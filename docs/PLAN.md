# Rewrite plan

One step per session. Keep this file short: done steps collapse to one line.
Spec: `docs/SPEC.md`. Legacy code: branch `legacy`.

## Done
- 01 Spec, session rules, legacy branch/tag (pushed).
- 02 Spec review; spec approved.
- 03 Legacy options-save hotfix on `legacy`, tag `legacy-fix-1` (not tested against HA; owner deploys).
- 04 uv + Python 3.14, legacy tests/code removed from main, skeleton loads one entry, CI fails on lint/test.
- 05 `schedule.py`: pure brightness/color schedule (B1–B5, C1–C8), June example tested.
- 06 `devices.py`: adapters (D1–D6, D8), tolerance per scale (Matter 1–254); Q3 verified. Param 25 is set by the owner's commissioning script.

## Next

### 07 Override engine (O1–O20)
Pure per-light state machine: inputs are reports, ticks, clear events; outputs are commands.
Tests cover every O rule, including the legacy failures (O1 OR-bug, O4 overwrite race).
Use `devices.py`: `adapter.matches(reported, commanded)` is O1/D7 (tolerance in 0–255); `async_set_level` / `async_preload` return False when skipped (off, offline, rate limit), so retry preload on the next target change. D7 resync logic belongs here.

### 08 HA wiring and persistence (P1–P4, N1, N2)
Entities, timers, state listener, store. End-to-end tests through the real state machine.
Use `schedule.py`: brightness is 0–255; build `ColorSettings(...).for_day(cycle, sun_times_for(hass, day))`
daily (C7); `sun_times_for` returns None on polar days; left unhandled by owner decision (never polar at the house). Timers: `next_boundary`, 60 s
`step_target` in ramps, 5 min while `in_sun_curve`.
Test plugin is 0.13.375 (pins HA 2026.10.4); bump in `pyproject.toml` once a 2026.11 release exists.

### 09 Config flow, migration, entities (S1–S5)
Options edit without re-creating; existing three groups load; entity IDs from S3 preserved.

### 10 Deploy and verify on the real house
Copy to `/Volumes/config`, owner restarts, watch one evening ramp. Then retire `kasa_smart_dim`.
