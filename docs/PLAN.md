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
- 07 `overrides.py`: pure per-light `OverrideEngine` (O1–O20, D2, D6–D8); owner decided O8/O10 edge cases (in spec).
- 08 `controller.py`: `GroupController` per entry (listener, wall-clock timers, delayed store, startup expire, preload retry), P1–P4, N1, N2; e2e tests.

## Next

### 09 Config flow, migration, entities (S1–S5)
Options edit without re-creating; existing three groups load; entity IDs from S3 preserved.
Entities call `entry.runtime_data` (`GroupController`): `async_clear(eid|None)` (Clear/Force Update),
`set_overrides_disabled`, `async_set_enabled(eid, on)` (S4 switch), `target()`, `lights[eid].engine.state`.
`GroupConfig.from_entry` reads the legacy keys in `const.py`; color ramp times are read only from
`color_*_time` as `resolve_color_time` specs — map the legacy `color_*_type/fixed_time/sun_event/sun_offset`
keys there (S2). Options change → reload the entry. Test plugin still 0.13.375 (HA 2026.10.4); bump when a 2026.11 release exists.

### 10 Deploy and verify on the real house
Copy to `/Volumes/config`, owner restarts, watch one evening ramp. Then retire `kasa_smart_dim`.
