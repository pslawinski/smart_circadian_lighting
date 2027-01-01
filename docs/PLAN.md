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
- 09 Config/options flow (reload on save), entities on the lights' devices, legacy unique IDs kept (S1–S5).
- 11 Reliability: lost commands (D9), bulb color range (C9), HS220 preload (D4), expired-while-offline (D7), instant switch after restart (B1). Simulated lights only.
- 11b Owner decisions of 2026-12-31: chosen turn-on level (D2), reconnect at another level (D7), night changes reset at the clear time (O9/O16), dimmed lights join the morning ramp (O10). To check on hardware: what ZEN77s and the Matter bulbs report while turning on.

## Next

### 10 Deploy and verify on the real house
Copy to `/Volumes/config`, owner restarts, watch one evening ramp. Then retire `kasa_smart_dim`.
On first load each entry deletes registry entities it no longer makes (legacy per-light `light`,
test-cycle buttons, global brightness sensor); check nothing else referenced them. New per-light
`switch.<light>_circadian_control`. The dashboard's color card points at a nonexistent
`sensor.circadian_brightness_graph_01ke23pmqr…` (pre-existing); the real one is
`sensor.circadian_color_temp_graph_01m21y9sftkhfxj43wy9sc20gw`. Test plugin still 0.13.375.
Found 2026-12-03: ramp steps turned off HS220s back on (`set_dimmer_transition` powers on). Fixed
on branch `fix/kasa-set-brightness-never-power-on` (D4 owner decision); the live house still
uses `kasa_smart_dim` entities, patched locally to never send a transition. Retiring it moves
the first group to the real `tplink` entities.
The rewrite has been live since 2026-12-03 (1.0.1). Steps 11 and 11b were copied to the share on
2026-12-31 and loaded on 2027-01-01. Found that day: a bulb that had stopped reporting got a false
color override. Owner decision: only solid colors and effects are color overrides (O19); frozen
brightness is covered by O2 (`tests/test_frozen_lights.py`). All of it is release
1.1.0, merged to main 2027-01-01; the owner creates the release after one real evening ramp.
A simulated evening with the live groups and fake lights showed no false overrides. Known, minor:
if a ramp's last command is lost without an error, the light stays 2-3 % off until the next
command. Previous version and
saved state: `/Volumes/config/scl_backup_2026-12-31` (delete once a few evenings went well).

### 12 YAML config
Owner idea (2026-12-31): config in YAML, so agents can edit it and it survives changes. The loader
should also reject what the config flow accepts today: the same light in two groups, unknown
entity IDs, and color times that fall out of order on some days of the year (sun-relative).
