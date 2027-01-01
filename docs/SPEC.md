# Smart Circadian Lighting — Specification

Status: **approved** (2026-11-28). This document is the source of truth for the rewrite.
Rule IDs (B1, O4, …) are stable; tests reference them. When a rule changes, edit it here first.

## 1. Purpose

Every light in the house follows one daily brightness rhythm — bright by day, dim at night,
slow ramps between — without anyone thinking about it, and backs off when a person makes a
deliberate choice.

### Goals
- G1 Lights come on already at the right level (no flash of full brightness at night).
- G2 Brightness follows the clock, not the sun.
- G3 Ramps are smooth: no visible steps.
- G4 Lights follow a person who is ahead of the schedule.
- G5 Lights back off when a person goes against the schedule.
- G6 No false overrides from the integration's own commands, rounding, power restores, or reconnects.
- G7 Color temperature (bulbs only) warms at night and follows the sun during the day.
- G8 Restarts and reloads change nothing.
- G9 Easy to run: groups editable in the UI, override state visible and clearable.
- G10 Light on the network: no extra polling; device config written only when it changes.

### Out of scope
Motion, presence, scenes, sun-based brightness, per-room profiles, a fast "test ramp" action
(ramps are verified by time-travel tests instead).

## 2. Terms

- **Group**: one config entry. A set of lights sharing one schedule. (Three exist today.)
- **Target**: the brightness/color temperature the schedule wants right now.
- **Ramp**: the morning or evening transition period. **Steady**: day or night.
- **Direction**: morning ramp goes up (brightening); evening ramp goes down (dimming).
- **Threshold**: `manual_override_threshold` (percent), converted to the 0–255 scale.
- **Color threshold**: per-group setting in kelvin (default 300 K) for color overrides (O19).
- **Tolerance**: the rounding error of a light's native scale (see D5).
- **Preload**: setting the level a switch will turn on at while it is off.
- **Soft hold**: the light keeps the person's level until the schedule catches up.
- **Hard override**: the light keeps the person's level until a clear event.
- **Color override**: the integration stops sending color to a bulb.

## 3. Brightness schedule

- B1 Four times per group: morning start, morning end, evening start, evening end. Fixed clock
  times. Any of them may cross midnight. The config flow rejects times that are not in cyclic
  order (morning start ≤ morning end ≤ evening start ≤ evening end ≤ next morning start).
  A zero-length ramp is allowed and means an instant switch.
- B2 Night (evening end → morning start): night brightness. Day (morning end → evening start):
  day brightness.
- B3 Morning ramp: linear from night to day brightness. Evening ramp: linear from day to night.
- B4 During a ramp, the integration sends a step every 60 s. Each step targets the schedule
  value 60 s ahead, with a 60 s fade if the light supports transitions. Steps smaller than the
  light's tolerance are skipped.
- B5 In steady periods the integration sends **no** periodic brightness commands. Brightness is
  sent only: at ramp start and end, when a light turns on (D2), when an override clears, and
  on Force Update.

## 4. Color temperature schedule (bulbs with color enabled)

Two clocks: the brightness ramps drive the warm/cool transitions; the sun drives the daytime curve.

- C1 Night: night color (default 1800 K).
- C2 Morning ramp: linear night color → sunrise/sunset color (default 2700 K). Times default to
  the brightness ramp ("sync") but can be fixed or sun-relative with an offset.
- C3 Evening ramp: linear sunrise/sunset color → night color.
- C4 Daytime sun curve runs only inside the day window (morning ramp end → evening ramp start):
  - effective sunrise = later of (sunrise, morning ramp end)
  - effective sunset = earlier of (sunset, evening ramp start)
  - effective sunrise → solar noon: sunrise/sunset color → midday color (default 5000 K)
  - solar noon → effective sunset: midday color → sunrise/sunset color
  - curve shape: cosine (eased) or linear, per group setting
- C5 Between the ramp and the effective sun time (when the sun is later/earlier than the ramp),
  hold at sunrise/sunset color.
- C6 If solar noon falls outside the day window, it is clamped into it.
- C7 Sun times are recalculated daily (and at startup/reload), never frozen.
- C8 Color is updated every 5 minutes during the day curve, color-only (no brightness in the
  command, so B5 holds). During color ramps it rides along with brightness steps.

- C9 The color asked of a bulb is kept within the range the bulb reports. (A 1800 K night on a
  bulb that stops at 2500 K was read back as a color override.)

Worked example (34.8° N, June: sunrise 05:35, solar noon 12:50, sunset 20:05; ramps
05:15–06:00 and 19:30–21:00): 06:00 → 2700 K, rises to 5000 K at 12:50, falls to 2700 K at
19:30, evening ramp to 1800 K by 21:00. (The legacy code held 2700 K all day here.)

## 5. Overrides

Override detection uses state reports from the light. A **report** is a state change in HA for
the light entity while it is on and online.

### Recognizing the integration's own changes
- O1 A report is ours if its brightness is within tolerance of the last commanded brightness.
  Brightness and color are judged **separately**: a matching color never excuses a brightness
  change, and vice versa.
- O2 While a fade is running, and for a 10 s grace period after it ends (late Z-Wave reports),
  a brightness between the fade's start and end (± tolerance) is ours.
  A reading (brightness or color temperature) that has not changed since the last command was
  sent is never a person's change, however long ago that was: the light has not followed, or has
  stopped reporting. Once it reports anything else, its old value counts as a change again.
- O3 The value in the report is the value judged. The integration never replaces it with a
  fresh poll and never forces a poll before a command.
- O4 Before sending a step, the integration compares the light's current reported state to what
  it expects. If they differ and the difference isn't ours, it judges that change first (O5–O8)
  and sends the step only if the result is "keep tracking" (O7). (Legacy bug: a step undid the person's change before it was judged.)

### During a ramp
- O5 **Against** the direction (dimming in the morning, brightening in the evening) and past the
  target by more than the threshold → **hard override**.
- O6 **Ahead** in the direction (brighter than target in the morning, dimmer than target in the
  evening) by more than the threshold → **soft hold** at the reported level. Same for every
  device type.
- O7 Any other change (small, or in direction but still behind the target) → keep tracking; the
  next step continues the ramp.
- O8 A person may refine a soft hold. Each new report is judged again by O5–O7 against the
  current target.
  A result of "keep tracking" ends the hold (owner, step 07). In a steady period a new report
  just moves the held level.

### During a steady period
- O9 Manual changes are left alone (B5 means nothing overwrites them). One made at night is
  remembered and undone at the next clear time (O16; owner, 2026-12-31).
- O10 At ramp start, a light's current level is judged against the ramp start target by O5/O6.
  Example: dimmed to 25 % at 17:00 → evening ramp starts at 19:30 → soft hold at 25 %.
  Brightened at 23:00 → morning ramp starts → soft hold.
  Exception (owner, 2026-12-31): a light below the morning ramp's start level joins the ramp
  instead of becoming a hard override. Dimming it during the ramp is still O5.
  A zero-length ramp is not judged: a light still at the last command gets the new level,
  anything else is left alone (owner, step 07).

### Behavior while overridden
- O11 Hard override: no brightness commands. It clears at turn-off (O15), so the light returns
  to schedule on the next turn-on.
- O12 Soft hold: no brightness commands. While off, preload (D8) is pinned to the held level.
  Survives off/on.
- O13 Color commands are unaffected by brightness overrides, and vice versa.

### Clearing
- O14 Soft hold clears when the target reaches the held level (morning: target ≥ held; evening:
  target ≤ held), and the light then tracks normally with no jump.
- O15 Hard override clears when the light is turned off.
- O16 All overrides clear at the next clear time. Two clear times per group (defaults 08:00 and
  02:00). An override older than the most recent clear time is expired (also checked at startup).
  The same goes for a night change (O9) and a chosen turn-on level (D2).
- O17 Clear Override button (per light and per group) clears immediately and sets the light to
  its target with no fade. Force Update does the same.
- O18 Group switch "Disable manual overrides": when on, no new overrides are detected.

### Color overrides
- O19 A bulb that switches into a color mode other than color temperature (RGB, HS, XY, effect),
  or whose color temperature changes by more than the color threshold and isn't ours (O1) →
  **color override**: no color commands. Brightness keeps following its own rules, sent as
  brightness-only so the color is kept.
- O20 Color override clears on turn-off, at clear time, or by button.

## 6. Devices

Each light is handled by an adapter chosen from the entity's platform and device model.

- D1 **Bulbs** (any light without preload: Matter, TP-Link KL125, template, others): no preload.
- D2 **Turn-on**: when a light turns on and is not held or overridden, set it to its target with
  no fade (brightness, plus color for color bulbs without a color override). For preloaded switches this is a no-op if the reported level already matches.
  Exception (owner, 2026-12-31): a light turned on **at a chosen level** keeps it until it is
  turned off or the next clear time (O16); during a ramp the level is judged by O5–O7. A level is
  chosen if it is not the level the light had before, the last command, the preload, or within the
  threshold of the target, and it has held still for 3 s (lights may report levels on the way up).
  Choosing exactly one of those levels looks like a plain turn-on and goes to target.
  So does a light's first turn-on in a group, when its level before is not known yet.
- D3 **Z-Wave Zooz ZEN77 and ZEN72** (allowlisted by manufacturer + model): preload via config parameter 18
  (1–99). Written only when the device-scale value changes, at most once per minute per light.
  Other Z-Wave models get no parameter writes unless added to the allowlist.
- D4 **Kasa HS220** (via HA's built-in TP-Link integration): preload by sending the raw
  `smartlife.iot.dimmer` / `set_brightness` command through TP-Link's existing device
  connection (from the entity's config entry). While off, this changes the level without turning
  it on; while on it changes the live level, which is why D8 limits preload to off.
  Owner decision (2026-12-03): an on HS220's level is also set with this command, never
  `light.turn_on`, and with no fade. HA's turn_on with a transition sends `set_dimmer_transition`,
  which powers the switch on, so a stale "on" state turned off lights back on.
  Uses TP-Link's real on/off state. No separate polling or discovery. Fallback if the private
  method disappears: send the legacy Kasa command to the host stored in the TP-Link entry.
  The preload and the live level are the same setting, so any time spent on makes the last
  preload stale: it is written again at turn-off (and after a restart) even if unchanged.
- D5 Tolerance is computed from the light's native scale (Z-Wave 0–99, Kasa 1–100, Matter 1–254, other bulbs 0–255)
  as the worst round-trip error to and from HA's 0–255 scale, not hard-coded.
- D6 Unavailable/unknown: the light is offline. Offline lights get no commands; override state
  is unchanged.
- D7 On reconnect: a level matching the last command (O1) is not an override; the light is
  resynced to target unless held or overridden. A light that comes back at another level than it
  last reported, or on after it was off, goes to target too (owner, 2026-12-31: a bulb's power-up
  level is nobody's choice; a change made while offline is lost). If it had a soft hold it gets the
  held level back; a hard override is left alone. A light that comes back unchanged at a level that
  isn't ours is judged by O5–O10. If an override was cleared while the light was offline
  (O16, O17), the light goes to target whatever level it reports.
- D8 Lights that are off get no `light.turn_on` commands (no ramp steps, no color updates).
  Preload is written only while the light is off: immediately when it turns off, then as the
  target changes (subject to D3's rate limit).
- D9 Lost commands. A command that fails, is cancelled, or gets no answer in 20 s is lost:
  - It never stops the group's timer, and other lights carry on (4 at a time per group).
  - It does not count as the last command (O1), and the level it left the light at is not an
    override.
  - It is retried after 30 s, doubling up to 15 min, until the light answers. The retry sends
    the current target, and nothing if a person has changed the light since.
  - The first loss is logged as a warning, repeats at debug level (N3).
  - A reload cancels commands in flight.

## 7. Persistence

- P1 Saved per group, per light: override kind (none/soft/hard), held level, color override,
  override timestamp, last commanded brightness/color, last reported brightness, time of an
  unjudged manual level (O9, D2), the reading at the last command if it has not changed since
  (O2), last preload value, circadian-active flag. Per group: the Disable Manual Overrides switch.
- P2 Saves are in-memory first and written with a short delay. Concurrent lights cannot overwrite
  each other.
- P3 Removing a light from a group deletes its saved state.
- P4 On load, expired overrides (O16) are cleared.

## 8. Configuration and entities

- S1 Settings are edited in the group's Configure dialog and apply on save without re-creating
  the group. Adding/removing lights adds/removes their entities.
- S2 Existing groups load unchanged: same config keys; legacy keys
  (`morning_start_brightness` etc.) are ignored.
- S3 Entity IDs referenced today must keep working:
  `button.smart_circadian_lighting_clear_manual_override_all_2`,
  `button.smart_circadian_lighting_force_circadian_update_all_2` (automations),
  `sensor.circadian_brightness_graph_<entry_id>` (dashboard). Keep unique IDs stable for all
  per-light entities.
- S4 Per light: override binary sensor (attributes: kind, held level, since), target brightness
  sensor, mode sensor, Clear Override and Force Update buttons, and a Circadian Control
  **switch** (replaces the legacy per-light `light` entity; its entity IDs change). When the
  switch is off the light gets no commands and override detection stops for it; when it turns
  back on the light is treated as a turn-on (D2) if it is on.
- S5 Per group: Disable Manual Overrides switch, Clear All and Force Update All buttons,
  brightness graph sensor, color graph sensor (color groups).

## 9. Non-functional

- N1 No forced polls (`homeassistant.update_entity`) anywhere.
- N2 All timers are wall-clock based (survive DST changes).
- N3 Debug logging per light; no log spam at info level.
- N4 Tests run against a real HA test instance (`pytest-homeassistant-custom-component`),
  drive real state changes, and assert the service calls lights receive. Each test names the
  rule IDs it covers.

## 10. Resolved questions

- Q1 Per-light control entity: a switch (S4). Nothing referenced the legacy light entity.
- Q2 Fast test ramp: dropped (out of scope); time-travel tests cover ramps, step 10 watches a
  real one.
- Q3 Z-Wave allowlist: ZEN77 (19 in the house) and ZEN72 (owner is adding some). Parameter 18 is
  the custom on-level on both. Checked in step 06 against the Z-Wave JS device files: range
  0–99, 0 meaning "previous brightness" (so writes use 1–99); a single tap uses it only when
  parameter 25 (single-tap upper paddle behavior) is 1. Other models are added only after the
  same check.
- Q4 Force Update clears overrides, same as Clear Override (O17).
