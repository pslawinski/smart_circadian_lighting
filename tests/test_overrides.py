"""Override engine (spec section 5, D2, D6–D8)."""

from datetime import UTC, datetime, timedelta

import pytest

from custom_components.smart_circadian_lighting.overrides import (
    Hold,
    OverrideEngine,
    Power,
    Preload,
    Report,
    SetLevel,
    Target,
    Verdict,
    judge,
)
from custom_components.smart_circadian_lighting.schedule import Period

T0 = datetime(2026, 6, 1, 19, 30, tzinfo=UTC)
MORNING, DAY, EVENING, NIGHT = Period.MORNING, Period.DAY, Period.EVENING, Period.NIGHT
TOL, THR = 3, 25  # Z-Wave tolerance, 10 % threshold ≈ 25/255


def on(b=None, k=None, mode="color_temp", effect=None):
    return Report(Power.ON, b, k, mode, effect)


OFF, OFFLINE = Report(Power.OFF), Report(Power.OFFLINE)


def at(minutes):
    return T0 + timedelta(minutes=minutes)


def engine(**kw):
    """An engine whose light is on at 200, with 200 last commanded during the day."""
    e = OverrideEngine(tolerance=TOL, threshold=THR, **kw)
    e.on_report(at(-10), OFF, Target(DAY, 200))
    e.on_report(at(-10), on(200), Target(DAY, 200))  # D2 turn-on
    e.on_tick(at(-1), on(200), Target(DAY, 200))
    return e


def test_judge_directions():
    """O5–O7: against past threshold = hard, ahead past threshold = soft, else track."""
    assert judge(100, 150, MORNING, THR) is Verdict.HARD
    assert judge(200, 150, MORNING, THR) is Verdict.SOFT
    assert judge(200, 150, EVENING, THR) is Verdict.HARD
    assert judge(100, 150, EVENING, THR) is Verdict.SOFT
    assert judge(170, 150, EVENING, THR) is Verdict.TRACK  # small
    assert judge(175, 150, EVENING, THR) is Verdict.TRACK  # exactly threshold is not "more"


def test_ramp_steps_with_fade_and_skip_small():
    """B4: a step per tick with a 60 s fade; steps within tolerance are skipped."""
    e = engine()
    assert e.on_tick(at(0), on(200), Target(EVENING, 190)) == [SetLevel(190, None, 60)]
    assert e.on_tick(at(1), on(190), Target(EVENING, 188)) == []
    assert e.on_tick(at(2), on(190), Target(EVENING, 180)) == [SetLevel(180, None, 60)]
    no_fade = engine(supports_transition=False)
    assert no_fade.on_tick(at(0), on(200), Target(EVENING, 190)) == [SetLevel(190, None, 0)]


def test_own_reports_are_not_overrides():
    """O1, O2: within tolerance of the command, or inside the fade (+10 s grace), is ours."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 150))
    for b in (200, 175, 152, 148):
        e.on_report(at(0.5), on(b), Target(EVENING, 150))
    e.on_report(at(1) + timedelta(seconds=9), on(198), Target(EVENING, 150))  # late report
    assert e.state.hold is None
    e.on_report(at(1) + timedelta(seconds=11), on(198), Target(EVENING, 150))
    assert e.state.hold is Hold.HARD  # grace over: brightening in the evening


def test_o1_or_bug_color_never_excuses_brightness():
    """O1 (legacy bug): a matching color does not make a brightness change ours, or vice versa."""
    e = engine()
    e.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e.on_report(at(2), on(100, 3000), Target(EVENING, 200, 3000))
    assert e.state.hold is Hold.SOFT and e.state.color_since is None
    e2 = engine()
    e2.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e2.on_report(at(2), on(200, 4000), Target(EVENING, 200, 3000))
    assert e2.state.hold is None and e2.state.color_since == at(2)


def test_o3_reported_value_is_judged():
    """O3: the engine judges the reported value as given; it asks for no poll."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    assert e.on_report(at(2), on(120), Target(EVENING, 195)) == []
    assert e.state.held == 120


def test_o4_overwrite_race_step_waits_for_judgment():
    """O4 (legacy bug): a change not yet reported through on_report is judged before a step."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    assert e.on_tick(at(3), on(100), Target(EVENING, 190)) == []  # soft hold, no step
    assert e.state.hold is Hold.SOFT and e.state.held == 100
    e2 = engine()
    e2.on_tick(at(0), on(200), Target(EVENING, 200))
    assert e2.on_tick(at(3), on(250), Target(EVENING, 190)) == []  # hard, no step
    assert e2.state.hold is Hold.HARD
    e3 = engine()
    e3.on_tick(at(0), on(200), Target(EVENING, 200))
    assert e3.on_tick(at(3), on(185), Target(EVENING, 190)) == [SetLevel(190, None, 60)]  # O7


def test_o5_hard_override_stops_brightness():
    """O5, O11: against the direction past threshold → hard; no brightness commands."""
    e = engine()
    e.on_tick(at(0), on(200), Target(MORNING, 150))
    e.on_report(at(2), on(100), Target(MORNING, 152))
    assert e.state.hold is Hold.HARD
    assert e.on_tick(at(3), on(100), Target(MORNING, 160)) == []


def test_o6_soft_hold_same_for_every_device():
    """O6: ahead past threshold → soft hold at the reported level, for bulbs and switches."""
    for kw in ({}, {"supports_preload": True}):
        e = engine(**kw)
        e.on_tick(at(0), on(200), Target(MORNING, 150))
        e.on_report(at(2), on(220), Target(MORNING, 152))
        assert (e.state.hold, e.state.held) == (Hold.SOFT, 220)


def test_o7_small_change_keeps_tracking():
    """O7: small, or in direction but behind target → next step continues the ramp."""
    e = engine()
    e.on_tick(at(0), on(200), Target(MORNING, 150))
    e.on_report(at(2), on(140), Target(MORNING, 152))  # small
    assert e.state.hold is None
    assert e.on_tick(at(3), on(140), Target(MORNING, 160)) == [SetLevel(160, None, 60)]


def test_o8_refine_soft_hold():
    """O8: each new report while held is judged again; O7 ends the hold (owner decision)."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(100), Target(EVENING, 195))
    e.on_report(at(3), on(80), Target(EVENING, 194))
    assert (e.state.hold, e.state.held) == (Hold.SOFT, 80)
    e.on_report(at(4), on(250), Target(EVENING, 193))
    assert e.state.hold is Hold.HARD
    e2 = engine()
    e2.on_tick(at(0), on(200), Target(EVENING, 200))
    e2.on_report(at(2), on(100), Target(EVENING, 195))
    e2.on_report(at(3), on(185), Target(EVENING, 194))  # within threshold
    assert e2.state.hold is None
    assert e2.on_tick(at(4), on(185), Target(EVENING, 193)) == [SetLevel(193, None, 60)]


def test_o9_steady_changes_left_alone():
    """O9, B5: in a steady period nothing is judged and no brightness is sent."""
    e = engine()
    e.on_report(at(-5), on(60), Target(DAY, 200))
    assert e.state.hold is None
    assert e.on_tick(at(-4), on(60), Target(DAY, 200)) == []


def test_o10_judged_at_ramp_start():
    """O10: dimmed at 17:00, evening ramp starts → soft hold; brightened at night → soft."""
    e = engine()
    e.on_report(at(-5), on(64), Target(DAY, 200))
    assert e.on_tick(at(0), on(64), Target(EVENING, 199)) == []
    assert (e.state.hold, e.state.held) == (Hold.SOFT, 64)
    n = OverrideEngine(tolerance=TOL, threshold=THR)
    n.on_report(at(0), OFF, Target(NIGHT, 30))
    n.on_report(at(0), on(30), Target(NIGHT, 30))
    n.on_tick(at(1), on(30), Target(NIGHT, 30))
    n.on_report(at(2), on(150), Target(NIGHT, 30))
    assert n.on_tick(at(3), on(150), Target(MORNING, 31)) == []
    assert n.state.hold is Hold.SOFT


def test_instant_switch_leaves_changed_lights_alone():
    """O10, B1 (owner decision): a zero-length ramp moves only lights matching the last command."""
    e = engine()
    assert e.on_tick(at(0), on(200), Target(NIGHT, 30)) == [SetLevel(30, None, 0)]
    e2 = engine()
    e2.on_report(at(-5), on(64), Target(DAY, 200))
    assert e2.on_tick(at(0), on(64), Target(NIGHT, 30)) == []
    assert e2.state.hold is None


def test_ramp_end_send_judges_first():
    """B5, O4: the send at ramp end judges with the ended ramp's direction, then no fade."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 40))
    assert e.on_tick(at(1), on(40), Target(NIGHT, 30)) == [SetLevel(30, None, 0)]
    e2 = engine()
    e2.on_tick(at(0), on(200), Target(EVENING, 40))
    e2.on_report(at(1), on(40), Target(EVENING, 40))
    assert e2.on_tick(at(3), on(200), Target(NIGHT, 30)) == []  # fade + grace over
    assert e2.state.hold is Hold.HARD


def test_ramp_end_send_to_a_light_that_never_moved():
    """B5, O2: a light still at its level from before the last command was not changed."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 40))
    assert e.on_tick(at(2), on(200), Target(NIGHT, 30)) == [SetLevel(30, None, 0)]
    assert e.state.hold is None


def test_o11_hard_clears_at_turn_off_back_to_schedule():
    """O11, O15, D2: hard override clears at turn-off; the next turn-on sets target, no fade."""
    e = engine(supports_preload=True)
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(255), Target(EVENING, 195))
    assert e.state.hold is Hold.HARD
    assert e.on_report(at(3), OFF, Target(EVENING, 194)) == [Preload(194)]
    assert e.state.hold is None
    assert e.on_report(at(4), on(194), Target(EVENING, 193)) == [SetLevel(193, None, 0)]


def test_o12_soft_hold_pins_preload_and_survives_off_on():
    """O12, D8: no commands while held; preload pinned to the held level; survives off/on."""
    e = engine(supports_preload=True)
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(100), Target(EVENING, 195))
    assert e.on_report(at(3), OFF, Target(EVENING, 194)) == [Preload(100)]
    assert e.on_tick(at(4), OFF, Target(EVENING, 190)) == [Preload(100)]
    assert e.on_report(at(5), on(100), Target(EVENING, 189)) == []
    assert e.state.hold is Hold.SOFT
    assert engine().on_report(at(0), OFF, Target(DAY, 200)) == []  # bulbs: no preload (D1)


def test_o13_color_and_brightness_independent():
    """O13, O19: color follows its schedule under a brightness hold, and vice versa."""
    e = engine()
    e.on_tick(at(0), on(200, 4000), Target(EVENING, 200, 4000))
    e.on_report(at(2), on(100, 4000), Target(EVENING, 195, 3900))
    assert e.on_tick(at(3), on(100, 4000), Target(EVENING, 190, 3800)) == [SetLevel(None, 3800, 60)]
    c = engine()
    c.on_tick(at(0), on(200, 4000), Target(EVENING, 200, 4000))
    c.on_report(at(2), on(200, mode="hs"), Target(EVENING, 195, 3900))
    assert c.on_tick(at(3), on(200, mode="hs"), Target(EVENING, 190, 3800)) == [
        SetLevel(190, None, 60)
    ]


def test_o14_soft_hold_clears_when_target_reaches_held():
    """O14: morning target ≥ held (evening ≤ held) clears the hold with no jump."""
    e = engine()
    e.on_tick(at(0), on(100), Target(MORNING, 100))
    e.on_report(at(2), on(160), Target(MORNING, 105))
    assert e.on_tick(at(3), on(160), Target(MORNING, 150)) == []
    assert e.on_tick(at(10), on(160), Target(MORNING, 161)) == [SetLevel(161, None, 60)]
    assert e.state.hold is None


def test_o14_after_long_off_preload_follows_target():
    """O14, O12: a hold caught up while off releases preload; turn-on is not judged hard."""
    e = engine(supports_preload=True)
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(100), Target(EVENING, 195))
    e.on_report(at(3), OFF, Target(EVENING, 194))
    assert e.on_tick(at(60), OFF, Target(EVENING, 90)) == [Preload(90)]
    assert e.state.hold is None


def test_o14_hold_released_after_on_is_not_misjudged():
    """O14: hold caught up while on but unticked (light off) is released, not turned hard."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(100), Target(EVENING, 195))
    e.on_report(at(3), OFF, Target(EVENING, 194))
    e.on_report(at(50), on(100), Target(EVENING, 60))  # bulb returns at its old level
    assert e.on_tick(at(51), on(100), Target(EVENING, 59)) == [SetLevel(59, None, 60)]
    assert e.state.hold is None


def test_o16_expire_at_clear_time_and_startup():
    """O16: overrides older than the clear time clear; a manual steady change is untouched."""
    e = engine()
    e.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e.on_report(at(2), on(100, mode="xy"), Target(EVENING, 195, 3000))
    cut = at(5)
    assert e.on_tick(at(3), on(100, mode="xy"), Target(EVENING, 190, 3000)) == []
    assert e.expire(cut, at(6), on(100, mode="xy"), Target(EVENING, 190, 2900)) == [
        SetLevel(190, 2900, 0)
    ]
    assert e.state.hold is None and e.state.color_since is None
    assert e.expire(at(1), at(7), on(100), Target(EVENING, 190)) == []  # newer than cutoff
    steady = engine()
    steady.on_report(at(-5), on(60), Target(DAY, 200))
    assert steady.expire(at(0), at(0), on(60), Target(DAY, 200)) == []


def test_o17_clear_button_and_force_update():
    """O17, Q4: clears every override and sets the target with no fade (preload when off)."""
    e = engine(supports_preload=True)
    e.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e.on_report(at(2), on(255, 6000), Target(EVENING, 195, 3000))
    assert e.state.hold is Hold.HARD and e.state.color_since
    assert e.clear(at(3), on(255, 6000), Target(EVENING, 190, 2900)) == [SetLevel(190, 2900, 0)]
    assert e.state.hold is None and e.state.color_since is None
    assert e.clear(at(4), OFF, Target(EVENING, 190)) == [Preload(190)]


def test_o18_disabled_detects_nothing():
    """O18: with overrides disabled the step proceeds over a person's change."""
    e = engine(disabled=True)
    e.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e.on_report(at(2), on(50, mode="hs"), Target(EVENING, 195, 3000))
    assert e.state.hold is None and e.state.color_since is None
    assert e.on_tick(at(3), on(50), Target(EVENING, 190, 2950)) == [SetLevel(190, 2950, 60)]


@pytest.mark.parametrize("report", [on(200, mode="rgb"), on(200, effect="colorloop")])
def test_o19_non_ct_mode_or_effect(report):
    """O19: switching to RGB/HS/XY or an effect is a color override; brightness-only after."""
    e = engine()
    e.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e.on_report(at(2), report, Target(EVENING, 195, 3000))
    assert e.state.color_since == at(2)


def test_o19_color_threshold():
    """O19: a CT change within the color threshold (or our fade) is not an override."""
    e = engine()
    e.on_tick(at(0), on(200, 4000), Target(EVENING, 200, 3000))
    e.on_report(at(0.5), on(200, 3500), Target(EVENING, 200, 3000))  # inside our fade
    e.on_report(at(5), on(200, 3250), Target(EVENING, 200, 3000))
    assert e.state.color_since is None
    e.on_report(at(6), on(200, 3400), Target(EVENING, 200, 3000))
    assert e.state.color_since == at(6)


def test_o20_color_override_clears_on_turn_off():
    """O20: color override clears on turn-off; the next turn-on sends color again."""
    e = engine()
    e.on_tick(at(0), on(200, 3000), Target(EVENING, 200, 3000))
    e.on_report(at(2), on(200, mode="hs"), Target(EVENING, 195, 3000))
    e.on_report(at(3), OFF, Target(EVENING, 194, 2950))
    assert e.state.color_since is None
    assert e.on_report(at(4), on(200, mode="hs"), Target(EVENING, 193, 2900)) == [
        SetLevel(193, 2900, 0)
    ]


def test_d6_offline_no_commands_state_kept():
    """D6: offline lights get no commands and keep their override state."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(100), Target(EVENING, 195))
    assert e.on_report(at(3), OFFLINE, Target(EVENING, 194)) == []
    assert e.on_tick(at(4), OFFLINE, Target(EVENING, 190)) == []
    assert e.clear(at(5), OFFLINE, Target(EVENING, 190)) == []
    assert e.state.hold is None  # cleared, but nothing sent


def test_d7_reconnect_matching_resyncs():
    """D7: back online at the last command (power restore) → resync to target, no fade."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(1), OFFLINE, Target(EVENING, 199))
    assert e.on_report(at(9), on(201), Target(EVENING, 180)) == [SetLevel(180, None, 0)]
    assert e.state.hold is None


def test_d7_reconnect_at_another_level_goes_to_target():
    """D7: a level the light did not have before it went offline is nobody's choice."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(1), OFFLINE, Target(EVENING, 199))
    assert e.on_report(at(9), on(90), Target(EVENING, 180)) == [SetLevel(180, None, 0)]
    assert e.state.hold is None


def test_d7_reconnect_unchanged_is_judged():
    """D7: a person's level that is still there is judged by O5–O10 (steady: left alone)."""
    e = engine()
    e.on_report(at(-0.5), on(90), Target(DAY, 200))
    e.on_report(at(1), OFFLINE, Target(EVENING, 199))
    assert e.on_report(at(9), on(90), Target(EVENING, 180)) == []
    assert (e.state.hold, e.state.held) == (Hold.SOFT, 90)
    s = engine()
    s.on_report(at(0), on(90), Target(DAY, 200))
    s.on_report(at(1), OFFLINE, Target(DAY, 200))
    assert s.on_report(at(9), on(90), Target(DAY, 200)) == []
    assert s.state.hold is None


def test_d7_reconnect_held_keeps_hold():
    """D7, O12: a held light reconnecting at its held level gets nothing."""
    e = engine()
    e.on_tick(at(0), on(200), Target(EVENING, 200))
    e.on_report(at(2), on(100), Target(EVENING, 195))
    e.on_report(at(3), OFFLINE, Target(EVENING, 194))
    assert e.on_report(at(9), on(100), Target(EVENING, 180)) == []
    assert e.state.hold is Hold.SOFT


def test_d8_off_lights_get_only_preload():
    """D8: off lights get no SetLevel; preload on turn-off and on every tick (adapter dedupes)."""
    e = engine(supports_preload=True)
    assert e.on_report(at(0), OFF, Target(EVENING, 199)) == [Preload(199)]
    assert e.on_tick(at(1), OFF, Target(EVENING, 190, 2900)) == [Preload(190)]


def test_d2_turn_on_sets_target_with_color():
    """D2: turn-on sets brightness and color to target with no fade."""
    e = engine()
    e.on_report(at(0), OFF, Target(EVENING, 199, 3000))
    assert e.on_report(at(1), on(200, 6500), Target(EVENING, 190, 2900)) == [SetLevel(190, 2900, 0)]
    assert e.on_report(at(1.1), on(200, 6500), Target(EVENING, 190, 2900)) == []  # late, ours


def test_steady_soft_hold_follows_person():
    """O8, O12: refining a soft hold during a steady period moves the held level."""
    e = engine(supports_preload=True)
    e.on_tick(at(0), on(200), Target(EVENING, 40))
    e.on_report(at(0.5), on(30), Target(EVENING, 40))
    e.on_tick(at(1), on(30), Target(EVENING, 38))
    e.on_tick(at(2), on(10), Target(NIGHT, 60))  # O4 at ramp end: 10 < 60 → soft hold
    assert (e.state.hold, e.state.held) == (Hold.SOFT, 10)
    e.on_report(at(10), on(20), Target(NIGHT, 60))
    assert e.state.held == 20
    assert e.on_report(at(11), OFF, Target(NIGHT, 60)) == [Preload(20)]
