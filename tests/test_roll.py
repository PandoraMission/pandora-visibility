"""Tests for the roll search module, ``pandoravisibility.roll``, and the radiator
keep-out it judges."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from pandoravisibility import Visibility, roll

LINE1 = "1 67395U 80229J   26057.99991898  .00000000  00000-0  37770-3 0    03"
LINE2 = "2 67395  97.8045 237.7476 0005389  58.8601 301.3159 14.88429171    08"
TARGET = SkyCoord(ra=79.17, dec=45.99, unit="deg")
TIMES = Time("2026-02-27T00:00:00") + np.arange(0, 180, 2) * u.min


def _table(passed, score, reaction="drop", boresight=None):
    """A hand-made RollTable with one per-sample criterion ``c``."""
    passed = np.asarray(passed, dtype=bool)
    n_rolls, n_samples = passed.shape
    criterion = roll.RollCriterion("c", False, 1.0, reaction, measure=None)
    return roll.RollTable(
        roll_degs=np.arange(n_rolls, dtype=float),
        sample_weights=np.ones(n_samples, int),
        boresight={"sun": np.ones(n_samples, bool) if boresight is None else boresight},
        criteria=[criterion],
        metric={"c": np.zeros(passed.shape)},
        passed={"c": passed},
        score={"c": np.asarray(score, dtype=float)},
        evaluated={"c": np.ones(n_rolls, bool)},
        tracker_ok=[np.zeros(passed.shape, bool)] * 2,
        solar=np.ones(passed.shape),
    )


# =====================================================================================
# Selection
# =====================================================================================
def _soft_table(visible, criteria, trackers=None, solar=None):
    """A RollTable whose boresight is clear and whose only "drop" criterion
    ``v`` (weight 0) passes where ``visible`` says; ``criteria`` maps a name
    to ``(reaction, passed, score, weight)``, each array (n_rolls,
    n_samples)."""
    visible = np.asarray(visible, dtype=bool)
    n_rolls, n_samples = visible.shape
    table = _table(visible, np.zeros(visible.shape))
    table.criteria = [roll.RollCriterion("v", False, 0.0, "drop", measure=None)]
    table.metric, table.passed, table.score = {}, {}, {}
    table.evaluated, table.shortfall = {}, {}
    rows = {"v": ("drop", visible, np.zeros(visible.shape), 0.0)}
    for name, (reaction, passed, score, weight) in {**rows, **criteria}.items():
        if name != "v":
            table.criteria.append(
                roll.RollCriterion(name, False, weight, reaction, measure=None)
            )
        table.passed[name] = np.asarray(passed, dtype=bool)
        table.score[name] = table.metric[name] = np.asarray(score, dtype=float)
        table.shortfall[name] = np.zeros(visible.shape)
        table.evaluated[name] = np.ones(n_rolls, bool)
    if trackers is not None:
        table.tracker_ok = [np.asarray(trackers, bool)] * 2
    if solar is not None:
        table.solar = np.asarray(solar, dtype=float)
    return table


def _rows(*rows, n=100):
    """(n_rolls, n) array, row k holding rows[k] in every sample."""
    return np.array([[value] * n for value in rows], dtype=float)


def _visible(*counts, n=100):
    return np.array([[1] * c + [0] * (n - c) for c in counts], dtype=bool)


def test_time_and_quality_trade_at_the_rate():
    """Roll 0 sees the most at the worst quality; roll 1 sees 3% less at the
    best; roll 2 10% less at the best. At a 5% rate roll 1 is worth the
    most; at 0 the longest wins; at 20% roll 1 still beats roll 2."""
    visible = _visible(100, 97, 90)
    score = _rows(-1.0, 1.0, 1.0)
    table = _soft_table(visible, {"r": ("warn", score >= 0, score, 1.0)})
    np.testing.assert_allclose(
        roll.roll_values(table, rate=0.05), [100, 97 * 1.05, 90 * 1.05]
    )
    assert roll.select_roll(table, rate=0.05) == 1
    assert roll.select_roll(table, rate=0.0) == 0
    assert roll.select_roll(table, rate=0.2) == 1


def test_a_small_quality_gain_is_not_worth_much_time():
    """Two rolls both missing the radiator: 8 of 195 minutes is not worth a
    0.45 deg smaller miss (score -0.35 against -0.345)."""
    visible = _visible(195, 187, n=200)
    score = _rows(-0.35, -0.345, n=200)
    table = _soft_table(visible, {"radiator": ("warn", score >= 0, score, 1.0)})
    assert roll.select_roll(table, rate=0.05) == 0


def test_trace_slightly_ahead_but_a_much_better_radiator_wins():
    """The trace weighs 1.2 to the radiator's 1: a small trace edge beats an
    equal radiator loss, a large radiator gain beats a small trace loss."""
    visible = np.ones((2, 10), bool)

    def pick(trace, radiator):
        criteria = {
            "trace": ("warn", np.ones((2, 10)), _rows(*trace, n=10), 1.2),
            "radiator": ("warn", np.ones((2, 10)), _rows(*radiator, n=10), 1.0),
        }
        return roll.select_roll(_soft_table(visible, criteria), rate=0.05)

    assert pick(trace=(0.9, 0.8), radiator=(0.1, 0.2)) == 0
    assert pick(trace=(1.0, 0.8), radiator=(0.1, 0.9)) == 1


def test_a_failing_drop_criterion_still_scores_where_visible():
    """A "drop" criterion removes its failing samples; where it passes, its
    margin still counts toward quality."""
    visible = np.ones((2, 10), bool)
    passed = np.ones((2, 10), bool)
    passed[0, :1] = False
    score = _rows(0.1, 0.9, n=10)
    table = _soft_table(visible, {"radiator": ("drop", passed, score, 1.0)})
    assert table.visible().sum(axis=1).tolist() == [9, 10]
    assert roll.select_roll(table, rate=0.05) == 1


def test_a_failing_pass_fail_warn_criterion_counts_as_the_worst_quality():
    """Power set to "warn" (weight 0): a roll failing it on half its time is
    worth less than one passing throughout, nothing else differing."""
    visible = np.ones((2, 10), bool)
    passed = np.ones((2, 10), bool)
    passed[0, :5] = False
    table = _soft_table(visible, {"power": ("warn", passed, np.zeros((2, 10)), 0.0)})
    assert table.visible().all()
    np.testing.assert_allclose(table.quality()[0], [-1] * 5 + [1] * 5)
    assert roll.select_roll(table, rate=0.05) == 1


def test_ties_go_to_duration_then_trackers_then_power_then_row():
    """With no scored criterion every roll is worth its duration; equal ones
    go to more samples with every tracker clear, then more power."""
    visible = _visible(10, 10, 10, 9, n=10)
    trackers = np.ones((4, 10), bool)
    trackers[0, :3] = False
    solar = np.full((4, 10), 0.8)
    solar[2] = 0.9
    table = _soft_table(visible, {}, trackers=trackers, solar=solar)
    assert roll.select_roll(table, rate=0.05) == 2
    table.solar = np.full((4, 10), 0.8)
    assert roll.select_roll(table, rate=0.05) == 1
    assert roll.select_roll(_soft_table(np.zeros((2, 3), bool), {})) is None


def test_reactions_and_relaxation_in_visible():
    """Only "drop" criteria and the boresight limit visibility."""
    boresight = np.array([True, True, False])
    drop = _table([[1, 0, 1]], [[1, 0, 1]], boresight=boresight)
    assert drop.visible().tolist() == [[True, False, False]]
    assert drop.visible(relax=["c"]).tolist() == [[True, True, False]]
    assert drop.visible(relax=["c", "boresight"]).tolist() == [[True, True, True]]
    warn = _table([[1, 0, 1]], [[1, 0, 1]], reaction="warn", boresight=boresight)
    assert warn.visible().tolist() == [[True, True, False]]


def test_quality_is_the_weighted_mean_of_scored_criteria():
    """Per-roll scores broadcast over the samples; weight-0 criteria only
    lower it where set to "warn" and failing; an unmeasured score is -1."""
    table = _table([[1, 1]], [[1.0, 0.0]])
    trace_ = roll.RollCriterion("trace", True, 3.0, "drop", measure=None)
    gate = roll.RollCriterion("gate", True, 0.0, "drop", measure=None)
    table.criteria = [trace_, gate] + table.criteria
    for name, value in (("trace", 0.5), ("gate", 1.0)):
        table.metric[name] = table.score[name] = np.array([value])
        table.passed[name] = np.array([False])
        table.evaluated[name] = np.array([True])
    np.testing.assert_allclose(table.quality(), [[(3 * 0.5 + 1.0) / 4, 1.5 / 4]])
    table.criteria[1] = roll.RollCriterion("gate", True, 0.0, "warn", measure=None)
    np.testing.assert_allclose(table.quality(), [[-1.0, -1.0]])
    table.criteria[1] = gate
    table.score["trace"] = np.array([np.nan])
    np.testing.assert_allclose(table.quality(), [[(-3 + 1.0) / 4, -3 / 4]])
    table.criteria = [gate]
    np.testing.assert_allclose(table.quality(), [[1.0, 1.0]])


# =====================================================================================
# Evaluation and search
# =====================================================================================
def test_best_roll_matches_get_visibility():
    """The module search is the one get_visibility(optimize_roll=True) runs."""
    vis = Visibility(LINE1, LINE2)
    expected = vis.get_visibility(
        TARGET, TIMES, optimize_roll=True, roll_step=5 * u.deg, min_power_frac=0.6
    )
    pre = vis._precompute(TIMES)
    target_b = vis._target_unit(TARGET, TIMES)
    result = roll.best_roll(
        vis,
        target_b[:, 0].copy(),
        pre,
        np.arange(0, 360, 5.0),
        target_b=target_b,
        min_power_frac=0.6,
        trace_field=vis._trace_field(TARGET, TIMES),
    )
    assert result["roll_deg"] == expected["roll_deg"][0]
    assert result["n_visible"] == expected["n_visible"]
    assert result["roll_score"] == expected["roll_score"][0]
    np.testing.assert_array_equal(result["visible"], expected["visible"])


def test_get_roll_table_contents_and_pruning(monkeypatch):
    """The table holds every criterion, a roll the power floor drops is never
    measured on the trace, and pruning does not change the pick."""
    vis = Visibility(LINE1, LINE2, radiator_sun_min=60 * u.deg)
    measured = []
    real = roll.trace.keepout

    def counting(roll_degs, *args):
        measured.append(len(roll_degs))
        return real(roll_degs, *args)

    monkeypatch.setattr(roll.trace, "keepout", counting)
    kwargs = dict(roll_step=10 * u.deg, min_power_frac=0.8)
    table = vis.get_roll_table(TARGET, TIMES, **kwargs)
    names = [criterion.name for criterion in table.criteria]
    assert names == ["power", "star_tracker", "trace", "radiator"]
    assert set(table.boresight) == {"moon", "sun", "earthlimb"}
    assert table.passed["radiator"].shape == (36, len(TIMES))
    alive = table.evaluated["trace"]
    assert measured == [alive.sum()]
    assert not alive[~table.passed["power"]].any()
    full = vis.get_roll_table(TARGET, TIMES, prune=False, **kwargs)
    assert full.evaluated["radiator"].all()
    for rate in (0.0, 0.05):
        assert roll.select_roll(full, rate=rate) == roll.select_roll(table, rate=rate)
    # Shortfalls: 0 where passing, how far the metric misses where failing
    for name in names:
        passed = full.passed[name]
        shortfall = full.shortfall[name]
        assert np.all(shortfall[passed] == 0) and np.all(shortfall[~passed] > 0)
    np.testing.assert_allclose(
        full.shortfall["radiator"],
        np.maximum(60 - full.metric["radiator"], 0),
    )
    # Pass/fail criteria carry no weight
    assert [c.weight for c in full.criteria] == [0.0, 0.0, 1.2, 1.0]
    # The radiator scores 0 at its keep-out, 1 at 180 deg, -1 at 0 deg
    angle = full.metric["radiator"]
    expected = np.where(angle >= 60, (angle - 60) / 120, (angle - 60) / 60)
    np.testing.assert_allclose(full.score["radiator"], expected)
    # A failing trace scores below 0 by its miss
    failing = ~full.passed["trace"] & full.evaluated["trace"]
    np.testing.assert_allclose(
        full.score["trace"][failing],
        np.maximum(full.metric["trace"][failing] / roll.trace.KEEPOUT_RAMP, -1),
    )
    # A second clear tracker scores; one, when one is required, does not;
    # none scores -1
    trackers = full.metric["star_tracker"]
    tracker_score = full.score["star_tracker"]
    assert np.all(tracker_score[trackers == 2] == 1)
    assert np.all(tracker_score[trackers == 1] == 0)
    assert np.all(tracker_score[trackers == 0] == -1)


def test_ignored_criteria_are_not_measured(monkeypatch):
    """An "ignore" criterion is left out of the table and never runs."""
    calls = []
    monkeypatch.setattr(
        roll.trace, "keepout", lambda *a: calls.append(1) or (np.ones(1), np.ones(1))
    )
    vis = Visibility(
        LINE1,
        LINE2,
        radiator_sun_min=60 * u.deg,
        roll_reactions={"trace": "ignore", "radiator": "ignore"},
    )
    table = vis.get_roll_table(TARGET, TIMES, roll_step=30 * u.deg)
    assert [c.name for c in table.criteria] == ["power", "star_tracker"]
    assert calls == []


def test_nothing_visible_still_holds_a_roll():
    """A power floor no roll reaches drops everything, yet a roll is held."""
    vis = Visibility(LINE1, LINE2)
    result = vis.get_visibility(
        TARGET, TIMES, optimize_roll=True, roll_step=10 * u.deg, min_power_frac=1.0
    )
    assert result["n_visible"] == 0
    assert np.isfinite(result["roll_deg"][0])
    assert np.isnan(result["roll_score"][0])


# =====================================================================================
# Radiator keep-out
# =====================================================================================
def test_radiator_keepout_in_roll_search():
    """With the keep-out dropping, no visible timestep violates it; with it
    warning, the search gives up at most roll_warn_tolerance of the time to
    keep the radiator clear for at least as long as without it."""
    kwargs = dict(optimize_roll=True, roll_step=2 * u.deg, min_power_frac=0.6)
    on = Visibility(LINE1, LINE2, radiator_sun_min=90 * u.deg)
    result = on.get_visibility(TARGET, TIMES, **kwargs)
    assert np.all(result["radiator_sun_angle"][result["visible"]] >= 90)

    off = Visibility(LINE1, LINE2).get_visibility(TARGET, TIMES, **kwargs)
    warn = Visibility(
        LINE1, LINE2, radiator_sun_min=90 * u.deg, roll_reactions={"radiator": "warn"}
    ).get_visibility(TARGET, TIMES, **kwargs)
    assert warn["n_visible"] >= off["n_visible"] / (1 + on.roll_warn_tolerance)

    def clear(result):
        return int(np.sum(result["visible"] & (result["radiator_sun_angle"] >= 90)))

    assert clear(warn) >= clear(off)


def test_radiator_keepout_at_fixed_roll_and_in_constraints():
    """A fixed roll violating the keep-out is not visible, the constraint
    breakdown agrees step for step, and "warn" leaves visibility alone."""
    on = Visibility(LINE1, LINE2, radiator_sun_min=60 * u.deg)
    off = Visibility(LINE1, LINE2)
    warn = Visibility(
        LINE1, LINE2, radiator_sun_min=60 * u.deg, roll_reactions={"radiator": "warn"}
    )
    for test_roll in (0 * u.deg, 180 * u.deg):
        result_on = on.get_visibility(TARGET, TIMES, roll=test_roll)
        result_off = off.get_visibility(TARGET, TIMES, roll=test_roll)
        radiator_ok = result_on["radiator_sun_angle"] >= 60
        np.testing.assert_array_equal(
            result_on["visible"], result_off["visible"] & radiator_ok
        )
        np.testing.assert_array_equal(
            warn.get_visibility(TARGET, TIMES, roll=test_roll)["visible"],
            result_off["visible"],
        )
        constraints = on.get_all_constraints(TARGET, TIMES, roll=test_roll)
        np.testing.assert_array_equal(constraints["radiator"], radiator_ok)
    np.testing.assert_allclose(
        on.get_visibility(TARGET, TIMES, roll=0 * u.deg)["radiator_sun_angle"],
        off.get_radiator_sun_angle(TARGET, TIMES, roll=0 * u.deg),
    )
    assert "radiator" not in off.get_all_constraints(TARGET, TIMES)
    assert "Radiator" in on.summary(TARGET, TIMES[0])


def test_sun_constrained_attitude_keeps_radiator_clear():
    """+Y = Sun x Z puts +X opposite the Sun's projection, so at least 90 deg."""
    vis = Visibility(LINE1, LINE2, radiator_sun_min=90 * u.deg)
    angle = vis.get_visibility(TARGET, TIMES)["radiator_sun_angle"]
    assert np.all(angle >= 90 - 1e-9)


def test_settings_validation():
    with pytest.raises(ValueError):
        Visibility(LINE1, LINE2, roll_warn_tolerance=-0.1)
    assert Visibility(LINE1, LINE2).roll_warn_tolerance == 0.05
    with pytest.raises(ValueError):
        Visibility(LINE1, LINE2, roll_reactions={"radiator": "keep"})
    with pytest.raises(TypeError):
        Visibility(LINE1, LINE2, radiator_sun_min=60)
    vis = Visibility(LINE1, LINE2, roll_weights={"radiator": 2.0})
    assert vis.roll_weights["radiator"] == 2.0
    assert vis.roll_weights["power"] == 0.0
    assert vis.roll_weights["trace"] == 1.2
    assert "radiator_sun" in repr(Visibility(LINE1, LINE2, radiator_sun_min=60 * u.deg))
