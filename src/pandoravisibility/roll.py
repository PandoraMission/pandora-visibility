"""Roll search: which single roll about the boresight to hold over a set of samples.

Everything that decides a roll lives here; ``visibility.py`` keeps the geometry
(attitude construction, keep-out separations, ephemerides) and calls
:func:`best_roll` from ``Visibility.get_visibility(optimize_roll=True)``.

Rolls are judged on an ordered list of criteria (:func:`roll_criteria`), most
important first: solar power, star trackers, NIRDA trace, radiator. Each gives
every roll, or every roll at every sample, a raw metric, a pass/fail verdict, a
score and a shortfall (how far a failure misses, 0 when passing). The score is
0 at the criterion's floor, rises to 1 above it (the trace stops rising
``trace.KEEPOUT_RAMP`` px past its keep-out, the radiator only with the Sun
straight behind it) and falls to -1 below it, in proportion to the miss.

A criterion's reaction says what a failure does: ``"drop"`` makes the failing
samples not visible (a hard limit); ``"warn"`` lets them count, the failure
lowering the roll's quality and the short-term scheduler logging the roll held;
``"ignore"`` leaves the criterion out: it is not measured at all.
:func:`evaluate_rolls` runs the criteria in order and stops evaluating a roll
once a ``"drop"`` criterion leaves it nothing visible, so expensive criteria
only run on rolls still in play. The result is a :class:`RollTable`.

Power and the star trackers are pass/fail (weight 0): they decide visibility
and nothing else. The trace and the radiator are scored (weights 1.2 and 1):
their weighted mean score is a sample's quality (:meth:`RollTable.quality`),
-1 where a pass/fail criterion set to ``"warn"`` fails. :func:`select_roll`
holds the roll with the most visible time, each sample counted ``1 + rate *
(quality + 1) / 2``: the best quality is worth ``rate`` of the time, a small
gain only a little. A caller with its own idea of a visible sample, such as the
short-term scheduler with its gap tolerances, edits the table's visibility and
selects again.

Adding a criterion is one measure function and one entry in
:func:`roll_criteria`.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from astropy import units as u

from . import trace

__all__ = [
    "REACTIONS",
    "RollCriterion",
    "RollTable",
    "roll_criteria",
    "evaluate_rolls",
    "roll_values",
    "select_roll",
    "best_roll",
]

REACTIONS = ("drop", "warn", "ignore")
# Samples per pass when building per-sample geometry. Each pass holds a few
# (n_rolls, 3, SAMPLE_CHUNK) float arrays, ~18 MB apiece at 1 deg steps, so a
# months-long call stays within memory.
SAMPLE_CHUNK = 2048


# =====================================================================================
# Criteria
# =====================================================================================
@dataclass(frozen=True)
class RollCriterion:
    """One thing a roll is judged on.

    Attributes
    ----------
    name : str
        Key of the criterion in a :class:`RollTable`.
    per_roll : bool
        True when the criterion has one value per roll (it does not change
        over the samples), False for one value per roll per sample.
    weight : float
        Relative weight in the quality score; 0 for a pass/fail criterion.
    reaction : str
        One of :data:`REACTIONS`.
    measure : callable
        ``measure(sweep, rows) -> (metric, passed, score, shortfall)`` for
        the roll rows given, each of shape (len(rows),) when ``per_roll``
        else (len(rows), n_samples). ``score`` is 0 at the threshold,
        rising to 1 above it and falling to -1 below it; ``shortfall`` is 0
        where passing, else how far the metric misses the threshold, in its
        units.
    """

    name: str
    per_roll: bool
    weight: float
    reaction: str
    measure: Callable


def roll_criteria(visibility, trace_field=None) -> list:
    """The active criteria for ``visibility``, most important first.

    Power is judged always, the star trackers when any tracker keep-out is
    active, the NIRDA trace when a ``trace_field`` is given, and the radiator
    when ``radiator_sun_min`` is above 0; a criterion whose reaction is
    ``"ignore"`` never is. Weights and reactions come from
    ``visibility.roll_weights`` and ``visibility.roll_reactions``.

    Parameters
    ----------
    visibility : Visibility
        Supplies the keep-outs, weights and reactions.
    trace_field : dict, optional
        Neighbor stars from ``star_field.query_field``; None leaves the trace
        out.

    Returns
    -------
    list of RollCriterion
    """
    active = [("power", True, _measure_power)]
    if visibility._st_constraint_active:
        active.append(("star_tracker", False, _measure_star_trackers))
    if trace_field is not None:
        active.append(("trace", True, _measure_trace))
    if visibility.radiator_sun_min > 0 * u.deg:
        active.append(("radiator", False, _measure_radiator))
    return [
        RollCriterion(
            name=name,
            per_roll=per_roll,
            weight=float(visibility.roll_weights.get(name, 0.0)),
            reaction=visibility.roll_reactions[name],
            measure=measure,
        )
        for name, per_roll, measure in active
        if visibility.roll_reactions[name] != "ignore"
    ]


class _Sweep:
    """The candidate rolls and the samples they are judged over.

    Holds what the measure functions share: the payload axes of every roll,
    the precomputed samples, and per-roll arrays the result reports (solar
    power and tracker verdicts), filled as criteria run.
    """

    def __init__(
        self, visibility, target_unit, pre, roll_degs, trace_field, min_power_frac
    ):
        self.visibility = visibility
        self.pre = pre
        self.roll_degs = roll_degs
        self.trace_field = trace_field
        self.min_power_frac = min_power_frac
        self.target_unit = target_unit
        self.n_samples = pre["zenith_unit"].shape[1]
        self.x_payload, self.y_payload = visibility._roll_attitude_batch(
            target_unit, np.deg2rad(roll_degs)
        )
        shape = (len(roll_degs), self.n_samples)
        self.solar = np.full(shape, np.nan)
        self.tracker_ok = [np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)]

    def chunks(self):
        """Sample slices of at most SAMPLE_CHUNK."""
        return [
            slice(start, start + SAMPLE_CHUNK)
            for start in range(0, self.n_samples, SAMPLE_CHUNK)
        ]

    def sun_cosine(self, axes):
        """(len(axes), n_samples) cosine between payload axes and the Sun.

        Summed over the components rather than matrix-multiplied, so the
        solar power, and every tie it breaks, stays bit-identical to earlier
        versions.
        """
        sun = self.pre["body_units"]["sun"]
        out = np.empty((len(axes), self.n_samples))
        for part in self.chunks():
            out[:, part] = np.sum(
                axes[:, :, np.newaxis] * sun[np.newaxis, :, part], axis=1
            )
        return np.clip(out, -1.0, 1.0)


def _measure_power(sweep, rows):
    """Mean solar array power over all samples, against ``min_power_frac``."""
    cos_sy = sweep.sun_cosine(sweep.y_payload[rows])
    solar = np.cos(np.pi / 2 - np.arccos(np.abs(cos_sy)))
    sweep.solar[rows] = solar
    mean_power = solar.mean(axis=1)
    floor = sweep.min_power_frac
    if floor is None:
        return (
            mean_power,
            np.ones(len(rows), dtype=bool),
            mean_power,
            np.zeros(len(rows)),
        )
    passed = mean_power >= floor
    shortfall = np.where(passed, 0.0, floor - mean_power)
    below = -np.clip(shortfall / floor, 0, 1) if floor > 0 else np.zeros(len(rows))
    if floor >= 1:
        return mean_power, passed, np.where(passed, 1.0, below), shortfall
    above = np.clip((mean_power - floor) / (1 - floor), 0, 1)
    return mean_power, passed, np.where(passed, above, below), shortfall


def _measure_star_trackers(sweep, rows):
    """Trackers clear of their keep-outs; pass/fail per ``st_required``.

    The metric is the number of constrained trackers passing. The score is
    0 with just the trackers required clear, rising to 1 with every
    constrained tracker clear, and -1 short of them; the shortfall is the
    trackers missing.
    """
    vis = sweep.visibility
    pre = sweep.pre
    x_rows, y_rows = sweep.x_payload[rows], sweep.y_payload[rows]
    per_tracker = [np.zeros((len(rows), sweep.n_samples), dtype=bool) for _ in (1, 2)]
    for part in sweep.chunks():
        n_part = len(range(sweep.n_samples)[part])
        z_col = np.tile(sweep.target_unit.reshape(3, 1), (1, n_part))
        body_units = {name: unit[:, part] for name, unit in pre["body_units"].items()}
        limb = np.asarray(pre["limb_angle_rad"])
        limb = limb[part] if limb.ndim else limb
        for tracker in (1, 2):
            per_tracker[tracker - 1][:, part] = _sweep_tracker(
                x_rows,
                y_rows,
                z_col,
                np.array(vis._get_star_tracker_body_xyz(tracker)),
                vis._st_checks_for(tracker),
                body_units,
                pre["zenith_unit"][:, part],
                limb,
            )
    for tracker in (1, 2):
        sweep.tracker_ok[tracker - 1][rows] = per_tracker[tracker - 1]
    passed = vis._combine_tracker_results(*per_tracker)
    constrained = vis._trackers_with_checks()
    n_passing = sum(per_tracker[tracker - 1].astype(int) for tracker in constrained)
    required = min(vis.st_required, len(constrained))
    spare = len(constrained) - required
    if spare > 0:
        score = np.where(passed, np.clip((n_passing - required) / spare, 0, 1), -1.0)
    else:
        score = np.where(passed, 1.0, -1.0)
    shortfall = np.where(passed, 0.0, np.maximum(required - n_passing, 1)).astype(float)
    return n_passing, passed, score, shortfall


def _sweep_tracker(
    x_payload, y_payload, z_col, st_body, checks, body_units, zenith_unit, limb_rad
):
    """One tracker's keep-out verdict for every roll at once.

    Parameters
    ----------
    x_payload, y_payload : np.ndarray
        (n_rolls, 3) payload axes from ``Visibility._roll_attitude_batch``.
    z_col : np.ndarray
        (3, n_samples) boresight direction, repeated over the samples.
    st_body : np.ndarray
        (3,) tracker boresight in body coordinates.
    checks : list
        Active checks from ``Visibility._st_checks_for``.
    body_units, zenith_unit, limb_rad
        Precomputed time-dependent quantities for the same samples.

    Returns
    -------
    np.ndarray
        (n_rolls, n_samples) bool, True where the tracker passes.
    """
    # (n_rolls, 3, n_samples)
    st_eci = (
        x_payload[:, :, np.newaxis] * st_body[0]
        + y_payload[:, :, np.newaxis] * st_body[1]
        + z_col[np.newaxis] * st_body[2]
    )
    st_eci = st_eci / np.linalg.norm(st_eci, axis=1, keepdims=True)

    ok = np.ones(st_eci.shape[::2], dtype=bool)  # (n_rolls, n_samples)
    for _, limit, key in checks:
        limit_deg = limit.to(u.deg).value
        if key == "sun_angle":
            dot = np.sum(st_eci * body_units["sun"][np.newaxis], axis=1)
            sep = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
        elif key == "moon_angle":
            dot = np.sum(st_eci * body_units["moon"][np.newaxis], axis=1)
            sep = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
        elif key == "earthlimb_angle":
            dot = np.sum(st_eci * zenith_unit[np.newaxis], axis=1)
            sep = np.rad2deg(np.arcsin(np.clip(dot, -1.0, 1.0)) + limb_rad)
        else:
            continue
        ok &= sep >= limit_deg
    return ok


def _measure_trace(sweep, rows):
    """NIRDA trace keep-out (``trace.keepout``): fails with a neighbor inside
    its keep-out at any roll within the roll uncertainty. The metric is the
    smallest margin to a keep-out, in pixels. A passing roll scores as
    ``trace.keepout`` does, 1 once every neighbor is ``trace.KEEPOUT_RAMP``
    px clear; a failing one scores its margin over that ramp, down to -1."""
    vis = sweep.visibility
    score, margin = trace.keepout(
        sweep.roll_degs[rows], sweep.trace_field, vis.nirda_roi_x, vis.nirda_roi_y
    )
    passed = margin >= 0
    below = np.maximum(np.where(passed, 0.0, margin) / trace.KEEPOUT_RAMP, -1.0)
    return margin, passed, np.where(passed, score, below), np.maximum(-margin, 0.0)


def _measure_radiator(sweep, rows):
    """Angle between body +X (the radiator) and the Sun, against
    ``radiator_sun_min``. The score rises from 0 at the keep-out to 1 with
    the Sun straight behind the radiator (180 deg) and falls to -1 with the
    Sun straight on it (0 deg)."""
    angle = np.rad2deg(np.arccos(sweep.sun_cosine(sweep.x_payload[rows])))
    limit = sweep.visibility.radiator_sun_min.to(u.deg).value
    passed = angle >= limit
    score = np.where(
        passed,
        (angle - limit) / max(180.0 - limit, 1e-9),
        (angle - limit) / max(limit, 1e-9),
    )
    return angle, passed, np.clip(score, -1, 1), np.maximum(limit - angle, 0.0)


# =====================================================================================
# Roll table
# =====================================================================================
@dataclass
class RollTable:
    """Every candidate roll judged on every criterion at every sample.

    Arrays indexed by roll have one row per entry of ``roll_degs``. A roll a
    ``"drop"`` criterion removed from play is not measured on the criteria
    after it: ``evaluated[name]`` is False there, its metric and score NaN
    and its verdict False.

    Attributes
    ----------
    roll_degs : np.ndarray
        (n_rolls,) candidate rolls, in degrees.
    sample_weights : np.ndarray
        (n_samples,) weight of each sample in a duration.
    boresight : dict
        Boresight keep-out name ("moon", "sun", "earthlimb", and "mars" or
        "jupiter" when active) to its (n_samples,) verdict. The boresight
        does not depend on roll.
    criteria : list of RollCriterion
        The criteria judged, most important first.
    metric, passed, score : dict
        Criterion name to its raw metric, verdict and score, (n_rolls,) for
        a per-roll criterion else (n_rolls, n_samples).
    evaluated : dict
        Criterion name to the (n_rolls,) rows it was measured at.
    tracker_ok : list of np.ndarray
        The two per-tracker verdicts, (n_rolls, n_samples) each; False where
        not measured or no tracker keep-out is active.
    solar : np.ndarray
        (n_rolls, n_samples) solar array power fraction.
    shortfall : dict or None
        Criterion name to how far it misses, shaped as ``metric`` (0 where
        passing, NaN where not measured). None, or a criterion missing,
        counts every failure as missing by 1.
    """

    roll_degs: np.ndarray
    sample_weights: np.ndarray
    boresight: dict
    criteria: list
    metric: dict
    passed: dict
    score: dict
    evaluated: dict
    tracker_ok: list
    solar: np.ndarray
    shortfall: dict | None = None

    @property
    def boresight_ok(self) -> np.ndarray:
        """(n_samples,) bool, every boresight keep-out passes."""
        return np.logical_and.reduce(list(self.boresight.values()))

    def per_sample(self, values, criterion, rows=None) -> np.ndarray:
        """(n_rows, n_samples) view of a criterion's per-roll or per-sample
        array at ``rows``; None (default) takes ``values`` whole."""
        values = np.asarray(values) if rows is None else np.asarray(values)[rows]
        if criterion.per_roll:
            return np.repeat(values[:, np.newaxis], len(self.sample_weights), axis=1)
        return values

    def visible(self, relax=()) -> np.ndarray:
        """(n_rolls, n_samples) bool: the boresight and every ``"drop"``
        criterion pass.

        Parameters
        ----------
        relax : collection of str, optional
            Criterion names, or "boresight", to leave out.
        """
        n_rolls, n_samples = len(self.roll_degs), len(self.sample_weights)
        visible = np.ones((n_rolls, n_samples), dtype=bool)
        if "boresight" not in relax:
            visible &= self.boresight_ok[np.newaxis, :]
        for criterion in self.criteria:
            if criterion.reaction != "drop" or criterion.name in relax:
                continue
            passed = self.passed[criterion.name]
            visible &= passed[:, np.newaxis] if criterion.per_roll else passed
            visible &= self.evaluated[criterion.name][:, np.newaxis]
        return visible

    def quality(self, rows=None) -> np.ndarray:
        """(n_rows, n_samples) quality in [-1, 1]: the weighted mean score
        of the weighted criteria, and -1 where a pass/fail (weight 0)
        criterion set to ``"warn"`` fails.

        1 everywhere it is not lowered when no criterion carries weight. A
        score not measured counts as -1.

        Parameters
        ----------
        rows : array-like of int, optional
            Roll rows to score; default every roll.
        """
        if rows is None:
            rows = np.arange(len(self.roll_degs))
        rows = np.asarray(rows)
        shape = (len(rows), len(self.sample_weights))
        total = np.zeros(shape)
        weight_sum = 0.0
        failing = np.zeros(shape, dtype=bool)
        for criterion in self.criteria:
            if criterion.reaction == "ignore":
                continue
            if criterion.weight > 0:
                score = np.nan_to_num(self.score[criterion.name][rows], nan=-1.0)
                total += criterion.weight * self.per_sample(score, criterion, None)
                weight_sum += criterion.weight
            elif criterion.reaction == "warn":
                passed = self.passed[criterion.name][rows]
                failing |= ~self.per_sample(passed, criterion, None)
        quality = total / weight_sum if weight_sum > 0 else np.ones(shape)
        return np.where(failing, -1.0, quality)


def evaluate_rolls(
    visibility,
    target_unit,
    pre,
    roll_degs,
    target_b=None,
    trace_field=None,
    min_power_frac=None,
    weights=None,
    prune=True,
) -> RollTable:
    """Judge every candidate roll on every active criterion.

    Parameters
    ----------
    visibility : Visibility
        Supplies the keep-outs, weights and reactions.
    target_unit : np.ndarray
        (3,) boresight direction, held fixed across the samples.
    pre : dict
        ``body_units``, ``zenith_unit`` and ``limb_angle_rad`` for the
        samples, as ``Visibility._precompute`` gives them.
    roll_degs : np.ndarray
        (n_rolls,) candidate rolls, in degrees.
    target_b : np.ndarray, optional
        (3, n_samples) per-sample boresight directions for the boresight
        keep-outs; default ``target_unit`` at every sample.
    trace_field : dict, optional
        Neighbor stars from ``star_field.query_field``; None skips the
        trace criterion.
    min_power_frac : float, optional
        Floor on a roll's mean solar power over the samples; None applies
        none.
    weights : np.ndarray, optional
        (n_samples,) weight of each sample in a duration, default 1. One
        group of samples is ranked strictly above another by giving each a
        weight larger than ``1 + rate`` times the other group's total in
        :func:`select_roll` (twice it always is).
    prune : bool, optional
        Stop measuring a roll once a ``"drop"`` criterion leaves it no
        visible sample (default). False measures every roll on every
        criterion.

    Returns
    -------
    RollTable
    """
    roll_degs = np.asarray(roll_degs, dtype=float)
    n_rolls = len(roll_degs)
    n_samples = pre["zenith_unit"].shape[1]
    if weights is None:
        weights = np.ones(n_samples, dtype=int)
    if target_b is None:
        target_b = target_unit[:, np.newaxis]
    boresight = visibility._boresight_checks(
        target_b, pre["body_units"], pre["zenith_unit"], pre["limb_angle_rad"]
    )
    sweep = _Sweep(visibility, target_unit, pre, roll_degs, trace_field, min_power_frac)
    criteria = roll_criteria(visibility, trace_field)

    # Rolls still in play, and where each could still be visible
    alive = np.ones(n_rolls, dtype=bool)
    usable = np.tile(np.logical_and.reduce(list(boresight.values())), (n_rolls, 1))
    metric, passed, score, shortfall, evaluated = {}, {}, {}, {}, {}
    for criterion in criteria:
        shape = (n_rolls,) if criterion.per_roll else (n_rolls, n_samples)
        metric[criterion.name] = np.full(shape, np.nan)
        passed[criterion.name] = np.zeros(shape, dtype=bool)
        score[criterion.name] = np.full(shape, np.nan)
        shortfall[criterion.name] = np.full(shape, np.nan)
        rows = np.flatnonzero(alive)
        if rows.size:
            values = criterion.measure(sweep, rows)
            metric[criterion.name][rows] = values[0]
            passed[criterion.name][rows] = values[1]
            score[criterion.name][rows] = values[2]
            shortfall[criterion.name][rows] = values[3]
        evaluated[criterion.name] = alive.copy()
        if prune and criterion.reaction == "drop":
            verdict = passed[criterion.name]
            usable &= verdict[:, np.newaxis] if criterion.per_roll else verdict
            alive &= usable.any(axis=1)

    return RollTable(
        roll_degs=roll_degs,
        sample_weights=np.asarray(weights),
        boresight=boresight,
        criteria=criteria,
        metric=metric,
        passed=passed,
        score=score,
        evaluated=evaluated,
        tracker_ok=sweep.tracker_ok,
        solar=sweep.solar,
        shortfall=shortfall,
    )


# =====================================================================================
# Selection
# =====================================================================================
def roll_values(table, visible=None, rate=0.0) -> np.ndarray:
    """(n_rolls,) what each roll is worth to :func:`select_roll`.

    Each visible sample counts its weight times ``1 + rate * (quality + 1)
    / 2`` (:meth:`RollTable.quality`): a roll of the best quality is worth
    ``1 + rate`` times its visible time, one of the worst its visible time.

    Parameters
    ----------
    table : RollTable
    visible : np.ndarray, optional
        (n_rolls, n_samples) bool; default ``table.visible()``.
    rate : float, optional
        Fraction of its time the best quality is worth over the worst.
    """
    if visible is None:
        visible = table.visible()
    counted = np.where(visible, table.sample_weights, 0).astype(float)
    if rate <= 0:
        return counted.sum(axis=1)
    worth = 1.0 + rate * (np.clip(table.quality(), -1, 1) + 1.0) / 2.0
    return (counted * worth).sum(axis=1)


def select_roll(table, visible=None, rate=0.0):
    """Row of the roll to hold: the one worth the most (:func:`roll_values`).

    Visible time and quality trade at ``rate``: with 0.05 a roll gives up
    at most 5% of its time for the best trace and radiator over the worst,
    and only a little for a small gain. Equal worth goes to the longer
    visible duration, then to more samples with every tracker clear, then
    to more mean solar power over the visible samples, then to the lower
    row; power and the trackers thus only break ties.

    Parameters
    ----------
    table : RollTable
    visible : np.ndarray, optional
        (n_rolls, n_samples) bool, which samples count as visible; default
        ``table.visible()``.
    rate : float, optional
        Fraction of its time the best quality is worth over the worst
        (``Visibility.roll_warn_tolerance``); 0 holds the longest visible
        roll.

    Returns
    -------
    int or None
        The row, or None when no roll has a visible sample of nonzero weight.
    """
    if visible is None:
        visible = table.visible()
    weights = table.sample_weights
    duration = visible @ weights
    if duration.max() <= 0:
        return None
    value = roll_values(table, visible, rate)
    # Values a rounding error apart tie
    value = np.round(value / value.max(), 12)
    trackers = (visible & table.tracker_ok[0] & table.tracker_ok[1]) @ weights
    counted = np.where(visible, weights, 0).astype(float)
    power = (np.nan_to_num(table.solar) * counted).sum(axis=1) / np.maximum(
        counted.sum(axis=1), 1e-12
    )
    rows = np.arange(len(table.roll_degs))
    # lexsort orders by its last key first
    order = np.lexsort((rows, -power, -trackers, -duration, -value))
    return int(order[0])


def _relaxation_steps(table) -> list:
    """Names to give up, cumulatively, when nothing is visible: least important
    criterion first, with the boresight given up just before the star trackers
    (or before power without them), so the fallback roll is the best for the
    trackers alone, then for power alone."""
    steps = []
    for criterion in reversed(table.criteria):
        if criterion.name in ("star_tracker", "power") and "boresight" not in steps:
            steps.append("boresight")
        steps.append(criterion.name)
    return steps


def best_roll(
    visibility,
    target_unit,
    pre,
    roll_degs,
    target_b=None,
    min_power_frac=None,
    weights=None,
    trace_field=None,
) -> dict:
    """Best single roll held over one set of precomputed samples.

    The search behind ``Visibility.get_visibility(optimize_roll=True)``:
    :func:`evaluate_rolls`, then :func:`select_roll` at the rate
    ``visibility.roll_warn_tolerance``. When no roll has a visible
    sample, every roll is measured on every criterion and criteria are given
    up one at a time (:func:`_relaxation_steps`) until some roll would be
    visible; that roll is held and reported with nothing visible. When even
    that fails, the best-lit roll is held, so an attitude is always returned.

    Parameters
    ----------
    visibility : Visibility
    target_unit, pre, roll_degs, target_b, min_power_frac, weights, trace_field
        As for :func:`evaluate_rolls`.

    Returns
    -------
    dict
        roll_deg : float in [-180, 180].
        n_visible : int, samples visible at that roll.
        visible, boresight_visible : (n_samples,) bool.
        n_st_pass : (n_samples,) int, constrained trackers passing where
            visible, else 0.
        solar_power_frac : (n_samples,) float, NaN where not visible.
        radiator_sun_angle : (n_samples,) float, body +X to Sun angle at that
            roll, in degrees.
        roll_score : float, quality (:meth:`RollTable.quality`) at that
            roll averaged over its visible samples (NaN with none visible).
        trace_score : float, trace score at that roll, below 0 when it
            fails the keep-out (NaN without a trace check).
        trace_ok : bool, whether that roll passes the trace keep-out (True
            without a trace check).
        trace_contamination : float, robust trace contamination at that
            roll (``trace.robust_contamination``), for diagnostics only
            (NaN without a trace check).
        trace_best_score, trace_best_roll_deg : float, the best trace score
            over the rolls the trace was measured at, and its roll in
            [-180, 180] (NaN without a trace check).
    """
    inputs = dict(
        target_b=target_b,
        trace_field=trace_field,
        min_power_frac=min_power_frac,
        weights=weights,
    )
    rate = getattr(visibility, "roll_warn_tolerance", 0.0)
    table = evaluate_rolls(visibility, target_unit, pre, roll_degs, **inputs)
    best = select_roll(table, rate=rate)
    if best is None:
        table = evaluate_rolls(
            visibility, target_unit, pre, roll_degs, prune=False, **inputs
        )
        # Nothing is visible whatever is held, so quality plays no part: the
        # roll that would see the most, then the tie-breaks
        relaxed = []
        for name in _relaxation_steps(table):
            relaxed.append(name)
            best = select_roll(table, table.visible(relaxed))
            if best is not None:
                break
        else:
            sweep = _Sweep(visibility, target_unit, pre, table.roll_degs, None, None)
            cos_sy = sweep.sun_cosine(sweep.y_payload)
            solar = np.cos(np.pi / 2 - np.arccos(np.abs(cos_sy)))
            best = int(np.argmax(solar.mean(axis=1)))

    visible = table.visible()[best]
    counted = np.where(visible, table.sample_weights, 0).astype(float)
    roll_score = (
        float((table.quality([best])[0] * counted).sum() / counted.sum())
        if counted.sum() > 0
        else np.nan
    )
    if "radiator" in table.metric:
        radiator_angle = table.metric["radiator"][best]
    else:
        sweep = _Sweep(
            visibility, target_unit, pre, table.roll_degs[[best]], None, None
        )
        radiator_angle = np.rad2deg(np.arccos(sweep.sun_cosine(sweep.x_payload)))[0]
    if "trace" in table.score:
        trace_scores = table.score["trace"]
        trace_score = float(trace_scores[best])
        trace_ok = bool(table.passed["trace"][best])
        trace_contamination = float(
            trace.robust_contamination(
                table.roll_degs[[best]],
                trace_field,
                visibility.nirda_roi_x,
                visibility.nirda_roi_y,
            )[0]
        )
        top = int(np.nanargmax(trace_scores))
        trace_best = float(trace_scores[top])
        trace_best_roll = float((table.roll_degs[top] + 180) % 360 - 180)
    else:
        trace_ok = True
        trace_score = trace_contamination = trace_best = trace_best_roll = np.nan
    passing = sum(
        table.tracker_ok[tracker - 1][best].astype(int)
        for tracker in visibility._trackers_with_checks()
    )
    return {
        "roll_deg": float((table.roll_degs[best] + 180) % 360 - 180),
        "n_visible": int(visible.sum()),
        "visible": visible,
        "boresight_visible": table.boresight_ok,
        "n_st_pass": np.where(visible, passing, 0),
        "solar_power_frac": np.where(visible, table.solar[best], np.nan),
        "radiator_sun_angle": radiator_angle,
        "roll_score": roll_score,
        "trace_score": trace_score,
        "trace_ok": trace_ok,
        "trace_contamination": trace_contamination,
        "trace_best_score": trace_best,
        "trace_best_roll_deg": trace_best_roll,
    }
