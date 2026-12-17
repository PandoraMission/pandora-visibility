"""Tests for Visibility.find_occultation_area and the occultation module."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body
from astropy.time import Time, TimeDelta

from pandoravisibility import Visibility, occultation

LINE1 = "1 67395U 80229J   26057.99991898  .00000000  00000-0  37770-3 0    03"
LINE2 = "2 67395  97.8009  58.3973 0006599 121.8878 132.9207 14.87804761    04"
TARGET = (192.0, 9.8)  # RA, Dec in degrees


@pytest.fixture(scope="module")
def times():
    """One day at 5-minute steps."""
    start = Time("2026-03-01T00:00:00", scale="utc")
    return start + TimeDelta(np.arange(0, 1440, 5) * u.min)


@pytest.fixture(scope="module")
def visibility():
    return Visibility(LINE1, LINE2)


@pytest.fixture(scope="module")
def area(visibility, times):
    return visibility.find_occultation_area(TARGET, times)


class TestGrid:
    def test_five_degree_grid(self):
        ra, dec = occultation.sky_grid(5.0)
        assert ra.shape == dec.shape == (36, 72)
        assert ra[0, 0] == 2.5 and ra[0, -1] == 357.5
        assert dec[0, 0] == -87.5 and dec[-1, 0] == 87.5

    def test_step_must_divide_180(self):
        with pytest.raises(ValueError):
            occultation.sky_grid(7.0)


def _area_from(score, step=5.0, threshold=0.9, sun_lost=None):
    ra, dec = occultation.sky_grid(step)
    return occultation.build_area(
        SkyCoord(0 * u.deg, 0 * u.deg),
        ra,
        dec,
        score,
        threshold,
        step,
        10,
        sun_lost=sun_lost,
    )


def _ring_area(ring):
    """Signed area of a closed RA/Dec ring in deg^2, positive counterclockwise."""
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])


class TestBuildArea:
    def test_polygon_around_a_box(self):
        ra, dec = occultation.sky_grid(5.0)
        score = np.where((abs(ra - 100) < 10) & (abs(dec - 20) < 5), 1.0, 0.1)
        result = _area_from(score)
        assert result.region.sum() == 4 * 2
        (ring,) = result.polygon
        np.testing.assert_array_equal(ring[0], ring[-1])
        assert ring[:, 0].min() == 90.0 and ring[:, 0].max() == 110.0
        assert ring[:, 1].min() == 15.0 and ring[:, 1].max() == 25.0
        assert _ring_area(ring) == pytest.approx(20 * 10)
        assert np.all(result.contains((ra[result.region], dec[result.region])))
        assert result.contains((91.0, 16.0)) and result.contains((109.0, 24.0))
        assert not result.contains((111.0, 20.0)) and not result.contains((100.0, 26.0))

    def test_region_wraps_through_ra_zero(self):
        ra, dec = occultation.sky_grid(5.0)
        d_ra = (ra + 180) % 360 - 180
        score = np.where((abs(d_ra) < 15) & (abs(dec) < 10), 1.0, 0.0)
        result = _area_from(score)
        assert result.region.sum() == 6 * 4
        (ring,) = result.polygon
        # RA is unwrapped, so the ring is one 30 deg wide piece.
        assert np.ptp(ring[:, 0]) == 30.0
        assert np.all(np.abs(np.diff(ring[:, 0])) <= 5.0)
        assert _ring_area(ring) == pytest.approx(30 * 20)
        assert result.contains((359.0, 0.0)) and result.contains((1.0, 0.0))
        assert not result.contains((16.0, 0.0))

    def test_hole_gets_its_own_ring(self):
        ra, dec = occultation.sky_grid(5.0)
        score = np.where((abs(ra - 100) < 15) & (abs(dec) < 15), 1.0, 0.0)
        score[(abs(ra - 100) < 5) & (abs(dec) < 5)] = 0.0
        result = _area_from(score)
        areas = sorted(_ring_area(ring) for ring in result.polygon)
        assert areas == pytest.approx([-10 * 10, 30 * 30])
        assert not result.contains((100.0, 0.0))

    def test_only_the_best_patch(self):
        ra, dec = occultation.sky_grid(5.0)
        score = np.zeros(ra.shape)
        score[(abs(ra - 50) < 5) & (abs(dec) < 5)] = 1.0
        score[(abs(ra - 250) < 5) & (abs(dec) < 5)] = 0.95
        result = _area_from(score)
        assert result.best.ra.deg == pytest.approx(47.5)
        assert result.best_score == 1.0
        assert np.all(abs(ra[result.region] - 50) < 5)
        assert not result.contains((250.0, 0.0))

    def test_sun_blocked_cells_are_left_out(self):
        ra, dec = occultation.sky_grid(5.0)
        box = (abs(ra - 100) < 10) & (abs(dec - 20) < 5)
        score = np.where(box, 0.95, 0.0)
        score[0, 0] = 1.0  # the best score, but the Sun blocks it sometimes
        sun_lost = np.zeros(ra.shape)
        sun_lost[0, 0] = 0.01
        edge = box & (ra > 105)
        sun_lost[edge] = 0.02
        result = _area_from(score, sun_lost=sun_lost)
        assert result.best_score == 0.95
        assert result.region.sum() == box.sum() - edge.sum()
        assert not np.any(result.region & (sun_lost > 0))
        assert not result.contains((107.5, 20.0))

    def test_nothing_visible(self):
        _ra, dec = occultation.sky_grid(5.0)
        result = _area_from(np.zeros(dec.shape))
        assert not result.region.any()
        assert result.polygon == []
        assert not result.contains((0.0, 0.0))
        assert not np.any(result.contains((np.arange(10.0), np.zeros(10))))
        assert not result.sun_lost.any()

    def test_polar_cap(self):
        _ra, dec = occultation.sky_grid(5.0)
        score = np.where(dec > 75, 1.0, 0.0)
        result = _area_from(score)
        assert result.region.sum() == 3 * 72
        # The cap's lower edge and the pole itself, each 360 deg around.
        assert sorted(np.ptp(ring[:, 0]) for ring in result.polygon) == [360, 360]
        assert {ring[0, 1] for ring in result.polygon} == {75.0, 90.0}
        assert result.contains((123.0, 85.0)) and not result.contains((0.0, 70.0))


class TestFindOccultationArea:
    def test_shapes_and_scores(self, area):
        assert area.score.shape == area.ra.shape == (36, 72)
        assert np.all((area.score >= 0) & (area.score <= 1))
        assert area.n_occulted > 0
        assert area.best_score == area.score[area.sun_lost <= 0].max()
        assert np.all(area.score[area.region] >= area.threshold * area.best_score)
        assert np.all((area.sun_lost >= 0) & (area.score + area.sun_lost <= 1))
        assert area.sun_lost.max() > 0
        assert not area.include_sun_blocked

    def test_polygon_matches_the_region(self, area):
        assert area.contains(area.best)
        np.testing.assert_array_equal(area.contains((area.ra, area.dec)), area.region)
        assert not np.any(area.region & (area.sun_lost > 0))
        assert len(area.polygon) >= 1

    def test_best_is_away_from_the_target(self, area):
        target = SkyCoord(TARGET[0] * u.deg, TARGET[1] * u.deg)
        assert area.best.separation(target) > 90 * u.deg
        # The target itself is blocked at every occulted step by definition.
        assert area.target.separation(target) < 1 * u.arcsec

    def test_skycoord_and_pair_agree(self, visibility, times, area):
        coord = SkyCoord(TARGET[0] * u.deg, TARGET[1] * u.deg)
        again = visibility.find_occultation_area(coord, times)
        np.testing.assert_array_equal(again.score, area.score)

    def test_stricter_limb_scores_lower(self, visibility, times, area):
        strict = visibility.find_occultation_area(
            TARGET, times, earthlimb_min=69 * u.deg
        )
        assert np.all(strict.score <= area.score + 1e-12)
        assert strict.score.sum() < area.score.sum()
        # The instance itself is untouched.
        assert visibility.use_dynamic_earthlimb

    def test_coarser_grid(self, visibility, times):
        result = visibility.find_occultation_area(TARGET, times, grid_step=10 * u.deg)
        assert result.score.shape == (18, 36)

    def test_target_never_occulted_raises(self, visibility, times):
        # The Sun's geocentric direction; in ICRS, centered on the solar
        # system barycenter, its direction would be meaningless.
        sun = get_body("sun", times[len(times) // 2])
        with pytest.raises(ValueError, match="never blocked"):
            visibility.find_occultation_area((sun.ra.deg, sun.dec.deg), times)

    def test_sun_blocked_target_with_include_sun_blocked(self, visibility, times):
        sun_blocked = (20.0, 0.0)  # within 91 deg of the Sun all day
        with pytest.raises(ValueError, match="include_sun_blocked"):
            visibility.find_occultation_area(sun_blocked, times)
        result = visibility.find_occultation_area(
            sun_blocked, times, include_sun_blocked=True
        )
        assert result.include_sun_blocked
        assert result.n_occulted > 0
        assert result.best_score > 0
        assert result.sun_lost.max() > 0

    def test_include_sun_blocked_counts_more_steps(self, visibility, times, area):
        wider = visibility.find_occultation_area(
            TARGET, times, include_sun_blocked=True
        )
        assert wider.n_occulted >= area.n_occulted

    @pytest.mark.parametrize(
        "kwargs",
        [{"threshold": 0.0}, {"threshold": 1.5}, {"grid_step": 7 * u.deg}],
    )
    def test_bad_options(self, visibility, times, kwargs):
        with pytest.raises(ValueError):
            visibility.find_occultation_area(TARGET, times, **kwargs)

    def test_grid_step_needs_units(self, visibility, times):
        with pytest.raises(TypeError):
            visibility.find_occultation_area(TARGET, times, grid_step=5)
