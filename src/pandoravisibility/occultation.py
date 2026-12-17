"""Where on the sky to look for an occultation target.

The Earth blocks most primary targets for part of every orbit. An occultation
target fills those gaps, so it must be visible while the primary is
Earth-occulted. ``Visibility.find_occultation_area`` scores a coarse RA/Dec
grid on that and returns an :class:`OccultationArea`: the scores, the patch
of best cells and the polygon outlining it.

The region is made of whole grid cells and the polygon follows their edges,
so it is exact on the grid: ``contains`` asks which cell a direction is in.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

__all__ = ["OccultationArea", "build_area", "sky_grid"]


def sky_grid(step_deg):
    """Cell centers of an RA/Dec grid with cells *step_deg* on a side.

    Parameters
    ----------
    step_deg : float
        Cell size in degrees; 180 must be a whole multiple of it.

    Returns
    -------
    ra, dec : np.ndarray
        Cell-center RA and Dec in degrees, each (n_dec, n_ra), RA along
        axis 1 from 0 deg and Dec along axis 0 from the south pole.
    """
    n_dec = round(180.0 / step_deg)
    if n_dec < 1 or not np.isclose(n_dec * step_deg, 180.0):
        raise ValueError(f"180 deg must be a whole multiple of grid_step ({step_deg})")
    ra = (np.arange(2 * n_dec) + 0.5) * step_deg
    dec = -90.0 + (np.arange(n_dec) + 0.5) * step_deg
    return np.meshgrid(ra, dec)


def unit_vectors(ra_deg, dec_deg):
    """(3, N) unit vectors for RA/Dec arrays in degrees."""
    ra = np.deg2rad(np.ravel(ra_deg))
    dec = np.deg2rad(np.ravel(dec_deg))
    return np.vstack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def _connected(mask, seed):
    """Cells of *mask* connected to *seed*, side by side.

    RA wraps around, and the cells of a pole row touch the one opposite them
    in RA across the pole.
    """
    n_dec, n_ra = mask.shape
    found = np.zeros_like(mask)
    found[seed] = True
    queue = deque([seed])
    while queue:
        j, i = queue.popleft()
        neighbors = [(j, (i - 1) % n_ra), (j, (i + 1) % n_ra)]
        for jj in (j - 1, j + 1):
            if 0 <= jj < n_dec:
                neighbors.append((jj, i))
        if j in (0, n_dec - 1):
            neighbors.append((j, (i + n_ra // 2) % n_ra))
        for cell in neighbors:
            if mask[cell] and not found[cell]:
                found[cell] = True
                queue.append(cell)
    return found


def _outline(region, step_deg):
    """Closed rings of RA/Dec vertices (deg) along the edges of *region*.

    Each cell side between a region cell and a cell outside it (or the edge
    of the grid at a pole) is an edge, directed so the region is on its left
    with RA to the right and Dec up. Edges are chained into rings: the outer
    boundary, plus one per hole. A ring's RA is unwrapped, so it stays
    continuous across 0/360 deg; one around a pole spans 360 deg. Every grid
    corner on the boundary is a vertex, so no side is longer than one cell.
    """
    n_dec, n_ra = region.shape

    def inside(j, i):
        return 0 <= j < n_dec and region[j, i % n_ra]

    edges = {}

    def add(start, end):
        key = (start[0] % n_ra, start[1])
        edges.setdefault(key, []).append((end[0] % n_ra, end[1]))

    for j, i in zip(*np.nonzero(region)):
        if not inside(j - 1, i):
            add((i, j), (i + 1, j))
        if not inside(j, i + 1):
            add((i + 1, j), (i + 1, j + 1))
        if not inside(j + 1, i):
            add((i + 1, j + 1), (i, j + 1))
        if not inside(j, i - 1):
            add((i, j + 1), (i, j))

    rings = []
    while edges:
        start = next(iter(edges))
        current, unwrapped = start, start[0]
        ring = [(unwrapped, start[1])]
        while True:
            ends = edges[current]
            end = ends.pop()
            if not ends:
                del edges[current]
            # Columns step by -1, 0 or +1, also across the 0/360 seam.
            unwrapped += (end[0] - current[0] + n_ra // 2) % n_ra - n_ra // 2
            ring.append((unwrapped, end[1]))
            current = end
            if current == start:
                break
        vertices = np.array(ring, dtype=float) * step_deg
        vertices[:, 1] -= 90.0
        rings.append(vertices)
    return rings


@dataclass(frozen=True)
class OccultationArea:
    """Sky region for an occultation target, from ``find_occultation_area``.

    Attributes
    ----------
    target : SkyCoord
        The primary target.
    ra, dec : np.ndarray
        Grid cell centers in degrees, (n_dec, n_ra).
    score : np.ndarray
        Per cell, the fraction of the primary's Earth-occulted time steps at
        which the cell center clears the boresight keep-outs.
    sun_lost : np.ndarray
        Per cell, the fraction of those steps at which the cell center clears
        every boresight keep-out but the Sun's: visibility the Sun takes away.
    region : np.ndarray
        Bool per cell: the cells the Sun keep-out never blocks at those steps
        that score at least ``threshold`` times ``best_score``, connected to
        the best of them. Empty when no such cell scores above 0.
    polygon : list of np.ndarray
        The region's outline as closed rings of (RA, Dec) vertices in
        degrees, each (N, 2): the outer boundary and one ring per hole. RA is
        unwrapped (it can run below 0 or above 360 deg) so a ring stays
        continuous. Empty with the region.
    best : SkyCoord
        The best-scoring cell center the Sun never blocks.
    best_score : float
        Its score.
    threshold : float
        Fraction of ``best_score`` a cell needs to join the region.
    n_occulted : int
        Number of time steps the primary was Earth-occulted, which the scores
        are fractions of.
    include_sun_blocked : bool
        Whether those steps include ones the Sun keep-out blocked the primary
        at too.
    """

    target: SkyCoord
    ra: np.ndarray
    dec: np.ndarray
    score: np.ndarray
    sun_lost: np.ndarray
    region: np.ndarray
    polygon: list
    best: SkyCoord
    best_score: float
    threshold: float
    n_occulted: int
    include_sun_blocked: bool = False

    def contains(self, coord):
        """Whether *coord* falls inside the region (the polygon).

        Parameters
        ----------
        coord : SkyCoord or (ra, dec)
            Direction(s); a pair is read as degrees.

        Returns
        -------
        bool or np.ndarray
            Same shape as *coord*.
        """
        coord = as_skycoord(coord)
        n_dec, n_ra = self.region.shape
        step = 180.0 / n_dec
        i = np.floor(coord.ra.wrap_at(360 * u.deg).deg / step).astype(int) % n_ra
        j = np.clip(np.floor((coord.dec.deg + 90.0) / step).astype(int), 0, n_dec - 1)
        inside = self.region[j, i]
        return bool(inside) if np.ndim(inside) == 0 else inside


def as_skycoord(radec):
    """A SkyCoord in ICRS from a SkyCoord or an (ra, dec) pair in degrees."""
    if isinstance(radec, SkyCoord):
        return radec.icrs
    ra, dec = radec
    return SkyCoord(u.Quantity(ra, u.deg), u.Quantity(dec, u.deg), frame="icrs")


def build_area(
    target,
    ra,
    dec,
    score,
    threshold,
    step_deg,
    n_occulted,
    sun_lost=None,
    include_sun_blocked=False,
):
    """Assemble an :class:`OccultationArea` from a scored grid.

    Parameters
    ----------
    target : SkyCoord
        The primary target.
    ra, dec : np.ndarray
        Grid cell centers from :func:`sky_grid`.
    score : np.ndarray
        Per-cell score, same shape.
    threshold : float
        Fraction of the best score a cell needs to join the region.
    step_deg : float
        Grid cell size in degrees.
    n_occulted : int
        Number of Earth-occulted time steps behind the scores.
    sun_lost : np.ndarray, optional
        Per-cell fraction lost to the Sun keep-out alone; zeros if omitted.
        Cells above 0 are kept out of the region.
    include_sun_blocked : bool
        Whether the steps include ones the Sun blocked the primary at too.
    """
    sun_lost = np.zeros_like(score) if sun_lost is None else sun_lost
    sun_free = sun_lost <= 0
    candidates = np.where(sun_free, score, -1.0)
    seed = np.unravel_index(int(np.argmax(candidates)), score.shape)
    best_score = float(max(candidates[seed], 0.0))
    if best_score > 0:
        region = _connected(sun_free & (score >= threshold * best_score), seed)
    else:
        region = np.zeros(score.shape, dtype=bool)
    return OccultationArea(
        target=target,
        ra=ra,
        dec=dec,
        score=score,
        sun_lost=sun_lost,
        region=region,
        polygon=_outline(region, step_deg),
        best=SkyCoord(ra[seed] * u.deg, dec[seed] * u.deg, frame="icrs"),
        best_score=best_score,
        threshold=threshold,
        n_occulted=n_occulted,
        include_sun_blocked=include_sun_blocked,
    )
