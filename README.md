# pandora-visibility
<a href="https://github.com/pandoramission/pandora-visibility/actions/workflows/python-package.yml"><img src="https://github.com/pandoramission/pandora-visibility/actions/workflows/python-package.yml/badge.svg" alt="Test status"/></a>

Tool for calculating the visibility of targets from Pandora

See the docs/ folder for an example notebook on using this software.

### Roll search
`Visibility.get_visibility(..., optimize_roll=True)` holds one roll about the boresight over the timesteps given. Every candidate roll is judged on an ordered list of criteria: solar power, the star trackers, the NIRDA trace keep-out and the radiator keep-out (`src/pandoravisibility/roll.py`). `roll_reactions` sets, per criterion, whether a failure loses the timestep ("drop", the default), counts but lowers the roll's quality ("warn"), or is not checked at all ("ignore"). Power and the star trackers are pass/fail. The trace and the radiator are also scored on how far they clear their keep-outs (`roll_weights`: trace 1.2, radiator 1.0): 0 at the keep-out, rising to 1 well clear of it, falling to -1 by how far a failure misses. The roll held is the one observing the most timesteps, each counted up to `roll_warn_tolerance` (default 5%) more for that quality, so the best trace and radiator are worth at most 5% of the time; ties go to more timesteps with both trackers clear, then more solar power. `Visibility.get_roll_table` returns the full judgement, roll by roll and timestep by timestep.

The radiator keep-out, `radiator_sun_min`, is the minimum angle between body +X, where the radiator sits, and the Sun. It defaults to 0 deg (off).

### NIRDA trace keep-out and the offline Gaia catalog
By default the roll search also judges each roll on where the NIRDA slitless traces of nearby stars land relative to the target's (`use_trace_sweep=True`, see `trace.keepout`). The rule, from the data reduction team, uses center-to-center detector offsets after the roll, at the worst roll within ±1° of the candidate. Neighbors up to 7.5 mag fainter in J and within 220 rows along the dispersion count, and a roll fails when one is closer across the dispersion than 15 columns (2 to 7.5 mag fainter), 20 columns (0 to 2 mag fainter) or the edge of the read-out window (brighter than the target). A neighbor's score rises from 0 at its limit to 1 twenty columns beyond it (twenty beyond the window edge for brighter neighbors), and a roll's score is the product over its neighbors; a failing roll scores below 0 by how far it misses. The limits are module constants at the top of `trace.py`.

The nearby stars come from a local copy of Gaia DR3 managed by [gaiaoffline](https://github.com/christinahedges/gaiaoffline), which is installed with this package but whose database (~30 GB) must be downloaded once, as described in its README (a precomputed copy is on Zenodo). Without the database, construct `Visibility` with `use_trace_sweep=False`.

`nirda_roi_x` and `nirda_roi_y` (default 80 x 256) set the read-out window: the flight ROI, with the target's pivot where it was measured on orbit; any other size centers the target's trace, keeping it within 225 columns of the right edge. `trace.robust_contamination` models the light neighbors put in the target's extraction aperture (worst spectral channel); it is reported for diagnostics but does not decide the roll. Every other model setting (roll-to-detector mapping, trace extent, aperture, line-spread function, roll uncertainty, catalog depth) is a module constant at the top of `trace.py` or `star_field.py`. `trace.plot_trace` draws the simulated subarray at a given roll.

### Simulated VISDA star field
`visda.plot_visible_field` draws what the visible camera (VISDA) would see in one uncoadded 0.2 s frame at a given roll: the Gaia stars from `star_field.query_visible_field` (same gaiaoffline catalog), in the VisSci detector frame, with a red box on the target and a blue box on the field center. The field size (default 1056 x 1056 px), the target's pixel, both box sizes and the BP magnitude limit (default 16) are keyword arguments. The camera model (pixel scale, roll-to-detector mapping, Gaia-to-counts photometry, PSF, noise and saturation) is a set of module constants at the top of `visda.py`, calibrated on VisSci data from orbit. Both docs notebooks end with these fields.

### Acknowledgements
This project incorporates code from [m4opt](https://github.com/m4opt/m4opt/), which is licensed under the BSD 3-Clause License.
