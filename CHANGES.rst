=========
Changelog
=========

1.0.0 (unreleased)
==================

The first release on PyPI.

Requirements and packaging
--------------------------

- Python 3.11 or later (was 3.9).
- Minimum versions: numpy 1.24, scipy 1.10, astropy 5.3 and matplotlib 3.7.
  CI now has a job that tests these versions on Python 3.11, beside the
  latest versions on Python 3.11 to 3.14.
- ``pandas``, ``joblib`` and ``h5py`` are no longer dependencies. Nothing
  used ``h5py``; the joblib cache in ``flystar.parallax`` had been disabled,
  and the one pandas call is now done with numpy.
- Removed the unused modules ``flystar.template``, ``flystar.examples``,
  ``flystar.align_old_functions`` and ``flystar.stitch_method2``.

Gaia and the absolute frame
---------------------------

- New module ``flystar.projection``: projections between ICRS and a plane of
  offsets about a projection center, the Jacobian that rotates proper motions
  and their errors into that plane, propagation on the sky, and the Gaia
  bright-star proper-motion correction.
- ``analysis.prepare_gaia_for_flystar`` and ``analysis.project_gaia`` take
  ``projection``. The default, ``'gnomonic'``, is a true tangent plane (FITS
  ``TAN``), with proper motions and errors rotated into the plane and errors
  that use Gaia's correlations. ``'flat'`` is a scaled equirectangular
  projection. **This changes the default output**: before 1.0 these functions
  copied proper motions into the plane unrotated. That code path is kept bit
  for bit as ``projection='flat_legacy'``, which is deprecated and raises a
  ``DeprecationWarning``; it will be removed in a future release.
- Both functions take ``correct_bright_pm`` to apply the Gaia bright-star
  proper-motion correction, and record the frame in the table's ``meta``
  (``projection``, ``proj_ra0``, ``proj_dec0``, ``frame``, ``parallax_ref``,
  ``data_release``, ``ref_epoch``, ``bright_pm_corrected``). The center may
  be a ``SkyCoord``, degrees or sexagesimal strings.
- New ``analysis.startable_to_radec`` converts an aligned table back to ICRS
  ``ra``, ``dec``, ``pmra``, ``pmdec`` and ``parallax`` with errors, in Gaia's
  column names and units. See "Getting to an absolute frame" in the alignment
  docs.

API changes to ``MosaicSelfRef`` and ``MosaicToRef``
----------------------------------------------------

- ``dr_tol`` is now a required argument, given before the optional ones.
  Matching is a radius search, so there is no meaningful default: the old
  ``dr_tol=[1.0]`` silently applied a one-unit radius in whatever units the
  reference frame happened to use.
- The ``iters`` argument is gone. It had never been read -- the iteration
  count has always come from the length of ``dr_tol`` -- so calls that passed
  a disagreeing ``iters`` were already running the ``dr_tol`` schedule. Drop
  it from the call.
- The number of iterations is now the length of the longest schedule given:
  ``dr_tol``, ``dm_tol``, ``outlier_tol`` or ``trans_args``. Any of them may
  be a single value, broadcast to that length, so ``dr_tol=0.5,
  dm_tol=[1.0, 0.5]`` is two passes at a constant radius, and all single
  values is a single pass. Two schedules of differing length remain an error.
  ``mag_lim`` does not take part -- its ``[min, max]`` form is a pair, not a
  schedule -- and is still checked against the resulting count.
- ``dm_tol`` now defaults to ``None``, which places no magnitude cut on the
  match. The old default of ``[1.0]`` rejected pairs more than one magnitude
  apart, which is wrong across filters and arbitrary within one.
- ``trans_args`` now carries a per-starlist axis as well as a per-iteration
  one, and is normalized to ``(N_iters, N_lists)``. It accepts a bare dict, a
  flat list of ``N_iters`` dicts, or a nested ``(N_iters, N_lists)`` list, so
  one epoch can be given a different transformation order from the rest. As
  with ``mag_lim``, a single axis indexes iterations, so existing calls keep
  working unchanged; per-list arguments use the nested form, a single
  iteration of them being ``[[...]]``.
- ``calc_bootstrap_errors`` now re-fits with the whole ``trans_args`` dict from
  the last iteration. It had been reaching for ``trans_args[0]['order']``,
  which took the *first* iteration's order -- bootstrapping a rising-order
  schedule at the loose starting order rather than the one the fit converged
  with -- and dropped every other key.
- ``matching`` now defaults to ``'chi2'`` everywhere: ``MosaicSelfRef``,
  ``MosaicToRef``, ``match.match``, ``match.match_name_override``,
  ``transform_and_match`` and ``generic_match``. The last two now take
  ``matching``, ``dchi2_tol`` and the chi^2 scales too. A star with several
  candidates inside the tolerances takes the candidate with the lowest
  :math:`\chi^2` (position, plus magnitude when ``dm_tol`` is set), if the pair
  is reciprocal and wins by ``dchi2_tol``; otherwise it is left unmatched as
  ambiguous. The old default, ``'legacy'``, matched such a star only if its
  nearest candidate in position was also its nearest in magnitude, which in
  crowded fields discarded good matches and split one star into several
  reference rows. Pass ``matching='legacy'`` to reproduce earlier results.
- ``calc_bootstrap_errors`` is faster, with the same errors for the same
  ``seed``: it computes the reference positions once instead of in every
  iteration, and transforms only the detections. ``processes``, which had
  no effect here, now runs that many iterations at once, in threads; the result
  does not depend on it. It helps with ``calc_vel_in_bootstrap=True``.
- Removed ``chunksize`` and ``mp_star_threshold`` from ``fit``,
  ``calc_bootstrap_errors`` and the other functions in ``align``. They had no
  effect on alignment. ``StarTable.fit_motion_models`` still has them, for
  ``bootstrap > 0``.
- New option ``keep_ref_orig`` (``False``, ``'footprint'`` or ``True``):
  which reference rows survive the cleanup that removes rows with no
  detections. Before, every such row was removed, so a catalog star that a
  refit pulled off its position was lost for good. With the option on, a kept
  row gets its catalog values back between iterations, and in the output it
  has ``n_detect = 0`` and is ``Empty`` unless ``update_ref_orig=False`` or
  the star is frozen. ``'footprint'`` keeps only the rows inside the union of
  the convex hulls of the lists' transformed detections. The default is
  ``'footprint'`` for ``MosaicToRef``, so catalog stars inside the lists'
  footprint that no list detects now stay in the output; pass
  ``keep_ref_orig=False`` for the earlier output. ``MosaicSelfRef`` defaults
  to ``False``. Every cleanup is now recorded: ``self.removed_rows`` lists
  the removed rows by name, and ``ref_table.meta`` carries the counts
  (``n_removed_rows``, ``n_removed_ref_orig``, ``n_kept_ref_orig``).
- ``MosaicToRef``: catalog motion models now reach the output only with
  ``update_ref_orig=False``, or for frozen stars (``update_ref_motion`` False).
  With ``True``, ``'periter'`` or ``'atend'``, the final pass also demotes a
  held model on a catalog star with too few epochs to fit it, such as an
  unfrozen ``Orbit`` with catalog elements, which before came out unchanged.
  To keep a catalog orbit, freeze that star. The new boolean output column
  ``motion_model_from_ref`` is True on the rows whose motion model is the
  input's (in ``MosaicSelfRef``, the frozen rows). ``fit_motion_models`` and
  ``update_ref_table_aggregates`` take a matching ``demote_held`` row mask.
- The final re-match no longer drops detections silently. Every detection
  left out is recorded in ``self.dropped_detections`` (list, row in the list,
  name, transformed position and magnitude, and reason), and
  ``ref_table.meta`` counts, per list, the matched, new and dropped
  detections by reason (``final_n_matched``, ``final_n_new_unmatched``,
  ``final_n_new_ambiguous``, ``final_n_dropped_unmatched``,
  ``final_n_dropped_ambiguous``).
- New options for unpaired detections on ``MosaicSelfRef`` and
  ``MosaicToRef``: ``final_unmatched`` and ``final_ambiguous`` (``'drop'``,
  the default, or ``'new_row'``) for the final re-match, and ``ambiguous``
  (``'new_row'``, the default, or ``'drop'``) for the iterations. The
  defaults reproduce earlier output. Final-pass rows are added list by list,
  so a star seen in several lists gets one row; rows from ambiguous detections
  are marked in the new column ``from_ambiguous``. ``ambiguous='drop'`` stops
  ambiguous detections from becoming duplicate rows during the iterations.
- ``match.match``, ``match.match_chi2`` and ``match.match_name_override``
  take ``return_status=False``. With ``True`` they also return, per
  catalog-1 star, ``'matched'``, ``'ambiguous'`` (a candidate passed the
  tolerances but no match was kept) or ``'unmatched'``.
- A starlist's ``w`` column is now read: a per-detection transformation
  weight, finite and ``>= 0``. ``w == 0`` takes the detection out of every
  step of that list's transformation (initial guess, transformation match,
  outlier rejection, fit and bootstrap); ``w > 0`` multiplies the
  ``trans_weights`` weight. The docstrings had long described this, but the
  column was only copied into ``ref_table``. A starlist's own
  ``use_in_trans`` column, which was ignored, is now an alias for ``w`` in
  {0, 1}, so runs whose starlists carry it change. When any list has either
  column, ``ref_table`` gets a per-list ``w`` column with each matched
  detection's weight. Runs without them are unchanged.
- New options for choosing motion models, on ``MosaicSelfRef``,
  ``MosaicToRef`` and ``StarTable.fit_motion_models``: ``min_epochs`` and
  ``min_baseline`` (per-run dicts from model name to a minimum number of
  epochs or a minimum time span), and ``model_selection`` (``'count'``, the
  default, or ``'bic'``). With ``'bic'`` each star is fit with every model the
  epoch and baseline checks allow and keeps the one with the lowest
  :math:`\chi^2_x + \chi^2_y + k \ln(2N)`; the choice goes to the new
  column ``motion_model_selected`` and each candidate's value to
  ``bic_<model>``. ``model_selection_at`` (``'iteration'``, the default, or
  ``'final'``) sets where the mosaics compare models: after each iteration's
  last list and in the final pass, or only in the final pass; between those
  points the last choice caps the model. ``calc_bootstrap_errors`` reuses the
  final choice. ``MotionModel.required_epochs`` takes the ``min_epochs`` dict.
  The defaults reproduce earlier output.
- The iterations now carry only the starlist columns the alignment uses
  (``name``, ``x``, ``y``, ``m``, their errors, ``t``, ``w``,
  ``use_in_trans``, ``n_detect`` and the motion-model columns). The
  reference list's other columns are added to ``ref_table`` at the end of
  ``fit()``, filled per list through ``idx_in_list``, with the same values
  and placeholders as before, but after the other columns. An
  ``iter_callback`` no longer sees them during the iterations, only in its
  last call. The new option ``keep_columns`` (``None``, a list of names, or
  ``'all'``) adds columns to the working set or carries every column as
  before.
- With name matching on, a row added during a run gets a blank
  ``name_key`` when another row already holds that name, so each name is
  the key of at most one row. Before, a named detection that missed its own
  row (for example, beyond ``name_match_dr_tol``) became an added row with
  the same key, and later detections of the star could pair with that row
  instead, splitting the star across rows. The added row is now matched by
  position only. ``match.match``, ``match.match_chi2``,
  ``match.match_name_override`` and ``match.same_name_candidates`` no
  longer take ``name_prefer2``/``prefer2``; the nearest same-name candidate
  always wins.

Documentation
-------------

- ``update_ref_orig=True`` is now documented as refitting the reference after
  every starlist. In the first iteration each star is then refit from a single
  epoch once the first list is in, so a catalog's motions are dropped and the
  other lists are aligned to a stationary reference. The docs now recommend
  ``'periter'`` over ``True`` for refining a reference catalog, with a new
  "Choosing update_ref_orig" section in the alignment guide. The behavior
  itself is unchanged.
- The ``update_ref_orig`` entry in the alignment guide described ``'atend'`` as
  never refitting. It refits in the final pass, and now says so.
- The example notebooks run against the current API. The name-matching example
  is rewritten. The OB150029 Gaia example runs end to end again: pass 2 ties
  its transformations to the Gaia stars only, pass 3 uses
  ``update_ref_orig='periter'``, and the result is converted back to RA and Dec
  and compared with Gaia.

Performance
-----------

- Measured against the code before these changes, on 35-list mosaics of
  10\ :sup:`4`–10\ :sup:`5` stars, the Roman F146 stack and the OB150029
  Gaia example (see :doc:`benchmark_alignment`). With default settings,
  runtime is within ±3% and peak memory is the same or lower everywhere,
  except that lists with extra columns are now faster and smaller: 12% faster
  and 10% less memory with 20 extra columns at 10\ :sup:`4` stars per list,
  14% less memory on the F146 stack. Each new
  option's cost is in its docstring: at most 11% more runtime, except that
  ``'new_row'`` for the final re-match grows memory with the rows it adds.
- The output changes with default settings come from the stale-motion fix
  below (positions and motions of most stars, and about 1% more rows on the
  synthetic mosaics), unique names, and the new ``motion_model_from_ref``
  column. On synthetic data with known truth, the fix cuts the median
  velocity error by 3–11×.
- ``fit`` now calls ``gc.freeze()`` when it starts and ``gc.unfreeze()``
  before it returns, so the ``gc.collect()`` after each starlist skips the
  objects that already existed, such as imported modules. Outputs are
  unchanged. Runtime fell by 10–25% on the synthetic mosaics and 5–11% on
  the Galactic Center AO and speckle run. A fit that raises leaves those
  objects frozen until ``gc.unfreeze()`` is called.

Bug fixes
---------

- ``starlists.restrict_by_name`` returns integer index arrays when no names
  match. They were empty float arrays, which made
  ``analysis.rename_after_flystar`` fail with ``IndexError``.

- ``calc_bootstrap_errors`` with ``calc_vel_in_bootstrap=True`` now gives
  errors for the orbital elements of ``Orbit`` stars. They were all NaN,
  because the fits did not get the starting elements. If an orbit fit fails in
  any iteration, that star's errors are NaN.
- ``calc_bootstrap_errors`` with ``calc_vel_in_bootstrap=True`` no longer
  refits stars whose motion the fit held (``update_ref_motion`` False). Their
  ``<param>_err_boot`` is NaN, since none of their motion parameters were fit;
  their ``xe_boot``, ``ye_boot`` and ``me_boot`` are computed as before.
  Frozen stars of every model had been refit in each draw, and frozen
  ``Orbit`` stars got orbital-element errors.
- ``calc_bootstrap_errors`` can be called again on the same object. It had
  failed with ``ValueError`` because its columns already existed; a repeat
  call now replaces them and removes ``<param>_err_boot`` columns it does not
  recompute. With ``update_errors=True``, a repeat call keeps the first
  ``xe_list`` (``ye_list``, ``me_list``) and adds the new bootstrap error to
  it, instead of to the previous total.
- ``calc_bootstrap_errors`` with ``calc_vel_in_bootstrap=True`` no longer
  fails with ``KeyError`` when an iteration leaves no star with one of the
  motion models (e.g. ``'pi'`` with few ``Parallax`` stars). A star that loses
  its model in any iteration gets NaN errors, as before.
- ``fit`` no longer fails with ``ValueError`` when a new star is added to the
  reference table after an ``Orbit`` star has been fit.
- ``calc_bootstrap_errors`` with ``calc_vel_in_bootstrap=True`` no longer
  fails with ``UnboundLocalError`` when the run's ``fixed_params_dict`` holds
  ``'t0'``. Each draw now holds t0 at the star's output ``t0`` in every case.
  With ``boot_epochs_min > 0``, per-star arrays in ``fixed_params_dict`` are
  cut to the bootstrapped rows, so they stay matched to the right stars.
- In the iterations after the first, a reference star refit from a single
  epoch no longer keeps an inconsistent position. The fast path that
  averages such stars (``combine_lists_xym``) set ``x0``/``y0`` to the new
  epoch's position but left ``t0`` and the motion parameters from the earlier
  fit, so the star was propagated with its old velocity from the wrong epoch.
  With epochs clustered in time this broke the matching, and stars split into
  several reference rows. Such a star now comes out as ``fit_motion_models``
  leaves it, and as it did before cea7916: Fixed at its measured position,
  with NaN motion parameters, until a second epoch gives it a motion again.
  Introduced in cea7916.
- ``Parallax`` is again chosen only for stars with at least 4 epochs, as in
  ``mm_rework``. Three epochs determine its five parameters, but three epochs
  in one season cannot separate the parallax from the proper motion, and the
  poor fit then broke the matching at other epochs. The threshold is the new
  class attribute ``min_epochs``: 4 for ``Parallax``, and ``None`` (meaning
  ``n_params``) for the other models. To change it, set the attribute before
  fitting::

      from flystar import motion_model
      motion_model.Parallax.min_epochs = 3     # allow 3 epochs again
      motion_model.Parallax.min_epochs = None  # same: None means n_params (3)

  Like ``demote``, the setting applies to every later fit in the Python
  process, in ``StarTable.fit_motion_models`` and in the aligners. flystar
  reads it at each fit, so a script can change it between two alignment runs.
  An aligner keeps no copy, so refitting an earlier aligner uses the current
  value. A new process starts from the default. A value below
  ``n_params`` counts as ``n_params``. Only model selection uses it: a star
  with fewer epochs gets the most complex model it can support from
  ``motion_models`` (``Linear`` if listed, otherwise ``Fixed``). The
  aligners' velocity bootstrap draws at least that many distinct epochs, so a
  star keeps its model in every draw.

0.1.0 (2026-08-26)
==================

Published to TestPyPI only.

FlyStar cross-matches and aligns stellar astrometry catalogues. It derives
the transformations between a stack of starlists and a common reference
frame, matches stars across them, and fits a motion model per star
(``Empty``, ``Fixed``, ``Linear``, ``Acceleration`` or ``Parallax``).

``MosaicSelfRef`` builds the reference frame from the starlists themselves;
``MosaicToRef`` aligns them to an external catalogue such as Gaia.

Notes for this release
----------------------

- The reference table records each star's identity in each starlist as
  ``idx_in_list``, an integer index into that starlist, rather than as a copy
  of the name. Use :func:`flystar.align.names_in_list` to recover the names.
  Tables written by pre-release versions of the code carry a string
  ``name_in_list`` column instead; ``flystar.plots`` and ``flystar.analysis``
  read either.
- ``jplephem`` is a hard requirement, not an extra: astropy uses it whenever a
  solar-system ephemeris is evaluated, which the ``Parallax`` motion model
  does.
- ``shapely``, ``astroquery`` and ``plotly`` are imported lazily by the
  features that need them (polygon footprints for the initial guess, Gaia and
  JPL Horizons queries, and interactive diagnostic plots respectively). Install
  them with ``pip install flystar[optional]``.
- Tests are not included in the distributions; run them from a checkout of the
  repository.
