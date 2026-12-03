=========
Changelog
=========

Unreleased
==========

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

Changes to the alignment loop
-----------------------------

- From the second iteration on, stars already in the reference keep their fit
  from the previous iteration while the starlists are matched, and all stars
  are refit once, after the last list. Before, each star was refit after every
  list from only the epochs matched so far in that iteration -- one epoch,
  then two close in time -- and the next list was matched against those poorly
  constrained fits. Stars added during an iteration are still fit as their
  lists come in, and the first iteration still builds the reference list by
  list. On 10 simulated OB150211-like fields this left 2 rather than 10 extra
  reference rows per field with ``matching='chi2'`` (118 rather than 140
  with ``'legacy'``), assigned 0.7 percentage points more of the detections to
  their own star, and reduced the median proper-motion error in 6 or 7 of the
  10 fields. The star-to-star precision, after removing a linear field that
  the transformations cannot distinguish from a frame error, was unchanged. On
  OB150211 itself the leave-one-epoch-out residuals of stars matched
  identically by both versions dropped from 1.77--1.93 to 1.71--1.74 mas
  (median). This changes the results of every run with more than one
  iteration.

Bug fixes
---------

- In the iterations after the first, a reference star refit from a single
  epoch no longer keeps an inconsistent position. The fast path that
  averages such stars (``combine_lists_xym``) set ``x0``/``y0`` to the new
  epoch's position but left ``t0`` and the motion parameters from the earlier
  fit, so the star was propagated with its old velocity from the wrong epoch.
  With epochs clustered in time this broke the matching, and stars split into
  several reference rows. ``x0``/``y0`` are now shifted so that the star's
  existing trajectory passes through the new position; its motion parameters
  and ``t0`` are kept. Introduced in cea7916.
- ``Parallax`` is again chosen only for stars with at least 4 epochs, as in
  ``mm_rework``. Three epochs determine its five parameters, but three epochs
  in one season cannot separate the parallax from the proper motion, and the
  poor fit then broke the matching at other epochs. The new ``min_epochs``
  argument of ``MosaicSelfRef``, ``MosaicToRef`` and
  ``StarTable.fit_motion_models`` sets, for that run, the fewest epochs
  before a model is chosen, keyed by model name: ``min_epochs={'Parallax':
  3}`` allows 3 epochs again, and ``None`` as a value means ``n_params``.
  Models not listed keep their default, the ``min_epochs`` class attribute
  (4 for ``Parallax``, ``n_params`` for the others). A value below
  ``n_params`` or an unknown model name is an error. Only model selection
  uses it.

0.1.0 (2026-08-26)
==================

First release on PyPI.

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
