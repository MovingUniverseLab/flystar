=========
Alignment
=========

Alignment is the iterative loop that turns a pile of single-epoch star lists
into one cross-matched :class:`~flystar.startables.StarTable` in a common
coordinate frame. Two driver classes in :mod:`flystar.align` implement it, and
they differ only in what the common frame *is*.

:class:`~flystar.align.MosaicSelfRef`
    The frame is defined by the data itself. One list is nominated as the
    reference for the first pass (``ref_index``, default 0); from the second
    iteration onward the reference becomes the sigma-clipped mean position of
    all lists. Use this when you have no external astrometric anchor and want a
    self-consistent relative frame.

:class:`~flystar.align.MosaicToRef`
    The frame is an external reference list you supply -- Gaia, an HST catalog,
    a previous alignment. The reference is not redefined by the data.

Both are constructed with their parameters and then run with ``fit()``:

.. code-block:: python

   from flystar import align, transforms

   msc = align.MosaicSelfRef(
       list_of_starlists,
       dr_tol=[1.0, 0.5, 0.3],       # one entry per iteration
       dm_tol=[2.0, 1.0, 1.0],
       outlier_tol=[None, 3.0, 3.0],
       trans_class=transforms.PolyTransform,
       trans_args=[{'order': 1}, {'order': 2}, {'order': 2}],
       motion_models=['Linear'],
       matching='chi2',
   )
   msc.fit()

   ref = msc.ref_table          # the StarTable result
   trans = msc.trans_list       # the derived transform objects, one per list

Note the per-iteration lists. ``dr_tol``, ``dm_tol``, ``outlier_tol`` and
``trans_args`` each take one entry per iteration, which is how you tighten
tolerances and raise the transformation order as the solution converges.

The parameters, group by group
==============================

Both aligners take the same arguments except where noted; there are a lot, so
they are grouped by what they control. Only ``list_of_starlists`` (and, for
:class:`~flystar.align.MosaicToRef`, ``ref_list``) is required.

Per-iteration schedules
-----------------------

These are the ones that take **one entry per iteration**, and are how the
solution converges: match loosely at first, then tighten as the transformation
becomes better known.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - What it does
   * - ``dr_tol``
     - required
     - Match radius per iteration, or one value for all of them. In
       reference-frame units, and must be generous enough on the first pass to
       cover the initial frame offsets.
   * - ``dm_tol``
     - ``None``
     - Match magnitude tolerance per iteration, or one value for all of them.
       ``None`` matches on position alone, with no magnitude cut.
   * - ``outlier_tol``
     - ``None``
     - Sigma clipping on the transformation residuals, per iteration, or one
       value for all of them. ``None`` in a slot means no rejection that pass.
       Rejection re-derives the transformation, so the rejected stars stop
       influencing it.
   * - ``trans_args``
     - ``{'order': 1}``
     - Arguments to ``trans_class``. A single dict applies everywhere; a list
       of dicts raises the order as the fit converges; a nested ``(N_iters,
       N_lists)`` list gives individual starlists their own arguments.
   * - ``mag_lim``
     - ``None``
     - Magnitude range for deriving the transformation. ``[min, max]`` applies
       everywhere; ``(N_iters, 2)`` varies by iteration; ``(N_iters, N_lists,
       2)`` varies by list as well.
   * - ``ref_mag_lim``
     - ``None``
     - :class:`~flystar.align.MosaicToRef` only. Magnitude range on the
       reference list. ``[min, max]`` applies everywhere; a sequence of
       ``iters`` entries (each ``None`` or a ``[min, max]`` pair) varies by
       iteration. There is exactly one reference list, so unlike ``mag_lim``
       there is no per-list form.

The number of match/transform/average passes is the length of the longest
schedule given: ``dr_tol``, ``dm_tol``, ``outlier_tol`` or ``trans_args``.
Single values are broadcast to it, so ``dr_tol=0.5, dm_tol=[1.0, 0.5]`` is two
passes at a constant radius, and all single values is a single pass. Two
schedules of differing length are an error rather than a guess. ``mag_lim``
and ``ref_mag_lim`` do not take part: a ``[min, max]`` pair is not itself a
schedule, so it is checked against the number of passes rather than setting
it.

.. list-table::
   :header-rows: 1
   :widths: 56 44

   * - Arguments
     - Result
   * - ``dr_tol=0.5``
     - One pass.
   * - ``dr_tol=[1.0, 0.5]``
     - Two passes, tightening the radius.
   * - ``dr_tol=0.5, dm_tol=[1.0, 0.5]``
     - Two passes at a constant radius, tightening the magnitude cut.
   * - ``dr_tol=0.5, outlier_tol=[None, 3, 3]``
     - Three passes, no clipping on the first.
   * - ``dr_tol=0.5, trans_args=[{'order': 1}, {'order': 2}]``
     - Two passes, raising the polynomial order once there are enough good
       matches to constrain it.
   * - ``dr_tol=0.5, mag_lim=[10, 15]``
     - One pass. ``mag_lim`` is a pair, not a schedule, so it does not add a
       second.
   * - ``dr_tol=[1.0, 0.5], outlier_tol=[None, 3, 3]``
     - ``AssertionError``: two schedules, of length 2 and 3.
   * - ``dr_tol=[1.0, 0.5, 0.3], dm_tol=[1.0, 1.0]``
     - ``AssertionError``: two schedules, of length 3 and 2.

``trans_args`` has a per-starlist axis on top of its per-iteration one, like
``mag_lim``, and is normalized to ``(N_iters, N_lists)``. A nested list gives
individual starlists their own transformation arguments::

   # Three lists, two iterations; the third list is fitted at a higher order.
   trans_args=[[{'order': 1}, {'order': 1}, {'order': 2}],
               [{'order': 2}, {'order': 2}, {'order': 3}]]

As with ``mag_lim``, a flat list indexes iterations, never starlists, so
per-list arguments always use the nested form -- see
:doc:`transformations` for the full set of forms.

Matching
--------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - What it does
   * - ``matching``
     - ``'chi2'``
     - How a star with several candidates inside the tolerances is resolved.
       See the section above.
   * - ``dchi2_tol``
     - ``9.0``
     - ``'chi2'`` only. How much better the winner must be than the runner-up,
       in :math:`\chi^2`. Below it the star is treated as ambiguous and left
       unmatched. 9.0 is a 3-sigma margin.
   * - ``match_sigma_pos``
     - ``None``
     - ``'chi2'`` only. Position scale for the :math:`\chi^2`. ``None``
       measures it from each list's own unambiguous pairs, so no error columns
       are needed.
   * - ``match_sigma_mag``
     - ``None``
     - ``'chi2'`` only. Magnitude scale, measured the same way.
   * - ``ambiguous``
     - ``'new_row'``
     - In the iterations, whether an ambiguous detection becomes a new row
       (``'new_row'``) or is left out of that pass (``'drop'``). See
       :ref:`unpaired-detections`.
   * - ``final_unmatched``
     - ``'drop'``
     - In the final re-match, whether a detection with no candidate is left
       out and recorded (``'drop'``) or becomes a new row (``'new_row'``).
   * - ``final_ambiguous``
     - ``'drop'``
     - The same for an ambiguous detection in the final re-match. New rows
       from ambiguous detections are marked ``from_ambiguous``.

The initial guess
-----------------

The first pass has no transformation yet, so one has to be found blind.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - What it does
   * - ``init_guess_mode``
     - ``'miracle'``
     - ``'miracle'`` blind-matches triangles among the brightest stars, using
       only positions and magnitudes. ``'name'`` intersects the ``name``
       columns -- cheaper and more robust, but only if your lists share a
       naming scheme.
   * - ``init_order``
     - ``1``
     - Order of the transformation used for that first guess.
   * - ``briteN``
     - ``None``
     - ``'miracle'`` only. How many of the brightest stars to triangle-match.
       ``None`` uses ``min(50, len(star_list))``.
   * - ``ignore_contains``
     - ``'star'``
     - ``'name'`` only. Excludes names containing this substring; see the note
       above. ``None`` matches on every name.
   * - ``trans_input``
     - ``None``
     - A list of ready-made transform objects to start from, one per list. Skips
       the blind guess entirely.
   * - ``starlist_vertices``
     - ``None``
     - Polygon vertices per list, shape ``(N_lists, N_vertices, 2)``, confining
       the initial guess to stars inside them. For partially overlapping lists.
       :class:`~flystar.align.MosaicToRef` also takes ``reflist_vertex`` for the
       reference.

The transformation
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - What it does
   * - ``trans_class``
     - ``PolyTransform``
     - The transformation model. See :doc:`transformations`.
   * - ``trans_weights``
     - ``None``
     - Which uncertainties weight the transformation fit:
       ``'both,var'``, ``'list,var'``, ``'ref,var'`` (or the ``,std``
       variants). ``None`` is unweighted. Needs position errors to exist.
   * - ``calc_trans_inverse``
     - ``False``
     - Also derive the inverse transformations, into ``trans_list_inverse``.
   * - ``mag_trans``
     - ``True``
     - Fit a magnitude offset per list alongside the positional transformation.

Which stars drive the fit
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - What it does
   * - ``mag_lim``
     - ``None``
     - Magnitude range used for deriving transformations, before ``mag_trans``.
       Accepts ``[min, max]``, ``(N_iters, 2)`` for per-iteration limits, or
       ``(N_iters, N_lists, 2)`` to vary by list as well. The single axis is
       iterations, like ``dr_tol``.
   * - ``iter_callback``
     - ``None``
     - Called with ``(ref_table, iteration)`` after every iteration, and once
       more with the number of iterations. Set ``use_in_trans = False`` on a
       row to drop that star from later transformations while keeping it in
       the output. During the iterations the table has only the alignment
       columns; see ``keep_columns``.
   * - ``ref_index``
     - ``0``
     - :class:`~flystar.align.MosaicSelfRef` only. Which list seeds the frame on
       the first pass; later passes use the sigma-clipped mean of all lists.
   * - ``ref_mag_lim``
     - ``None``
     - :class:`~flystar.align.MosaicToRef` only. Magnitude range on the
       reference list, before ``mag_trans``. Accepts ``[min, max]`` for every
       iteration, or a sequence of ``iters`` entries (each ``None`` or a
       ``[min, max]`` pair) to vary by iteration -- the single axis is
       iterations, like ``mag_lim``, but there is no per-list form since
       there is exactly one reference list.
   * - ``use_ref_new``
     - ``False``
     - :class:`~flystar.align.MosaicToRef` only. Whether stars newly added to
       ``ref_table`` are used in subsequent transformations, or merely carried.
   * - ``update_ref_orig``
     - ``False``
     - :class:`~flystar.align.MosaicToRef` only. When to refit the reference
       stars from the transformed lists. ``False`` never refits, which holds
       an absolute frame such as Gaia. ``'periter'`` refits after the last
       list of each iteration, and is the choice for refining a catalog.
       ``'atend'`` refits only in the final pass. ``True`` refits after every
       list, which drops the catalog's motions in the first iteration; see
       :ref:`choosing-update-ref-orig`. See also update_ref_motion below.
       In the output, catalog motion models survive only with ``False`` or
       for frozen stars; otherwise every catalog star gets the model its
       detections support, and a catalog ``Orbit`` with too few epochs is
       demoted. ``motion_model_from_ref`` marks the rows whose motion model
       is the catalog's.
   * - ``keep_ref_orig``
     - ``'footprint'`` / ``False``
     - Which reference rows survive when rows with no detections are removed,
       after each iteration and after the final pass. ``False`` removes them
       like any other row; ``'footprint'`` keeps those inside the union of the
       convex hulls of the lists' transformed detections; ``True`` keeps all.
       Between iterations a kept row gets its reference values back, so the
       next pass matches against the catalog rather than a refit with no data.
       In the output it has ``n_detect = 0`` and keeps its catalog values
       under ``update_ref_orig=False`` or when frozen; otherwise it is
       ``Empty``. ``self.removed_rows`` records the removed rows, and
       ``ref_table.meta`` counts them per cleanup (``n_removed_rows``,
       ``n_removed_ref_orig``, ``n_kept_ref_orig``). The default is
       ``'footprint'`` for :class:`~flystar.align.MosaicToRef` and ``False``
       for :class:`~flystar.align.MosaicSelfRef`.

.. _choosing-update-ref-orig:

Choosing update_ref_orig
------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - Value
     - Reference stars are refit
     - Use it to
   * - ``False``
     - never
     - hold an absolute frame, such as Gaia.
   * - ``'periter'``
     - after the last list of each iteration, and in the final pass
     - refine a catalog with the lists. **Recommended** whenever the catalog
       should change.
   * - ``'atend'``
     - only in the final pass
     - align every iteration to the catalog as given, then report the stars'
       own fits.
   * - ``True``
     - after every list
     - Kept for compatibility; use ``'periter'`` instead.

.. tip::

   To treat a reference catalog as an initial guess, use
   ``update_ref_orig='periter'`` rather than ``True``.

   With ``True`` the reference is refit as soon as the first list is in. At
   that point every star has a single epoch, so each one is refit as
   ``Fixed``: its catalog motion is dropped, and the remaining lists of the
   first iteration are aligned to a stationary reference. For a catalog with
   real proper motions, that leaves a frame error which the later iterations
   do not fully remove. With ``'periter'`` the catalog, with its motions,
   anchors every list of an iteration, and the refit uses all the lists at
   once.

.. _update-ref-motion:

Per-star freeze control: update_ref_motion
----------------------------------------------

While update_ref_orig applies a *catalog-level* update policy, the
update_ref_motion column on ref_list (and ref_table) gives
*per-star* control over whether a star's motion model is refit each iteration.

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Value
     - Meaning
   * - True (default)
     - Refit this star normally.  The update_ref_orig setting still applies
       -- original-catalog stars may or may not be updated depending on
       update_ref_orig.
   * - False
     - Freeze this star unconditionally.  Its position **and** all motion-model
       parameters are preserved on every iteration regardless of
       update_ref_orig.  This is an override that takes precedence over
       everything else.

Stars that do not have this column are treated as True.  Stars added to the
reference frame during alignment (via use_ref_new=True) always start with
update_ref_motion=True so that they are immediately refittable.

To freeze a handful of high-quality anchor stars while letting the rest of the
catalog evolve freely::

    from astropy.table import Column
    import numpy as np

    # ref_list is your input StarTable / StarList
    freeze_mask = np.zeros(len(ref_list), dtype=bool)
    freeze_mask[anchor_indices] = True          # indices of stars to freeze
    ref_list['update_ref_motion'] = ~freeze_mask

    align_obj = MosaicToRef(
        ref_list=ref_list,
        update_ref_orig='periter',   # all other stars update once per iteration
        ...
    )

.. admonition:: Interaction between update_ref_orig and update_ref_motion
   :class: note

   Think of update_ref_orig as a policy for the *whole catalog* and
   update_ref_motion as a per-star veto power:

   * update_ref_orig decides, for each iteration, which stars *may* be
     updated — it selects based on the ref_orig flag and the pass number.
   * A star with update_ref_motion=False is *always* frozen, no matter
     what update_ref_orig says.  Internally, the frozen mask is OR-ed into
     the keep_orig array before any values are restored, so both controls
     act through the same code path.

   Combining the two::

       update_ref_orig=False,     update_ref_motion=True   # whole catalog frozen (Gaia mode)
       update_ref_orig='periter', update_ref_motion=True   # whole catalog evolves
       update_ref_orig=False,     update_ref_motion=False  # redundantly frozen; fine
       update_ref_orig='periter', update_ref_motion=False  # THIS star frozen; rest evolve

Motion fitting
--------------

These are handed straight to
:meth:`~flystar.startables.StarTable.fit_motion_models`; see
:doc:`motion_models`.

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - Parameter
     - Default
     - What it does
   * - ``motion_models``
     - ``['Empty', 'Fixed']``
     - Candidate models. Each star gets the most complex one it has enough
       epochs to support, unless a ``motion_model_input`` column requests
       otherwise. Add ``'Linear'`` if you want proper motions at all -- the
       default fits none. Accepts a single name, a list of names, the
       :class:`~flystar.motion_model.MotionModel` subclasses themselves, or a
       mixture; see the note below.
   * - ``fixed_params_dict``
     - ``None``
     - Fixed model parameters, e.g. ``{'ra': ..., 'dec': ...}`` for
       ``Parallax``. ``t0`` is computed per star if omitted.
   * - ``vel_weights``
     - ``'var'``
     - Weighting scheme for the motion fit: ``'var'`` for
       :math:`1/\sigma^2`, ``'std'`` for :math:`1/|\sigma|`.
   * - ``absolute_sigma``
     - ``True``
     - ``scipy``'s convention for the reported errors.
   * - ``min_epochs``
     - ``None``
     - Per-run minimum number of epochs per model, e.g. ``{'Parallax': 4}``.
       A model left out uses its class's ``min_epochs``. See
       :ref:`choosing-models`.
   * - ``min_baseline``
     - ``None``
     - Per-run minimum time span per model, in the units of ``t``, e.g.
       ``{'Linear': 1.0}``. Off by default.
   * - ``model_selection``
     - ``'count'``
     - ``'count'``: the most complex model a star's epochs support.
       ``'bic'``: compare the allowed models by BIC.
   * - ``model_selection_at``
     - ``'iteration'``
     - With ``'bic'``, where models are compared: after each iteration's
       last list and in the final pass (``'iteration'``), or only in the final
       pass (``'final'``).

.. admonition:: Ways to name a motion model
   :class: note

   ``motion_models`` accepts any of these, and mixes them freely:

   .. code-block:: python

      motion_models='Linear'                      # a single name
      motion_models=['Linear']                    # a list of names
      motion_models=['Linear', 'Acceleration']    # several
      motion_models=[motion_model.Linear]         # the classes themselves
      motion_models=[motion_model.Linear, 'Acceleration']   # mixed
      motion_models='linear'                      # case does not matter

   The valid names are ``'Empty'``, ``'Fixed'``, ``'Linear'``,
   ``'Acceleration'`` and ``'Parallax'``, matched case-insensitively, so
   ``'linear'`` and ``'Linear'`` are the same model. Only the canonical
   spelling propagates -- ``motion_model_used`` in the output reads ``'Linear'``
   however you spelled the input -- so there is still exactly one name to
   compare against downstream. A genuine misspelling raises rather than being
   silently ignored; the match is case-insensitive, not fuzzy.

   Whatever you pass, ``'Empty'`` and ``'Fixed'`` are always added if absent,
   and the list is sorted by increasing parameter count, since that ordering is
   what "the most complex model this star can support" is resolved against. So
   ``motion_models='Linear'`` becomes ``['Empty', 'Fixed', 'Linear']``, and
   ``msc.motion_models`` reports the expanded list rather than what you passed.

   ``trans_args`` broadcasts too, but over iterations and starlists rather
   than over stars: a single dict is used everywhere, so
   ``trans_args={'order': 1}`` and ``trans_args=[{'order': 1}] * iters`` are
   equivalent. It also takes a nested ``(N_iters, N_lists)`` form, for when
   one list needs a different transformation from the rest. See
   :doc:`transformations`.

.. _choosing-models:

How each star's model is chosen
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default (``model_selection='count'``) a star gets the most complex model in
``motion_models`` that its number of distinct epochs supports. Each model's
threshold is its class attribute ``min_epochs`` (``Linear`` 2,
``Acceleration`` 3, ``Parallax`` 4), and ``min_epochs`` overrides it for one
run. ``min_baseline`` adds a second gate: a star whose detections span less
time than a model's baseline is demoted, as if it had too few epochs. A
``motion_model_input`` column is a ceiling, never a floor, and frozen rows and
held orbits are not demoted.

With ``model_selection='bic'``, the count rule and the baseline gate decide
only which models a star *may* have. Each star is then fit with every allowed
model and keeps the one with the lowest

.. math::

   \mathrm{BIC} = \chi^2_x + \chi^2_y + k \ln(2N),

where :math:`k` is the model's number of fit parameters and :math:`N` the
star's number of valid epochs; ties go to the simpler model. The
:math:`\chi^2` is the one the fit already reports, so with
``vel_weights='std'`` it is not on its usual scale and BIC differences are not
calibrated. ``'bic'`` needs ``xe`` and ``ye``.

The comparison fits every candidate model, so it runs only at selection points
rather than at every per-list update. With ``model_selection_at='iteration'``
(the default) those are the update after the last list of each iteration and
the final pass; between them, the per-list updates use the count rule capped
at the last choice, so a star chosen as ``Fixed`` stays ``Fixed`` for the next
iteration's matching. With ``'final'`` the iterations use the count rule
alone and models are compared once. A comparison is not capped by an earlier
choice, so a star can move up once it has the epochs.

The choice is written to ``motion_model_selected``, and each candidate's
BIC to ``bic_<model>`` (NaN where the model was not tried).
``calc_bootstrap_errors`` reuses the final choice in every draw rather than
comparing again, so its errors leave out the uncertainty in the choice of
model.

Output and bookkeeping
----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - What it does
   * - ``save_path``
     - ``None``
     - Directory for the results: ``PREFIX_input.txt``,
       ``PREFIX_ref_table.hdf5``, ``PREFIX_trans_list.pkl``.
   * - ``prefix_name``
     - ``'msr'`` / ``'mtr'``
     - Prefix for those file names.
   * - ``save_object``
     - ``True``
     - Also pickle the whole mosaic object. Heavier and tied to flystar's class
       definitions, but lets you reload and call methods like
       ``calc_bootstrap_errors`` later.
   * - ``save_plot``
     - ``True``
     - Also save a transformation diagnostic plot per (list, iteration). Real
       cost on large lists -- an unthinned scatter at dpi=300 each time.
   * - ``inherit_n_detect``
     - ``True``
     - If an input list carries its own ``n_detect`` (because it is itself the
       output of an earlier align), add that instead of counting 1, so
       ``n_detect`` totals raw detections.
   * - ``keep_columns``
     - ``None``
     - Which starlist columns the iterations carry. ``None``: only the
       columns the alignment uses; the reference list's other columns are
       added to ``ref_table`` at the end. A list of names: those as well.
       ``'all'``: every column, as before. See :ref:`Extra columns <extra-columns>`.
   * - ``verbose``
     - ``True``
     - ``0``-``9``, or ``False``/``True`` for least/most.

What ``fit()`` produces
=======================

``fit()``'s output is ``self.ref_table``. It carries both the full 2D record of
every matched measurement -- ``x``, ``y``, ``m`` and their uncertainties, one
column per input list -- and the collapsed per-star quantities: ``x0``, ``y0``,
``m0``, their ``_err`` counterparts, ``n_detect``, and the motion-model
parameters with ``motion_model_used`` recording which model each star got.

Other bookkeeping columns: ``motion_model_from_ref`` is True where a row's
motion model is the input's rather than fit here (frozen rows, and in
:class:`~flystar.align.MosaicToRef` every catalog row under
``update_ref_orig=False``); ``from_ambiguous``, present with
``final_ambiguous='new_row'``, marks rows made from ambiguous detections in
the final re-match. ``self.dropped_detections`` lists the detections the final
re-match left out, and ``self.removed_rows`` the rows removed for having no
detections; ``ref_table.meta`` carries the counts of both (see
:ref:`unpaired-detections` and ``keep_ref_orig``).

.. _extra-columns:

Columns the alignment does not use (fluxes, quality flags, catalog ids) are
not carried through the iterations. The alignment uses ``name``, ``x``, ``y``,
``m``, ``xe``, ``ye``, ``me``, ``t``, ``w``, ``use_in_trans``, ``n_detect``,
the motion-model columns and the columns FlyStar writes itself; the rest of
the reference list's columns (``star_lists[ref_index]``, or the
:class:`~flystar.align.MosaicToRef` catalog) are added to ``ref_table`` at the
end of ``fit()``, one column per list, read from each list through
``idx_in_list``. The values, and the placeholders where a star was not
detected or a list lacks the column, are the same as when the columns are
carried; only the column order differs (these columns come last), and as
before a column that only some non-reference lists have does not appear. An
``iter_callback`` sees these columns only in its last call. Name the columns
it needs in ``keep_columns``, or pass ``keep_columns='all'`` to carry
everything as earlier versions did.

``self.trans_list`` holds the derived :class:`~flystar.transforms.Transform2D`
objects, one per input list. If ``calc_trans_inverse=True`` was set,
``self.trans_list_inverse`` holds their inverses.

Passing ``save_path`` writes the results to disk: ``PREFIX_input.txt`` (the fit
parameters), ``PREFIX_ref_table.hdf5``, and ``PREFIX_trans_list.pkl`` (the
transform objects need pickling, as they are not plain data).

Matching
========

The ``matching`` keyword selects how a star with more than one candidate inside
the tolerances is resolved.

``'chi2'`` (default)
    Candidates are scored as ``(dr/sigma_pos)**2 + (dm/sigma_mag)**2`` and only
    reciprocal best pairs winning by ``dchi2_tol`` (default 9.0, a 3-sigma
    margin) are kept; below that margin the star is treated as genuinely
    ambiguous and left unmatched. The scales are measured from the star lists'
    own unambiguous pairs by default, so no error columns are required. See
    :func:`~flystar.match.match_chi2`.

``'legacy'``
    The historical rule: a multi-candidate star is matched only if its nearest
    candidate in position is also its nearest in magnitude. In a crowded field
    this discards good matches -- a candidate 20x closer in position loses to
    one a few hundredths of a magnitude nearer -- and each discarded star then
    becomes a duplicate reference row that makes the next star list ambiguous in
    turn, so one split seeds the next. Use it to reproduce alignments made
    before ``'chi2'`` became the default. ``ambiguous='drop'`` stops the
    discarded stars from becoming rows (see :ref:`unpaired-detections`).

.. _unpaired-detections:

Unmatched and ambiguous detections
----------------------------------

Every detection that is not matched is one of two kinds, as
:func:`~flystar.match.match` reports with ``return_status=True``:

ambiguous
    At least one reference row was a candidate inside ``dr_tol`` (and
    ``dm_tol``), but the detection was matched to none: no candidate won by
    ``dchi2_tol`` (``'chi2'``), its nearest candidate in position was not its
    nearest in magnitude (``'legacy'``), or its candidate went to another
    detection.
unmatched
    No reference row was a candidate.

What happens to each depends on the stage and on three options:

.. list-table::
   :header-rows: 1
   :widths: 18 18 32 32

   * - Detection
     - Stage
     - ``'new_row'``
     - ``'drop'``
   * - unmatched
     - iterations
     - Always: a new row. This is how stars missing from the reference are
       found.
     - Not available.
   * - ambiguous
     - iterations (``ambiguous``)
     - Default. A new row, which may split an existing star into two rows.
     - Left out of this pass. It can still match in a later pass.
   * - unmatched
     - final re-match (``final_unmatched``)
     - A new row.
     - Default. Left out and recorded.
   * - ambiguous
     - final re-match (``final_ambiguous``)
     - A new row, with ``from_ambiguous`` True.
     - Default. Left out and recorded.

The defaults reproduce earlier versions. In the final re-match, new rows are
added list by list, right after each list is matched, so a star seen in
several lists gets one row that the later lists match, not one row per list.
A new row starts at its detection's position, gets a unique name and a
``name_key`` like any row added in the iterations, and is then fit with the
rest: a row seen once comes out ``Fixed``.

Nothing the final re-match leaves out goes unrecorded:

- ``self.dropped_detections`` is a table with one row per detection left out:
  ``list_index``, ``idx_in_list`` (its row in that star list), ``name``,
  ``x``, ``y``, ``m`` (transformed into the reference frame) and ``reason``
  (``'unmatched'`` or ``'ambiguous'``).
- ``ref_table.meta`` holds one count per list for each outcome:
  ``final_n_matched``, ``final_n_new_unmatched``, ``final_n_new_ambiguous``,
  ``final_n_dropped_unmatched`` and ``final_n_dropped_ambiguous``. For every
  list they add up to its number of detections.

.. code-block:: python

    msc.fit()
    dropped = msc.dropped_detections
    print(np.unique(dropped['reason'], return_counts=True))  # left out, by reason
    print(msc.ref_table.meta['final_n_dropped_ambiguous'])   # per list

A large ``final_n_dropped_ambiguous`` means many detections sit near more than
one reference row, often because earlier passes split stars into several rows;
``ambiguous='drop'`` in the iterations prevents those splits.

The initial guess for the first transformation comes from
``init_guess_mode='miracle'`` (:func:`~flystar.match.miracle_match_briteN`,
a triangle match on the ``briteN`` brightest stars) at order ``init_order``.
Where the lists only partially overlap, ``starlist_vertices`` restricts the
initial guess to stars inside the given polygons.

``init_guess_mode='name'`` is the alternative, and is much more robust when
your star lists already carry consistent names. It has one sharp edge worth
knowing: ``ignore_contains`` (default ``'star'``) excludes any name containing
that substring from the match. The default is deliberate -- auto-detected
sources labelled ``star_1``, ``star_2``, ... carry per-epoch detection indices
rather than stable identities, so matching on them would pair unrelated stars.
But it means a catalog whose names happen to contain ``'star'`` gets filtered
away. Pass ``ignore_contains=None`` when your names are genuinely stable across
epochs. The filter warns when it excludes anything, and ``''`` is rejected
rather than treated as "off".

Controlling which stars drive the fit
=====================================

Several mechanisms narrow the set of stars used to *derive* transformations,
without dropping them from the output. In order of increasing specificity:

``mag_lim``
    A magnitude range per list.

``ref_mag_lim``
    :class:`~flystar.align.MosaicToRef` only. The same idea, on the single
    reference list rather than per starlist.

``outlier_tol``
    Per-iteration sigma clipping on the transformation residuals. Rejection
    triggers a re-derivation of the transformation, so the rejected stars do
    not continue to influence it.

The ``'w'`` column
    An optional per-detection weight column on an input
    :class:`~flystar.starlists.StarList`, finite and ``>= 0``. It decides, for
    each star and epoch, what is good enough to constrain that list's
    transformation. A detection with ``w == 0`` takes no part in it at all: not
    in the initial guess, the transformation match, the outlier rejection, the
    fit or the bootstrap; it is still matched and averaged into the output.
    For ``w > 0`` the weight entering the fit is
    ``w * weight_from_keyword`` (see ``trans_weights``). A list without the
    column has ``w = 1``. Being usable (``w > 0``) is necessary but not
    sufficient -- magnitude limits and outlier rejection still take
    precedence. There is no reference-side ``w``: on the reference side, the
    reference table's ``use_in_trans`` decides, as below. When any list
    carries ``w`` (or ``use_in_trans``), ``ref_table`` gets a per-list ``w``
    column with each matched detection's weight.

A starlist's ``'use_in_trans'`` column
    An alias for ``w`` in {0, 1}: ``False`` means ``w = 0``. If a list has
    both, the weight is ``w`` where ``use_in_trans`` is ``True`` and 0 where it
    is ``False``. (Earlier versions ignored this column on the starlists.)

``iter_callback``
    A function called with ``(ref_table, iteration)`` at the end of every
    iteration, and once more after the final re-matching pass with an index
    equal to the number of iterations -- one past the last iteration -- so
    that final call can be told apart from the end of the last iteration. The table handed in is the live
    ``ref_table``, so setting ``use_in_trans = False`` on a row excludes that
    star from subsequent transformations while keeping it in the output.
    During the iterations that table has only the alignment columns; a
    callback that reads another starlist column needs it in ``keep_columns``
    (see :ref:`Extra columns <extra-columns>`).

.. code-block:: python

   def reject_bright_saturated(table, i):
       if i == 0:
           table['use_in_trans'][table['m0'] < 10.0] = False

   msc = align.MosaicSelfRef(lists, iter_callback=reject_bright_saturated,
                             dr_tol=[1., .5, .3], dm_tol=[2., 1., 1.])
   msc.fit()

Parallelism
===========

``fit()`` takes ``processes`` for the per-star motion-model fitting (see
:doc:`motion_models` -- it only helps when ``bootstrap > 0``) and,
independently, ``match_workers`` for the KDTree neighbour search inside
:func:`~flystar.match.match`.

``match_workers`` defaults to 1, deliberately: grabbing every core is the wrong
default on a shared machine. Set ``-1`` to use all cores, which is measurably
faster on large star lists and does not change the matching result -- the
per-query neighbour lists are identical, order included, regardless of thread
count.

Getting to an absolute frame
============================

:mod:`flystar.analysis` provides the Gaia path from a relative alignment to
ICRS: :func:`~flystar.analysis.query_gaia`,
:func:`~flystar.analysis.prepare_gaia_for_flystar` and
:func:`~flystar.analysis.project_gaia` build the reference list,
:class:`~flystar.align.MosaicToRef` aligns your star lists to it, and
:func:`~flystar.analysis.startable_to_radec` converts the result back to RA,
Dec, proper motions and parallax.
:meth:`~flystar.startables.StarTable.shift_reference_frame` applies velocity
and parallax offsets to both the fitted motion parameters and the time-series
astrometry when you only want to move a relative frame onto Gaia's.

The derivations, the size of each effect and the decisions behind the defaults
are in ``docs/plans/tangent_plane/tangent_plane_report.pdf`` in the
repository.

The frame
---------

The Gaia reference list is a plane of arcsec offsets about a fixed **projection
center** (the tangent point) that you choose:

- **Axes.** :math:`x` is west-positive and :math:`y` north-positive, like a
  north-up image: :math:`x = -\xi`, :math:`y = \eta`, with :math:`(\xi, \eta)`
  the standard (east, north) coordinates of the projection.
- **Center.** Given in ICRS, as a :class:`~astropy.coordinates.SkyCoord`, as
  numbers in degrees, or as sexagesimal strings (RA in hours). It does not move
  with the target. Put it near the middle of the field: projection errors grow
  with distance from it.
- **Epoch.** Each star's position is at its own catalog epoch, stored as
  ``t0`` (J2016.0 for DR3).
- **Parallax.** Positions are as seen from the **Solar System barycenter**,
  like Gaia's, so a star's fitted ``x0``, ``y0`` and parallax are directly
  comparable with Gaia's (see :doc:`motion_models`).

The ``projection`` keyword chooses how the sphere is flattened:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - ``projection``
     - What it is
   * - ``'gnomonic'``
     - **Default.** The tangent-plane (TAN) projection, the same as a FITS
       ``TAN`` WCS. Proper motions and their errors are rotated into the plane
       with the projection's Jacobian at each star.
   * - ``'flat'``
     - A scaled equirectangular projection,
       :math:`\xi = (\alpha - \alpha_0)\cos\delta_0`,
       :math:`\eta = \delta - \delta_0`, with proper motions and errors
       transformed consistently. It differs from ``'gnomonic'`` by about
       0.15 mas for a 10" adaptive-optics field at the Galactic Center, but by
       5 mas at 1' (17 mas at :math:`\delta_0 = +60^\circ`), growing as the
       square of the distance from the center.
   * - ``'flat_legacy'``
     - **Deprecated**, and will be removed in a future release. FlyStar's code
       path before 1.0, kept bit for bit: proper motions are copied into the
       plane unrotated, and ``x0_err`` carries the old
       :math:`\sigma_{\alpha*}\cos\delta_0` error. It adds no ``ra``/``dec``
       columns. Using it raises a ``DeprecationWarning``; use it only to
       reproduce earlier results.

Every table that :func:`~flystar.analysis.prepare_gaia_for_flystar` and
:func:`~flystar.analysis.project_gaia` return records its frame in ``meta``:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Key
     - Meaning
   * - ``projection``
     - ``'gnomonic'``, ``'flat'`` or ``'flat_legacy'``.
   * - ``proj_ra0``, ``proj_dec0``
     - The projection center (deg, ICRS).
   * - ``frame``
     - ``'icrs'``.
   * - ``parallax_ref``
     - ``'ssb'``: parallax measured from the Solar System barycenter.
   * - ``data_release``, ``ref_epoch``
     - The Gaia release and its catalog epoch.
   * - ``bright_pm_corrected``
     - Whether the bright-star proper-motion correction was applied.
   * - ``epoch``, ``include_parallax``
     - :func:`~flystar.analysis.project_gaia` only: the epoch projected to, and
       whether the parallax shift was added.

Building the reference list
---------------------------

.. code-block:: python

   from astropy.coordinates import SkyCoord
   from flystar import analysis

   center = SkyCoord('17:51:40.2082 -29:53:26.502', unit=('hourangle', 'deg'))

   gaia = analysis.query_gaia(center, search_radius=30.0)        # arcsec

   # Each star at its catalog epoch, with its proper motion and parallax,
   # ready to use as the reference list for MosaicToRef.
   ref = analysis.prepare_gaia_for_flystar(gaia, center)

   # Or: Gaia's positions at one epoch, as a StarList. The barycentric
   # parallax shift for an observer at the Earth is included by default.
   lis = analysis.project_gaia(gaia, 2021.37, center)

Things to know:

- :func:`~flystar.analysis.project_gaia` moves each star **on the sky** from
  its catalog epoch to ``epoch`` and only then projects it, so the result does
  not depend on the order of the two steps. Its errors include Gaia's
  correlations between position, proper motion and parallax.
- **Parallax is included by default** (``include_parallax=True``). ``epoch``
  is then taken as an exact UTC decimal year. Stars without a Gaia parallax
  are not shifted. Pass ``include_parallax=False`` for a table that has no
  parallax columns.
- ``correct_bright_pm=True`` applies the Cantat-Gaudin & Brandt (2021)
  correction to the proper motions of stars with :math:`G \le 13`. Their
  motions are rotated relative to the faint-star frame by up to a few tens of
  :math:`\mu`\ as/yr, which matters when bright and faint reference stars are
  mixed. It is off by default and supports DR3 (and EDR3) only.
- The tables keep each star's ``ra`` and ``dec`` (deg) as columns.

Back to RA and Dec
------------------

:func:`~flystar.analysis.startable_to_radec` inverts the frame. It returns
a table with Gaia's column names and units: ``ra``, ``dec``, ``ra_error``,
``dec_error``, ``pmra``, ``pmdec``, their errors, ``parallax`` and
``parallax_error``, plus ``ref_epoch`` and the spherical offsets ``dlon``,
``dlat`` from the reference point.

You must pass the frame: the center ``ra_ref``, ``dec_ref`` and the
``projection`` (keyword only) are required. The function never reads them
from the table's ``meta``, because an alignment can shift, scale or rotate
its output relative to the reference list. For a table aligned to a Gaia
reference list, take them from that list's ``meta``:

.. code-block:: python

   from flystar import align

   msc = align.MosaicToRef(ref, star_lists, ...)
   msc.fit()
   tab = msc.ref_table

   # The frame of the Gaia reference list.
   frame = dict(ra_ref=ref.meta['proj_ra0'], dec_ref=ref.meta['proj_dec0'],
                projection=ref.meta['projection'])

   radec = analysis.startable_to_radec(tab, **frame)       # each star at its t0
   radec_2020 = analysis.startable_to_radec(tab, **frame, epoch=2020.0)

The center can also be a SkyCoord (with ``dec_ref`` omitted) or a
sexagesimal string, as for :func:`~flystar.analysis.prepare_gaia_for_flystar`.
``parallax_ref`` (default ``'ssb'``) is only recorded in the output ``meta``.

For a frame that is offset, in other units or rotated, ``ra_ref``,
``dec_ref`` give the ICRS position of the plane point ``(x_ref, y_ref)``
(default ``(0, 0)``), ``scale`` the arcsec per unit (for a frame in pixels),
and ``pa`` the position angle of :math:`+y` east of north:

.. code-block:: python

   radec = analysis.startable_to_radec(tab, ra_ref=center, x_ref=512.0, y_ref=512.0,
                                       projection='gnomonic', scale=0.00994, pa=0.7)

``dlon`` and ``dlat`` are astropy's spherical offsets
(:meth:`~astropy.coordinates.SkyCoord.spherical_offsets_to`), which do not
depend on any projection. They are **not** the same as ``x0``, ``y0``: the two
differ at third order in the distance from the reference, by about 0.2 mas at
5' and 46 mas at 30'. Compare RA and Dec, not offsets, across frames.

Note that :func:`~flystar.analysis.query_gaia` contacts the live Gaia TAP
service and the astroquery version pinned here exposes no timeout, so a slow
day at ESA will block rather than fail. Cache the catalog once and read it from
disk in anything automated.
