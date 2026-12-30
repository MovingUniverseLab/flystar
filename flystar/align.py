import os
import gc
import pdb
import copy
import pickle
import warnings
import datetime
import functools
import numpy as np
import re
import matplotlib.pyplot as plt
from tqdm import tqdm
from flystar import match, transforms, plots, motion_model
from flystar.starlists import StarList
from flystar import startables
from flystar.startables import StarTable
from astropy.table import Table, Column, vstack
from astropy.utils.exceptions import AstropyUserWarning


# Columns the alignment reads or writes, besides the motion-model parameters
# (and names ending in '_orig' or starting with 'bic_').
ALIGNMENT_COLUMNS = ('name', 'x', 'y', 'm', 'xe', 'ye', 'me', 't', 'w', 'use_in_trans',
                     'n_detect', 'n_detect_list', 'detect', 'n_params', 'm0', 'm0_err',
                     'motion_model_input', 'motion_model_used', 'motion_model_selected',
                     'motion_model_from_ref', 'update_ref_motion', 'used_in_trans',
                     'idx_in_list', 'name_key', 'ref_orig', 'from_ambiguous', 'chi2_x',
                     'chi2_y')


def alignment_columns(colnames, keep_columns=None):
    """
    Split column names into those the alignment carries and the rest.

    Parameters
    ----------
    colnames : list of str
        Column names, in table order.
    keep_columns : list of str or None, optional
        Extra names to carry. By default None.

    Returns
    -------
    working : list of str
        The names the alignment carries, in table order: ALIGNMENT_COLUMNS,
        every motion-model parameter (with errors and fixed values), names
        ending in ``_orig`` or starting with ``bic_``, and keep_columns.
    extra : list of str
        The other names, in table order.
    """
    # Every name FlyStar reads or writes.
    known = set(ALIGNMENT_COLUMNS)
    known |= set(motion_model.all_motion_model_param_names(with_errors=True,
                                                           with_fixed=True))
    if keep_columns:
        known |= set(keep_columns)

    working = [name for name in colnames
               if (name in known) or name.endswith('_orig') or name.startswith('bic_')]
    extra = [name for name in colnames if name not in working]

    return working, extra


def trim_to_alignment_columns(star_list, keep_columns=None):
    """
    A copy of a starlist with only the columns the alignment carries.

    Parameters
    ----------
    star_list : StarList
        The list to trim. Not modified.
    keep_columns : list of str or None, optional
        Extra names to carry. By default None.

    Returns
    -------
    StarList
        ``star_list`` itself if it has nothing to drop; otherwise a new
        table sharing the kept columns' data, with the same meta.
    """
    _, extra = alignment_columns(star_list.colnames, keep_columns)
    if len(extra) == 0:
        return star_list

    # A new table over the same column data, minus the extras.
    trimmed = star_list.__class__(star_list, copy=False)
    trimmed.remove_columns(extra)

    return trimmed


def _carry_alignment_columns(fit_method):
    """
    Run a fit() on starlists trimmed to the alignment columns.

    Parameters
    ----------
    fit_method : function
        MosaicSelfRef.fit or MosaicToRef.fit. It must call
        ``self.restore_columns(add_to_ref_table=True)`` once the final
        pass is done.

    Returns
    -------
    function
        The wrapped fit: it trims the lists before the fit and, if the
        fit raises, puts the full lists back.
    """
    @functools.wraps(fit_method)
    def wrapper(self, *args, **kwargs):
        self.trim_columns()
        try:
            out = fit_method(self, *args, **kwargs)
        finally:
            # A no-op after a fit that restored the columns itself.
            self.restore_columns()
        return out

    return wrapper


class MosaicSelfRef(object):
    """
    Align a stack of starlists to a reference frame built from the lists
    themselves.

    The first iteration uses one of the input lists (``ref_index``) as the
    reference. Every iteration after that aligns against the sigma-clipped
    average of all the lists, so the reference frame is progressively defined
    by the whole stack rather than by any single list. Use
    :class:`MosaicToRef` instead when the alignment should be tied to an
    external reference catalog (Gaia, say) that is not one of the starlists.

    Construct the object with the alignment settings, then call
    :meth:`fit` to run the alignment. The results are left on the object:
    ``ref_table`` (the combined :class:`~flystar.startables.StarTable`) and
    ``trans_list`` (one transformation per starlist). The input starlists
    are kept as ``star_lists``, which is what maps
    ``ref_table['idx_in_list']`` back to per-list names -- see
    :func:`names_in_list`.

    See :meth:`__init__` for the full list of settings.

    Attributes
    ----------
    ref_table : StarTable
        The combined table produced by :meth:`fit`, holding both the
        per-list (2D) quantities and the averaged (1D) ones.
    trans_list : list of transforms.Transform2D
        The best-fit transformation for each starlist, in input order.
    trans_list_inverse : list of transforms.Transform2D
        The reference-to-starlist transformations. Only present when the
        object was constructed with ``calc_trans_inverse=True``.

    Examples
    --------

    .. code-block:: python

        msc = align.MosaicSelfRef(list_of_starlists, dr_tol=[1.0, 0.5],
                                  ref_index=0, dm_tol=[2.0, 1.0],
                                  trans_class=transforms.PolyTransform,
                                  trans_args={'order': 1})
        msc.fit()
        msc.ref_table['x0']    # averaged positions
        msc.trans_list[0].px   # transformation for the first starlist

    Most settings take either a single value, used for the whole run, or a
    schedule of one value per iteration; the number of passes is the length
    of the longest schedule given. ``trans_args`` and ``mag_lim`` go one
    level further and also take a value per starlist:

    .. code-block:: python

        # Three starlists, two iterations.
        msc = align.MosaicSelfRef(
            list_of_starlists,
            dm_tol=1.0,                               # one value, every iteration
            dr_tol=[1.0, 0.5],                        # one per iteration
            outlier_tol=[None, 3.0],                  # no clipping on the first pass
            trans_args=[{'order': 1}, {'order': 2}],  # raise the order as it converges
            mag_lim=[13, 19],                         # one [min, max] everywhere
        )

    The same run, but now the third list is a wide-field camera whose
    distortion a shared order cannot absorb. The nested form is
    ``(N_iters, N_lists)``: one entry per starlist, per iteration.

    .. code-block:: python

        msc = align.MosaicSelfRef(
            list_of_starlists,
            dr_tol=[1.0, 0.5],
            trans_args=[[{'order': 1}, {'order': 1}, {'order': 2}],   # pass 1
                        [{'order': 2}, {'order': 2}, {'order': 3}]],  # pass 2
            mag_lim=[[[13, 19], [13, 19], [14, 20]],                  # pass 1
                     [[13, 19], [13, 19], [14, 20]]],                 # pass 2
        )

    A flat list always indexes iterations, never starlists, even when its
    length happens to equal the number of lists. Per-list settings therefore
    always use the nested form, and a single pass of them has an outer
    length of 1:

    .. code-block:: python

        # One pass; each list gets its own transformation order.
        trans_args=[[{'order': 1}, {'order': 1}, {'order': 2}]]
    """
    def __init__(
            self,
            list_of_starlists,
            dr_tol,
            starlist_vertices=None,
            # Alignment parameters
            ref_index=0,
            dm_tol=None,
            outlier_tol=None,
            matching='chi2',
            dchi2_tol=9.0,
            match_sigma_pos=None,
            match_sigma_mag=None,
            name_match=False,
            name_match_dr_tol=None,
            name_match_exclude=('star',),
            ambiguous='new_row',
            final_unmatched='drop',
            final_ambiguous='drop',
            # Transformation parameters
            trans_class=transforms.PolyTransform,
            trans_args={'order': 1},
            trans_input=None,
            trans_weights=None,
            init_order=1,
            init_guess_mode='miracle',
            briteN=None,
            ignore_contains='star',
            calc_trans_inverse=False,
            # Magnitude parameters
            mag_trans=True,
            mag_lim=None,
            # Motion model parameters
            motion_models=['Empty', 'Fixed'],
            fixed_params_dict=None,
            vel_weights='var',
            absolute_sigma=True,
            min_epochs=None,
            min_baseline=None,
            model_selection='count',
            model_selection_at='iteration',
            # Advanced options
            inherit_n_detect=True,
            keep_ref_orig=False,
            keep_columns=None,
            iter_callback=None,
            save_path=None,
            save_plot=True,
            save_object=True,
            save_format='hdf5',
            prefix_name='msr',
            verbose=True
    ):
        """
        Make a mosaic object by passing in a list of starlists and then running fit().

        Parameters
        ----------
        list_of_starlists : array of StarList objects
            An array or list of flystar.starlists.StarList objects (which are Astropy Tables).
            There should be one for each starlist and they must contain 'x', 'y', and 'm' columns.

            Each starlist may carry a per-detection weight column 'w' (finite,
            >= 0). It decides, epoch by epoch, which detections help derive that
            list's transformation, and how much:

            w == 0
                The detection takes no part in the transformation: not in the
                initial guess, the transformation match, the outlier
                rejection, the fit or the bootstrap. It is still matched and
                averaged into the output.
            w > 0
                The detection may be used, and its fit weight is
                w * weight_from_keyword (see trans_weights).

            A list without 'w' has w = 1 everywhere. A starlist's own
            'use_in_trans' column is an alias for w in {0, 1}: False means
            w = 0. With both columns, the weight is w where use_in_trans is
            True and 0 where it is False. A usable detection can still be left
            out by mag_lim or the outlier rejection. There is no reference-side
            w: reference stars are selected by the reference table's
            'use_in_trans', as before. When any list has 'w' or 'use_in_trans',
            ref_table carries each matched detection's weight in a per-list
            'w' column.
        starlist_vertices : list or array, optional
            A list or array of polygon vertices coordinates for each starlist. Initial guess will only use stars in overlapping regions defined by these polygons.
            Shape of (N_lists, N_vertices, 2) in the format of [[x1, y1], [x2, y2], ..., [xN, yN]] for each starlist, by default None
        ref_index : int, optional
            The index of the reference epoch. (default = 0). Note that this is the reference
            list only for the first iteration. Subsequent iterations will utilize the sigma-clipped
            mean of the positions from all the starlists.
        dr_tol : float, list or array
            The delta-radius (dr) tolerance for matching in units of the reference
            coordinate system. Required: matching is a radius search, so there is no
            meaningful default. This is a list of dr values, one for each iteration of
            matching/transformation, or a single value used for every iteration.
        dm_tol : float, list or array, or None, optional
            The delta-magnitude (dm) tolerance for matching in units of the reference coordinate system.
            This is a list of dm values, one for each iteration of matching/transformation,
            or a single value used for every iteration. None (the default) places
            no magnitude cut on the match, matching on position alone.
        outlier_tol : float, list or array, optional
            The outlier tolerance (in units of sigma) for rejecting outlier stars.
            This is a list of tol values, one for each iteration of matching/transformation,
            or a single value used for every iteration, by default None.

            The number of iterations is the length of the longest of ``dr_tol``,
            ``dm_tol``, ``outlier_tol`` and ``trans_args``; single values are
            broadcast to it, and two sequences of differing length are an error.
            All single values therefore means a single iteration.
        matching : str, optional
            How a star with more than one candidate inside the tolerances is
            resolved, and how one-to-one is enforced. 'chi2' (default) scores
            candidates as (dr/sigma_pos)^2 + (dm/sigma_mag)^2, with the scales
            measured from the starlists themselves, and keeps reciprocal best
            pairs that win by dchi2_tol. See match.match_chi2 for the details.
            'legacy' keeps the historical behavior: a multi-candidate star
            is matched only if its nearest candidate in position is also its
            nearest in magnitude. In a crowded field that discards good matches -- a
            candidate 20x closer loses to one a few hundredths of a magnitude
            nearer -- and each discarded star then becomes a duplicate
            reference row that makes the next starlist ambiguous in turn, so
            one split seeds the next.
            By default 'chi2'.
        dchi2_tol : float, optional
            matching='chi2' only. How much better the best candidate must be
            than the runner-up, in chi^2. Default 9.0, a 3-sigma margin. Below
            it the star is treated as genuinely ambiguous and left unmatched, by default 9.0.
        match_sigma_pos : float or None, optional
            matching='chi2' only. Position scale for the chi^2, in reference
            coordinate units. None (default) measures it from the unambiguous
            pairs of each starlist, so no error columns are required, by default None.
        match_sigma_mag : float or None, optional
            matching='chi2' only. Magnitude scale for the chi^2. None (default)
            measures it the same way.
            If not provided, will be None for each iteration, by default None.
        name_match : bool or {'override', 'tiebreak'}, optional
            Match stars by name. 'override' (or True): a starlist star with a
            name that is not anonymous and is unique in its list is paired
            with the same-name reference row within ``name_match_dr_tol``
            before positional matching, overriding the dr_tol/dm_tol checks
            (no magnitude check on name pairs). 'tiebreak': java align's
            rule, names decide only matches that position and magnitude
            leave ambiguous. See match.match, Notes. Names starting with any
            string in ``name_match_exclude`` are anonymous. Rows added during
            the alignment keep their plain starlist name in a 'name_key'
            column, so later lists can match them by name; if another row
            already holds that name, the key is blank and the row is matched
            by position only. Name pairs enter
            the transformation only for use_in_trans rows, and are still
            subject to outlier rejection. By default False (positions and
            magnitudes only; output unchanged).
        name_match_dr_tol : float or list of float, optional
            Largest separation for a same-name pair, in reference coordinate
            units; one value, or one per iteration (the last is used for the
            final matching). Independent of, and may exceed, dr_tol.
            Required when name_match is on.
        name_match_exclude : tuple of str, optional
            Name prefixes that mark a star as anonymous, by default
            ('star',).
        ambiguous : {'new_row', 'drop'}, optional
            What the iterations do with an ambiguous detection: one that had
            a reference candidate inside dr_tol (and dm_tol), but was matched
            to none, because no candidate won clearly or its candidate went
            to another detection (see the status of :func:`match.match`).
            'new_row' (default, the earlier behavior) adds it as a new row,
            like an unmatched detection; such rows can duplicate an existing
            star. 'drop' leaves it out of this list's rows for the iteration.
            Unmatched detections, with no candidate, always become new rows
            in the iterations: that is how stars missing from the reference
            are found.
        final_unmatched : {'drop', 'new_row'}, optional
            What the final re-match (:meth:`match_lists`) does with a
            detection that has no reference candidate. 'drop' (default, the
            earlier behavior) leaves it out of the output and records it in
            ``self.dropped_detections``. 'new_row' adds a row for it, right
            after its list is matched, so later lists can match the same
            star to that row: a star found in several lists gets one row.
        final_ambiguous : {'drop', 'new_row'}, optional
            The same for an ambiguous detection in the final re-match. 'drop'
            (default) records it in ``self.dropped_detections``; 'new_row'
            adds a row for it and marks it in the boolean column
            ``from_ambiguous``, since such a row may split an existing star.
            Cost of 'new_row' for both (35-list mosaics, see
            docs/benchmark_alignment.rst): 5-11% more runtime; memory grows
            with the rows added (2x on a crowded field where the final pass
            added 14,000 rows to 10,000).
        trans_class : transforms.Transform2D object (or subclass), optional
            The transform class that will be used to when deriving the optimal
            transformation parameters between each list and the reference list, by default transforms.PolyTransform.
        trans_args : dict, list of dict, or list of list of dict, optional
            Extra keywords needed by the transformation object (for instance,
            "order"). Carries a per-list axis as well as a per-iteration one,
            and is normalized to (N_iters, N_lists). Accepted forms, which
            mirror ``mag_lim``'s:

            - ``{'order': 2}`` -- those arguments everywhere,
            - ``[{...}, ...]`` of length N_iters -- per iteration, the same
              for every starlist (e.g. increasing order in later iterations),
            - ``[[{...}, ...], ...]`` of shape (N_iters, N_lists) -- fully
              specified, giving individual starlists their own arguments.

            As with ``mag_lim`` the single axis indexes ITERATIONS, so that
            one axis means the same thing across every schedule argument; a
            flat list is never read as per-list. Per-list arguments therefore
            always use the nested form, and a single iteration of them is
            ``[[...]]``, with an outer length of 1. Use it when one list needs
            a different transformation from the rest -- a different
            instrument, or a detector whose distortion the shared order does
            not capture. By default {'order': 1}.
        trans_input : transform object, or array or list of them, optional
            If not None, then this should contain an array or list of transform
            objects that will be used as the initial guess in the alignment and matching.
            There must be one per starlist, in the same order; entries may be
            None. A single transform object (rather than a sequence) is used as
            the initial guess for every starlist.
            By default None.
        trans_weights : str, optional
            Either None (def), 'both,var', 'list,var', or 'ref,var' depending on whether you want
            to weight by the positional uncertainties (variances) in the individual starlists, or also with
            the uncertainties in the reference frame itself.  Note weighting only works when there
            are positional uncertainties availabe. Other options include 'both,std', 'list,std', 'list,var'.
            By default None.
        init_order : int, optional
            The order of the initial transformation used for the first iteration, by default 1.
        init_guess_mode : str, optional
            If no initial transformations are passed in via the trans_input keyword, then we have
            to make the initial transformation and matching blindly. We can do this in a couple of
            different ways. Options are 'miracle' or 'name' (see trans_initial_guess() for more details).
            By default 'miracle'.
        ignore_contains : str or None, optional
            Only used when init_guess_mode='name'. Names containing this
            substring are left out of the name match. The default 'star'
            is there because auto-detected sources are conventionally
            labelled star_1, star_2, ... per epoch -- those indices are
            per-list detection numbers, not stable identities, so matching
            on them pairs unrelated stars. Genuinely named sources (S0-2,
            irs16NE, ...) mean the same thing in every list.
            Pass None to match on every name, which is what you want when
            the names really are stable identifiers across epochs (a
            cross-matched catalog, or synthetic data). '' is rejected
            rather than treated as "off": every name contains the empty
            string, so it would discard everything. By default 'star'.
        briteN : int, optional
            If init_guess_mode is 'miracle', this is the number of brightest stars to use in the miracle match.
            Default is min(50, len(star_list)).
        calc_trans_inverse : boolean, optional
            If true, then calculate the inverse transformation (from reference to starlist)
            in addition to the normal transformation (from starlist to reference). The inverse
            calculation is calculated by switching the order to the positions in match_and_transform.
            The inverse transformations are saved in self.trans_list_inverse.
            self.trans_list_inverse doesn't exist if calc_trans_inverse == False, by default False.
        mag_trans : bool, optional
            If true, this will also calculate and (temporarily) apply a zeropoint offset to
            magnitudes in each list to bring them into a common magnitude system. This is
            essential for matching (with finite dm_tol) starlists of different filters or
            starlists that are not photometrically calibrated. Note that the final_table columns
            of 'm', 'm0', and 'm0_err' will contain the transformed magnitudes while the
            final_table column 'm_orig' will contain the original un-transformed magnitudes.
            If mag_trans = False, then no such zeropoint offset it applied at any point, by default True.
        mag_lim : array, optional
            Magnitude range on the starlists used for finding the
            transformations, applied BEFORE the magnitude transformation. Its
            single axis indexes iterations, exactly like dr_tol, dm_tol and
            outlier_tol:

            =========================  =========================================
            shape                      meaning
            =========================  =========================================
            None                       no limit anywhere (default)
            ``(2,)``                   one [min, max] everywhere
            ``(N_iters, 2)``           per iteration, same for every list
            ``(N_iters, N_lists, 2)``  per iteration and per list
            =========================  =========================================

            Per-starlist limits are given with the 3D form. Note that the 2D
            form previously meant ``(N_lists, 2)``; it now means
            ``(N_iters, 2)`` so that one axis means the same thing across every
            schedule argument, by default None.
        motion_models : list of MotionModel or str, or str, optional
            Motion models or their names to use for new or unassigned stars. 
            'Empty' and 'Fixed' will always be added. Can be a single string (e.g., 
            'Linear') or a list of motion models string or class 
            (e.g., ['Linear', 'Parallax'], [Linear, Acceleration])
            Note that the provided motion models have to have different numbers of 
            parameters, otherwise the code will not know which one to use for new stars.
            The most complex motion model will be used for new stars, by default None.
        fixed_params_dict : None or dict, optional
            Dictionary of motion model fixed parameters, e.g., ra, dec, pa, obsLocation, 
            t0, etc. See motion_model classes for details.
            By default None.
        vel_weights : str, optional
            Either 'var' (def) or 'std', depending on whether you want to weight the motion model
            fits by the variance or standard deviation of the position data, by default 'var'.
        min_epochs : dict or None, optional
            Per-run minimum number of distinct epochs before a model is
            chosen, from model name to count, e.g. {'Parallax': 4}. A model
            left out uses its class attribute (MotionModel.min_epochs). Not
            for 'Empty' or 'Fixed'. By default None.
        min_baseline : dict or None, optional
            Per-run minimum time span of a star's detections before a model
            is chosen, from model name to span in the units of t, e.g.
            {'Linear': 1.0, 'Acceleration': 4.0}. A star below it is demoted
            like a star with too few epochs (a held Orbit is not). Not for
            'Empty' or 'Fixed'. By default None (no baseline gate). Costs
            under 7% runtime on 35-list mosaics; on lists spanning a fraction
            of the motion's time scale it can save much more, by keeping
            Linear fits from fragmenting the mosaic.
        model_selection : {'count', 'bic'}, optional
            How each star's motion model is chosen. 'count' (default): the
            most complex model its epochs (and min_baseline) support. 'bic':
            at the selection points set by model_selection_at, each star is
            fit with every model those checks allow and keeps the one with
            the lowest BIC = chi2_x + chi2_y + k ln(2N) (k fit parameters, N
            valid epochs); motion_model_input stays a ceiling. The choice is
            written to 'motion_model_selected' and each candidate's BIC to
            'bic_<model>'. Requires xe and ye. With vel_weights='std' the
            chi2 is not on its usual scale, so BIC differences are not
            calibrated. The bootstrap reuses the final choice and does not
            compare models again, so its errors leave out the uncertainty in
            the choice. Cost on 35-list mosaics: 4-7% more runtime with
            model_selection_at='iteration', 0-4% with 'final'; no change in
            memory or in the bootstrap's runtime.
        model_selection_at : {'iteration', 'final'}, optional
            With model_selection='bic', where models are compared: the
            per-list updates inside an iteration always use the count rule.
            'iteration' (default): after the last list of each iteration and
            in the final pass; between those points, the per-list updates
            treat 'motion_model_selected' as a ceiling, so the choice reaches
            the matching. 'final': only in the final pass. The comparison is
            not capped by an earlier choice. By default 'iteration'.
        absolute_sigma : bool, optional
            Controls how x0_err/y0_err/m0_err (and Linear/Acceleration/
            Parallax's own fit_param_errs) are computed, for every star
            regardless of which motion model actually ends up fitting it --
            stars combined via a plain weighted average (Fixed/Empty-eligible
            stars, via StarTable.combine_lists) and stars fit with
            Linear/Acceleration/Parallax etc. (via MotionModel.run_fit) both
            honor this the same way. If True (default), the formal
            error-propagated uncertainty, trusting the per-epoch input
            errors (xe/ye/me) as correct. If False, that propagated
            uncertainty is instead rescaled by sqrt(chi2/dof) (scipy's own
            absolute_sigma=False convention) -- how much the epochs actually
            disagree, regardless of what their individual errors claim. More
            honest than absolute_sigma=True when input errors are
            systematically underestimated, at the cost of not shrinking as
            more epochs are added (unlike a true standard-error-of-the-mean).
            See StarTable.combine_lists and MotionModel.run_fit for details.
            By default True.
        inherit_n_detect : bool, optional
            If True, and an input starlist already has its own 'n_detect' column
            (e.g. it is itself the output of a previous, lower-level align pass),
            use that starlist's own n_detect value -- instead of counting 1 --
            as the contribution from that starlist when computing this mosaic's
            n_detect. So a star's final n_detect reflects the total number of
            raw detections it represents, however many alignment layers deep.
            Starlists without their own 'n_detect' still contribute 1 per
            detection, same as when this is False. By default True.
        keep_ref_orig : bool or 'footprint', optional
            Which rows of the reference list (``ref_orig``) survive the
            cleanup that removes rows with no detections, after each
            iteration and after the final pass.

            False
                Remove them like any other row (the earlier behavior).
            'footprint'
                Keep those whose reference position falls inside the lists'
                footprint: the union of the convex hulls of each list's
                detections, transformed into the reference frame. Rows
                outside every list are removed.
            True
                Keep all of them.

            During the iterations a kept row with no detections gets its
            reference-list values back (position, magnitude and motion
            model), so the next pass matches against the reference rather
            than against a refit with no data. In the final catalog it has
            ``n_detect = 0`` and is ``Empty``, with NaN parameters and
            infinite errors, unless it is frozen (``update_ref_motion``
            False). Rows whose names repeat in the reference list are kept
            but not restored. By default False. On 35-list mosaics either
            setting costs under 4% runtime.

            Every cleanup is recorded: ``self.removed_rows`` holds one entry
            per cleanup (the stage, and the removed rows' names and
            ``ref_orig`` flags), and ``ref_table.meta`` holds the counts in
            'n_removed_rows', 'n_removed_ref_orig' and 'n_kept_ref_orig',
            one value per cleanup.
        keep_columns : None, 'all' or list of str, optional
            Which starlist columns the iterations carry. By default (None),
            only the columns the alignment uses: name, x, y, m, xe, ye, me,
            t, w, use_in_trans, n_detect, the motion-model columns and the
            columns FlyStar writes itself. The reference list's other
            columns are added to ref_table at the end of fit(), per list,
            filled through 'idx_in_list': the values and the placeholders
            for undetected stars are the same as when they are carried, but
            the columns come after the others, and an iter_callback sees
            them only in its last call (after the final pass). Leaving them
            out saves memory and time when the lists have many columns. A
            list of names adds those columns to the working set, for example
            columns an iter_callback reads. 'all' carries every column
            through the iterations, as before; with 20 extra columns on 35
            lists that costs 15% more runtime and memory at 10^4 stars per
            list, and about 30% at 10^5.
        iter_callback : None or function, optional
            A function to call (that accepts a StarTable object and an iteration number)
            at the end of every iteration, and once more after the final
            re-matching pass with an index equal to the number of iterations
            (one past the last iteration), so that last call can be told apart
            from the end of the last iteration. Useful for plotting or printing state, and for
            rejecting stars between iterations: the table handed in is the live
            ref_table, so setting `use_in_trans = False` on a row excludes it
            from subsequent transformations while keeping the star in the
            output, by default None.
        save_path : str, optional
            Directory to save fit results to: PREFIX_input.txt (the fit
            parameters), PREFIX_ref_table.<ext> (self.ref_table, extension
            set by save_format), and PREFIX_trans_list.pkl (self.trans_list
            -- the derived transform objects, which aren't plain data and so
            need pickling). If calc_trans_inverse is True,
            PREFIX_trans_list_inverse.pkl (self.trans_list_inverse) is also
            saved. calc_bootstrap_errors writes
            PREFIX_ref_table_bootstrap.<ext> (and PREFIX_bootstrap.pkl when
            save_object is True) to the same directory. By default None
            (nothing saved).
        save_plot : bool, optional
            If save_path is set, also save a transformation diagnostic plot
            for every (starlist, iteration) under
            save_path/transformation_plots/iterN/. These are a real cost on
            large starlists (an unthinned scatter of every star, saved at
            dpi=300, once per starlist per iteration) -- set to False to
            keep saving results without paying for them. Ignored if
            save_path is None. By default True.
        save_object : bool, optional
            If save_path is set, also pickle the entire mosaic object (self)
            to PREFIX.pkl. This is a much heavier, less stable file
            than the ref_table.hdf5/trans_list.pkl saved by default (it's
            tied to flystar's class definitions, so it can break across
            flystar versions) -- but it lets you reload the whole object
            later (e.g. `with open(...) as f: msc = pickle.load(f)`) and
            keep using its normal instance methods (e.g.
            calc_bootstrap_errors) with their usual, self-contained
            parameter list, rather than having to supply every piece of
            alignment config by hand. Ignored if save_path is None. By
            default True.
        save_format : {'hdf5', 'fits', 'pkl'}, optional
            File format for PREFIX_ref_table.<ext>. 'hdf5' (default) stores
            nan as plain nan and has no header keyword length limit.
            'fits' round-trips nan through a MaskedColumn on read (silently
            changing every nan-containing column's dtype), and FITS header
            keywords are capped at 8 characters, so meta keys longer than
            that (e.g. 'list_times') are written using the HIERARCH
            convention -- handled here on a column-sharing copy of
            ref_table, so self.ref_table's own meta keys are never renamed.
            'pkl' pickles self.ref_table directly: slower to load and tied
            to flystar's/astropy's class definitions like save_object, but
            preserves every column and meta key exactly as-is. Ignored if
            save_path is None. By default 'hdf5'.
        prefix_name : str, optional
            Prefix for the saved file names (see save_path), by default 'msr'.
        verbose : bool or int (0 to 9, inclusive), optional
            Controls the verbosity of print statements. (0 least, 9 most verbose).
            For backwards compatibility, 0 = False, 9 = True.
            (Note: technically right now no checks on whether the number is an integer or not...)

        Examples
        --------
        .. code-block:: python

            mtr = align.MosaicToRef(list_of_starlists,
                                    dr_tol=0.1, dm_tol=5,
                                    outlier_tol=[None], mag_lim=[13, 21],
                                    trans_class=transforms.PolyTransform,
                                    trans_args=[{'order': 1}],
                                    weights='both,std',
                                    init_guess_mode='miracle', verbose=False)
            mtr.fit()

            # Access a list of all the transformation parameters:
            trans_list = mtr.trans_list

            # Access the fully-combined reference table.
            stars_table = mtr.ref_table

            # Plot the magnitude of the first star vs. time:
            # Overplot the mean magnitude.
            plt.plot(stars_table['t'][0, :], stars_table['m'][0, :], 'k.')
            plt.axhline(stars_table['m0'][0])

            # Plot the X position of the first star vs. time:
            # Overplot the best-fit proper motion.
            times = stars_table['t'][0, :]
            plt.errorbar(times, stars_table['x'][0, :], yerr=stars_table['xe'][0, :])
            plt.axhline(stars_table['x0'][0] + stars_table['vx'][0]*(times - stars_table['t0'][0])), by default True.
        """
        # The number of iterations is just how long the per-iteration
        # schedules are. Every one of them gets a vote: whichever is given as
        # a sequence sets the count, and a single value is broadcast up to it
        # in fix_iterable_conditions(). dr_tol is required -- matching is a
        # radius search, so there is no meaningful default -- but it is not
        # privileged in setting the length, so dr_tol=0.5 with
        # dm_tol=[1., 0.5] is two passes at a constant radius. Two sequences
        # that disagree are still an error, raised in
        # fix_iterable_conditions(); only single values broadcast, so nothing
        # here can silently paper over a mismatch. mag_lim does not vote: its
        # [min, max] form is a pair, not a schedule, and would claim two
        # iterations.
        self.iters = max(schedule_len(tol)
                         for tol in (dr_tol, dm_tol, outlier_tol, trans_args))

        self.star_lists = list_of_starlists
        self.starlist_vertices = starlist_vertices
        self.ref_index = ref_index

        # Per-detection transformation weights: on when any list has 'w' or
        # 'use_in_trans'. Reading them checks each list's values.
        self.has_detection_weights = any(
            ('w' in sl.colnames) or ('use_in_trans' in sl.colnames)
            for sl in self.star_lists)
        for sl in self.star_lists:
            detection_weights(sl)
        self.dr_tol = dr_tol
        self.dm_tol = dm_tol
        self.trans_args = trans_args
        self.init_order = init_order
        self.mag_trans = mag_trans
        self.mag_lim = mag_lim
        self.trans_weighting = trans_weights
        self.vel_weighting = vel_weights

        # Motion-model gates and selection.
        gate_opts = (('min_epochs', min_epochs), ('min_baseline', min_baseline))
        for opt_name, opt_val in gate_opts:
            if opt_val is None:
                continue
            if not isinstance(opt_val, dict):
                raise ValueError(f"{opt_name} must be a dict from model name to "
                                 f"value, got {opt_val!r}")

            # Only models with motion parameters can be gated.
            known = motion_model.motion_model_map()
            for name in opt_val:
                if (name not in known) or (name in ('Empty', 'Fixed')):
                    raise ValueError(f"{opt_name}: {name!r} is not a model with "
                                     "motion parameters")
        if model_selection not in ('count', 'bic'):
            raise ValueError("model_selection must be 'count' or 'bic', "
                             f"got {model_selection!r}")
        if model_selection_at not in ('iteration', 'final'):
            raise ValueError("model_selection_at must be 'iteration' or 'final', "
                             f"got {model_selection_at!r}")
        self.min_epochs = min_epochs
        self.min_baseline = min_baseline
        self.model_selection = model_selection
        self.model_selection_at = model_selection_at
        self.trans_input = trans_input
        self.trans_class = trans_class
        self.calc_trans_inverse = calc_trans_inverse
        self.absolute_sigma = absolute_sigma
        self.inherit_n_detect = inherit_n_detect
        self.fixed_params_dict = fixed_params_dict
        # MosaicToRef overwrites this when the caller passes a list.
        # An empty value freezes nobody, which is today's refit.
        self.init_guess_mode = init_guess_mode
        self.briteN = briteN
        self.ignore_contains = ignore_contains
        self.iter_callback = iter_callback
        self.save_path = save_path
        self.save_plot = save_plot
        self.save_object = save_object
        if save_format not in ('hdf5', 'fits', 'pkl'):
            raise ValueError(f"save_format must be 'hdf5', 'fits', or 'pkl', got {save_format!r}")
        self.save_format = save_format
        self.prefix_name = prefix_name
        self.verbose = verbose

        if self.starlist_vertices is not None:
            import shapely
            self.reflist_polygon = shapely.make_valid(shapely.Polygon(self.starlist_vertices[self.ref_index]))
        else:
            self.reflist_polygon = None

        for ii in range(len(self.star_lists)):
            # Check x and y are 1d
            if self.star_lists[ii]['x'].ndim != 1 or self.star_lists[ii]['y'].ndim != 1:
                raise ValueError(f"StarList at index {ii} has x and y that are not 1D. x.ndim={self.star_lists[ii]['x'].ndim}, y.ndim={self.star_lists[ii]['y'].ndim}. Please flatten these columns to be 1D.")
            # Add list_time to meta if not present
            if 'list_time' not in self.star_lists[ii].meta:
                assert 't' in self.star_lists[ii].colnames, f"StarList at index {ii} does not have 'list_time' in meta and does not have 't' column. Please add one of these."
                unique_t = np.unique(self.star_lists[ii]['t'])
                assert unique_t.size == 1, f"The time values of starlist at index {ii} are not unique."
                self.star_lists[ii].meta['list_time'] = unique_t[0]

        if outlier_tol is None:
            self.outlier_tol = [None] * self.iters
        else:
            self.outlier_tol = outlier_tol

        self.matching = matching
        self.dchi2_tol = dchi2_tol
        self.match_sigma_pos = match_sigma_pos
        self.match_sigma_mag = match_sigma_mag
        if name_match is True:
            name_match = 'override'
        if name_match not in (False, None, 'override', 'tiebreak'):
            raise ValueError("name_match must be False, True, 'override' or "
                             f"'tiebreak', got {name_match!r}")
        self.name_match = name_match if name_match else False
        self.name_match_dr_tol = name_match_dr_tol
        self.name_match_exclude = tuple(name_match_exclude)

        # What happens to unmatched and ambiguous detections.
        for opt_name, opt_val in (('ambiguous', ambiguous),
                                  ('final_unmatched', final_unmatched),
                                  ('final_ambiguous', final_ambiguous)):
            if opt_val not in ('new_row', 'drop'):
                raise ValueError(f"{opt_name} must be 'new_row' or 'drop', "
                                 f"got {opt_val!r}")
        self.ambiguous = ambiguous
        self.final_unmatched = final_unmatched
        self.final_ambiguous = final_ambiguous

        # Organize motion models into a list of MotionModel classes, sorted by increasing number of parameters.
        self.motion_models = motion_model.organize_motion_models(motion_models)

        # if motion_model_for_new_star is None:
        #     self.motion_model_for_new_star = self.motion_models[-1]
        # elif isinstance(motion_model_for_new_star, str):
        #     assert motion_model_for_new_star in all_mm_map.keys(), f"motion_model_for_new_star must be in {list(all_mm_map.keys())}"
        #     self.motion_model_for_new_star = all_mm_map[motion_model_for_new_star]

        self.N_lists = len(self.star_lists)

        # Hard-coded values:
        self.use_ref_new = True
        self.update_ref_orig = True

        # Which reference rows survive the zero-detection cleanup.
        if keep_ref_orig is None:
            keep_ref_orig = False
        if keep_ref_orig not in (False, True, 'footprint'):
            raise ValueError("keep_ref_orig must be False, True or 'footprint', "
                             f"got {keep_ref_orig!r}")
        self.keep_ref_orig = keep_ref_orig

        # Which starlist columns the iterations carry.
        if isinstance(keep_columns, str) and (keep_columns != 'all'):
            keep_columns = [keep_columns]
        if (keep_columns is not None) and (keep_columns != 'all'):
            keep_columns = list(keep_columns)
            if not all(isinstance(name, str) for name in keep_columns):
                raise ValueError("keep_columns must be None, 'all' or a list of "
                                 f"column names, got {keep_columns!r}")
        self.keep_columns = keep_columns
        self._full_columns = None

        ##########
        # Error checking for parameters.
        ##########
        self.fix_iterable_conditions()  # fix dr_tol, dm_tol, outlier_tol, mag_lim, trans_args to be iterable.
        self.fix_name_match_dr_tol()

        # A single transformation object means "use this one as the initial
        # guess for every starlist", so replicate it up to one per list before
        # anything downstream tries to index or len() it. Note the entries are
        # the same object, not copies -- the alignment only reads an input
        # transformation and then replaces it with a derived one, exactly as
        # trans_args replicates a single dict across iterations.
        if (self.trans_input is not None) and (not isinstance(self.trans_input, (list, tuple, np.ndarray))):
            self.trans_input = [self.trans_input] * self.N_lists

        check_trans_input(self.star_lists, self.trans_input, self.mag_trans)

        ##########
        # Setup transformation lists and arguments.
        #     - Keep a list of the transformation objects for each epochs.
        #     - Load up previous transformations, if they exist.
        #     - Keep a list of trans_args, one for each starlist. If only a single
        #       is passed in, replicate for all star lists, all loop iterations.
        ##########
        self.setup_trans_info()
        return

    def fix_iterable_conditions(self):
        """
        Normalize the per-iteration settings into arrays of length ``iters``.

        ``iters`` is the length of the longest schedule, set in ``__init__``.
        ``dr_tol``, ``dm_tol`` and ``outlier_tol`` may each be given as a
        single value (used for every iteration) or as a sequence with one
        entry per iteration; single values are broadcast here and the lengths
        are checked, so two sequences that disagree are an error.
        ``trans_args`` is treated the same way, a bare dict being replicated
        for every iteration.

        ``mag_lim`` is normalized to shape ``(N_iters, N_lists, 2)``. Its
        accepted forms are:

        - ``None`` -- no magnitude cut anywhere,
        - ``[min, max]`` -- that cut on every list, every iteration,
        - ``(N_iters, 2)`` -- per iteration, the same for every list,
        - ``(N_iters, N_lists, 2)`` -- fully specified.

        Note that the single-axis form indexes ITERATIONS, matching
        ``dr_tol``/``dm_tol``/``outlier_tol``, so that one axis means the
        same thing across every schedule argument. Per-starlist limits must
        use the 3D form.

        Raises
        ------
        AssertionError
            If a sequence-valued setting has a length other than ``iters``,
            or ``mag_lim`` has a 3D shape other than
            ``(iters, N_lists, 2)``.
        ValueError
            If ``mag_lim`` has a shape that is not one of the forms above.
        """
        for name in ('dr_tol', 'dm_tol', 'outlier_tol'):
            tol = np.atleast_1d(getattr(self, name))
            if len(tol) == 1:
                tol = np.repeat(tol, self.iters)
            assert len(tol) == self.iters, \
                (f'len({name})={len(tol)} != iters={self.iters}. The per-iteration '
                 f'settings must be single values or sequences of the same length; '
                 f'iters is the longest one given.')
            setattr(self, name, tol)

        # Format self.mag_lim to be (N_iters, N_lists, 2) array. If only a single mag_lim is passed in, replicate for all lists.
        # mag_lim accepts, and is normalized to, (N_iters, N_lists, 2). Its
        # single-axis form indexes ITERATIONS, exactly like dr_tol, dm_tol and
        # outlier_tol:
        #   None                     -> no cut anywhere
        #   [min, max]               -> that cut on every list, every iteration
        #   (N_iters, 2)             -> per iteration, same for every list
        #   (N_iters, N_lists, 2)    -> fully specified
        # Per-starlist limits are expressed with the 3D form. The 2D form used
        # to mean (N_lists, 2); it now means (N_iters, 2), so that one axis
        # means the same thing across every schedule argument.
        if self.mag_lim is None:
            self.mag_lim = np.array([[None] * len(self.star_lists)] * self.iters)
        else:
            # asarray first, so lists work as readily as arrays.
            self.mag_lim = np.asarray(self.mag_lim)

            if (self.mag_lim.ndim == 1) and (len(self.mag_lim) == 2):
                # One pair for everything.
                self.mag_lim = np.array([[self.mag_lim] * len(self.star_lists)] * self.iters)
            elif (self.mag_lim.ndim == 2) and (self.mag_lim.shape == (self.iters, 2)):
                # Per iteration; same for every starlist.
                self.mag_lim = np.repeat(self.mag_lim[:, np.newaxis, :],
                                         len(self.star_lists), axis=1)
            elif self.mag_lim.ndim == 3:
                assert self.mag_lim.shape == (self.iters, len(self.star_lists), 2), \
                    (f'mag_lim must have shape (iters, N_lists, 2) = '
                     f'({self.iters}, {len(self.star_lists)}, 2), but has shape {self.mag_lim.shape}')
            else:
                extra = ''
                if self.mag_lim.ndim == 2 and self.mag_lim.shape == (len(self.star_lists), 2):
                    extra = (' Note that the 2D form now indexes iterations, not starlists, to match '
                             'dr_tol/dm_tol/outlier_tol. For per-starlist limits use the 3D form.')
                raise ValueError(
                    f'mag_lim must be None, a 2-element array, a (N_iters, 2) = '
                    f'({self.iters}, 2) array, or a (N_iters, N_lists, 2) = '
                    f'({self.iters}, {len(self.star_lists)}, 2) array. '
                    f'Got shape {self.mag_lim.shape}.' + extra
                )

        # trans_args carries a per-list axis as well as a per-iteration one and
        # is normalized to (N_iters, N_lists): a list of iterations, each one a
        # list holding one dict per starlist. Accepted forms mirror mag_lim's:
        #   {...}                        -> that dict everywhere
        #   [{...}, ...]   (N_iters)     -> per iteration, same for every list
        #   [[{...}, ...], ...]          -> (N_iters, N_lists), fully specified
        # As with mag_lim the single axis indexes ITERATIONS, so that one axis
        # means the same thing across every schedule argument -- a flat list is
        # never read as per-list. Per-list arguments therefore always use the
        # nested form, a single iteration of them being [[...]] with an outer
        # length of 1. The default stays a bare dict rather than a length-1
        # list because a bare dict remains valid for whatever `iters` turns out
        # to be, while a list has to be kept in sync with it by hand.
        n_lists = len(self.star_lists)
        if isinstance(self.trans_args, dict):
            self.trans_args = [self.trans_args] * self.iters
        assert len(self.trans_args) == self.iters, \
            (f'len(trans_args)={len(self.trans_args)} != iters={self.iters}. The '
             f'per-iteration settings must be single values or sequences of the '
             f'same length; iters is the longest one given.')

        rows = []
        for nn, entry in enumerate(self.trans_args):
            if isinstance(entry, dict):
                rows.append([entry] * n_lists)
                continue
            entry = list(entry)
            if not all(isinstance(d, dict) for d in entry):
                raise ValueError(
                    f'trans_args[{nn}] must be a dict, or a sequence of dicts with '
                    f'one entry per starlist. Got {entry!r}.'
                )
            if len(entry) != n_lists:
                raise ValueError(
                    f'trans_args[{nn}] has {len(entry)} entries but there are '
                    f'{n_lists} starlists. A per-list trans_args row needs one dict '
                    f'per starlist; pass a single dict to use it for all of them. '
                    f'Note the flat list form indexes iterations, not lists, so '
                    f'per-list arguments for a single iteration are [[...]].'
                )
            rows.append(entry)
        self.trans_args = rows

        return


    @_carry_alignment_columns
    def fit(self, processes=1, chunksize=None, match_workers=1, mp_star_threshold=100_000):
        """
        Using the current parameter settings, match and transform all the lists
        to a reference position. Note in the first pass, the reference position
        is just the specified input reference starlist. In subsequent iterations,
        this is updated.

        The ultimate outcome is the creation of self.ref_table. This reference
        table will contain "averaged" quantities as well as a big 2D array of all
        the matched original and transformed quantities.

        Averaged columns on ref_table:
        x0
        y0
        m0
        x0e
        y0e
        m0e
        additional motion_model columns

        Parameters
        ----------
        processes : int, optional
            Number of processes to use for parallel processing, maximum os.cpu_count(), by default 1 (no multiprocessing)
        chunksize : int, optional
            Chunk size for multiprocessing, by default None (auto)
        match_workers : int, optional
            Number of worker threads scipy uses for the KDTree neighbor search inside
            match.match(). Default is 1 (single-threaded), which is the safe choice on
            shared/multi-tenant machines where grabbing all cores would step on other
            users' jobs. Set to -1 to use all available CPU cores (measurably faster on
            large starlists, with no change in matching results -- the neighbor lists
            returned per query point are identical, order included, regardless of thread
            count), or to a specific positive integer to cap the thread count on a shared
            machine.
        mp_star_threshold : int, optional
            Minimum number of stars needing the per-star motion-model fitting
            path before a multiprocessing Pool is used for fitting, even if
            processes > 1. A star needs that path only when bootstrap > 0
            (bootstrap resampling isn't vectorized across stars). Below this
            threshold, fitting runs serially instead -- Pool startup/IPC
            overhead isn't worth it for small workloads. See
            StarTable.fit_motion_models for details. By default 100_000.

        Notes
        -----
        The fit calls ``gc.freeze()`` when it starts and ``gc.unfreeze()``
        before it returns. Objects that already exist (imported modules, the
        input starlists) are then skipped by the ``gc.collect()`` run after
        each starlist, which otherwise walks every tracked object in the
        process. A fit that raises leaves those objects frozen; call
        ``gc.unfreeze()`` to release them.
        """
        # Move every object that exists now (imported modules, input lists)
        # out of the collector's reach, so the gc.collect() after each list
        # only walks objects made during the fit. Undone before returning.
        gc.freeze()

        # Setup save_path:
        if self.save_path:
            if not os.path.exists(os.path.dirname(self.save_path)):
                os.makedirs(os.path.dirname(self.save_path))

        # Save input params
        input_filename = f'{self.prefix_name}_input.txt'
        input_dict = {
            'ref_index': self.ref_index,
            'iters': self.iters,
            'dr_tol': self.dr_tol,
            'dm_tol': self.dm_tol,
            'outlier_tol': self.outlier_tol,
            'matching': self.matching,
            'dchi2_tol': self.dchi2_tol,
            'match_sigma_pos': self.match_sigma_pos,
            'match_sigma_mag': self.match_sigma_mag,
            **({'name_match': self.name_match,
                'name_match_dr_tol': self.name_match_dr_tol,
                'name_match_exclude': self.name_match_exclude}
               if self.name_match else {}),
            'trans_class': self.trans_class,
            'trans_args': self.trans_args,
            'trans_input': self.trans_input,
            'trans_weights': self.trans_weighting,
            'init_order': self.init_order,
            'init_guess_mode': self.init_guess_mode,
            'calc_trans_inverse': self.calc_trans_inverse,
            'mag_trans': self.mag_trans,
            'mag_lim': self.mag_lim,
            'motion_models': self.motion_models,
            'fixed_params_dict': self.fixed_params_dict,
            'vel_weights': self.vel_weighting,
            'absolute_sigma': self.absolute_sigma,
            'min_epochs': self.min_epochs,
            'min_baseline': self.min_baseline,
            'model_selection': self.model_selection,
            'model_selection_at': self.model_selection_at,
            'keep_ref_orig': self.keep_ref_orig,
            'keep_columns': self.keep_columns,
            'ambiguous': self.ambiguous,
            'final_unmatched': self.final_unmatched,
            'final_ambiguous': self.final_ambiguous,
            'iter_callback': self.iter_callback,
            'save_path': self.save_path,
            'prefix_name': self.prefix_name,
            'verbose': self.verbose
        }
        if self.save_path is not None:
            if not os.path.exists(self.save_path):
                os.makedirs(self.save_path)
            with open(os.path.join(self.save_path, input_filename), 'w') as file:
                for key, value in input_dict.items():
                    file.write(f'{key}:\t{value}\n')

        ##########
        # Setup a reference table to store data. It will contain:
        #    x0, y0, m0 -- the running average of positions: 1D
        #    x, y, m, (opt. errors) -- the transformed positions for the lists: 2D
        #    x_orig, y_orig, m_orig, (opt. errors) -- the transformed errors for the lists: 2D
        #    w, w_orig (optiona) -- the input and output weights of stars in transform: 2D
        ##########
        if 't0' in self.star_lists[self.ref_index].colnames: self.t0_provided = True
        else: self.t0_provided = False
        self.ref_table = self.setup_ref_table_from_starlist(self.star_lists[self.ref_index])
        # Save the reference index to the meta data on the reference list.
        self.ref_table.meta['ref_list'] = self.ref_index

        ##########
        #
        # Repeat transform + match of all the starlists several times.
        #
        ##########
        # Build the name_key column once before the iteration loop so the
        # match.match call sites can read it directly (updated when new stars
        # are added inside the loop via set_name_keys).
        self.setup_name_keys()

        # Snapshot the reference rows for keep_ref_orig, and start the
        # record of removed rows.
        self.save_ref_catalog()

        # Per-list detection weights, if any list has them.
        self.setup_weight_column()

        for nn in range(self.iters):

            # If we are on subsequent iterations, remove matching results from the
            # prior iteration. This leaves aggregated (1D) columns alone.
            if nn > 0:
                self.reset_ref_values()

            if self.verbose > 0:
                print("\n**********")
                print("**********")
                print('Starting iter {0:d} with ref_table shape:'.format(nn), self.ref_table['x'].shape)
                print("**********")
                print("**********")

            # ALL the action is in here. Match and transform the stack of starlists.
            # This updates trans objects and the ref_table.
            self.match_and_transform(
                self.mag_lim[nn][self.ref_index],
                self.dr_tol[nn],
                self.dm_tol[nn],
                self.outlier_tol[nn],
                self.trans_args[nn],
                nn,
                processes=processes,
                chunksize=chunksize,
                match_workers=match_workers,
                mp_star_threshold=mp_star_threshold
            )
            # Clean up the reference table: count detections and drop the
            # rows with none (see keep_ref_orig).
            self.cleanup_zero_detections(nn)

            if self.iter_callback is not None:
                self.iter_callback(self.ref_table, nn)


        ##########
        #
        # Re-do all matching given final transformations.
        #        No trimming this time.
        #        First rest the reference table 2D values.
        ##########
        self.reset_ref_values(exclude=['used_in_trans'])

        if self.verbose > 0:
            print("**********")
            print("Final Matching")
            print("**********")

        self.match_lists(self.dr_tol[-1], self.dm_tol[-1], workers=match_workers)
        # Hard-coded not to keep ref values for MosaicSelfRef. The final pass
        # is always a selection point.
        self.update_ref_table_aggregates(processes=processes, chunksize=chunksize,
                                         mp_star_threshold=mp_star_threshold,
                                         selection_point=True)

        ##########
        # Clean up output table.
        #
        ##########
        # Find where stars are detected.
        if self.verbose > 0:
            print('')
            print('   Preparing the reference table...')

        # Count detections and drop the rows with none (see keep_ref_orig).
        self.cleanup_zero_detections('final')

        # Flag the rows whose motion model is the input catalog's.
        self.set_motion_model_from_ref()

        # Add back the columns the iterations did not carry.
        self.restore_columns(add_to_ref_table=True)

        if self.iter_callback is not None:
            # nn + 1, not nn: the loop above already called back with nn at the
            # end of that iteration, and this call comes after a further stage
            # (the final re-match and aggregate update). Reusing nn made the
            # two indistinguishable, so a callback with side effects -- say one
            # that accumulates outlier rejections -- ran twice for the last
            # iteration with no way to tell. nn + 1 == self.iters marks "after
            # the final matching pass".
            self.iter_callback(self.ref_table, nn + 1)

        # Add times into ref_table meta data
        all_epochs = [s.meta['list_time'] for s in self.star_lists]
        self.ref_table.meta['list_times'] = all_epochs

        # Update chi2 values in ref table, as motion_model_used may have changed
        x_inferred, y_inferred, _, _ = self.ref_table.predict_positions(all_epochs)
        # Ensure x_inferred and y_inferred is 2D for chi2 calculation
        if x_inferred.ndim == 1:
            x_inferred = x_inferred[:, np.newaxis]
        if y_inferred.ndim == 1:
            y_inferred = y_inferred[:, np.newaxis]
        weighted_xy = ('xe' in self.ref_table.colnames) and ('ye' in self.ref_table.colnames)
        if weighted_xy:
            chi2_x_2d = ((self.ref_table['x'] - x_inferred) / self.ref_table['xe'])**2
            chi2_y_2d = ((self.ref_table['y'] - y_inferred) / self.ref_table['ye'])**2
        else:
            chi2_x_2d = (self.ref_table['x'] - x_inferred)**2
            chi2_y_2d = (self.ref_table['y'] - y_inferred)**2
        chi2_x = np.nansum(chi2_x_2d, axis=1)
        chi2_y = np.nansum(chi2_y_2d, axis=1)
        chi2_x[~np.isfinite(chi2_x_2d).any(axis=1)] = np.nan
        chi2_y[~np.isfinite(chi2_y_2d).any(axis=1)] = np.nan
        self.ref_table['chi2_x'] = chi2_x
        self.ref_table['chi2_y'] = chi2_y

        # Update t0 and n_fit when no fitting is run because all motion_model_input==Fixed.
        # 't0' may already exist as a column (e.g. supplied by the input
        # reference list) without being populated for every row -- newly
        # added stars get a NaN placeholder when their row is created (see
        # add_rows_for_new_stars), and nothing else ever fills it in for the
        # all-Fixed case. So the check has to be "which rows still need a
        # value", not just "does the column exist".
        needs_t0 = (
            np.ones(len(self.ref_table), dtype=bool) if 't0' not in self.ref_table.colnames
            else ~np.isfinite(self.ref_table['t0'])
        )
        needs_n_fit = 'n_fit' not in self.ref_table.colnames

        if needs_t0.any() or needs_n_fit:
            x_data = np.ma.masked_invalid(self.ref_table['x'].data, copy=True)
            y_data = np.ma.masked_invalid(self.ref_table['y'].data, copy=True)
            if weighted_xy:
                xe_data = np.ma.masked_invalid(self.ref_table['xe'].data, copy=True)
                ye_data = np.ma.masked_invalid(self.ref_table['ye'].data, copy=True)
                xe_data.mask[np.isclose(xe_data, 0.)] = True
                ye_data.mask[np.isclose(ye_data, 0.)] = True
                fill_with_one = np.all(xe_data.mask, axis=1) & np.all(ye_data.mask, axis=1)
                xe_data[fill_with_one] = 1.
                ye_data[fill_with_one] = 1.
            else:
                xe_data = None
                ye_data = None

            if np.ndim(x_data) == 1:
                x_data = x_data[:, np.newaxis]
            if np.ndim(y_data) == 1:
                y_data = y_data[:, np.newaxis]
            if weighted_xy:
                if np.ndim(xe_data) == 1:
                    xe_data = xe_data[:, np.newaxis]
                if np.ndim(ye_data) == 1:
                    ye_data = ye_data[:, np.newaxis]

            if 't' in self.ref_table.colnames:
                t_data = copy.deepcopy(self.ref_table['t'].data)
            else:
                t_data = np.array(self.ref_table.meta['list_times'])
                t_data = np.broadcast_to(t_data, xe_data.shape)

            # Update t0, adapted from startables.fit_motion_models. Only the
            # rows that need it are written -- rows that already have a
            # valid t0 (e.g. from the input reference list) are left alone.
            if needs_t0.any():
                weights = 1. / np.hypot(xe_data, ye_data) if weighted_xy else None
                # t_data must be masked (not just weights) and np.ma.average
                # (not plain np.average) must be used here: for the
                # fill_with_one rows above (no usable xe/ye anywhere at all),
                # the substitute weight is uniform/unmasked, but t can still
                # be genuinely NaN in undetected epochs. Plain np.average's
                # weight-sum denominator doesn't respect t's own mask in that
                # case, silently corrupting the result. np.ma.average does,
                # and with a uniform weight that's equivalent to
                # combine_lists()'s plain (unweighted) mean of just the valid
                # epochs -- i.e. these stars' t0 still reflects their real
                # detections, it's just not astrometric-error-weighted.
                t0_new = np.ma.average(np.ma.masked_invalid(t_data), axis=1, weights=weights).filled(np.nan)
                if 't0' not in self.ref_table.colnames:
                    self.ref_table['t0'] = t0_new
                else:
                    self.ref_table['t0'][needs_t0] = t0_new[needs_t0]

            # Update n_fit: unique epochs with valid data
            if needs_n_fit:
                xy_mask = ~ (x_data.mask | y_data.mask)
                if weighted_xy:
                    xy_mask &= ~ (xe_data.mask | ye_data.mask)

                self.ref_table['n_fit'] = np.array([
                    len(set(t_data[i][xy_mask[i]]))
                    for i in range(len(self.ref_table))
                ])

        if self.save_path is not None:
            # HDF5 (unlike FITS) stores nan as plain nan -- astropy.io.fits.open()
            # round-trips nan through a MaskedColumn instead, silently changing
            # every nan-containing column's type on read back -- and it's just
            # column data, not tied to flystar's class definitions the way a
            # pickle of self or self.ref_table would be. The transform objects
            # still need pickling (they're real objects, not plain data), but
            # that's a much smaller, more stable pickle than the whole self.
            # trans_list_inverse is saved as its own file, only when requested
            # (calc_trans_inverse) -- keeping it out of trans_list.pkl means that
            # file's content is always the same shape, rather than sometimes a
            # plain list and sometimes a dict depending on calc_trans_inverse.
            self._write_ref_table(self.save_path, self.prefix_name)
            with open(os.path.join(self.save_path, f'{self.prefix_name}_trans_list.pkl'), 'wb') as file:
                pickle.dump(self.trans_list, file)
            if self.calc_trans_inverse:
                with open(os.path.join(self.save_path, f'{self.prefix_name}_trans_list_inverse.pkl'), 'wb') as file:
                    pickle.dump(self.trans_list_inverse, file)
            if self.save_object:
                with open(os.path.join(self.save_path, f'{self.prefix_name}.pkl'), 'wb') as file:
                    pickle.dump(self, file)

        if self.verbose > 0:
            print('===================================')
            print('========== Done with fit ==========')
            print('===================================')

        # Hand the objects frozen at the start back to the collector.
        gc.unfreeze()

        return

    def _write_ref_table(self, save_path, prefix_name, suffix=''):
        """
        Write self.ref_table to save_path/PREFIX_ref_table<suffix>.<ext>, in
        self.save_format. `suffix` distinguishes a table written outside of
        fit() -- calc_bootstrap_errors passes '_bootstrap' -- and must not
        change the format that save_format asked for.

        'fits' needs meta keys renamed for the HIERARCH convention (see
        suppress_meta_warnings), which is done on a column-sharing copy so
        self.ref_table's own meta is never touched -- a later save in a
        different format, or a plain `self.ref_table.meta['list_times']`
        lookup, must keep working regardless of what was last written here.
        """
        if self.save_format == 'hdf5':
            self.ref_table.write(os.path.join(save_path, f'{prefix_name}_ref_table{suffix}.hdf5'), path='data', overwrite=True)
        elif self.save_format == 'fits':
            ref_table_out = self.ref_table.copy(copy_data=False)
            ref_table_out.meta = suppress_meta_warnings(self.ref_table)
            ref_table_out.write(os.path.join(save_path, f'{prefix_name}_ref_table{suffix}.fits'), overwrite=True)
        elif self.save_format == 'pkl':
            with open(os.path.join(save_path, f'{prefix_name}_ref_table{suffix}.pkl'), 'wb') as file:
                pickle.dump(self.ref_table, file)

    def match_and_transform(self, ref_mag_lim, dr_tol, dm_tol, outlier_tol, trans_args, nn=None, processes=1, chunksize=None, match_workers=1, mp_star_threshold=100_000):
        """
        Given some reference list of positions, loop through all the starlists
        transform and match them.

        One call is one iteration: every starlist is transformed onto the
        current reference frame, matched against it, and its transformation
        re-derived from the matches. ``self.trans_list`` and
        ``self.ref_table`` are both updated in place, the latter growing by
        the stars that no reference star matched.

        Parameters
        ----------
        ref_mag_lim : array or None
            Magnitude limits applied to the reference list, as [min, max].
            Stars outside are flagged out of the transformation fit rather
            than removed. None applies no cut.
        dr_tol : float
            Matching radius for this iteration, in reference coordinate units.
        dm_tol : float
            Matching magnitude tolerance for this iteration, in magnitudes.
        outlier_tol : float or None
            Sigma threshold for rejecting matched stars from the
            transformation fit. None does no rejection.
        trans_args : list of dict
            Extra keywords for the transformation class this iteration, one
            dict per starlist, e.g. [{'order': 2}, {'order': 3}, ...].
            ``fix_iterable_conditions`` normalizes ``self.trans_args`` to
            (N_iters, N_lists), and ``fit`` passes one row of it per
            iteration, so a caller that wants the same arguments everywhere
            still just passes a bare dict to ``__init__``.
        nn : int, optional
            Index of the current iteration, used only for progress messages,
            by default None.
        processes : int, optional
            Number of processes for the motion-model fitting, by default 1.
        chunksize : int, optional
            Chunk size for that multiprocessing, by default None (auto).
        match_workers : int, optional
            Worker threads for the KDTree neighbour search in match.match().
            See :meth:`fit`, by default 1.
        mp_star_threshold : int, optional
            Minimum number of stars before a multiprocessing Pool is used for
            fitting. See :meth:`fit`, by default 100_000.

        Returns
        -------
        None
        """
        if self.starlist_vertices is not None:
            import shapely

        # Visit the reference list first so it anchors the frame before any
        # other list updates the aggregates. ii stays the list's own index
        # (and its column in ref_table); kk is only its place in the visit.
        list_order = self.list_processing_order()
        n_order = len(list_order)

        for kk, ii in enumerate(list_order):
            # Is this the last list visited in this iteration?
            is_last = (kk == n_order - 1)

            # trans_args is this iteration's row, one dict per starlist --
            # fix_iterable_conditions normalized it to (N_iters, N_lists) --
            # so everything below uses the entry for the list being fitted.
            targs = trans_args[ii]
            if self.verbose > 0:
                print()
                print("    **********")
                if nn is not None:
                    print(f"    Iteration {nn+1} / {self.iters}")
                print(f'    Matching catalog {ii + 1} / {len(self.star_lists)} with {len(self.star_lists[ii]):d} stars')
                print(f'     dr  < {dr_tol}')
                print(f'    |dm| < {dm_tol}')
                print(f'    outlier tol: {outlier_tol}')
                print(f'    mag_lim: {self.mag_lim[nn][ii]}')
                print(f'    trans_args: {targs}')
                print("    **********")

            star_list = self.star_lists[ii]

            list_epoch = star_list.meta['list_time']
            ref_list = self.get_ref_list_from_table(list_epoch, processes=processes, chunksize=chunksize)

            trans = self.trans_list[ii]

            # Trim a COPY of the reference and star lists based on magnitude.
            #       ref_list gets marked via the "use_in_trans" flag.
            #       star_list_orig_trim is actually trimmed but not yet transformed.
            #       star_list_T is trimmed and transformed
            self.apply_mag_lim_via_use_in_trans(ref_list, ref_mag_lim)
            star_list_orig_trim = apply_mag_lim(star_list, self.mag_lim[nn][ii])  # trimmed, untransformed copy

            # Detections with w == 0 take no part in the transformation: not
            # in the initial guess, the match, the outlier rejection or the
            # fit. w_trim holds the weights of the ones left.
            w_trim = detection_weights(star_list_orig_trim)
            if np.any(w_trim == 0):
                star_list_orig_trim = star_list_orig_trim[w_trim > 0]
                w_trim = w_trim[w_trim > 0]
            star_list_T = StarList(star_list_orig_trim, copy=True)  # trimmed, will be transformed copy

            assert len(star_list_orig_trim) > 0, f"No stars remain after applying mag_lim={self.mag_lim[nn][ii]} and w > 0 to star_list at index {ii}. Please check your mag_lim and w."

            ### Initial match and transform: 1st order (if we haven't already).
            if trans is None:
                # Only use "use_in_trans" reference stars, even for initial guessing.
                keepers = ref_list['use_in_trans']
                trans = trans_initial_guess(
                    ref_list=ref_list[keepers],
                    star_list=star_list_orig_trim,
                    trans_args=self.trans_args[0][ii],
                    mode=self.init_guess_mode,
                    order=self.init_order,
                    briteN=self.briteN,
                    ignore_contains=self.ignore_contains,
                    polygon_reflist=self.reflist_polygon,
                    polygon_starlist=shapely.Polygon(self.starlist_vertices[ii]) if self.starlist_vertices is not None else None,
                    buffer=dr_tol,
                    motion_models=self.motion_models,
                    fixed_params_dict=self.fixed_params_dict,
                    mag_trans=self.mag_trans,
                    verbose=self.verbose
                )
                if np.isnan(trans.px.parameters).any() or np.isnan(trans.py.parameters).any():
                    raise ValueError(f"Initial transformation contains NaN parameters. trans.px={trans.px.parameters}, trans.py={trans.py.parameters}.")

            if self.mag_trans:
                star_list_T.transform_xym(trans) # trimmed, transformed
            else:
                star_list_T.transform_xy(trans)

            # Match stars between the transformed, trimmed lists.
            # Only use stars specified by "use_in_trans" column.
            use_in_trans = ref_list['use_in_trans']
            _use = np.asarray(use_in_trans, dtype=bool)
            if self.name_match:
                _keys = np.asarray(self.ref_table['name_key']).astype(str)
            idx1, idx2, dr, dm = match.match(
                star_list_T['x'], star_list_T['y'], star_list_T['m'],
                ref_list['x'][use_in_trans], ref_list['y'][use_in_trans], ref_list['m'][use_in_trans],
                dr_tol=dr_tol, dm_tol=dm_tol, workers=match_workers, verbose=self.verbose,
                matching=self.matching, dchi2_tol=self.dchi2_tol,
                sigma_pos=self.match_sigma_pos, sigma_mag=self.match_sigma_mag,
                names1=np.asarray(star_list_T['name']).astype(str) if self.name_match else None,
                names2=_keys[_use] if self.name_match else None,
                name_dr_tol=self.name_match_dr_tol[nn] if self.name_match else None,
                name_exclude=self.name_match_exclude if self.name_match else ('star',),
                name_mode=self.name_match if self.name_match else 'override',
            )
            # Restore idx2 to the full reference list indices
            idx2 = np.where(use_in_trans)[0][idx2]

            if len(idx1) == 0 or len(idx2) == 0:
                try:
                    import plotly.graph_objects as go
                    fig = go.Figure()
                    plots.plotly_stars(
                        x=star_list_T['x'],
                        y=star_list_T['y'],
                        color='C0',
                        label='Transformed Starlist',
                        fig=fig
                    )
                    plots.plotly_stars(
                        x=ref_list['x'][use_in_trans],
                        y=ref_list['y'][use_in_trans],
                        color='C3',
                        label='Reference List (use_in_trans=True)',
                        fig=fig
                    )
                    fig.show()
                except ImportError:
                    fig, ax = plt.subplots()
                    ax.scatter(star_list_T['x'], star_list_T['y'], s=1, c='C0', alpha=0.5, label='Transformed Starlist')
                    ax.scatter(ref_list['x'][use_in_trans], ref_list['y'][use_in_trans], s=1, c='C3', alpha=0.5, label='Reference List (use_in_trans=True)')
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                    ax.set_title(f'Matching Results for Catalog {ii + 1}')
                    ax.legend()
                    plt.show()
                raise ValueError(f"align.match_and_transform: No matches found between star_list at index {ii} and the reference list. Check your dr_tol={dr_tol} and dm_tol={dm_tol} values.")

            if self.verbose > 1:
                print( '  Match 1: Found ', len(idx1), ' matches out of ', len(star_list_T),
                       '. If match count is low, check dr_tol, dm_tol.' )

            # Outlier rejection
            if outlier_tol is not None:
                keepers =  self.outlier_rejection_indices(star_list_T[idx1], ref_list[idx2], outlier_tol, verbose=self.verbose)
                keepers = self.guard_outlier_rejection(keepers, targs, ii, 'pre-fit')
                if self.verbose > 1:
                    print( '  Rejected ', len(idx1) - sum(keepers), ' outliers.' )

                idx1 = idx1[keepers]
                idx2 = idx2[keepers]

            # Determine weights in the fit.
            weight = self.get_weights_for_lists(ref_list[idx2], star_list_T[idx1])
            weight = self.apply_detection_weights(weight, w_trim[idx1])

            # Derive the best-fit transformation parameters.
            if self.verbose > 1:
                print( '  Using ', len(idx1), ' stars in transformation.' )
            trans = self.trans_class.derive_transform(
                star_list_orig_trim['x'][idx1], star_list_orig_trim['y'][idx1],
                ref_list['x'][idx2], ref_list['y'][idx2],
                **targs,
                m=star_list_orig_trim['m'][idx1], mref=ref_list['m'][idx2],
                weights=weight, mag_trans=self.mag_trans
            )
            check_transform_finite(
                trans, len(idx1),
                f'align.match_and_transform: starlist {ii}, '
                f'order={targs.get("order")} fit'
            )

            # Outlier rejection: ref stars in final transformation, if desired.
            # This is a second pass: the transformation derived just above is
            # applied, residuals are re-measured against it, and if any star is
            # now an outlier the transformation is derived again without it.
            if outlier_tol != None:
                # Re-transform the TRIMMED list, not the full star_list: idx1
                # indexes star_list_orig_trim (mag_lim applied), so building
                # this from star_list would read the wrong rows whenever
                # mag_lim actually trimmed something.
                star_list_T = StarList(star_list_orig_trim, copy=True)
                if self.mag_trans:
                    star_list_T.transform_xym(trans)
                else:
                    star_list_T.transform_xy(trans)

                # Let's look at just the ref stars used in the transformation, which are idx1 and idx2
                keepers =  self.outlier_rejection_indices(star_list_T[idx1], ref_list[idx2],
                                                          outlier_tol)
                keepers = self.guard_outlier_rejection(keepers, targs, ii, 'post-fit')

                # keepers is a boolean MASK over idx2, so len(keepers) is always
                # len(idx2) -- counting with len() made the message read 0 and
                # the guard below unsatisfiable, so this whole second pass never
                # ran. Count the True entries instead.
                n_keep = np.count_nonzero(keepers)

                if self.verbose > 1:
                    print( '  Rejected ', len(idx2) - n_keep, ' outliers, final trans.' )

                # If at least 1 ref star was eliminated, redo transformation
                if n_keep < len(idx2):
                    # Return print statment if verbose high enough
                    if self.verbose > 7:
                        print('=========================')
                        print('OUTLIER FOUND: list {0}'.format(star_list['t'][0]))
                        outlier_names = np.setdiff1d(ref_list['name'][idx2], ref_list['name'][idx2][keepers])
                        print('Outliers:')
                        for jj in outlier_names:
                            print('{0}'.format(jj))
                        print('=========================')

                    # Update set of ref stars (indices are idx1, idx2 here, to be compatible downstream)
                    idx1 = idx1[keepers]
                    idx2 = idx2[keepers]

                    # Determine weights in the fit.
                    weight = self.get_weights_for_lists(ref_list[idx2], star_list_T[idx1])
                    weight = self.apply_detection_weights(weight, w_trim[idx1])

                    # Redo transformation
                    if self.verbose > 1:
                        print( 'Recalculating trans after outlier reject. Using ', len(idx1), ' stars in transformation.' )
                    trans = self.trans_class.derive_transform(star_list_orig_trim['x'][idx1], star_list_orig_trim['y'][idx1],
                                                      ref_list['x'][idx2], ref_list['y'][idx2],
                                                      **targs,
                                                      m=star_list_orig_trim['m'][idx1], mref=ref_list['m'][idx2],
                                                      weights=weight, mag_trans=self.mag_trans)
                    check_transform_finite(
                        trans, len(idx1),
                        f'align.match_and_transform: starlist {ii}, '
                        f'order={targs.get("order")} refit after outlier '
                        f'rejection'
                    )

            # Save the final transformation
            self.trans_list[ii] = trans

            # If desired, calculate and save the inverse transformation
            # NOTE: We will not recalculate weights here
            if self.calc_trans_inverse:
                if self.verbose > 1:
                    print('Calculating inverse transformation...')

                trans_inv = self.trans_class.derive_transform(
                    ref_list['x'][idx2], ref_list['y'][idx2],
                    star_list_orig_trim['x'][idx1], star_list_orig_trim['y'][idx1],
                    targs['order'], m=ref_list['m'][idx2],
                    mref=star_list_orig_trim['m'][idx1], weights=weight,
                    mag_trans=self.mag_trans
                )
                self.trans_list_inverse[ii] = trans_inv

            # Apply the XY transformation to a new copy of the starlist and
            # do one final match between the two (now transformed) lists.
            star_list_T = StarList(star_list, copy=True)
            if self.mag_trans:
                star_list_T.transform_xym(self.trans_list[ii])
            else:
                star_list_T.transform_xy(self.trans_list[ii])

            if self.verbose > 7:
                hdr = '{nr:20s} {n:s} {xl:9s} {xr:9s} {yl:9s} {yr:9s} {ml:6s} {mr:6s} '
                hdr += '{dx:7s} {dy:7s} {dm:6s} {xo:9s} {yo:9s} {mo:6s}'
                print(hdr.format(nr='name_ref', n='name_lis',
                                     xl='x_lis_T', xr='x_ref',
                                     yl='y_lis_T', yr='y_ref',
                                     ml='m_lis_T', mr='m_ref',
                                     dx='dx_mpix', dy='dy_mpix', dm='dm',
                                     xo='x_orig', yo='y_orig', mo='m_orig'))

                fmt = '{nr:20s} {n:s} {xl:9.5f} {xr:9.5f} {yl:9.5f} {yr:9.5f} {ml:6.2f} {mr:6.2f} '
                fmt += '{dx:7.2f} {dy:7.2f} {dm:6.2f} {xo:9.5f} {yo:9.5f} {mo:6.2f}'
                for foo in range(len(idx1)):
                    star_s = star_list_orig_trim[idx1[foo]]
                    star_r = ref_list[idx2[foo]]
                    star_t = star_list_T[idx1[foo]]
                    print(fmt.format(nr=star_r['name'], n=star_s['name'], xl=star_t['x'], xr=star_r['x'],
                                     yl=star_t['y'], yr=star_r['y'],
                                     ml=star_t['m'], mr=star_r['m'],
                                     dx=(star_t['x'] - star_r['x']) * 1e3,
                                     dy=(star_t['y'] - star_r['y']) * 1e3,
                                     dm=(star_t['m'] - star_r['m']),
                                     xo=star_s['x'], yo=star_s['y'], mo=star_s['m']))

            if self.name_match:
                _keys = np.asarray(self.ref_table['name_key']).astype(str)
            match_out = match.match(
                star_list_T['x'], star_list_T['y'], star_list_T['m'],
                ref_list['x'], ref_list['y'], ref_list['m'],
                dr_tol=dr_tol, dm_tol=dm_tol, workers=match_workers, verbose=self.verbose,
                matching=self.matching, dchi2_tol=self.dchi2_tol,
                sigma_pos=self.match_sigma_pos, sigma_mag=self.match_sigma_mag,
                names1=np.asarray(star_list_T['name']).astype(str) if self.name_match else None,
                names2=_keys if self.name_match else None,
                name_dr_tol=self.name_match_dr_tol[nn] if self.name_match else None,
                name_exclude=self.name_match_exclude if self.name_match else ('star',),
                name_mode=self.name_match if self.name_match else 'override',
                return_status=(self.ambiguous == 'drop'),
            )

            idx_lis, idx_ref, dr, dm = match_out[:4]

            # With ambiguous='drop', ambiguous detections get no new row.
            idx_lis_skip = None
            if self.ambiguous == 'drop':
                idx_lis_skip = np.flatnonzero(match_out[4] == 'ambiguous')
                if self.verbose > 1:
                    print(f'    Not adding {len(idx_lis_skip):d} ambiguous detections as new rows.')

            if self.verbose > 1:
                print( '  Match 2: After trans, found ', len(idx_lis), ' matches out of ', len(star_list_T),
                       '. If match count is low, check dr_tol, dm_tol.' )

            ## Make plot, if desired
            if self.save_path and self.save_plot:
                plot_path = os.path.join(self.save_path, 'transformation_plots', f'iter{nn}', f"Transformed_Positions_Starlist_{ii}_t_{list_epoch}.png")
                plots.trans_positions(ref_list, ref_list[idx_ref], star_list_T, star_list_T[idx_lis], save_path=plot_path, show_plot=False)

            ### Update the observed (but transformed) values in the reference table.
            self.update_ref_table_from_list(star_list, star_list_T, ii, idx_ref, idx_lis, idx2,
                                            idx_lis_skip=idx_lis_skip)

            ### Update the "average" values to be used as the reference frame for the next list.
            #   "Last" means the last list visited, not the highest index.
            hold_ref_orig = (self.update_ref_orig==False) or (self.update_ref_orig=='atend') or (self.update_ref_orig=='periter' and not is_last)
            if hold_ref_orig and not is_last:
                keep_orig = self.ref_table['ref_orig'] | (~np.isfinite(self.ref_table['x'][:,ii]))
            elif hold_ref_orig:
                keep_orig = self.ref_table['ref_orig']
            elif not is_last:
                keep_orig = ~np.isfinite(self.ref_table['x'][:,ii])
            else:
                keep_orig=None
            # The last list of an iteration is a selection point under
            # model_selection_at='iteration'.
            at_iteration = (getattr(self, 'model_selection_at', 'iteration')
                            == 'iteration')
            selection_point = is_last and at_iteration
            self.update_ref_table_aggregates(keep_orig=keep_orig, processes=processes,
                                             chunksize=chunksize,
                                             mp_star_threshold=mp_star_threshold,
                                             selection_point=selection_point)

            # Update ref list polygon
            if self.starlist_vertices is not None:
                self.reflist_polygon = shapely.make_valid(self.reflist_polygon.union(shapely.Polygon(self.starlist_vertices[ii])))

            # Print out some metrics
            if self.verbose > 0:
                msg1 = '    {0:2s} (mean and std) for {1:10s}: {2:8.5f} +/- {3:8.5f}'
                print('    Residuals: ')
                print(msg1.format('dr', 'all stars', dr.mean(), dr.std()))
                print(msg1.format('dm', 'all stars', dm.mean(), dm.std()))  # ref_list - ref_table

                # Calculate the residuals just for those used in the transformation
                used = np.where(self.ref_table['used_in_trans'][:, ii])[0]
                used_good = used[np.isin(used, idx_ref)]

                dr_u = np.hypot(ref_list['x'][used_good] - self.ref_table['x'][used_good, ii],
                                ref_list['y'][used_good] - self.ref_table['y'][used_good, ii])
                dm_u = ref_list['m'][used_good] - self.ref_table['m'][used_good, ii]
                print(msg1.format('dr', 'trans stars', dr_u.mean(), dr_u.std()))
                print(msg1.format('dm', 'trans stars', dm_u.mean(), dm_u.std()))
                print('    Used {0:d} trans ref stars.'.format(len(used)))
                print('    Dropped {0:d} matches after transform.'.format(len(used) - len(used_good)))
            gc.collect()  # clean up memory after each iteration

            # Save ref_table after each iteration
            # print(f"Saving self after iteration {ii=}")
            # if self.save_path:
            #     with open(os.path.join(self.save_path, f"{self.prefix_name}_iter.pkl"), 'wb') as file:
            #         pickle.dump(self, file)

        return

    def fix_name_match_dr_tol(self):
        """
        Check name_match_dr_tol and make it one value per iteration.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If name_match is True and name_match_dr_tol is missing or has the
            wrong length.
        """
        if not self.name_match:
            return None
        gate = self.name_match_dr_tol
        if gate is None:
            raise ValueError('name_match requires name_match_dr_tol')
        if np.ndim(gate) == 0:
            gate = [float(gate)] * self.iters
        else:
            gate = [float(gg) for gg in gate]
        if len(gate) != self.iters:
            raise ValueError(f'name_match_dr_tol has {len(gate)} entries; '
                             f'expected 1 or iters={self.iters}')
        self.name_match_dr_tol = gate

        return None

    def setup_trans_info(self):
        """ Setup transformation info into a usable format.

        Parameters
        ----------
        trans_input : list or None
        trans_args : list of dict
            Already broadcast/validated by fix_iterable_conditions --
            one dict per iteration.
        N_lists : int
        iters : int
        """
        trans_input = self.trans_input
        N_lists = len(self.star_lists)

        trans_list = [None for ii in range(N_lists)]
        if trans_input is not None:
            trans_list = [trans_input[ii] for ii in range(N_lists)]

        self.trans_list = trans_list

        # Add inverse trans list, if desired
        if self.calc_trans_inverse:
            trans_list_inverse = [None] * N_lists
            self.trans_list_inverse = trans_list_inverse

        return

    def setup_ref_table_from_starlist(self, star_list):
        """
        Start with the reference list.... this will change and grow
        over time, so make a copy that we will keep updating.
        The reference table will contain one column for every named
        array in the original reference star list.

        Parameters
        ----------
        star_list : StarList
            The starlist to seed the reference table with -- for
            :class:`MosaicSelfRef` this is ``star_lists[ref_index]``.

        Returns
        -------
        StarTable
            The seeded reference table. Per-list quantities get a length-1
            epoch axis that grows as further starlists are added; motion
            model parameters stay 1D. ``update_ref_motion`` stays 1D as well, so
            the per-list reset does not erase it.
        """
        col_arrays = {}

        # update_ref_motion is a per-star mode, like motion_model_input. Left as a
        # 2D column it is wiped to None when the per-list values are reset.
        motion_model_col_names = (
            motion_model.all_motion_model_param_names(
                with_errors=True, with_fixed=True,
            )
            + [
                'm0', 'm0_err', 'use_in_trans',
                'motion_model_input', 'motion_model_used', 'update_ref_motion',
            ]
        )
        for col_name in star_list.colnames:
            if col_name == 'name':
                # The "name" column is 1D. Per-list identity is carried by
                # "idx_in_list": the row index this star occupies in each
                # input starlist (-1 where it wasn't detected). That recovers
                # the per-list name as star_lists[j]['name'][idx] -- see
                # names_in_list() -- for 4 bytes an entry instead of the 120
                # a U30 copy of the name cost. On a mosaic that column is the
                # single largest thing in the reference table, and it is
                # rebuilt in full every time the table grows.
                col_arrays['name'] = star_list[col_name].data
                col_arrays['idx_in_list'] = np.arange(
                    len(star_list), dtype=np.int32)[:, np.newaxis]
                continue
            elif col_name == 'n_detect' and self.inherit_n_detect:
                # Don't let this collide with the 1D 'n_detect' aggregate
                # that update_n_detect() computes -- store this starlist's
                # own per-star detection count (e.g. from a previous,
                # lower-level align pass) under its per-list name instead,
                # same as every other list-column.
                new_col_name = 'n_detect_list'
            else:
                new_col_name = col_name

            # Make every column's 2D arrays per star except "name" and those
            # columns used for the motion model.
            if col_name in motion_model_col_names:
                col_arrays[new_col_name] = star_list[col_name].data
            else:
                new_col_data = star_list[col_name].data[:, np.newaxis]
                col_arrays[new_col_name] = new_col_data

        # Use the columns from the ref list to make the ref_table.
        ref_table = StarTable(**col_arrays)

        # That constructor builds the table from the input list's COLUMNS, so
        # anything the caller put in the input's meta is gone. Carry over the
        # motion model fixed parameters (ra, dec, pa, obsLocation, ...): both
        # fit_motion_models and determine_motion_models look up fixed parameters
        # in table meta -- their "or as table metadata" error message promises
        # exactly that -- and without this the promise cannot be kept for a
        # MosaicToRef ref_list, which is the natural place to attach an ra/dec
        # for Parallax. Only recognized fixed-parameter names are copied: the
        # rest of the input's meta (n_lists, n_stars, list_times, EPNAMES) is
        # bookkeeping for the table it came from -- a ref list carried over from
        # an earlier alignment describes that alignment's lists, not the single
        # one this table starts with -- and would corrupt this table's own. An explicit fixed_params_dict still wins,
        # since every lookup consults it before the table.
        fixed_param_names = set()
        for mm_class in motion_model.motion_model_map().values():
            fixed_param_names |= set(mm_class.fixed_param_names)
            fixed_param_names |= set(mm_class.optional_fixed_params)
        for key in sorted(fixed_param_names):
            if key in star_list.meta and key not in ref_table.meta:
                ref_table.meta[key] = star_list.meta[key]

        # Make new columns to hold original values. These will be copies
        # of the old columns and will only include x, y, m, xe, ye, me.
        # The columns we have already created will hold transformed values.
        trans_col_names = ['x', 'y', 'm', 'xe', 'ye', 'me', 'w']
        for old_name in trans_col_names:
            if old_name in ref_table.colnames:
                new_col = ref_table[old_name].copy()
                new_col.name = old_name + '_orig'
                ref_table.add_column(new_col)

        # Make sure ref_table has the necessary x0, y0, m0 and associated
        # error columns. If they don't exist, then add them as a copy of
        # the original x,y,m etc columns.
        new_cols_arr = ['x0', 'y0', 'm0']
        orig_cols_arr = ['x', 'y', 'm']
        ref_cols = ref_table.keys()
        for new_col, orig_col in zip(new_cols_arr, orig_cols_arr):
            if new_col not in ref_cols:
                # Some munging to convert data shape from (N,1) to (N,),
                # since these are all 1D cols
                vals = np.array(ref_table[orig_col]).flatten()

                # Now add to ref_table
                ref_table.add_column(vals, name=new_col)

        # Do the same thing for the x0e, y0e, m0e columns, but
        # ONLY IF THEY ALREADY EXIST IN REF_TABLE! Otherwise,
        # just fill these tables with zeros. We need something
        # in these columns in order for the error propagation to
        # work later on.
        new_err_cols = ['x0_err', 'y0_err', 'm0_err']
        orig_err_cols = ['xe', 'ye', 'me']
        for new_err_col, orig_err_col in zip(new_err_cols, orig_err_cols):
            # If the orig col name (e.g. xe) is in the ref_table, but the new col name
            # (e.g. x0e) doesn't exist, then add the x0e column as a duplicate of xe.
            if (orig_err_col in ref_cols) and (new_err_col not in ref_cols):
                # Some munging to convert data shape from (N,1) to (N,),
                # since these are all 1D cols
                vals = np.transpose(np.array(ref_table[orig_err_col]))[0]
                # Now add to ref_table
                ref_table.add_column(vals, name=new_err_col)
            elif (orig_err_col not in ref_cols) and (new_err_col not in ref_cols):
                # If neither the orig_err_col or new_err_col is in the ref_table, put in the
                # new_err_cols as an array of zeros
                vals = np.zeros(len(ref_table))
                ref_table.add_column(vals, name=new_err_col)

        # Final check: ref_table should now have x0, y0, m0, x0e, y0e, and m0e columns
        # This is necessary for later steps, even if the columns are just zeros.
        final_new_cols = np.concatenate((new_cols_arr, new_err_cols))
        for ii in final_new_cols:
            assert ii in ref_table.keys(), f"ref_table is missing necessary column {ii}."

        # Make sure we have a column to indicate whether each star
        # CAN BE USED in the transformation. This will be 1D
        if 'use_in_trans' not in ref_table.colnames:
            ref_table.add_column(np.ones(len(ref_table), dtype=bool), name='use_in_trans')

        # Make sure we have a column to indicate whether each star
        # IS USED in the transformation. This will be 2D
        if 'used_in_trans' not in ref_table.colnames:
            ref_table.add_column(np.zeros([len(ref_table), 1], dtype=bool), name='used_in_trans')

        # Keep track of whether this is an original reference star.
        ref_table.add_column(np.ones(len(ref_table), dtype=bool), name='ref_orig')

        # Make sure we have a per-list column to track each starlist's
        # detection-count contribution, even if this particular (seed)
        # starlist doesn't provide its own 'n_detect' -- a later starlist
        # in the mosaic still might, and copy_over_values needs somewhere
        # to write it. Gets reset to invalid below like any other 2D
        # column, then correctly (re)populated once this starlist goes
        # through its own match/copy_over_values pass.
        if self.inherit_n_detect and 'n_detect_list' not in ref_table.colnames:
            ref_table.add_column(np.zeros((len(ref_table), 1), dtype=int), name='n_detect_list')

        # Now reset the original values to invalids... they will be filled in
        # at later times. Preserve content only in the columns: name, x0, y0, m0 (and 0e).
        # Note that these are all the 1D columsn.
        for col_name in ref_table.colnames:
            if len(ref_table[col_name].data.shape) == 2:      # Find the 2D columns
                if col_name in ['xe', 'ye', 'me']:
                    ref_table[col_name][:, -1] = np.inf
                else:
                    ref_table._set_invalid_list_values(col_name, -1)

        # 'motion_model_input' is deliberately NOT auto-filled here. It used to
        # be populated with motion_models[-1].name whenever the input starlist
        # lacked it, which made the column always present and therefore
        # indistinguishable from a real per-star request -- so propagation,
        # which honors the column when present (see
        # determine_motion_models), would have been tied straight back to
        # the fitting setting: with motion_models=['Fixed'] every row would
        # read 'Fixed' and a reference carrying real velocities would be frozen
        # at its catalog epoch. Leaving it absent keeps "present" meaning "the
        # caller asked for this". Fitting is unaffected: fit_motion_models
        # already handles the column being absent, and its no-column branch
        # ("most complex model in motion_models with n_fit >= n_params") is
        # exactly what the uniformly-auto-filled column used to produce.

        # Add time column if it doesn't exist
        if 't' not in ref_table.colnames:
            ref_table.add_column(np.full((len(ref_table), 1), np.nan), name='t')

        return ref_table

    def apply_mag_lim_via_use_in_trans(self, ref_list, ref_mag_lim):
        """Set the use_in_trans flag to False for any star in the
        star list that falls beyond the magnitude limits.

        This should really only be applied to reference star lists.

        Parameters
        ----------
        ref_list : StarList
            The reference list to flag. Modified in place: its
            'use_in_trans' column is cleared for stars outside the limits.
            Uses 'm0' if present, otherwise 'm'.
        ref_mag_lim : array or None
            The [min, max] magnitudes to keep in the transformation. None
            leaves every star flagged in.

        Returns
        -------
        None
        """
        if ref_mag_lim is not None:
            # Support 'm0' (primary) or 'm' column name.
            if 'm0' in ref_list.colnames:
                mcol = 'm0'
            else:
                mcol = 'm'

            # NaN comparisons are always False, so a star with a non-finite
            # magnitude (e.g. no usable 'me' to weight it by) would otherwise
            # never get excluded by the range check below and would flood
            # into use_in_trans with an unknown magnitude.
            no_use = ~np.isfinite(ref_list[mcol]) | (ref_list[mcol] < ref_mag_lim[0]) | (ref_list[mcol] >= ref_mag_lim[1])

            ref_list['use_in_trans'][no_use]  = False

        return

    def outlier_rejection_indices(self, star_list, ref_list, outlier_tol, verbose=True):
        """
        Determine the outliers based on the residual positions between two different
        starlists and some threshold (in sigma). Return the indices of the stars
        to keep (that shouldn't be rejected as outliers).

        Note that we assume that the star_list and ref_list are already transformed and
        matched.

        Parameters
        ----------
        star_list : StarList
            starlist with 'x', 'y'
        ref_list : StarList
            starlist with 'x0', 'y0'
        outlier_tol : float
            Number of sigma inside which we keep stars and outside of which we
            reject stars as outliers.

        verbose : boolean, optional

        Returns
        -------
        keepers : boolean array
            The boolean array of the stars to keep.
        """
        # Optionally propogate the reference positions forward in time.
        xref = ref_list['x']
        yref = ref_list['y']

        # Residuals
        x_resid_on_old_trans = star_list['x'] - xref
        y_resid_on_old_trans = star_list['y'] - yref
        resid_on_old_trans = np.hypot(x_resid_on_old_trans, y_resid_on_old_trans)

        threshold = np.median(resid_on_old_trans) + (outlier_tol * resid_on_old_trans.std())

        # Keep stars sitting exactly AT the threshold. When every residual is
        # identical the std is 0 and the threshold collapses onto the median,
        # so a strict '<' rejects all of them -- which is precisely what
        # happens to the reference list's own starlist under an identity
        # transform, where the residuals are all exactly 0. Rejecting 100% of
        # the matches leaves derive_transform with nothing to fit and it
        # returns NaN coefficients, which only surface much later as
        # 'x1 does not contain any finite values!' out of match.match.
        keepers = resid_on_old_trans <= threshold

        if verbose:
            msg = '  Outlier Rejection: Keeping {0:d} of {1:d}'
            print(msg.format(sum(keepers), len(resid_on_old_trans)))

        return keepers

    def guard_outlier_rejection(self, keepers, trans_args, ii, stage):
        """
        Refuse an outlier rejection that would starve the transformation fit.

        Outlier rejection is a heuristic; the transformation is the result. If a
        rejection pass leaves fewer stars than the transformation has free
        parameters per axis, derive_transform returns NaN coefficients rather
        than raising, and the NaNs propagate silently into the transformed
        positions and the reference table. Keeping every matched star -- a
        transformation fit including some outliers -- is strictly better than a
        transformation made of NaNs, so drop the rejection and say so.

        Parameters
        ----------
        keepers : boolean array
            The mask returned by outlier_rejection_indices.
        trans_args : dict
            The derive_transform keywords for this iteration.
        ii : int
            Index of the starlist being matched, for the warning message.
        stage : str
            Which rejection pass this is, for the warning message.

        Returns
        -------
        keepers : boolean array
            The input mask, or an all-True mask if the rejection was refused.
        """
        n_keep = np.count_nonzero(keepers)
        n_req = min_stars_for_transform(trans_args)

        if n_keep >= n_req:
            return keepers

        warnings.warn(
            f'align.match_and_transform: outlier rejection ({stage}) on starlist '
            f'{ii} would leave {n_keep} of {len(keepers)} matched stars, fewer '
            f'than the {n_req} needed for an order={trans_args.get("order")} '
            f'transformation. Keeping all matched stars instead. This usually '
            f'means the residuals are nearly all identical -- e.g. a starlist '
            f'matched against a reference built from itself -- so the '
            f'median + outlier_tol * sigma threshold has no scatter to work '
            f'with.',
            AstropyUserWarning
        )

        return np.ones(len(keepers), dtype=bool)

    def setup_name_keys(self):
        """
        Add the 'name_key' column to ref_table, if name matching needs it.

        Every fit method must call this right after it builds ref_table and
        before the first match: the match.match call sites in
        match_and_transform read ref_table['name_key'] for every list.
        Keeping the step in one method means an overriding fit cannot leave
        it out (MosaicToRef.fit once did, and raised KeyError: 'name_key').

        Returns
        -------
        None
            ``self.ref_table`` gains 'name_key' in place when
            ``self.name_match`` is set and the column is missing.

        Notes
        -----
        Rows added later get their keys from set_name_keys, not from here.
        """
        # Nothing to do without name matching, or if the column exists.
        if (not self.name_match) or ('name_key' in self.ref_table.colnames):
            return None

        # ref_name_keys strips only the leading "<n>_" from added rows, so a
        # suffixed name ("  3_S0-2_1") would get the wrong key. Keys must be
        # built before any row is added; added rows get theirs from
        # set_name_keys.
        if ('ref_orig' in self.ref_table.colnames and
                not np.all(np.asarray(self.ref_table['ref_orig'], dtype=bool))):
            raise RuntimeError(
                "setup_name_keys: ref_table already has rows added during the "
                "alignment, so their name keys can't be rebuilt from 'name'. "
                "Build 'name_key' before the first match.")

        # Keys for the rows the table has now: the reference rows.
        self.ref_table['name_key'] = ref_name_keys(self.ref_table)

        return None

    def trim_columns(self):
        """
        Swap in copies of the starlists that carry only the alignment columns.

        Returns
        -------
        None
            ``self.star_lists`` (and ``self.ref_list`` in
            :class:`MosaicToRef`) are replaced by trimmed copies that share
            the column data; the full tables are kept in
            ``self._full_columns`` until :meth:`restore_columns`.

        Notes
        -----
        The extra columns written to ``ref_table`` at the end are those of
        the reference list (``star_lists[ref_index]``, or the reference
        catalog of :class:`MosaicToRef`), because those are the columns
        ``ref_table`` is built from when every column is carried.
        """
        self._full_columns = None
        if getattr(self, 'keep_columns', None) == 'all':
            return None

        # The table ref_table is built from.
        full_ref_list = getattr(self, 'ref_list', None)
        if full_ref_list is None:
            ref_source = self.star_lists[self.ref_index]
        else:
            ref_source = full_ref_list
        _, extra = alignment_columns(ref_source.colnames, self.keep_columns)

        # Trim every list; a list with nothing to drop is used as is.
        trimmed = [trim_to_alignment_columns(sl, self.keep_columns)
                   for sl in self.star_lists]
        if all(t is sl for t, sl in zip(trimmed, self.star_lists)):
            if (full_ref_list is None) or (len(extra) == 0):
                return None

        self._full_columns = {'star_lists': self.star_lists, 'ref_list': full_ref_list,
                              'ref_source': ref_source, 'extra': extra}
        self.star_lists = trimmed
        if full_ref_list is not None:
            self.ref_list = trim_to_alignment_columns(full_ref_list, self.keep_columns)

        return None

    def restore_columns(self, add_to_ref_table=False):
        """
        Put the full starlists back, optionally adding the extra columns.

        Parameters
        ----------
        add_to_ref_table : bool, optional
            If True, add each extra column of the reference list to
            ``ref_table`` as a per-list (2D) column: list jj's value for
            the star in row ii is ``star_lists[jj][col][idx_in_list[ii, jj]]``,
            and undetected entries (or lists without the column) get the
            placeholder ``StarTable._set_invalid_list_values`` uses. A
            column ``ref_table`` already has is left alone. By default
            False (only restore the lists, as after a failed fit).

        Returns
        -------
        None
        """
        full = self._full_columns
        if full is None:
            return None

        # The full tables go back first, so a failure below leaves them.
        self.star_lists = full['star_lists']
        if full['ref_list'] is not None:
            self.ref_list = full['ref_list']
        self._full_columns = None
        if not add_to_ref_table:
            return None

        # Row of each star in each list; -1 where it was not detected.
        # Shape: [N_rows, N_lists]
        idx = np.asarray(self.ref_table['idx_in_list'])
        n_rows, n_lists = idx.shape

        for col_name in full['extra']:
            # Columns the run wrote itself (an aggregate of the same name)
            # replaced the carried column; keep them.
            if col_name in self.ref_table.colnames:
                continue

            # Same dtype as the column ref_table would have built from the
            # reference list. Like that column, it is not masked.
            data = full['ref_source'][col_name].data
            shape = (n_rows, n_lists) + data.shape[1:]
            self.ref_table[col_name] = np.empty(shape, dtype=data.dtype)

            # Placeholders everywhere, then each list's detections (the
            # values under any mask, as when the column is carried).
            for jj in range(n_lists):
                self.ref_table._set_invalid_list_values(col_name, jj)
                star_list = self.star_lists[jj]
                if col_name not in star_list.colnames:
                    continue
                det = idx[:, jj] >= 0
                values = np.ma.getdata(star_list[col_name])
                self.ref_table[col_name][det, jj] = values[idx[det, jj]]

        return None

    def setup_weight_column(self):
        """
        Give ref_table a per-list 'w' column when any list has weights.

        Returns
        -------
        None

        Notes
        -----
        The column holds each matched detection's weight (see
        detection_weights) and NaN where a list has no detection. A 'w' that
        came 1D from the reference list is replaced.
        """
        if not self.has_detection_weights:
            return None

        tab = self.ref_table
        if ('w' not in tab.colnames) or (np.ndim(tab['w']) != 2):
            n_cols = tab['x'].shape[1]
            if 'w' in tab.colnames:
                tab.remove_column('w')
            tab.add_column(Column(np.full((len(tab), n_cols), np.nan), name='w'))

        return None

    def store_detection_weights(self, star_list, ii, idx_ref, idx_lis):
        """
        Write matched detections' weights into ref_table's 'w' column.

        Parameters
        ----------
        star_list : StarList
            The list the detections come from.
        ii : int
            The list's column in ref_table.
        idx_ref, idx_lis : array of int
            Matched rows of ref_table and of star_list.

        Returns
        -------
        None
        """
        if (not self.has_detection_weights) or ('w' not in self.ref_table.colnames):
            return None

        w = detection_weights(star_list)
        self.ref_table['w'][np.asarray(idx_ref, dtype=int), ii] = w[np.asarray(idx_lis, dtype=int)]

        return None

    def apply_detection_weights(self, weight, w):
        """
        Multiply the keyword weights by the per-detection weights.

        Parameters
        ----------
        weight : numpy array or None
            Weights from get_weights_for_lists, or None (unweighted).
        w : numpy array of float
            The detections' w, in the same order.

        Returns
        -------
        weight : numpy array or None
            ``weight * w``; ``w`` alone when weight is None; weight unchanged
            when no list has per-detection weights.
        """
        if not self.has_detection_weights:
            return weight

        w = np.asarray(w, dtype=float)
        if weight is None:
            return w

        return np.asarray(weight, dtype=float) * w

    def save_ref_catalog(self):
        """
        Snapshot the reference rows and start the record of removed rows.

        Called once at the start of fit(), right after the reference table
        is built and before any list is matched. With keep_ref_orig on,
        cleanup_zero_detections puts these values back on kept rows that
        have no detections, and tests the footprint at these positions.

        Returns
        -------
        None

        Notes
        -----
        Sets ``self.removed_rows`` to an empty list. Sets
        ``self._ref_catalog`` to None when keep_ref_orig is False, and
        otherwise to a dict with:

        'row_of' : dict
            Reference name -> snapshot row, for names that occur once.
        'cols' : dict of numpy arrays, each shape = [N_ref]
            The magnitude, motion-model parameters, their errors and fixed
            values, and the motion model and parameter count those values
            support.
        """
        self.removed_rows = []

        # Nothing to restore when reference rows are removed like any other.
        if not self.keep_ref_orig:
            self._ref_catalog = None
            return None

        tab = self.ref_table

        # The aggregate columns to put back: magnitude and every 1D
        # motion-model column present (parameters, errors, fixed values).
        col_names = ['m0', 'm0_err']
        col_names += motion_model.all_motion_model_param_names(
            with_errors=True, with_fixed=True)
        cols = {}
        for col in col_names:
            if (col in tab.colnames) and (tab[col].ndim == 1):
                cols[col] = np.array(tab[col])

        # The model each row's reference values support, as the first
        # aggregate pass assigns it. A restored row needs it to predict
        # positions in the next pass.
        mm_used, n_params = determine_motion_models(
            tab, self.motion_models, self.fixed_params_dict, verbose=False)
        cols['motion_model_used'] = np.asarray(mm_used).astype(str)
        cols['n_params'] = np.asarray(n_params, dtype=int)

        # Map each name to its row. A repeated name can't say which row is
        # which, so those rows are not restored.
        names = np.asarray(tab['name']).astype(str)
        uniq, counts = np.unique(names, return_counts=True)
        single = set(uniq[counts == 1])
        row_of = {name: rr for rr, name in enumerate(names) if name in single}

        self._ref_catalog = {'row_of': row_of, 'cols': cols}

        return None

    def ref_catalog_rows(self, rows):
        """
        Snapshot rows of the given reference-table rows.

        Parameters
        ----------
        rows : numpy array of int, shape = [N]
            Rows of self.ref_table.

        Returns
        -------
        src : numpy array of int, shape = [N]
            The matching row of the save_ref_catalog snapshot, or -1 where
            the row's name is not in it (or repeats there).
        """
        catalog = getattr(self, '_ref_catalog', None)

        # Without a snapshot no row can be found.
        if (catalog is None) or (len(rows) == 0):
            return np.full(len(rows), -1, dtype=int)

        # Look the rows up by name.
        names = np.asarray(self.ref_table['name'])[rows].astype(str)
        row_of = catalog['row_of']
        src = np.array([row_of.get(name, -1) for name in names], dtype=int)

        return src

    def list_footprints(self):
        """
        Convex hulls of each list's detections in the reference frame.

        Returns
        -------
        hulls : list of numpy arrays, each shape = [N_facets, 3]
            The facet equations (scipy.spatial.ConvexHull.equations) of the
            hull of each list that has a transformation and at least three
            finite positions not on one line. A point (x, y) is inside a hull
            when a * x + b * y + c <= 0 for every facet row (a, b, c).
        """
        from scipy.spatial import ConvexHull, QhullError

        hulls = []
        for ii, star_list in enumerate(self.star_lists):
            trans = self.trans_list[ii]
            if trans is None:
                continue

            # Every detection of the list, in the reference frame.
            x_t, y_t = trans.evaluate(np.asarray(star_list['x'], dtype=float),
                                      np.asarray(star_list['y'], dtype=float))

            # Shape of pts: [N_finite, 2]
            pts = np.column_stack([x_t, y_t])
            pts = pts[np.all(np.isfinite(pts), axis=1)]

            # A hull needs three points that are not on one line.
            if len(pts) < 3:
                continue
            try:
                hull = ConvexHull(pts)
            except QhullError:
                continue

            hulls.append(hull.equations)

        return hulls

    def ref_rows_to_keep(self, candidates):
        """
        Which zero-detection reference rows the cleanup keeps.

        Parameters
        ----------
        candidates : numpy array, dtype=bool, shape = [len(self.ref_table)]
            Reference rows ('ref_orig') with no detections.

        Returns
        -------
        keep : numpy array, dtype=bool, shape = [len(self.ref_table)]
            The candidates that keep_ref_orig spares: none for False, all
            for True, and for 'footprint' those whose reference position
            falls inside the lists' footprint (see list_footprints).
        """
        keep = np.zeros(len(candidates), dtype=bool)

        # Nothing to keep, or nothing to decide.
        if (not self.keep_ref_orig) or (not np.any(candidates)):
            return keep
        if self.keep_ref_orig is True:
            keep[candidates] = True
            return keep

        # 'footprint': test the reference position, from the snapshot where
        # there is one. A refit with no detections has NaN positions.
        rows = np.where(candidates)[0]
        x = np.array(self.ref_table['x0'][rows], dtype=float)
        y = np.array(self.ref_table['y0'][rows], dtype=float)
        src = self.ref_catalog_rows(rows)
        found = src >= 0
        if np.any(found):
            cols = self._ref_catalog['cols']
            x[found] = cols['x0'][src[found]]
            y[found] = cols['y0'][src[found]]

        inside = _points_in_hulls(x, y, self.list_footprints())
        keep[rows[inside]] = True

        return keep

    def restore_ref_catalog(self, rows):
        """
        Put the reference values back on the given rows.

        Parameters
        ----------
        rows : numpy array of int
            Rows of self.ref_table. Rows whose name is not in the
            save_ref_catalog snapshot are left alone.

        Returns
        -------
        None
        """
        src = self.ref_catalog_rows(rows)
        found = src >= 0
        rows = np.asarray(rows)[found]
        src = src[found]

        if len(rows) == 0:
            return None

        # Copy each saved column back onto those rows.
        for col, vals in self._ref_catalog['cols'].items():
            if col in self.ref_table.colnames:
                self.ref_table[col][rows] = vals[src]

        return None

    def cleanup_zero_detections(self, stage):
        """
        Count each row's detections, then remove the rows that have none.

        Reference rows ('ref_orig') are kept as keep_ref_orig says. During
        the iterations a kept row gets its reference values back, so the
        next pass matches against them. After the final pass it is left as
        the final aggregate step made it.

        Parameters
        ----------
        stage : int or str
            The iteration number, or 'final' after the final pass.

        Returns
        -------
        None

        Notes
        -----
        Appends to ``self.removed_rows`` a dict with 'stage', 'name' (the
        removed rows' names) and 'ref_orig' (their flags), and appends one
        count per cleanup to ref_table.meta 'n_removed_rows',
        'n_removed_ref_orig' and 'n_kept_ref_orig'.
        """
        tab = self.ref_table

        # Count each row's detections.
        tab.detections(weight_col='n_detect_list' if self.inherit_n_detect else None)
        zero = (np.asarray(tab['n_detect']) == 0)
        if 'ref_orig' in tab.colnames:
            ref_orig = np.asarray(tab['ref_orig'], dtype=bool)
        else:
            ref_orig = np.zeros(len(tab), dtype=bool)

        # Reference rows the cleanup spares; every other empty row goes.
        keep = self.ref_rows_to_keep(zero & ref_orig)
        idx = np.where(zero & ~keep)[0]

        # Between iterations, spared rows go back to their reference values.
        if stage != 'final':
            self.restore_ref_catalog(np.where(keep)[0])

        if self.verbose:
            print(f'    *** Getting rid of {len(idx):d} out of {len(tab):d} junk sources'
                  f' (kept {np.count_nonzero(keep):d} reference rows with no detections)')

        # Record what is removed, then remove it.
        if not hasattr(self, 'removed_rows'):
            self.removed_rows = []
        self.removed_rows.append({
            'stage': stage,
            'name': np.asarray(tab['name'])[idx].astype(str),
            'ref_orig': ref_orig[idx],
        })
        counts = (('n_removed_rows', len(idx)),
                  ('n_removed_ref_orig', int(np.count_nonzero(ref_orig[idx]))),
                  ('n_kept_ref_orig', int(np.count_nonzero(keep))))
        for key, count in counts:
            tab.meta[key] = list(tab.meta.get(key, [])) + [count]

        tab.remove_rows(idx)

        return None

    def set_motion_model_from_ref(self):
        """
        Add the 'motion_model_from_ref' column to the reference table.

        True where a row's output motion model and parameters are the
        reference list's rather than a fit to the lists' detections: frozen
        rows (``update_ref_motion`` False), and every reference row when
        update_ref_orig is False.

        Returns
        -------
        None
        """
        tab = self.ref_table

        # Frozen rows always hold their input motion model.
        from_ref = np.array(motion_model.frozen_motion_mask(tab), dtype=bool)

        # With update_ref_orig=False, every catalog row is held too.
        if (not self.update_ref_orig) and ('ref_orig' in tab.colnames):
            from_ref |= np.asarray(tab['ref_orig'], dtype=bool)

        tab['motion_model_from_ref'] = from_ref

        return None

    def list_processing_order(self):
        """
        Order in which match_and_transform visits the starlists.

        The reference list goes first, then the rest in index order. This
        makes ``ref_index=k`` equivalent to moving list k to the front and
        using ``ref_index=0``: the reference list's own measurements anchor
        the reference frame before any other list updates the aggregates.
        Columns in ``ref_table`` stay in input order either way.

        Returns
        -------
        list_order : list of int, length = len(self.star_lists)
            Starlist indices in the order they are matched.

        Notes
        -----
        A negative ``ref_index`` keeps plain index order. That covers
        :class:`MosaicToRef`, whose ``ref_index=-1`` means "no input list
        is the reference".
        """
        n_lists = len(self.star_lists)
        list_order = list(range(n_lists))

        # Move the reference list to the front, if it is one of the lists.
        if 0 < self.ref_index < n_lists:
            list_order.remove(self.ref_index)
            list_order.insert(0, self.ref_index)

        return list_order

    def update_ref_table_from_list(self, star_list, star_list_T, ii, idx_ref, idx_lis, idx_ref_in_trans,
                                   idx_lis_skip=None):
        """
        Copy one list's matches into the reference table and add its new stars.

        Parameters
        ----------
        star_list : StarList
            The original star list.

        star_list_T : StarList
            The original star list now transformed into the reference coordinate system.

        ii : int
            The index of this epoch/starlist in the final table.

        idx_ref : np.array dtype=int
            The indices of the matched targets in the reference list/table.

        idx_lis : np.array dtype=int
            The indices of the matched targets in the origin starlist (epoch).

        idx_ref_in_trans : np.array dtype=int
            The indices in the reference table (self.ref_table).

        idx_lis_skip : np.array dtype=int, optional
            Unmatched starlist indices that must not become new rows (the
            ambiguous detections, with ambiguous='drop'). By default None
            (every unmatched detection becomes a new row).

        Returns
        -------
        None
            ``self.ref_table`` is updated in place: grown by one list-column
            if list ``ii`` has none yet, filled for the matched stars, and
            grown by new rows for the unmatched ones.
        """
        ### Update the reference table for matched stars.
        #   Add the matched stars to the reference table.
        #   Every list, the reference list included, needs its own column.

        # Per-list columns are positional: list ii always writes column ii.
        # The seed column that setup_ref_table_from_starlist() builds from the
        # reference list is reset to invalid, so it is just a blank column 0
        # and belongs to list 0, not to list ref_index. Grow the table whenever
        # this list has no column yet -- including when ii == ref_index.
        # Skipping the reference list here used to leave the table one column
        # short for any ref_index > 0 (IndexError in copy_over_values).
        # It is a loop because the reference list is visited first: with
        # ref_index = k the table must grow from 1 to k + 1 columns at once.
        # The lists before k fill their (blank) columns when their turn comes.
        while ii >= self.ref_table['x'].shape[1]:
            # This call only grows the table by one blank list-column --
            # copy_over_values() below fills in the real x/y/m/etc data for
            # it. list_times is tracked as per-list meta, not a column, and
            # add_starlist() has no value for it to give here -- but that's
            # fine, since fit() unconditionally rebuilds the whole list_times
            # array from self.star_lists every iteration (a few lines below
            # match_and_transform's return), superseding whatever this call
            # would set anyway. Silence the "missing" warning rather than
            # compute a value here just to have it immediately overwritten.
            self.ref_table.add_starlist(warn_missing_meta=False)

        copy_over_values(self.ref_table, star_list, star_list_T, ii, idx_ref, idx_lis)
        self.store_detection_weights(star_list, ii, idx_ref, idx_lis)
        self.ref_table['used_in_trans'][idx_ref_in_trans, ii] = True

        ### Add the unmatched stars and grow the size of the reference table.
        # Skipped detections count as "not new", like the matched ones.
        idx_not_new = np.asarray(idx_lis, dtype=int)
        if idx_lis_skip is not None:
            idx_not_new = np.concatenate([idx_not_new, np.asarray(idx_lis_skip, dtype=int)])
        self.add_new_rows(star_list, star_list_T, ii, idx_not_new)

        return

    def add_new_rows(self, star_list, star_list_T, ii, idx_not_new):
        """
        Add a reference-table row for each detection of one list not listed.

        Parameters
        ----------
        star_list : StarList
            The original star list.
        star_list_T : StarList
            The same list transformed into the reference frame.
        ii : int
            The list's index (its column in the reference table).
        idx_not_new : np.array dtype=int
            Starlist indices that do NOT get a new row (matched, or skipped).

        Returns
        -------
        idx_lis_new : np.array dtype=int
            Starlist indices of the detections given new rows.
        idx_ref_new : np.array dtype=int
            Their new rows in self.ref_table.

        Notes
        -----
        A new row starts at its detection's transformed position, gets a
        unique name (see update_old_and_new_names) and a 'name_key', and is
        used in later transformations only if use_ref_new is True.
        """
        self.ref_table, idx_lis_new, idx_ref_new = add_rows_for_new_stars(
            self.ref_table,
            star_list,
            idx_not_new,
            # motion_model_name=self.motion_model_for_new_star.name
            motion_model_name=self.motion_models[-1].name,
            fixed_params_dict=self.fixed_params_dict
        )

        if len(idx_ref_new) > 0:
            if self.verbose > 0:
                print('    Adding {0:d} new stars to the reference table.'.format(len(idx_ref_new)))

            copy_over_values(self.ref_table, star_list, star_list_T, ii, idx_ref_new, idx_lis_new)
            self.store_detection_weights(star_list, ii, idx_ref_new, idx_lis_new)

            # Copy the single-epoch values to the aggregate (only for new stars).
            self.ref_table['x0'][idx_ref_new] = star_list_T['x'][idx_lis_new]
            self.ref_table['y0'][idx_ref_new] = star_list_T['y'][idx_lis_new]
            self.ref_table['m0'][idx_ref_new] = star_list_T['m'][idx_lis_new]

            self.ref_table['name'] = update_old_and_new_names(self.ref_table, star_list, ii, idx_ref_new)
            if 'name_key' in self.ref_table.colnames:
                self.ref_table['name_key'] = set_name_keys(
                    self.ref_table['name_key'], idx_ref_new,
                    np.asarray(star_list['name']).astype(str)[idx_lis_new])

            if self.use_ref_new == True:
                self.ref_table['use_in_trans'][idx_ref_new] = True
            else:
                self.ref_table['use_in_trans'][idx_ref_new] = False

        return idx_lis_new, idx_ref_new

    def update_ref_table_aggregates(self, keep_orig=None, n_boot=0, seed=None,
                                    processes=1, chunksize=None, mp_star_threshold=100_000,
                                    demote_held=None, selection_point=False):
        """        Average positions or fit velocities.
        Average magnitudes.
        Calculate bootstrap errors if desired.

        Update the use_in_trans values as needed. TODO: ????.

        Updates aggregate columns in self.ref_table in place.


        Parameters
        ----------
        keep_orig : array-like of bool, optional
            Boolean array indicating which stars to keep original values for, by default None
        n_boot : int, optional
            Number of bootstrap iterations, by default 0
        seed : int, optional
            Random seed for reproducible bootstrap results, by default None
        processes : int, optional
            Number of processes used to fit the motion models, by default 1
            (no multiprocessing).
        chunksize : int, optional
            Chunk size for that multiprocessing, by default None (auto).
        mp_star_threshold : int, optional
            Minimum number of stars needing the per-star fitting path before
            a multiprocessing Pool is used, even when processes > 1. See
            :meth:`fit`, by default 100_000.
        demote_held : array-like of bool, shape = [len(self.ref_table)], optional
            Rows whose requested model is demoted when they have too few
            epochs for it, even if the model's ``demote`` setting would hold
            it (e.g. an ``Orbit`` with catalog elements); their held model's
            parameters are cleared. Rows in keep_orig, and frozen rows, are
            restored afterwards as usual. By default None (every model
            follows its own ``demote``).
        selection_point : bool, optional
            True where models are compared (see model_selection_at): with
            model_selection='bic', the refit rows are compared by BIC and
            'motion_model_selected' is updated. Elsewhere the count rule is
            used, capped by 'motion_model_selected' when model_selection_at
            is 'iteration'. By default False.

        Returns
        -------
        None

        Notes
        -----
        **Interaction between** update_ref_orig **and** update_ref_motion:

        update_ref_orig (a :class:`MosaicToRef` instance attribute) controls
        whether stars originally from the reference catalog (ref_orig=True)
        have their positions and velocities updated each iteration.  It acts on
        a *group* of stars based on catalog membership.

        update_ref_motion=False on an individual star (a boolean column of
        ref_table) is an unconditional per-star freeze: that star's position
        *and* motion-model parameters are preserved on every iteration,
        regardless of update_ref_orig.  Internally, the frozen mask is
        OR-ed into the keep_orig boolean array so that the restore step
        covers both controls simultaneously.

        In short: update_ref_orig manages catalog-level update policy;
        update_ref_motion is a per-star override that always takes precedence.
        """
        # Frozen stars are held on every pass, for every model. A
        # fit_motion cell overrides the list. Union into keep_orig
        # before the save so the restore covers them.
        frozen = motion_model.frozen_motion_mask(self.ref_table)
        if np.any(frozen):
            if keep_orig is None:
                keep_orig = frozen
            else:
                keep_orig = np.asarray(keep_orig, dtype=bool) | frozen

        # Keep track of the original reference values.
        # In certain cases, we will NOT update these.
        if (keep_orig is not None) and (np.count_nonzero(keep_orig) > 0):
            vals_orig = {}
            vals_orig['m0'] = self.ref_table['m0'][keep_orig]
            vals_orig['m0_err'] = self.ref_table['m0_err'][keep_orig]
            # Collect all motion model parameter names
            motion_model_class_names = []
            if 'motion_model_input' in self.ref_table.keys():
                motion_model_class_names += self.ref_table['motion_model_input'].tolist()
            if 'motion_model_used' in self.ref_table.keys():
                motion_model_class_names += self.ref_table['motion_model_used'][keep_orig].tolist()
                vals_orig['motion_model_used'] = self.ref_table['motion_model_used'][keep_orig]
                vals_orig['n_params'] = self.ref_table['n_params'][keep_orig]
            motion_model_col_names = motion_model.motion_model_param_names(motion_model_class_names, with_errors=True, with_fixed=True)
            for mm in motion_model_col_names:
                if mm in self.ref_table.keys():
                    vals_orig[mm] = self.ref_table[mm][keep_orig]
            fit_star_idxs = ~keep_orig
        else:
            fit_star_idxs = None

        weighted_xy = ('xe' in self.ref_table.colnames) and ('ye' in self.ref_table.colnames)
        weighted_m = ('me' in self.ref_table.colnames)

        # Route each star to the fastest applicable fitting path instead of
        # an all-or-nothing check on the *requested* motion_model_input.
        #
        # If Empty/Fixed are the only motion models even possible (nothing
        # more complex was requested), there's no ambiguity to resolve at
        # all: every star is guaranteed to end up Empty or Fixed regardless
        # of how many epochs it has, so route all of them through the fast,
        # vectorized combine_lists_xym without needing fit_motion_models's
        # fuller classification. (combine_lists honors absolute_sigma the
        # same way Fixed.run_fit does, so these stars' errors are computed
        # consistently either way.)
        #
        # Otherwise (Linear/Parallax/etc. are also possible), a star with at
        # most 1 valid (finite x, y, xe, ye) epoch can still only ever
        # qualify for Empty or Fixed -- and combine_lists_xym already
        # produces identical output for both (0 valid epochs -> nan/inf,
        # matching Empty; >=1 -> weighted average, matching Fixed) -- so
        # it's safe to route those stars the same way, regardless of
        # whether *other* stars need something more complex. This is a
        # conservative (never-wrong) check: the raw count here is always >=
        # the deduplicated-unique-times count fit_motion_models itself
        # uses, so a star this flags as "<=1" can never actually qualify
        # for a model needing more. Only stars with >=2 valid epochs (which
        # MIGHT qualify for Linear/Parallax/etc.) go through
        # fit_motion_models's fuller (and more expensive) classification.
        # Previously, a single star needing something other than Fixed
        # forced ALL stars -- including a huge Fixed/Empty majority -- through
        # the slower fit_motion_models.
        if {mm.name for mm in self.motion_models} <= {'Empty', 'Fixed'}:
            guaranteed_simple = np.ones(len(self.ref_table), dtype=bool)
        else:
            valid_epoch = np.isfinite(self.ref_table['x']) & np.isfinite(self.ref_table['y'])
            if weighted_xy:
                valid_epoch &= np.isfinite(self.ref_table['xe']) & np.isfinite(self.ref_table['ye'])
            guaranteed_simple = valid_epoch.sum(axis=1) <= 1

        if weighted_xy:
            # fit_motion_models falls back to a unit weight (xe=ye=1) for a
            # star whose xe/ye are invalid (or ~0) across *every* epoch, so
            # it still gets a position instead of being dropped -- mirrored
            # here from startables.py's fill_with_one logic. combine_lists
            # has no such fallback and would produce nan/inf for these
            # stars instead of the same weighted-by-1 result, so keep them
            # out of the "simple" bucket and let fit_motion_models handle
            # them regardless of how few epochs they have.
            xe_bad = ~np.isfinite(self.ref_table['xe']) | np.isclose(self.ref_table['xe'], 0)
            ye_bad = ~np.isfinite(self.ref_table['ye']) | np.isclose(self.ref_table['ye'], 0)
            needs_error_fallback = xe_bad.all(axis=1) & ye_bad.all(axis=1)
            guaranteed_simple &= ~needs_error_fallback

        # A star whose model's demote setting keeps it despite too few epochs
        # (e.g. an Orbit with initial elements) must not be averaged by
        # combine_lists_xym, which would replace x0/y0 and ignore the model.
        # Frozen stars are already outside need_update.
        # Rows in demote_held are averaged like any other: their held model
        # is demoted.
        if demote_held is not None:
            demote_held = np.asarray(demote_held, dtype=bool)
        if 'motion_model_input' in self.ref_table.colnames:
            mm_map = motion_model.motion_model_map()
            requested = np.asarray(self.ref_table['motion_model_input']).astype(str)
            for name in np.unique(requested[guaranteed_simple]):
                if (name not in mm_map) or (mm_map[name].demote == 'always'):
                    continue
                rows = guaranteed_simple & (requested == name)
                keep_model = mm_map[name].keep_model_mask(self.ref_table, rows)
                if demote_held is not None:
                    keep_model &= ~demote_held[rows]
                guaranteed_simple[rows] = ~keep_model

        need_update = fit_star_idxs if fit_star_idxs is not None else np.ones(len(self.ref_table), dtype=bool)
        simple_idxs = guaranteed_simple & need_update
        complex_idxs = (~guaranteed_simple) & need_update

        # BIC only at selection points; elsewhere the count rule, capped by
        # the last selection when it runs every iteration.
        bic_on = (getattr(self, 'model_selection', 'count') == 'bic')
        model_selection = 'bic' if (bic_on and selection_point) else 'count'
        at_iteration = (getattr(self, 'model_selection_at', 'iteration') == 'iteration')
        selected_ceiling = bic_on and (not selection_point) and at_iteration

        if np.any(simple_idxs):
            # Only (re)average the rows that actually changed this round
            # (fit_star_idxs) -- for a mosaic that keeps growing across many
            # starlists, recomputing every already-settled row every time
            # this is called would make the total cost grow quadratically in
            # the number of starlists.
            if self.verbose > 0:
                print(f'Fixed/Empty motion model: combining lists for {np.count_nonzero(simple_idxs)} stars.')
            self.ref_table.combine_lists_xym(weighted_xy=weighted_xy, weighted_m=weighted_m, select_stars=simple_idxs,
                                             absolute_sigma=self.absolute_sigma)
            # combine_lists_xym sets only x0/y0/m0 and their errors. A star
            # with one valid epoch so far this iteration can still carry the
            # motion model, t0, and motion parameters of an earlier fit or the
            # input catalog (each iteration clears the per-list columns, not
            # the aggregates), and predict_positions would move the new x0/y0
            # with that old velocity from the old t0. Leave the star as
            # fit_motion_models would: Fixed, with NaN motion parameters and
            # infinite errors on them, so it stays at its measured position
            # until a second epoch gives it a motion again.
            valid = np.isfinite(self.ref_table['x']) & np.isfinite(self.ref_table['y'])
            if weighted_xy:
                valid &= np.isfinite(self.ref_table['xe']) & np.isfinite(self.ref_table['ye'])
            n_valid = valid.sum(axis=1)
            one_epoch = np.flatnonzero(simple_idxs & (n_valid == 1))
            if len(one_epoch) > 0 and 'motion_model_used' in self.ref_table.colnames:
                self.ref_table['motion_model_used'][one_epoch] = 'Fixed'

            # Rows in demote_held lose their held model's parameters too, with
            # one epoch or none, so no catalog motion is left behind.
            if demote_held is not None:
                held_rows = np.flatnonzero(simple_idxs & demote_held & (n_valid <= 1))
            else:
                held_rows = np.zeros(0, dtype=int)

            # Models that fit_motion_models demotes outright are cleared on
            # every one-epoch row. Models that can keep a star on its initial
            # values (demote 'never' or 'on-missing-init', e.g. Orbit) use
            # those values as the starting point of their fit, so they are
            # cleared only on the demote_held rows.
            for mm in motion_model.motion_model_map().values():
                if mm.name in ('Fixed', 'Empty'):
                    continue
                rows = one_epoch if mm.demote == 'always' else held_rows
                if len(rows) == 0:
                    continue
                for par in mm.fit_param_names:
                    if par in ('x0', 'y0'):
                        continue
                    if par in self.ref_table.colnames:
                        self.ref_table[par][rows] = np.nan
                    if par + '_err' in self.ref_table.colnames:
                        self.ref_table[par + '_err'][rows] = np.inf

        if np.any(complex_idxs):
            self.ref_table.fit_motion_models(
                motion_models=self.motion_models,
                fixed_params_dict=self.fixed_params_dict,
                weighting=self.vel_weighting,
                absolute_sigma=self.absolute_sigma,
                select_stars=complex_idxs,
                bootstrap=n_boot,
                seed=seed,
                processes=processes,
                chunksize=chunksize,
                mp_star_threshold=mp_star_threshold,
                verbose=self.verbose,
                demote_held=demote_held,
                min_epochs=getattr(self, 'min_epochs', None),
                min_baseline=getattr(self, 'min_baseline', None),
                model_selection=model_selection,
                selected_ceiling=selected_ceiling
            )
            # Combine (transformed) magnitudes
            if 'me' in self.ref_table.colnames:
                weights_col = 'me'
            else:
                weights_col = None
            self.ref_table.combine_lists('m', weights_col=weights_col, ismag=True, select_stars=complex_idxs,
                                         absolute_sigma=self.absolute_sigma)

        # if (keep_orig is not None) and (sum(keep_orig) > 0):
        # Determine motion_model_used for keep_orig stars
        # Filter possible motion models based on available columns
        # Only take the selective path if these columns already exist -- on
        # the very first call they don't, so every row needs a value
        # regardless of fit_star_idxs.
        mm_cols_exist = ('motion_model_used' in self.ref_table.colnames) and ('n_params' in self.ref_table.colnames)
        if (fit_star_idxs is not None) and mm_cols_exist:
            # As above: only re-classify the rows that changed this round.
            motion_model_used_new, n_params_new = determine_motion_models(
                self.ref_table[fit_star_idxs], self.motion_models, self.fixed_params_dict, processes, chunksize, self.verbose > 0
            )
            motion_model_used = np.array(self.ref_table['motion_model_used'], dtype=object)
            n_params = np.array(self.ref_table['n_params'])
            motion_model_used[fit_star_idxs] = motion_model_used_new
            n_params[fit_star_idxs] = n_params_new
        else:
            motion_model_used, n_params = determine_motion_models(self.ref_table, self.motion_models, self.fixed_params_dict, processes, chunksize, self.verbose > 0)

        # Assign the determined motion models
        self.ref_table['motion_model_used'] = Column(motion_model_used, name='motion_model_used',
                                                     dtype=f'U{startables._MOTION_MODEL_NAME_WIDTH}')
        self.ref_table['n_params'] = Column(n_params, name='n_params', dtype=int)

        # Replace the originals if we are supposed to keep them fixed.
        if (keep_orig is not None) and (np.count_nonzero(keep_orig) > 0):
            for val in vals_orig.keys():
                self.ref_table[val][keep_orig] = vals_orig[val]

        # At a selection point, the averaged rows (one epoch or none) were
        # not compared: their selection is the model they have.
        if model_selection == 'bic' and np.any(simple_idxs):
            if 'motion_model_selected' not in self.ref_table.colnames:
                name_dtype = f'U{startables._MOTION_MODEL_NAME_WIDTH}'
                self.ref_table['motion_model_selected'] = Column(
                    np.full(len(self.ref_table), '', dtype=name_dtype),
                    name='motion_model_selected')
            used = self.ref_table['motion_model_used'][simple_idxs]
            self.ref_table['motion_model_selected'][simple_idxs] = used

        return

    def get_weights_for_lists(self, ref_list, star_list):
        """
        Build the per-star weights used when fitting a transformation.

        The scheme is set by the object's ``trans_weights`` setting, which
        selects whose uncertainties are used (the reference list, the
        starlist, or both) and whether the weight goes as the inverse
        variance or the inverse standard deviation. Stars whose weight comes
        out non-finite (e.g. from a zero uncertainty) are given zero weight.

        Parameters
        ----------
        ref_list : StarList
            The reference stars taking part in the fit, already matched
            row-for-row with ``star_list``. Uses its 'xe'/'ye' columns if
            they exist.
        star_list : StarList
            The starlist stars taking part in the fit, matched row-for-row
            with ``ref_list``. Uses its 'xe'/'ye' columns if they exist.

        Returns
        -------
        numpy.ndarray or None
            One weight per matched star, or None when ``trans_weights`` is
            None or neither list carries uncertainties (in which case the
            fit is unweighted).
        """
        if 'xe' in ref_list.colnames:
            var_xref = ref_list['xe']**2
            var_yref = ref_list['ye']**2
        else:
            var_xref = 0.0
            var_yref = 0.0

        if 'xe' in star_list.colnames:
            var_xlis = star_list['xe']**2
            var_ylis = star_list['ye']**2
        else:
            var_xlis = 0.0
            var_ylis = 0.0

        if self.trans_weighting is not None:
            # A star with zero variance here (e.g. xe=ye=0) deliberately
            # produces inf, which the isfinite check right below this block
            # already catches and zeroes out -- this is expected, not a bug,
            # so silence the warning numpy would otherwise raise for it.
            with np.errstate(divide='ignore'):
                if self.trans_weighting == 'both,var':
                    weight = 1.0 / (var_xref + var_xlis + var_yref + var_ylis)
                if self.trans_weighting == 'both,std':
                    weight = 1.0 / np.sqrt(var_xref + var_xlis + var_yref + var_ylis)
                if self.trans_weighting == 'ref,var':
                    weight = 1.0 / (var_xref + var_yref)
                if self.trans_weighting == 'ref,std':
                    weight = 1.0 / np.sqrt(var_xref + var_yref)
                if self.trans_weighting == 'list,var':
                    weight = 1.0 / (var_xlis + var_ylis)
                if self.trans_weighting == 'list,std':
                    weight = 1.0 / np.sqrt(var_xlis + var_ylis)
        else:
            weight = None

        # One last check to make sure we had weights at all.
        # Technically, this is mis-use; but lets handle it anyhow.
        if ('xe' not in ref_list.colnames) and ('ye' not in star_list.colnames):
            weight = None

        if weight is not None:
            bad = np.isfinite(weight) == False
            if sum(bad) == len(weight):
                # Catch the case where we had no positional errors at all...
                # The fit should be unweighted.
                weight = None
            else:
                # Fix bad weights:
                weight[bad] = 0.0

        if weight is not None and np.all(weight == 0.0):
            # Catch the case where all weights were bad.
            weight = None

        return weight


    def match_lists(self, dr_tol, dm_tol, workers=1):
        """
        Using the existing trans objects, match all the starlists to the
        reference starlist (self.ref_table), propogated to the appropriate epoch.

        No trimming of stars.
        No new transformations derived.

        The resulting matched values will be used to update self.ref_table

        Parameters
        ----------
        dr_tol : float
            Matching radius, in reference coordinate units.
        dm_tol : float
            Matching magnitude tolerance, in magnitudes.
        workers : int, optional
            Number of worker threads scipy uses for the KDTree neighbor search
            inside match.match(). By default 1. See MosaicSelfRef.fit for details.

        Returns
        -------
        None

        Notes
        -----
        Each detection is matched, ambiguous or unmatched (see the status of
        :func:`match.match`). final_unmatched and final_ambiguous decide what
        happens to the last two:

        'drop'
            The detection is left out and recorded in
            ``self.dropped_detections``, a Table with one row per dropped
            detection: 'list_index', 'idx_in_list', 'name', 'x', 'y', 'm'
            (transformed into the reference frame) and 'reason'
            ('unmatched' or 'ambiguous').
        'new_row'
            The detection gets a new row right after its list is matched,
            before the next list is, so a later list can match the same star
            to that row. A new row starts Fixed at the detection's position;
            the aggregate step after this method fits it like any other row.
            Rows from ambiguous detections have 'from_ambiguous' True (the
            column exists when final_ambiguous='new_row').

        ``ref_table.meta`` gets one count per list for each outcome:
        'final_n_matched', 'final_n_new_unmatched', 'final_n_new_ambiguous',
        'final_n_dropped_unmatched' and 'final_n_dropped_ambiguous'.
        """
        # Ensure name_key exists (match_lists may be called without a prior align).
        self.setup_name_keys()

        # Which kinds of unpaired detection become new rows.
        make_rows = {'unmatched': self.final_unmatched == 'new_row',
                     'ambiguous': self.final_ambiguous == 'new_row'}
        if make_rows['ambiguous'] and ('from_ambiguous' not in self.ref_table.colnames):
            self.ref_table['from_ambiguous'] = np.zeros(len(self.ref_table), dtype=bool)

        # Start the record of what this match leaves out or adds.
        dropped = {key: [] for key in ('list_index', 'idx_in_list', 'name', 'x', 'y', 'm', 'reason')}
        counts = {key: [] for key in ('final_n_matched', 'final_n_new_unmatched', 'final_n_new_ambiguous',
                                      'final_n_dropped_unmatched', 'final_n_dropped_ambiguous')}

        for ii in range(self.N_lists):
            # Apply the XY transformation to a new copy of the starlist and
            # do one final match between the two (now transformed) lists.
            star_list_T = StarList(self.star_lists[ii], copy=True)
            if self.mag_trans:
                star_list_T.transform_xym(self.trans_list[ii])
            else:
                star_list_T.transform_xy(self.trans_list[ii])

            xref, yref, _, _ = self.ref_table.predict_positions(
                star_list_T.meta['list_time'],
                fixed_params_dict=self.fixed_params_dict
            )
            mref = self.ref_table['m0']

            if self.name_match:
                _keys = np.asarray(self.ref_table['name_key']).astype(str)
            idx_lis, idx_ref, dr, dm, status = match.match(
                star_list_T['x'], star_list_T['y'], star_list_T['m'],
                xref, yref, mref,
                dr_tol=dr_tol, dm_tol=dm_tol, workers=workers,
                verbose=self.verbose,
                matching=self.matching, dchi2_tol=self.dchi2_tol,
                sigma_pos=self.match_sigma_pos, sigma_mag=self.match_sigma_mag,
                names1=np.asarray(star_list_T['name']).astype(str) if self.name_match else None,
                names2=_keys if self.name_match else None,
                name_dr_tol=self.name_match_dr_tol[-1] if self.name_match else None,
                name_exclude=self.name_match_exclude if self.name_match else ('star',),
                name_mode=self.name_match if self.name_match else 'override',
                return_status=True,
            )

            if self.verbose > 0:
                fmt = 'Matched {0:5d} out of {1:5d} stars in list {2:2d} [dr = {3:7.4f} ± {4:6.4f}, dm = {5:5.2f} ± {6:4.2f}]'
                print(fmt.format(len(idx_lis), len(star_list_T), ii, dr.mean(), dr.std(), dm.mean(), dm.std()))

            copy_over_values(self.ref_table, self.star_lists[ii], star_list_T, ii, idx_ref, idx_lis)
            self.store_detection_weights(self.star_lists[ii], ii, idx_ref, idx_lis)

            # Unpaired detections that get a row now, so the later lists can
            # match the same star to it.
            is_new = np.zeros(len(status), dtype=bool)
            for reason, on in make_rows.items():
                if on:
                    is_new |= (status == reason)
            if np.any(is_new):
                idx_lis_new, idx_ref_new = self.add_new_rows(
                    self.star_lists[ii], star_list_T, ii, np.flatnonzero(~is_new))

                # Start Fixed at the detection, so predict_positions puts the
                # row there for the next list.
                if 'motion_model_used' in self.ref_table.colnames:
                    self.ref_table['motion_model_used'][idx_ref_new] = 'Fixed'
                if 'n_params' in self.ref_table.colnames:
                    self.ref_table['n_params'][idx_ref_new] = motion_model.Fixed.n_params

                # Mark the rows that may split an existing star.
                if 'from_ambiguous' in self.ref_table.colnames:
                    self.ref_table['from_ambiguous'][idx_ref_new] = (status[idx_lis_new] == 'ambiguous')

            # Record the detections left out.
            idx_drop = np.flatnonzero((status != 'matched') & ~is_new)
            dropped['list_index'].append(np.full(len(idx_drop), ii, dtype=int))
            dropped['idx_in_list'].append(idx_drop)
            dropped['name'].append(np.asarray(star_list_T['name']).astype(str)[idx_drop])
            for col in ('x', 'y', 'm'):
                dropped[col].append(np.asarray(star_list_T[col], dtype=float)[idx_drop])
            dropped['reason'].append(status[idx_drop])

            # Count each outcome for this list.
            counts['final_n_matched'].append(len(idx_lis))
            for reason in ('unmatched', 'ambiguous'):
                counts[f'final_n_new_{reason}'].append(int(np.count_nonzero(is_new & (status == reason))))
                counts[f'final_n_dropped_{reason}'].append(int(np.count_nonzero(~is_new & (status == reason))))

            if self.verbose > 0:
                print(f'    Final match, list {ii:d}: new rows {np.count_nonzero(is_new):d}, '
                      f'dropped {len(idx_drop):d} (unmatched or ambiguous)')

        # Keep the drop record on the object and the counts in meta.
        self.dropped_detections = Table({key: np.concatenate(vals) if len(vals) > 0 else np.zeros(0)
                                         for key, vals in dropped.items()})
        for key, vals in counts.items():
            self.ref_table.meta[key] = vals

        return None

    def get_ref_list_from_table(self, epoch, processes=1, chunksize=None):
        """
        Convert the averaged quantites in self.ref_table into a StarList object
        appropriate for the specified epoch.

        Columns in resulting reference list will include:

            name
            x
            y
            m
            xe (optional)
            ye (optional)
            me (optional)
            use_in_trans (optional)

        Parameters
        ----------
        epoch : float
            The time to propagate the reference stars to, in the same units
            as the table's 't0' column (usually decimal years).
        processes : int, optional
            Number of processes used if the motion models still need to be
            determined, by default 1.
        chunksize : int, optional
            Chunk size for that multiprocessing, by default None (auto).

        Returns
        -------
        StarList
            The reference stars at ``epoch``, ready to be matched against a
            transformed starlist.
        """
        # Reference stars will be named.
        name = self.ref_table['name']
        # Calculate x, y, xe, ye

        if 'motion_model_used' not in self.ref_table.colnames:
            # motion_models=None, not self.motion_models: nothing has been fit
            # yet at this point, so the only truthful thing this column can say
            # is which model the row's own parameters constitute. Restricting to
            # the fitting configuration would label a reference star carrying
            # catalog vx/vy as 'Fixed' -- a row holding Linear parameters while
            # claiming to be Fixed, with n_params=1. Rows that later get fit are
            # re-classified against self.motion_models after the fit.
            motion_model_used, n_params = determine_motion_models(self.ref_table, None, self.fixed_params_dict, processes, chunksize, self.verbose > 0)
            self.ref_table['motion_model_used'] = Column(motion_model_used, name='motion_model_used',
                                                     dtype=f'U{startables._MOTION_MODEL_NAME_WIDTH}')
            self.ref_table['n_params'] = Column(n_params, name='n_params', dtype=int)

        # Propagation is deliberately NOT restricted to self.motion_models.
        # That setting says which models to FIT for the observed stars; how far
        # a star should be moved to reach this epoch is a separate question,
        # answered by the parameters that star actually has. A reference star
        # imported from an external catalog (Gaia, say) may carry vx/vy/t0 that
        # were never fit here, and must still move with Linear even when
        # motion_models=['Fixed'] -- otherwise its velocity sits unused in the
        # table and the reference is silently frozen at its catalog epoch.
        # predict_positions decides per star which model moves it: a
        # 'motion_model_input' request where usable, else the most complex model
        # that star's own parameters support. Deliberately not restricted to
        # self.motion_models, which governs fitting only.
        x, y, xe, ye = self.ref_table.predict_positions(
            epoch, fixed_params_dict=self.fixed_params_dict
        )

        m = self.ref_table['m0']

        if 'm0_err' in self.ref_table.colnames:
            me = self.ref_table['m0_err']
        else:
            me = None

        # Check if we have any information about which stars to
        # use in the transformation.
        use_in_trans = np.ones(len(x), dtype=bool)
        if 'use_in_trans' in self.ref_table.colnames:
            use_in_trans = self.ref_table['use_in_trans']

        # Make starlist
        ref_list = StarList(name=name, x=x, y=y, m=m)
        ref_list.add_column(use_in_trans, name='use_in_trans')

        # Check if we should add errors.
        if (xe is not None) and (ye is not None):
            ref_list['xe'] = xe
            ref_list['ye'] = ye

        if me is not None:
            ref_list['me'] = me

        return ref_list

    def reset_ref_values(self, exclude=None):
        """
        Reset all the 2D arrays in the reference table. This is the action
        we take at the beginning of each new iteration. We don't preserve matching
        results from the prior iterations.

        Parameters
        ----------
        exclude : list of str, optional
            Column names to leave untouched, e.g. ['used_in_trans'] when the
            record of which stars fed the transformations has to survive into
            the final matching pass. By default None, which resets every 2D
            column.

        Returns
        -------
        None
        """
        # All 2D columns should be reset.
        for col_name in self.ref_table.colnames:
            if (exclude is not None) and (col_name in exclude):
                continue

            if len(self.ref_table[col_name].data.shape) == 2:      # Find the 2D columns
                # Loop through epochs for this array.
                for cc in range(self.ref_table[col_name].shape[1]):
                    self.ref_table._set_invalid_list_values(col_name, cc)

        return

    def boot_fixed_params(self, idx_good, t0_arr):
        """
        Fixed motion-model parameters for the bootstrap's velocity draws.

        Parameters
        ----------
        idx_good : numpy array, dtype=bool, shape = [len(self.ref_table)]
            Rows of self.ref_table that enter the bootstrap.
        t0_arr : array_like, shape = [idx_good.sum()]
            Each bootstrapped star's output t0.

        Returns
        -------
        fixed_params : dict
            A copy of self.fixed_params_dict (or a new dict), with per-star
            arrays cut to the bootstrapped rows and 't0' set to t0_arr.

        Notes
        -----
        t0 is always fixed to each star's output t0, even when the run fixed
        t0 itself: the column holds the value each fit used, which can differ
        by star (reference stars keep the reference list's t0).
        """

        n_rows = len(self.ref_table)
        fixed_params = {}

        # Per-star arrays follow the rows the bootstrap keeps; scalars,
        # strings and other-length values pass through unchanged.
        for key, val in (self.fixed_params_dict or {}).items():
            if (np.ndim(val) > 0) and (len(val) == n_rows):
                fixed_params[key] = np.asarray(val)[idx_good]
            else:
                fixed_params[key] = val

        # Hold t0 at each star's output t0.
        fixed_params['t0'] = t0_arr

        return fixed_params

    def calc_bootstrap_errors(self, n_boot=100, seed=None, boot_epochs_min=-1, calc_vel_in_bootstrap=True, update_errors=False, processes=1, chunksize=None, mp_star_threshold=100_000, verbose=True):
        """
        Function to calculate bootstrap errors for the transformations as well
        as the proper motions. For each iteration, this will:

        1) Draw full-size bootstrap w/replacement sample from reference stars in
           ref_table and re-calculate the transformations for each epoch
        2) Apply transformation to all stars in each epoch
        3) If calc_vel_in_bootstrap, for each star draw a full-size bootstrap
           sample w/replacement from epochs
        4) If calc_vel_in_bootstrap, calculate proper motion for each star
           using the resampled epochs

        The saved outputs will be: x_trans, y_trans, m_trans (transformed postions/mags),
        as well as the proper motion fit parameters.

        Final calculated errors:

        - ``std(x_trans)`` -> x-direction transformation error (and likewise
          for y_trans, m_trans)
        - ``std(x0)`` -> x0e (and same with all proper motion fit parameters)

        Parameters
        ----------
        n_boot : int, optional
            Number of bootstrap iterations when calculating transformations and the proper motion.
            PM bootstrap is only done for final proper motion calculation
            (e.g., not for each iteration of the starlist for matching), by default 100
        seed : int, optional
            Random seed for reproducible bootstrap results, by default None.
        mp_star_threshold : int, optional
            Minimum number of stars needing the per-star fitting path before a
            multiprocessing Pool is used, even when processes > 1. See
            :meth:`fit`, by default 100_000.
        boot_epochs_min : int, optional
            In order to be included in bootstrap analysis, non-reference stars must be detected in
            at least boot_epochs_min epochs. If boot_epochs_min = -1, then all stars will
            be included in the analysis, regardless of the number of epochs detected.
            For stars that fail boot_epochs_min criteria, np.nan is used, by default -1
        calc_vel_in_bootstrap : boolean, optional
           If true, do bootstrap sample w/ replacement over the epochs and calculate
           stellar proper motions, as well as the bootstrap over reference stars
           to calculate positional alignment errors. If false, only
           calculate position alignment errors, by default True
        update_errors : boolean, optional
            If True, save the starlist errors as xe_list, bootstrap errors as xe_boot, and their quad sum as xe (and likewise for ye and me). If False (default), leave the starlist errors in place as xe and bootstrap errors as xe_boot.
            By default False.
        processes : int, optional
            Number of processes to use for parallel processing, maximum os.cpu_count(), by default 1 (no multiprocessing)
        chunksize : int, optional
            Chunk size for multiprocessing, by default None (auto)
        verbose : boolean, optional
            Print verbose information or not, by default True

        Returns
        -------
        New columns will be added to self.ref_table:
        'xe_boot', 2D column: bootstrap x pos uncertainties due to transformation for each epoch
        'ye_boot', 2D column: bootstrap y pos uncertainties due to transformation for each epoch
        'me_boot', 2D column: bootstrap mag uncertainties due to transformation for each epoch

        If calc_vel_in_bootstrap:
        '<param>_err_boot', 1D column: bootstrap uncertainties in <param> for motion model fit

        For stars that fail boot_epochs_min criteria, np.nan is used
        """
        # First, assert than n_boot > 0
        assert n_boot > 0, f'{n_boot=} is not possive!'

        ref_table = StarTable(self.ref_table, copy=True)
        n_epochs = len(ref_table['x'][0])
        t_arr = np.array(ref_table.meta['list_times'])
        t0_arr = ref_table['t0']

        # Identify reference stars. If desired, trim ref_table to only stars to only
        # reference stars and those that pass boot_epochs_min criteria
        if boot_epochs_min > 0:
            idx_good = (ref_table['n_detect'] >= boot_epochs_min) | (ref_table['use_in_trans'])
            ref_table = ref_table[idx_good]
            t0_arr = t0_arr[idx_good]
        else:
            idx_good = np.ones(len(ref_table), dtype=bool)

        # Initialize sums for output
        x_boot_sum = np.zeros((len(ref_table['x']), n_epochs))
        x2_boot_sum = np.zeros((len(ref_table['x']), n_epochs))
        y_boot_sum = np.zeros((len(ref_table['x']), n_epochs))
        y2_boot_sum = np.zeros((len(ref_table['x']), n_epochs))
        m_boot_sum = np.zeros((len(ref_table['x']), n_epochs))
        m2_boot_sum = np.zeros((len(ref_table['x']), n_epochs))

        # Set up motion model parameters
        if 'motion_model_used' in ref_table.keys():
            motion_model_list = np.unique(ref_table['motion_model_used']).tolist()
        elif 'motion_model_input' in ref_table.keys():
            motion_model_list = np.unique(ref_table['motion_model_input']).tolist()

        if 'Empty' not in motion_model_list:
            motion_model_list.append('Empty')
        if 'Fixed' not in motion_model_list:
            motion_model_list.append('Fixed')

        motion_col_list = motion_model.motion_model_param_names(motion_model_list, with_errors=False, with_fixed=False)
        if calc_vel_in_bootstrap:
            motion_boot_sum = {}
            motion2_boot_sum = {}
            for col in motion_col_list:
                motion_boot_sum[col] = np.zeros((len(ref_table['x'])))
                motion2_boot_sum[col] = np.zeros((len(ref_table['x'])))

        all_mm_map = motion_model.motion_model_map()
        motion_model_list = [all_mm_map[mm_name] for mm_name in motion_model_list]
        # Each draw needs as many distinct epochs as model selection does, so
        # a star keeps its model in every draw (capped at the epochs there are).
        run_min_epochs = getattr(self, 'min_epochs', None)
        motion_boot_min_epochs = np.max([mm.required_epochs(run_min_epochs)
                                         for mm in motion_model_list])

        # Fixed parameters for the velocity draws. t0 is always each star's
        # own output t0 (so we get a reasonable error on x0, y0), even when
        # the run fixed t0: the column holds what the fit used, which can
        # differ by star (e.g. reference stars keep the reference list's t0).
        boot_fixed_params = self.boot_fixed_params(idx_good, t0_arr)

        ### IF MEMORY PROBLEMS HERE:
        ### DEFINE MEAN, STD VARIABLES AND BUILD THEM RATHER THAN SAVING FULL ARRAY
        ### DECREASE PRECISION ON ARRAYS (32 bit instead of 64: dtype=np.float32)
        ### AT SOME POINT, NEED TO CONVERT BACK (LOOK UP HOW TO DO THIS CAREFULLY)
        rng = np.random.default_rng(seed)
        for ii in tqdm(range(n_boot), desc='Bootstrap iterations', disable=not verbose):
            # Recalculate transformations using bootstrap sample of
            # reference stars. Use a loop for each epoch here, so we
            # can handle case where different reference stars are used
            # in different epochs

            # Initialize data arrays
            x_trans_arr = np.ones((len(ref_table['x']), n_epochs)) * -999
            y_trans_arr = np.ones((len(ref_table['x']), n_epochs)) * -999
            m_trans_arr = np.ones((len(ref_table['x']), n_epochs)) * -999
            xe_trans_arr = np.ones((len(ref_table['x']), n_epochs)) * -999
            ye_trans_arr = np.ones((len(ref_table['x']), n_epochs)) * -999
            me_trans_arr = np.ones((len(ref_table['x']), n_epochs)) * -999

            for jj in range(n_epochs):
                # Extract bootstrap sample of matched reference stars for this epoch
                good = np.where((ref_table['used_in_trans'][:,jj] == True) & (~np.isnan(ref_table['x_orig'][:,jj])))[0]
                samp_idx = rng.choice(good, len(good), replace=True)

                # Get reference star positions in particular epoch from ref_list.
                t_epoch = t_arr[jj]
                ref_orig = self.get_ref_list_from_table(t_epoch, processes=processes, chunksize=chunksize)[idx_good]

                ## Get idx of reference stars in bootstrap sample in the ref_orig.
                ## Then, use these to build reference starlist for the alignment
                #idx_tmp = []
                #for ff in range(len(samp_idx)):
                #    name_tmp = ref_table['name'][idx_ref][samp_idx[ff]]
                #    foo = np.where(ref_orig['name'] == name_tmp)[0][0]
                #    idx_tmp.append(foo)

                ref_boot = StarList(name=ref_orig['name'][samp_idx],
                                       x=ref_orig['x'][samp_idx],
                                       y=ref_orig['y'][samp_idx],
                                       m=ref_orig['m'][samp_idx],
                                       xe=ref_orig['xe'][samp_idx],
                                       ye=ref_orig['ye'][samp_idx],
                                       me=ref_orig['me'][samp_idx])

                # Now build star list with original positions of the reference stars
                # in the bootstrap sample
                starlist_boot = StarList(name=ref_table['name'][samp_idx],
                                         x=ref_table['x_orig'][:,jj][samp_idx],
                                         y=ref_table['y_orig'][:,jj][samp_idx],
                                         m=ref_table['m_orig'][:,jj][samp_idx],
                                         xe=ref_table['xe_orig'][:,jj][samp_idx],
                                         ye=ref_table['ye_orig'][:,jj][samp_idx],
                                         me=ref_table['me_orig'][:,jj][samp_idx])

                # Sanity check: makes sure names match between ref_boot and starlist_boot,
                # since they need to line up
                assert np.all(ref_boot['name'] == starlist_boot['name'])

                # Calculate weights based on weights keyword. If weights desired, will need to
                # make starlist objects for this
                if self.trans_weighting is not None:
                    # In order for weights calculation to work, we need to apply a transformation
                    # to the star_list_T so it is in the same units as ref_boot. So, we'll apply
                    # the final transformation for the epoch to get close enough for the
                    # purposes of the bootstrap calculation
                    starlist_boot_T = StarList(starlist_boot, copy=True)
                    if self.mag_trans:
                        starlist_boot_T.transform_xym(self.trans_list[jj])
                    else:
                        starlist_boot_T.transform_xy(self.trans_list[jj])

                    weight = self.get_weights_for_lists(ref_boot, starlist_boot_T)
                else:
                    weight = None

                # Per-detection weights, as in the fit (w == 0 detections are
                # never used_in_trans, so they are not drawn).
                if self.has_detection_weights and ('w' in ref_table.colnames):
                    weight = self.apply_detection_weights(
                        weight, np.asarray(ref_table['w'][samp_idx, jj], dtype=float))

                # Recalculate transformation
                # The bootstrap re-derives the transformation this epoch actually
                # ended on -- self.trans_list[jj], applied just above for the
                # weights -- so it has to use the arguments that produced it:
                # the LAST iteration's, for THIS list. It used to read
                # trans_args[0], which on a rising-order schedule bootstrapped a
                # lower order than the fit it was quoting errors for (pass 3
                # here runs order 2 then 3, so the errors came from an order-2
                # refit). Splatting the whole dict rather than pulling 'order'
                # out also carries any other transformation argument across.
                trans = self.trans_class.derive_transform(starlist_boot['x'], starlist_boot['y'],
                                                                   ref_boot['x'], ref_boot['y'],
                                                                   **self.trans_args[-1][jj],
                                                                   m=starlist_boot['m'], mref=ref_boot['m'],
                                                                   weights=weight, mag_trans=self.mag_trans)
                #print(jj)

                # Apply transformation to *all* orig positions in this epoch. Need to make a new
                # FLYSTAR starlist object with the original positions for this. We don't
                # use the original starlist itself (i.e. self.star_lists[jj])
                # because we want to preserve the matched order of ref_table
                starlist = StarList(name=ref_table['name'], x=ref_table['x_orig'][:,jj],
                                               y=ref_table['y_orig'][:,jj],
                                               m=ref_table['m_orig'][:,jj],
                                               xe=ref_table['xe_orig'][:,jj],
                                               ye=ref_table['ye_orig'][:,jj],
                                               me=ref_table['me_orig'][:,jj])
                starlist_T = StarList(starlist, copy=True)
                if self.mag_trans:
                    starlist_T.transform_xym(trans)
                else:
                    starlist_T.transform_xy(trans)

                # Add output to pos arrays
                x_trans_arr[:,jj] = starlist_T['x']
                y_trans_arr[:,jj] = starlist_T['y']
                m_trans_arr[:,jj] = starlist_T['m']
                xe_trans_arr[:,jj] = starlist_T['xe']
                ye_trans_arr[:,jj] = starlist_T['ye']
                me_trans_arr[:,jj] = starlist_T['me']

            # Sum each value as its difference from the first iteration's.
            # Summing the raw values (positions up to hundreds of arcsec) and
            # their squares leaves the variance -- often ~1e-14 -- to
            # cancellation between two nearly equal sums, which rounds a small
            # spread to 0, or below 0 and so to a NaN error.
            if ii == 0:
                x_shift, y_shift, m_shift = x_trans_arr.copy(), y_trans_arr.copy(), m_trans_arr.copy()
            x_boot_sum += x_trans_arr - x_shift
            x2_boot_sum += (x_trans_arr - x_shift)**2
            y_boot_sum += y_trans_arr - y_shift
            y2_boot_sum += (y_trans_arr - y_shift)**2
            if self.mag_trans:
                m_boot_sum += m_trans_arr - m_shift
                m2_boot_sum += (m_trans_arr - m_shift)**2

            # t2 = time.time()
            #print('=================================================')
            #print('Time to do {0} epochs: {1}s'.format(n_epochs,  t2-t1))
            #print('=================================================')

            # Finally, calculate proper motions for this bootstrap iteration
            # for each star, if desired. Draw a full-sample bootstrap over the epochs
            # for each star, and then run it through the startable fit_velocities machinery
            if calc_vel_in_bootstrap:
                boot_idx = rng.choice(np.arange(0, n_epochs, 1), size=n_epochs)
                while len(np.unique(boot_idx)) < min(motion_boot_min_epochs, n_epochs):
                    boot_idx = rng.choice(np.arange(0, n_epochs, 1), size=n_epochs)
                t_boot = t_arr[boot_idx]

                star_table = StarTable(name=ref_table['name'],
                                        x=x_trans_arr[:,boot_idx],
                                        y=y_trans_arr[:,boot_idx],
                                        m=m_trans_arr[:,boot_idx],
                                        xe=xe_trans_arr[:,boot_idx],
                                        ye=ye_trans_arr[:,boot_idx],
                                        me=me_trans_arr[:,boot_idx],
                                        t=np.tile(t_boot, (len(ref_table),1)))
                if 'motion_model_used' in ref_table.columns:
                    star_table['motion_model_input'] = ref_table['motion_model_used']

                # The final choice (motion_model_used) is the ceiling; no
                # models are compared, and the same gates apply.
                star_table.fit_motion_models(
                    motion_models=self.motion_models,
                    fixed_params_dict=boot_fixed_params,
                    weighting=self.vel_weighting,
                    absolute_sigma=self.absolute_sigma,
                    processes=processes,
                    chunksize=chunksize,
                    mp_star_threshold=mp_star_threshold,
                    verbose=False,
                    min_epochs=getattr(self, 'min_epochs', None),
                    min_baseline=getattr(self, 'min_baseline', None)
                )

                # Save proper motion fit results to output arrays, as
                # differences from the first iteration's (see above)
                if ii == 0:
                    motion_shift = {col: np.array(star_table[col], dtype=float) for col in motion_col_list}
                for col in motion_col_list:
                    d = np.asarray(star_table[col], dtype=float) - motion_shift[col]
                    motion_boot_sum[col] += d
                    motion2_boot_sum[col] += d**2

                # Quick check to make sure bootstrap calc was valid: output t0 should be
                # same as input t0_arr, since we used fixed_t0 option
                np.testing.assert_array_equal(star_table['t0'], t0_arr)

                #t3 = time.time()
                #print('=================================================')
                #print('Time to calc proper motions: {0}s'.format(t3-t2))
                #print('=================================================')

        # Calculate the bootstrap error values: the standard deviation over the
        # iterations, from the sums of the differences. Clip the variance at 0
        # so that rounding can never make it negative.
        def boot_std(s, s2):
            return np.sqrt(np.clip(s2/n_boot - (s/n_boot)**2, 0, None))

        x_err_b = boot_std(x_boot_sum, x2_boot_sum)
        y_err_b = boot_std(y_boot_sum, y2_boot_sum)
        m_err_b = boot_std(m_boot_sum, m2_boot_sum)

        motion_data_err = {}
        if calc_vel_in_bootstrap:
            for col in motion_col_list:
                motion_data_err[col] = boot_std(motion_boot_sum[col], motion2_boot_sum[col])
        else:
            for col in motion_col_list:
                motion_data_err[col] = np.nan

        # Add summary statistics to *original* ref_table, i.e. ref_table
        # hanging off of mosaic object.
        col_heads_2D = ['xe_boot', 'ye_boot', 'me_boot']
        data_dict = {'xe_boot': x_err_b, 'ye_boot': y_err_b, 'me_boot': m_err_b}
        for col in motion_col_list:
            data_dict[col+'_err_boot'] = motion_data_err[col]

        for ff in col_heads_2D:
            col = Column(np.ones((len(self.ref_table), n_epochs)), name=ff)
            col.fill(np.nan)

            col[idx_good] = data_dict[ff]
            self.ref_table.add_column(col)

        # # Calculate chi^2 with bootstrap positional errors
        # # Determine which motion model to use:
        # motion_model_list = sorted(motion_model_list, key=lambda mm: mm.n_params)
        # mm_n_params = np.sort([mm.n_params for mm in motion_model_list])

        # required_params = [all_mm_map[mm_name].n_params for mm_name in self.ref_table['motion_model_input']]
        # mm_digitized = np.digitize(
        #     x=np.minimum(np.array(self.ref_table['n_detect']), required_params),
        #     bins=mm_n_params
        # ) - 1
        # self.ref_table['motion_model_used'] = np.array([motion_model_list[d].name for d in mm_digitized], dtype='U20')


        x_pred, y_pred, _, _ = self.ref_table.predict_positions(t_arr, fixed_params_dict=self.fixed_params_dict)
        if np.ndim(x_pred) == 1:
            x_pred = x_pred[:, np.newaxis]
        if np.ndim(y_pred) == 1:
            y_pred = y_pred[:, np.newaxis]
        xe_comb = np.hypot(self.ref_table['xe'], self.ref_table['xe_boot'])
        ye_comb = np.hypot(self.ref_table['ye'], self.ref_table['ye_boot'])
        data_dict['chi2_x_boot'] = np.nansum((self.ref_table['x'] - x_pred)**2 / xe_comb**2, axis=1)
        data_dict['chi2_y_boot'] = np.nansum((self.ref_table['y'] - y_pred)**2 / ye_comb**2, axis=1)
        for ff in ['chi2_x_boot', 'chi2_y_boot']:
            col = Column(np.ones(len(self.ref_table)), name=ff)
            col.fill(np.nan)

            col[idx_good] = data_dict[ff][idx_good]
            self.ref_table.add_column(col)

        # Now handle the velocities, if they were calculated
        if calc_vel_in_bootstrap:
            col_heads_1D = [col+'_err_boot' for col in motion_col_list]

            for ff in col_heads_1D:
                col = Column(np.ones(len(self.ref_table)), name=ff)
                col.fill(np.nan)

                col[idx_good] = data_dict[ff]
                self.ref_table.add_column(col)

        if verbose:
            print('===================================')
            print('======= Done with bootstrap =======')
            print('===================================')

        if update_errors:
            self.ref_table['xe_list'] = self.ref_table['xe']
            self.ref_table['ye_list'] = self.ref_table['ye']
            self.ref_table['me_list'] = self.ref_table['me']
            self.ref_table['xe'] = np.hypot(self.ref_table['xe_list'], self.ref_table['xe_boot'])
            self.ref_table['ye'] = np.hypot(self.ref_table['ye_list'], self.ref_table['ye_boot'])
            self.ref_table['me'] = np.hypot(self.ref_table['me_list'], self.ref_table['me_boot'])
            print("Saved starlist errors to xe_list and added xe_boot to xe in quadrature.")
            print("The same was done for ye and me.")

        if self.save_path is not None:
            # Same save options fit() honors: the ref table goes out in
            # save_format (not hardwired to pickle), and the object itself is
            # only dumped when save_object was asked for.
            self._write_ref_table(self.save_path, self.prefix_name, suffix='_bootstrap')
            if self.save_object:
                with open(os.path.join(self.save_path, self.prefix_name+'_bootstrap.pkl'), 'wb') as file:
                    pickle.dump(self, file)

        return


class MosaicToRef(MosaicSelfRef):
    """
    Align a stack of starlists to an external reference list.

    Same machinery as :class:`MosaicSelfRef`, except that the reference frame
    is anchored by a catalog passed in separately (``ref_list``) rather than
    being built from the starlists. That reference list is not one of the
    aligned lists: it supplies the coordinate system, and may carry its own
    motion-model parameters (proper motions, parallax) so that it can be
    propagated to each starlist's epoch.

    Whether stars found only in the starlists are allowed to join the
    reference frame, and whether the reference stars' own positions are
    updated by the fit, are controlled by ``use_ref_new`` and
    ``update_ref_orig``. Set both to False to hold the input catalog fixed
    and simply transform everything onto it.

    Individual stars can also be frozen regardless of ``update_ref_orig`` by
    setting the ``update_ref_motion`` column to ``False`` in the input
    ``ref_list``.  A frozen star's position and motion-model parameters are
    never updated, even if ``update_ref_orig=True``.  Stars without this column,
    or with ``update_ref_motion=True``, follow the normal ``update_ref_orig``
    logic.  Stars newly added to the reference frame during alignment always start
    with ``update_ref_motion=True``.

    See :meth:`__init__` for the full list of settings, and
    :class:`MosaicSelfRef` for the attributes left behind by :meth:`fit` and
    for worked examples of the per-iteration and per-starlist forms that
    ``trans_args``, ``mag_lim`` and the tolerance schedules accept.
    """
    def __init__(
        self,
        ref_list,
        list_of_starlists,
        dr_tol,
        reflist_vertex=None,
        starlist_vertices=None,
        # Alignment parameters
        dm_tol=None,
        outlier_tol=None,
        matching='chi2',
        dchi2_tol=9.0,
        match_sigma_pos=None,
        match_sigma_mag=None,
        name_match=False,
        name_match_dr_tol=None,
        name_match_exclude=('star',),
        ambiguous='new_row',
        final_unmatched='drop',
        final_ambiguous='drop',
        # Reference behavior (MosiacToRef specific)
        use_ref_new=False,
        update_ref_orig=False,
        keep_ref_orig='footprint',
        # Transformation parameters
        trans_class=transforms.PolyTransform,
        trans_args={'order': 1},
        trans_input=None,
        trans_weights=None,
        init_order=1,
        init_guess_mode='miracle',
        briteN=None,
        ignore_contains='star',
        calc_trans_inverse=False,
        # Magnitude parameters
        mag_trans=True,
        mag_lim=None,
        ref_mag_lim=None,
        # Motion model parameters
        motion_models=['Empty', 'Fixed'],
        fixed_params_dict=None,
        vel_weights='var',
        absolute_sigma=True,
        min_epochs=None,
        min_baseline=None,
        model_selection='count',
        model_selection_at='iteration',
        # Advanced options
        inherit_n_detect=True,
        keep_columns=None,
        iter_callback=None,
        save_path=None,
        save_plot=True,
        save_object=True,
        save_format='hdf5',
        prefix_name='mtr',
        verbose=True
    ):

        """
        Parameters
        ----------
        ref_list : StarList object
            All starlists will be aligned to this one.
            Must have columns (x, y, m, xe, ye, me) or (x0, y0, m0, x0_err, y0_err, m0_err).
            May have t or t0 columns.
            May have motion model parameters

        list_of_starlists : array of StarList objects
            An array or list of flystar.starlists.StarList objects (which are Astropy Tables).
            There should be one for each starlist and they must contain 'x', 'y', and 'm' columns.

            Each starlist may carry a per-detection weight column 'w' (finite,
            >= 0). It decides, epoch by epoch, which detections help derive that
            list's transformation, and how much:

            w == 0
                The detection takes no part in the transformation: not in the
                initial guess, the transformation match, the outlier
                rejection, the fit or the bootstrap. It is still matched and
                averaged into the output.
            w > 0
                The detection may be used, and its fit weight is
                w * weight_from_keyword (see trans_weights).

            A list without 'w' has w = 1 everywhere. A starlist's own
            'use_in_trans' column is an alias for w in {0, 1}: False means
            w = 0. With both columns, the weight is w where use_in_trans is
            True and 0 where it is False. A usable detection can still be left
            out by mag_lim or the outlier rejection. There is no reference-side
            w: reference stars are selected by the reference table's
            'use_in_trans', as before. When any list has 'w' or 'use_in_trans',
            ref_table carries each matched detection's weight in a per-list
            'w' column.


        reflist_vertex : array, optional
            An array of polygon vertices coordinates for the reference starlist. Initial guess will only use stars in overlapping regions defined by these polygons.
            Shape of (N_vertices, 2) in the format of [[x1, y1], [x2, y2], ..., [xN, yN]] for the reference starlist, by default None

        starlist_vertices : list or array, optional
            A list or array of polygon vertices coordinates for each starlist. Initial guess will only use stars in overlapping regions defined by these polygons.
            Shape of (N_lists, N_vertices, 2) in the format of [[x1, y1], [x2, y2], ..., [xN, yN]] for each starlist, by default None


        dr_tol : float, list or array
            The delta-radius (dr) tolerance for matching in units of the reference
            coordinate system. Required: matching is a radius search, so there is no
            meaningful default. This is a list of dr values, one for each iteration of
            matching/transformation, or a single value used for every iteration.

        dm_tol : float, list or array, or None, optional
            The delta-magnitude (dm) tolerance for matching in units of the reference coordinate system.
            This is a list of dm values, one for each iteration of matching/transformation,
            or a single value used for every iteration. None (the default) places
            no magnitude cut on the match, matching on position alone.

        outlier_tol : float, list or array, optional
            The outlier tolerance (in units of sigma) for rejecting outlier stars.
            This is a list of tol values, one for each iteration of matching/transformation,
            or a single value used for every iteration.

            The number of iterations is the length of the longest of ``dr_tol``,
            ``dm_tol``, ``outlier_tol`` and ``trans_args``; single values are
            broadcast to it, and two sequences of differing length are an error.
            All single values therefore means a single iteration.
        matching : str, optional
            How a star with more than one candidate inside the tolerances is
            resolved, and how one-to-one is enforced. 'chi2' (default) scores
            candidates as (dr/sigma_pos)^2 + (dm/sigma_mag)^2, with the scales
            measured from the starlists themselves, and keeps reciprocal best
            pairs that win by dchi2_tol. See match.match_chi2 for the details.
            'legacy' keeps the historical behavior: a multi-candidate star
            is matched only if its nearest candidate in position is also its
            nearest in magnitude. In a crowded field that discards good matches -- a
            candidate 20x closer loses to one a few hundredths of a magnitude
            nearer -- and each discarded star then becomes a duplicate
            reference row that makes the next starlist ambiguous in turn, so
            one split seeds the next.
            By default 'chi2'.
        dchi2_tol : float, optional
            matching='chi2' only. How much better the best candidate must be
            than the runner-up, in chi^2. Default 9.0, a 3-sigma margin. Below
            it the star is treated as genuinely ambiguous and left unmatched.
        match_sigma_pos : float or None, optional
            matching='chi2' only. Position scale for the chi^2, in reference
            coordinate units. None (default) measures it from the unambiguous
            pairs of each starlist, so no error columns are required.
        match_sigma_mag : float or None, optional
            matching='chi2' only. Magnitude scale for the chi^2. None (default)
            measures it the same way.
        name_match : bool or {'override', 'tiebreak'}, optional
            Match stars by name. 'override' (or True): a starlist star with a
            name that is not anonymous and is unique in its list is paired
            with the same-name reference row within ``name_match_dr_tol``
            before positional matching, overriding the dr_tol/dm_tol checks
            (no magnitude check on name pairs). 'tiebreak': java align's
            rule, names decide only matches that position and magnitude
            leave ambiguous. See match.match, Notes. Names starting with any
            string in ``name_match_exclude`` are anonymous. Rows added during
            the alignment keep their plain starlist name in a 'name_key'
            column, so later lists can match them by name; if another row
            already holds that name, the key is blank and the row is matched
            by position only. Name pairs enter
            the transformation only for use_in_trans rows, and are still
            subject to outlier rejection. By default False (positions and
            magnitudes only; output unchanged).
        name_match_dr_tol : float or list of float, optional
            Largest separation for a same-name pair, in reference coordinate
            units; one value, or one per iteration (the last is used for the
            final matching). Independent of, and may exceed, dr_tol.
            Required when name_match is on.
        name_match_exclude : tuple of str, optional
            Name prefixes that mark a star as anonymous, by default
            ('star',).
        ambiguous : {'new_row', 'drop'}, optional
            What the iterations do with an ambiguous detection: one that had
            a reference candidate inside dr_tol (and dm_tol), but was matched
            to none, because no candidate won clearly or its candidate went
            to another detection (see :class:`MosaicSelfRef`).
            'new_row' (default, the earlier behavior) adds it as a new row,
            like an unmatched detection; such rows can duplicate an existing
            star. 'drop' leaves it out of this list's rows for the iteration.
            Unmatched detections, with no candidate, always become new rows
            in the iterations: that is how stars missing from the reference
            are found.
        final_unmatched : {'drop', 'new_row'}, optional
            What the final re-match (:meth:`match_lists`) does with a
            detection that has no reference candidate. 'drop' (default, the
            earlier behavior) leaves it out of the output and records it in
            ``self.dropped_detections``. 'new_row' adds a row for it, right
            after its list is matched, so later lists can match the same
            star to that row: a star found in several lists gets one row.
        final_ambiguous : {'drop', 'new_row'}, optional
            The same for an ambiguous detection in the final re-match. 'drop'
            (default) records it in ``self.dropped_detections``; 'new_row'
            adds a row for it and marks it in the boolean column
            ``from_ambiguous``, since such a row may split an existing star.
            Cost of 'new_row' for both (35-list mosaics, see
            docs/benchmark_alignment.rst): 5-11% more runtime; memory grows
            with the rows added (2x on a crowded field where the final pass
            added 14,000 rows to 10,000).

        use_ref_new : boolean, optional
            Each pass, new stars are matched and added to the ref_table. However, we don't
            necessarily want to use these in the reference frame in subsequent passes.
            If True, then the new stars will be used in later passes/iterations.
            If False, then the new stars will be carried, but not used in the transformation.
            We determine which stars to use through setting a boolean use_in_trans flag.

        update_ref_orig : boolean or str, optional
            Should we update the reference values (position, velocity, t0) after each starlist
            is transformed in each iteration?

                False if you want to get into an absolute reference frame and are using Gaia data.
                True if you want to use the reference list as more of an initial guess.
                'periter' if you want to align all the starlists, then calculate the velocity.

            Note that this only impacts the stars that are in the original reference list... the
            newly identified stars that end up in ref_table will always be updated; but not always
            used for transformation fitting.

            In the final catalog, a reference star's motion model and its
            parameters come from the catalog only with update_ref_orig=False,
            or when the star is frozen (update_ref_motion=False). With True,
            'periter' or 'atend', every other reference star gets the model
            fit to the lists' detections, and nothing of the catalog's motion
            model is carried over: a star with too few epochs for its catalog
            model is demoted, even a model that would otherwise be held on its
            catalog values (an Orbit with elements); a star detected once is
            Fixed at that detection; and a star with no detections, kept by
            keep_ref_orig, is Empty. During the iterations catalog values are
            still used to predict positions for matching. The output column
            'motion_model_from_ref' is True on the rows whose motion model is
            the catalog's.

            See also update_ref_motion in ref_list below.

        keep_ref_orig : bool or 'footprint', optional
            Which reference-list rows (``ref_orig``) survive the cleanup that
            removes rows with no detections, after each iteration and after
            the final pass.

            False
                Remove them like any other row.
            'footprint'
                Keep those whose catalog position falls inside the lists'
                footprint: the union of the convex hulls of each list's
                detections, transformed into the reference frame. Catalog
                stars outside every list are removed.
            True
                Keep all of them, including catalog stars that no list
                covers.

            During the iterations a kept row with no detections gets its
            catalog values back (position, magnitude and motion model), so
            the next pass matches against the catalog rather than against a
            refit with no data. In the final catalog such a row has
            ``n_detect = 0``. With update_ref_orig=False, or when the star is
            frozen (``update_ref_motion`` False), it keeps its catalog
            values; otherwise it is ``Empty``, with NaN parameters and
            infinite errors. By default 'footprint'. On 35-list mosaics either
            setting costs under 4% runtime.

            Every cleanup is recorded: ``self.removed_rows`` holds one entry
            per cleanup (the stage, and the removed rows' names and
            ``ref_orig`` flags), and ``ref_table.meta`` holds the counts in
            'n_removed_rows', 'n_removed_ref_orig' and 'n_kept_ref_orig',
            one value per cleanup.

        update_ref_motion (ref_list column) : bool per star, optional
            A boolean column on the input ref_list (and ref_table) that
            provides per-star control over whether a star's motion model is
            refit each iteration.

                True  (default) — refit this star normally, subject to
                      update_ref_orig.
                False — freeze this star: its position and all motion-model
                        parameters are preserved unconditionally on every
                        iteration, regardless of update_ref_orig.

            Stars without this column are treated as True.  Stars added
            to the reference frame during alignment are always initialised to
            True.  Setting update_ref_motion=False is the recommended
            way to anchor specific high-quality stars while still letting the
            rest of the catalog evolve.

        trans_class : transforms.Transform2D object (or subclass), optional
            The transform class that will be used to when deriving the optimal
            transformation parameters between each list and the reference list.

        trans_args : dict, list of dict, or list of list of dict, optional
            Extra keywords needed by the transformation object (for instance,
            "order"). Carries a per-list axis as well as a per-iteration one,
            and is normalized to (N_iters, N_lists). Accepted forms, which
            mirror ``mag_lim``'s:

            - ``{'order': 2}`` -- those arguments everywhere,
            - ``[{...}, ...]`` of length N_iters -- per iteration, the same
              for every starlist (e.g. increasing order in later iterations),
            - ``[[{...}, ...], ...]`` of shape (N_iters, N_lists) -- fully
              specified, giving individual starlists their own arguments.

            As with ``mag_lim`` the single axis indexes ITERATIONS, so that
            one axis means the same thing across every schedule argument; a
            flat list is never read as per-list. Per-list arguments therefore
            always use the nested form, and a single iteration of them is
            ``[[...]]``, with an outer length of 1. Use it when one list needs
            a different transformation from the rest -- a different
            instrument, or a detector whose distortion the shared order does
            not capture. By default {'order': 1}.

        trans_input : transform object, or array or list of them, optional
            def = None. If not None, then this should contain an array or list of transform
            objects that will be used as the initial guess in the alignment and matching.
            There must be one per starlist, in the same order; entries may be
            None. A single transform object (rather than a sequence) is used as
            the initial guess for every starlist.

        trans_weights : str, optional
            Either None (def), 'both,var', 'list,var', or 'ref,var' depending on whether you want
            to weight by the positional uncertainties (variances) in the individual starlists, or also with
            the uncertainties in the reference frame itself.  Note weighting only works when there
            are positional uncertainties availabe. Other options include 'both,std', 'list,std', 'list,var'.

        init_order : int, optional
            Polynomial transformation order to use for initial guess transformation.
            Order=1 should be used in most cases, but sometimes higher order is needed

        init_guess_mode : string, optional
            If no initial transformations are passed in via the trans_input keyword, then we have
            to make the initial transformation and matching blindly. We can do this in a couple of
            different ways. Options are 'miracle' or 'name' (see trans_initial_guess() for more details).

        ignore_contains : str or None, optional
            Only used when init_guess_mode='name'. Names containing this
            substring are left out of the name match. The default 'star'
            is there because auto-detected sources are conventionally
            labelled star_1, star_2, ... per epoch -- those indices are
            per-list detection numbers, not stable identities, so matching
            on them pairs unrelated stars. Genuinely named sources (S0-2,
            irs16NE, ...) mean the same thing in every list.

            Pass None to match on every name, which is what you want when
            the names really are stable identifiers across epochs (a
            cross-matched catalog, or synthetic data). '' is rejected
            rather than treated as "off": every name contains the empty
            string, so it would discard everything. By default 'star'.

        briteN : int, optional
            If init_guess_mode is 'miracle', this is the number of brightest stars to use in the miracle match.
            Default is min(50, len(star_list)).

        calc_trans_inverse : boolean, optional
            If true, then calculate the inverse transformation (from reference to starlist)
            in addition to the normal transformation (from starlist to reference). The inverse
            calculation is calculated by switching the order to the positions in match_and_transform.
            The inverse transformations are saved in self.trans_list_inverse.
            self.trans_list_inverse doesn't exist if calc_trans_inverse == False

        mag_trans : boolean, optional
            If true, this will also calculate and (temporarily) apply a zeropoint offset to
            magnitudes in each list to bring them into a common magnitude system. This is
            essential for matching (with finite dm_tol) starlists of different filters or
            starlists that are not photometrically calibrated. Note that the final_table columns
            of 'm', 'm0', and 'm0_err' will contain the transformed magnitudes while the
            final_table column 'm_orig' will contain the original un-transformed magnitudes.
            If mag_trans = False, then no such zeropoint offset it applied at any point.

        mag_lim : array, optional
            Magnitude range on the starlists used for finding the
            transformations, applied BEFORE the magnitude transformation. Its
            single axis indexes iterations, exactly like dr_tol, dm_tol and
            outlier_tol:

            =========================  =========================================
            shape                      meaning
            =========================  =========================================
            None                       no limit anywhere (default)
            ``(2,)``                   one [min, max] everywhere
            ``(N_iters, 2)``           per iteration, same for every list
            ``(N_iters, N_lists, 2)``  per iteration and per list
            =========================  =========================================

            Per-starlist limits are given with the 3D form. Note that the 2D
            form previously meant ``(N_lists, 2)``; it now means
            ``(N_iters, 2)`` so that one axis means the same thing across every
            schedule argument.

        ref_mag_lim : array, optional
            Magnitude range on the reference catalog for finding the
            transformations. There is exactly one reference list, so unlike
            mag_lim there's no per-list axis -- its single-axis form indexes
            iterations, same as dr_tol/dm_tol/mag_lim:

            =========================  =========================================
            shape                      meaning
            =========================  =========================================
            None                       no limit anywhere (default)
            ``(2,)``                   one [min, max] every iteration
            ``(N_iters, 2)``           per iteration
            =========================  =========================================

            Either side of a pair may itself be None for an open bound, e.g.
            ``[13, None]``. Entries broadcast/validate the same way as
            dr_tol/dm_tol/mag_lim -- see fix_ref_mag_lim.

        motion_models : list of str or MotionModel objects, optional
            List of motion model names (strings) or MotionModel objects to use


        fixed_params_dict : None or dict, optional
            Dictionary of fixed parameters for motion models

        vel_weights : str, optional
            Either 'var' (def) or 'std', depending on whether you want to weight the motion model
            fits by the variance or standard deviation of the position data

        min_epochs : dict or None, optional
            Per-run minimum number of distinct epochs before a model is
            chosen, from model name to count, e.g. {'Parallax': 4}. A model
            left out uses its class attribute (MotionModel.min_epochs). Not
            for 'Empty' or 'Fixed'. By default None.
        min_baseline : dict or None, optional
            Per-run minimum time span of a star's detections before a model
            is chosen, from model name to span in the units of t, e.g.
            {'Linear': 1.0, 'Acceleration': 4.0}. A star below it is demoted
            like a star with too few epochs (a held Orbit is not). Not for
            'Empty' or 'Fixed'. By default None (no baseline gate). Costs
            under 7% runtime on 35-list mosaics; on lists spanning a fraction
            of the motion's time scale it can save much more, by keeping
            Linear fits from fragmenting the mosaic.
        model_selection : {'count', 'bic'}, optional
            How each star's motion model is chosen. 'count' (default): the
            most complex model its epochs (and min_baseline) support. 'bic':
            at the selection points set by model_selection_at, each star is
            fit with every model those checks allow and keeps the one with
            the lowest BIC = chi2_x + chi2_y + k ln(2N) (k fit parameters, N
            valid epochs); motion_model_input stays a ceiling. The choice is
            written to 'motion_model_selected' and each candidate's BIC to
            'bic_<model>'. Requires xe and ye. With vel_weights='std' the
            chi2 is not on its usual scale, so BIC differences are not
            calibrated. The bootstrap reuses the final choice and does not
            compare models again, so its errors leave out the uncertainty in
            the choice. Cost on 35-list mosaics: 4-7% more runtime with
            model_selection_at='iteration', 0-4% with 'final'; no change in
            memory or in the bootstrap's runtime.
        model_selection_at : {'iteration', 'final'}, optional
            With model_selection='bic', where models are compared: the
            per-list updates inside an iteration always use the count rule.
            'iteration' (default): after the last list of each iteration and
            in the final pass; between those points, the per-list updates
            treat 'motion_model_selected' as a ceiling, so the choice reaches
            the matching. 'final': only in the final pass. The comparison is
            not capped by an earlier choice. By default 'iteration'.

        absolute_sigma : bool, optional
            If True, the velocity fit will use absolute errors in the data. If False, relative errors will be used, by default False.

        inherit_n_detect : bool, optional
            If True, and an input starlist already has its own 'n_detect' column
            (e.g. it is itself the output of a previous, lower-level align pass),
            use that starlist's own n_detect value -- instead of counting 1 --
            as the contribution from that starlist when computing this mosaic's
            n_detect. So a star's final n_detect reflects the total number of
            raw detections it represents, however many alignment layers deep.
            Starlists without their own 'n_detect' still contribute 1 per
            detection, same as when this is False. By default True.

        keep_columns : None, 'all' or list of str, optional
            Which starlist columns the iterations carry. By default (None),
            only the columns the alignment uses: name, x, y, m, xe, ye, me,
            t, w, use_in_trans, n_detect, the motion-model columns and the
            columns FlyStar writes itself. The reference list's other
            columns are added to ref_table at the end of fit(), per list,
            filled through 'idx_in_list': the values and the placeholders
            for undetected stars are the same as when they are carried, but
            the columns come after the others, and an iter_callback sees
            them only in its last call (after the final pass). Leaving them
            out saves memory and time when the lists have many columns. A
            list of names adds those columns to the working set, for example
            columns an iter_callback reads. 'all' carries every column
            through the iterations, as before; with 20 extra columns on 35
            lists that costs 15% more runtime and memory at 10^4 stars per
            list, and about 30% at 10^5.
        iter_callback : None or function, optional
            A function to call (that accepts a StarTable object and an iteration number)
            at the end of every iteration, and once more after the final
            re-matching pass with an index equal to the number of iterations
            (one past the last iteration), so that last call can be told apart
            from the end of the last iteration. Useful for plotting or printing state, and for
            rejecting stars between iterations: the table handed in is the live
            ref_table, so setting `use_in_trans = False` on a row excludes it
            from subsequent transformations while keeping the star in the
            output.

        save_path : str, optional
            Directory to save fit results to: PREFIX_input.txt (the fit
            parameters), PREFIX_ref_table.<ext> (self.ref_table, extension
            set by save_format), and PREFIX_trans_list.pkl (self.trans_list
            -- the derived transform objects, which aren't plain data and so
            need pickling). If calc_trans_inverse is True,
            PREFIX_trans_list_inverse.pkl (self.trans_list_inverse) is also
            saved. calc_bootstrap_errors writes
            PREFIX_ref_table_bootstrap.<ext> (and PREFIX_bootstrap.pkl when
            save_object is True) to the same directory. By default None
            (nothing saved).

        prefix_name : str, optional
            Filename prefix for everything written under ``save_path``, by
            default 'mtr'.
        save_plot : bool, optional
            If save_path is set, also save a transformation diagnostic plot
            for every (starlist, iteration) under
            save_path/transformation_plots/iterN/. These are a real cost on
            large starlists (an unthinned scatter of every star, saved at
            dpi=300, once per starlist per iteration) -- set to False to
            keep saving results without paying for them. Ignored if
            save_path is None. By default True.

        save_object : bool, optional
            If save_path is set, also pickle the entire mosaic object (self)
            to PREFIX.pkl. This is a much heavier, less stable file
            than the ref_table.hdf5/trans_list.pkl saved by default (it's
            tied to flystar's class definitions, so it can break across
            flystar versions) -- but it lets you reload the whole object
            later (e.g. `with open(...) as f: mtr = pickle.load(f)`) and
            keep using its normal instance methods (e.g.
            calc_bootstrap_errors) with their usual, self-contained
            parameter list, rather than having to supply every piece of
            alignment config by hand. Ignored if save_path is None. By
            default True.

        save_format : {'hdf5', 'fits', 'pkl'}, optional
            File format for PREFIX_ref_table.<ext>. 'hdf5' (default) stores
            nan as plain nan and has no header keyword length limit.
            'fits' round-trips nan through a MaskedColumn on read (silently
            changing every nan-containing column's dtype), and FITS header
            keywords are capped at 8 characters, so meta keys longer than
            that (e.g. 'list_times') are written using the HIERARCH
            convention -- handled on a column-sharing copy of ref_table, so
            self.ref_table's own meta keys are never renamed. 'pkl' pickles
            self.ref_table directly: slower to load and tied to
            flystar's/astropy's class definitions like save_object, but
            preserves every column and meta key exactly as-is. Ignored if
            save_path is None. By default 'hdf5'.

        verbose : bool or int (0 to 9, inclusive), optional
            Controls the verbosity of print statements. (0 least, 9 most verbose).
            For backwards compatibility, 0 = False, 9 = True.
            (Note: technically right now no checks on whether the number is an integer or not...)

        Examples
        --------

        .. code-block:: python

            mtr = align.MosaicToRef(my_gaia, list_of_starlists,
                                    dr_tol=0.1, dm_tol=5,
                                    outlier_tol=[None], mag_lim=[13, 21],
                                    trans_class=transforms.PolyTransform,
                                    trans_args=[{'order': 1}],
                                    use_ref_new=False,
                                    update_ref_orig=False,
                                    mag_trans=False,
                                    weights='both,std',
                                    init_guess_mode='miracle', verbose=False)
            mtr.fit()

            # Access a list of all the transformation parameters:
            trans_list = mtr.trans_list

            # Access the fully-combined reference table.
            stars_table = mtr.ref_table

            # Plot the magnitude of the first star vs. time:
            # Overplot the mean magnitude.
            plt.plot(stars_table['t'][0, :], stars_table['m'][0, :], 'k.')
            plt.axhline(stars_table['m0'][0])

            # Plot the X position of the first star vs. time:
            # Overplot the best-fit proper motion.
            times = stars_table['t'][0, :]
            plt.errorbar(times, stars_table['x'][0, :], yerr=stars_table['xe'][0, :])
            plt.axhline(stars_table['x0'][0] + stars_table['vx'][0]*(times - stars_table['t0'][0]))
        """
        super().__init__(
            list_of_starlists,
            # Alignment parameters
            ref_index=-1,
            dr_tol=dr_tol,
            dm_tol=dm_tol,
            outlier_tol=outlier_tol,
            matching=matching,
            dchi2_tol=dchi2_tol,
            match_sigma_pos=match_sigma_pos,
            match_sigma_mag=match_sigma_mag,
            name_match=name_match,
            name_match_dr_tol=name_match_dr_tol,
            name_match_exclude=name_match_exclude,
            ambiguous=ambiguous,
            final_unmatched=final_unmatched,
            final_ambiguous=final_ambiguous,
            # Transformation parameters
            trans_class=trans_class,
            trans_args=trans_args,
            trans_input=trans_input,
            trans_weights=trans_weights,
            init_order=init_order,
            init_guess_mode=init_guess_mode,
            briteN=briteN,
            ignore_contains=ignore_contains,
            calc_trans_inverse=calc_trans_inverse,
            # Magnitude parameters
            mag_trans=mag_trans,
            mag_lim=mag_lim,
            # Motion model parameters
            motion_models=motion_models,
            # motion_model_for_new_star=motion_model_for_new_star,
            fixed_params_dict=fixed_params_dict,
            vel_weights=vel_weights,
            min_epochs=min_epochs,
            min_baseline=min_baseline,
            model_selection=model_selection,
            model_selection_at=model_selection_at,
            absolute_sigma=absolute_sigma,
            # Advanced options
            inherit_n_detect=inherit_n_detect,
            keep_ref_orig=keep_ref_orig,
            keep_columns=keep_columns,
            iter_callback=iter_callback,
            save_path=save_path,
            save_plot=save_plot,
            save_object=save_object,
            save_format=save_format,
            prefix_name=prefix_name,
            verbose=verbose
        )

        self.starlist_vertices = starlist_vertices
        self.ref_list = StarList(ref_list, copy=True)

        # Check for duplicate names in the reference list.
        if 'name' in self.ref_list.colnames:
            names = np.asarray(self.ref_list['name']).astype(str)
            unique, counts = np.unique(names, return_counts=True)
            dupes = unique[counts > 1]
            if len(dupes) > 0:
                raise ValueError(
                    f'ref_list contains {len(dupes)} duplicate name(s): '
                    f'{list(dupes[:5])}{"..." if len(dupes) > 5 else ""}. '
                    f'Each star in the reference list must have a unique name.'
                )

        # Setup magnitude limits on the reference list. 
        self.ref_mag_lim = ref_mag_lim
        self.fix_ref_mag_lim()
        self.update_ref_orig = update_ref_orig
        self.use_ref_new = use_ref_new

        # None freezes no stars. A name in the list is held fixed unless that
        # row's fit_motion cell says 'fit'.

        if reflist_vertex is not None:
            import shapely
            self.reflist_polygon = shapely.make_valid(shapely.Polygon(reflist_vertex))
        else:
            self.reflist_polygon = None

        # If motion_model_used in columns, remove it and raise a warning, since it will only be determined after the fit.
        if 'motion_model_used' in self.ref_list.colnames:
            warnings.warn("Warning: 'motion_model_used' column found in ref_list. This column will be determined after the fit, so it is being removed from the input ref_list to avoid confusion.")
            self.ref_list.remove_column('motion_model_used')

        # Do some temporary clean up of the reference list.
        if ('x' not in self.ref_list.colnames) and ('x0' in self.ref_list.colnames):
            self.ref_list['x'] = self.ref_list['x0']
            self.ref_list['y'] = self.ref_list['y0']
        if ('xe' not in self.ref_list.colnames) and ('x0_err' in self.ref_list.colnames):
            self.ref_list['xe'] = self.ref_list['x0_err']
            self.ref_list['ye'] = self.ref_list['y0_err']
        if ('m' not in self.ref_list.colnames) and ('m0' in self.ref_list.colnames):
            self.ref_list['m'] = self.ref_list['m0']
        if ('me' not in self.ref_list.colnames) and ('m0_err' in self.ref_list.colnames):
            self.ref_list['me'] = self.ref_list['m0_err']
        if ('t' not in self.ref_list.colnames) and ('t0' in self.ref_list.colnames):
            self.ref_list['t'] = self.ref_list['t0']

        return

    def fix_ref_mag_lim(self):
        """
        Normalize ref_mag_lim into a length-``iters`` list, one entry per
        iteration, mirroring fix_iterable_conditions' treatment of
        dr_tol/dm_tol/mag_lim: a single value broadcasts to every
        iteration, a sequence must have one entry per iteration, and
        ``iters`` is the length of the longest schedule set in __init__.

        Unlike mag_lim, there's exactly one reference list, so the
        per-iteration form is flat -- ``(N_iters, 2)``, not
        ``(N_iters, N_lists, 2)``.

        A flat ``[min, max]`` pair is told apart from a per-iteration
        sequence by content, not just length: a pair's two sides are each
        None or a scalar, where a per-iteration sequence's entries are each
        None or a pair. So unlike mag_lim's old (N_lists, 2) vs
        (N_iters, 2) ambiguity, there's no shape collision to worry about
        here regardless of how many iterations there are.

        Each resolved entry is either ``None`` (no cut that iteration --
        left as None so apply_mag_lim_via_use_in_trans's own `is not None`
        check can skip the cut entirely, same as before this method
        existed) or a ``[min, max]`` pair with any open (None) side
        resolved to +/-inf, since the comparisons downstream
        (`ref_list[mcol] < ref_mag_lim[0]`) can't handle a bare None.

        Raises
        ------
        AssertionError
            If a per-iteration sequence's length is not iters.
        """
        def is_single_pair(val):
            if val is None:
                return True
            return len(val) == 2 and all(v is None or np.isscalar(v) for v in val)

        if is_single_pair(self.ref_mag_lim):
            schedule = [self.ref_mag_lim] * self.iters
        else:
            schedule = list(self.ref_mag_lim)
            assert len(schedule) == self.iters, \
                (f'len(ref_mag_lim)={len(schedule)} != iters={self.iters}. ref_mag_lim must '
                 f'be None, a 2-element [min, max], or a sequence of those with one entry '
                 f'per iteration; iters is the longest schedule given.')

        def resolve(lim):
            if lim is None:
                return None
            lo, hi = lim
            return [lo if lo is not None else -np.inf, hi if hi is not None else np.inf]

        self.ref_mag_lim = [resolve(lim) for lim in schedule]

    @_carry_alignment_columns
    def fit(self, processes=1, chunksize=None, match_workers=1, mp_star_threshold=100_000):
        """
        Using the current parameter settings, match and transform all the lists
        to a reference position. Note in the first pass, the reference position
        is just the specified input reference starlist. In subsequent iterations,
        this is (optionally) updated.

        The ultimate outcome is the creation of self.ref_table. This reference
        table will contain "averaged" quantities as well as a big 2D array of all
        the matched original and transformed quantities.

        Averaged columns on ref_table:
        x0
        y0
        m0
        x0e
        y0e
        m0e
        addl. motion_model parameters

        Parameters
        ----------
        processes : int, optional
            Number of processes to use for parallel processing, maximum os.cpu_count(), by default 1 (no multiprocessing)
        chunksize : int, optional
            Chunk size for multiprocessing, by default None (auto)
        match_workers : int, optional
            Number of worker threads scipy uses for the KDTree neighbor search inside
            match.match(). Default is 1 (single-threaded), which is the safe choice on
            shared/multi-tenant machines where grabbing all cores would step on other
            users' jobs. Set to -1 to use all available CPU cores (measurably faster on
            large starlists, with no change in matching results). See MosaicSelfRef.fit
            for details.
        mp_star_threshold : int, optional
            Minimum number of stars actually requiring the per-star motion-model
            fitting path before a multiprocessing Pool is used for fitting, even
            if processes > 1. See StarTable.fit_motion_models for details.
            By default 100_000.

        Notes
        -----
        The fit calls ``gc.freeze()`` when it starts and ``gc.unfreeze()``
        before it returns. Objects that already exist (imported modules, the
        input starlists) are then skipped by the ``gc.collect()`` run after
        each starlist, which otherwise walks every tracked object in the
        process. A fit that raises leaves those objects frozen; call
        ``gc.unfreeze()`` to release them.
        """
        # Move every object that exists now (imported modules, input lists)
        # out of the collector's reach, so the gc.collect() after each list
        # only walks objects made during the fit. Undone before returning.
        gc.freeze()

        # Create a log file of the parameters used in the fit.
        # Setup save_path:
        if self.save_path:
            if not os.path.exists(os.path.dirname(self.save_path)):
                os.makedirs(os.path.dirname(self.save_path))

        # Save input params
        input_filename = f'{self.prefix_name}_input.txt'
        input_dict = {
            'iters': self.iters,
            'dr_tol': self.dr_tol,
            'dm_tol': self.dm_tol,
            'outlier_tol': self.outlier_tol,
            'use_ref_new': self.use_ref_new,
            'update_ref_orig': self.update_ref_orig,
            **({'name_match': self.name_match,
                'name_match_dr_tol': self.name_match_dr_tol,
                'name_match_exclude': self.name_match_exclude}
               if self.name_match else {}),
            'trans_class': self.trans_class,
            'trans_args': self.trans_args,
            'trans_input': self.trans_input,
            'trans_weights': self.trans_weighting,
            'init_order': self.init_order,
            'init_guess_mode': self.init_guess_mode,
            'calc_trans_inverse': self.calc_trans_inverse,
            'mag_trans': self.mag_trans,
            'mag_lim': self.mag_lim,
            'ref_mag_lim': self.ref_mag_lim,
            'motion_models': self.motion_models,
            'fixed_params_dict': self.fixed_params_dict,
            'vel_weights': self.vel_weighting,
            'absolute_sigma': self.absolute_sigma,
            'min_epochs': self.min_epochs,
            'min_baseline': self.min_baseline,
            'model_selection': self.model_selection,
            'model_selection_at': self.model_selection_at,
            'keep_ref_orig': self.keep_ref_orig,
            'keep_columns': self.keep_columns,
            'ambiguous': self.ambiguous,
            'final_unmatched': self.final_unmatched,
            'final_ambiguous': self.final_ambiguous,
            'iter_callback': self.iter_callback,
            'save_path': self.save_path,
            'prefix_name': self.prefix_name,
            'verbose': self.verbose
        }
        if self.save_path is not None:
            if not os.path.exists(self.save_path):
                os.makedirs(self.save_path)
            with open(os.path.join(self.save_path, input_filename), 'w') as file:
                for key, value in input_dict.items():
                    file.write(f'{key}:\t{value}\n')

        ##########
        # Setup a reference table to store data. It will contain:
        #    x0, y0, m0 -- the running average of positions: 1D
        #    x, y, m, (opt. errors) -- the transformed positions for the lists: 2D
        #    x_orig, y_orig, m_orig, (opt. errors) -- the transformed errors for the lists: 2D
        #    w, w_orig (optiona) -- the input and output weights of stars in transform: 2D
        ##########
        if 't0' in self.ref_list.colnames: self.t0_provided = True
        else: self.t0_provided = False
        self.ref_table = self.setup_ref_table_from_starlist(self.ref_list)

        # Build name_key before the loop, the same way MosaicSelfRef.fit does:
        # the matching calls in match_and_transform read it for every list.
        self.setup_name_keys()

        # Snapshot the catalog rows for keep_ref_orig, and start the record
        # of removed rows.
        self.save_ref_catalog()

        # Per-list detection weights, if any list has them.
        self.setup_weight_column()

        ##########
        # Repeat transform + match of all the starlists several times.
        ##########
        for nn in range(self.iters):
            # If we are on subsequent iterations, remove matching results from the
            # prior iteration. This leaves aggregated (1D) columns alone.
            if nn > 0:
                self.reset_ref_values()

            if self.verbose > 0:
                print(" ")
                print("**********")
                print("**********")
                print('Starting iter {0:d} with ref_table shape:'.format(nn), self.ref_table['x'].shape)
                print("**********")
                print("**********")

            # ALL the action is in here. Match and transform the stack of starlists.
            # This updates trans objects and the ref_table.
            self.match_and_transform(
                self.ref_mag_lim[nn],
                self.dr_tol[nn],
                self.dm_tol[nn],
                self.outlier_tol[nn],
                self.trans_args[nn],
                nn,
                processes=processes,
                chunksize=chunksize,
                match_workers=match_workers,
                mp_star_threshold=mp_star_threshold
            )

            # Clean up the reference table: count detections and drop the
            # rows with none (see keep_ref_orig).
            self.cleanup_zero_detections(nn)

            if self.iter_callback is not None:
                self.iter_callback(self.ref_table, nn)

        ##########
        # Re-do all matching given final transformations.
        # No trimming this time.
        # First reset the reference table 2D values.
        ##########
        self.reset_ref_values(exclude=['used_in_trans'])

        if self.verbose > 0:
            print("**********")
            print("Final Matching")
            print("**********")

        self.match_lists(self.dr_tol[-1], self.dm_tol[-1], workers=match_workers)

        # Final aggregates. Catalog motion models reach the output only with
        # update_ref_orig=False (keep_orig holds every catalog row) or for
        # frozen stars (held inside update_ref_table_aggregates). Otherwise
        # catalog rows are refit, and a held model (e.g. an Orbit with
        # catalog elements) on a row with too few epochs is demoted.
        if self.update_ref_orig:
            keep_orig = None
            demote_held = np.asarray(self.ref_table['ref_orig'], dtype=bool)
        else:
            keep_orig = self.ref_table['ref_orig']
            demote_held = None
        self.update_ref_table_aggregates(keep_orig=keep_orig, processes=processes,
                                         chunksize=chunksize,
                                         mp_star_threshold=mp_star_threshold,
                                         demote_held=demote_held, selection_point=True)

        ##########
        # Clean up output table.
        ##########
        # Find where stars are detected.
        if self.verbose > 0:
            print('    Preparing the reference table...')

        # Count detections and drop the rows with none (see keep_ref_orig).
        self.cleanup_zero_detections('final')

        # Flag the rows whose motion model is the input catalog's.
        self.set_motion_model_from_ref()

        # Add back the columns the iterations did not carry.
        self.restore_columns(add_to_ref_table=True)

        if self.iter_callback is not None:
            # nn + 1, not nn: the loop above already called back with nn at the
            # end of that iteration, and this call comes after a further stage
            # (the final re-match and aggregate update). Reusing nn made the
            # two indistinguishable, so a callback with side effects -- say one
            # that accumulates outlier rejections -- ran twice for the last
            # iteration with no way to tell. nn + 1 == self.iters marks "after
            # the final matching pass".
            self.iter_callback(self.ref_table, nn + 1)

        # Add times into ref_table meta data
        all_epochs = [s.meta['list_time'] for s in self.star_lists]
        self.ref_table.meta['list_times'] = all_epochs

        # Update chi2 values in ref table, as motion_model_used may have changed
        x_inferred, y_inferred, _, _ = self.ref_table.predict_positions(all_epochs, fixed_params_dict=self.fixed_params_dict)
        # Convert x_inferred and y_inferred to 2D arrays if they are 1D (i.e. if only one epoch), so that the chi2 calculation works correctly.
        if x_inferred.ndim == 1:
            x_inferred = x_inferred[:, np.newaxis]
        if y_inferred.ndim == 1:
            y_inferred = y_inferred[:, np.newaxis]
        weighted_xy = ('xe' in self.ref_table.colnames) and ('ye' in self.ref_table.colnames)
        if weighted_xy:
            chi2_x_2d = ((self.ref_table['x'] - x_inferred) / self.ref_table['xe'])**2
            chi2_y_2d = ((self.ref_table['y'] - y_inferred) / self.ref_table['ye'])**2
        else:
            chi2_x_2d = (self.ref_table['x'] - x_inferred)**2
            chi2_y_2d = (self.ref_table['y'] - y_inferred)**2
        chi2_x = np.nansum(chi2_x_2d, axis=1)
        chi2_y = np.nansum(chi2_y_2d, axis=1)
        chi2_x[~np.isfinite(chi2_x_2d).any(axis=1)] = np.nan
        chi2_y[~np.isfinite(chi2_y_2d).any(axis=1)] = np.nan
        self.ref_table['chi2_x'] = chi2_x
        self.ref_table['chi2_y'] = chi2_y

        # Update t0 and n_fit when no fitting is run because all motion_model_input==Fixed.
        # 't0' may already exist as a column (e.g. supplied by the input
        # reference list) without being populated for every row -- newly
        # added stars get a NaN placeholder when their row is created (see
        # add_rows_for_new_stars), and nothing else ever fills it in for the
        # all-Fixed case. So the check has to be "which rows still need a
        # value", not just "does the column exist".
        needs_t0 = (
            np.ones(len(self.ref_table), dtype=bool) if 't0' not in self.ref_table.colnames
            else ~np.isfinite(self.ref_table['t0'])
        )
        needs_n_fit = 'n_fit' not in self.ref_table.colnames

        if needs_t0.any() or needs_n_fit:
            x_data = np.ma.masked_invalid(self.ref_table['x'].data, copy=True)
            y_data = np.ma.masked_invalid(self.ref_table['y'].data, copy=True)
            if weighted_xy:
                xe_data = np.ma.masked_invalid(self.ref_table['xe'].data, copy=True)
                ye_data = np.ma.masked_invalid(self.ref_table['ye'].data, copy=True)
                xe_data.mask[np.isclose(xe_data, 0.)] = True
                ye_data.mask[np.isclose(ye_data, 0.)] = True
                fill_with_one = np.all(xe_data.mask, axis=1) & np.all(ye_data.mask, axis=1)
                xe_data[fill_with_one] = 1.
                ye_data[fill_with_one] = 1.
            else:
                xe_data = None
                ye_data = None

            if np.ndim(x_data) == 1:
                x_data = x_data[:, np.newaxis]
            if np.ndim(y_data) == 1:
                y_data = y_data[:, np.newaxis]
            if weighted_xy:
                if np.ndim(xe_data) == 1:
                    xe_data = xe_data[:, np.newaxis]
                if np.ndim(ye_data) == 1:
                    ye_data = ye_data[:, np.newaxis]

            if 't' in self.ref_table.colnames:
                t_data = self.ref_table['t'].data
            else:
                t_data = np.array(self.ref_table.meta['list_times'])
                t_data = np.broadcast_to(t_data, xe_data.shape)

            # Update t0, adapted from startables.fit_motion_models. Only the
            # rows that need it are written -- rows that already have a
            # valid t0 (e.g. from the input reference list) are left alone.
            if needs_t0.any():
                weights = 1. / np.hypot(xe_data, ye_data) if weighted_xy else None
                # t_data must be masked (not just weights) and np.ma.average
                # (not plain np.average) must be used here: for the
                # fill_with_one rows above (no usable xe/ye anywhere at all),
                # the substitute weight is uniform/unmasked, but t can still
                # be genuinely NaN in undetected epochs. Plain np.average's
                # weight-sum denominator doesn't respect t's own mask in that
                # case, silently corrupting the result. np.ma.average does,
                # and with a uniform weight that's equivalent to
                # combine_lists()'s plain (unweighted) mean of just the valid
                # epochs -- i.e. these stars' t0 still reflects their real
                # detections, it's just not astrometric-error-weighted.
                t0_new = np.ma.average(np.ma.masked_invalid(t_data), axis=1, weights=weights).filled(np.nan)
                if 't0' not in self.ref_table.colnames:
                    self.ref_table['t0'] = t0_new
                else:
                    self.ref_table['t0'][needs_t0] = t0_new[needs_t0]

            # Update n_fit: unique epochs with valid data
            if needs_n_fit:
                xy_mask = ~ (x_data.mask | y_data.mask)
                if weighted_xy:
                    xy_mask &= ~ (xe_data.mask | ye_data.mask)

                self.ref_table['n_fit'] = np.array([
                    len(set(t_data[i][xy_mask[i]]))
                    for i in range(len(self.ref_table))
                ])

        if self.save_path is not None:
            # HDF5 (unlike FITS) stores nan as plain nan -- astropy.io.fits.open()
            # round-trips nan through a MaskedColumn instead, silently changing
            # every nan-containing column's type on read back -- and it's just
            # column data, not tied to flystar's class definitions the way a
            # pickle of self or self.ref_table would be. The transform objects
            # still need pickling (they're real objects, not plain data), but
            # that's a much smaller, more stable pickle than the whole self.
            # trans_list_inverse is saved as its own file, only when requested
            # (calc_trans_inverse) -- keeping it out of trans_list.pkl means that
            # file's content is always the same shape, rather than sometimes a
            # plain list and sometimes a dict depending on calc_trans_inverse.
            self._write_ref_table(self.save_path, self.prefix_name)
            with open(os.path.join(self.save_path, f'{self.prefix_name}_trans_list.pkl'), 'wb') as file:
                pickle.dump(self.trans_list, file)
            if self.calc_trans_inverse:
                with open(os.path.join(self.save_path, f'{self.prefix_name}_trans_list_inverse.pkl'), 'wb') as file:
                    pickle.dump(self.trans_list_inverse, file)
            if self.save_object:
                with open(os.path.join(self.save_path, f'{self.prefix_name}.pkl'), 'wb') as file:
                    pickle.dump(self, file)

        if self.verbose > 0:
            print('===================================')
            print('========== Done with fit ==========')
            print('===================================')

        # Hand the objects frozen at the start back to the collector.
        gc.unfreeze()

        return

def schedule_len(value):
    """
    The number of iterations a per-iteration setting asks for.

    A single value -- a scalar, None, or a bare dict of transformation
    arguments -- asks for one, and is broadcast to however many iterations
    the other settings call for. A sequence asks for one iteration per
    entry.

    Parameters
    ----------
    value : scalar, None, dict, or sequence
        A schedule argument: ``dr_tol``, ``dm_tol``, ``outlier_tol`` or
        ``trans_args``. For ``trans_args``' nested (N_iters, N_lists) form
        the outer length is the iteration count, which is what this returns.

    Returns
    -------
    int
        ``len(value)`` for a sequence, 1 otherwise.
    """
    if (value is None) or isinstance(value, dict) or (not np.iterable(value)):
        return 1

    return len(value)


# TODO: This is sometimes run on a startable, not a starlist, at least as currently used
def predict_positions(t, startable, motion_models=None, fixed_params_dict=None, return_errors=False):
    """
    Take a startable, check to see if it has motion/velocity columns.
    If it does, then propagate the positions forward in time
    to the desired epoch. If no motion/velocities exist, then just
    use ['x0', 'y0'] or ['x', 'y']

    Parameters
    ----------
    t : float
        The time to propagate to. Usually in decimal years;
        but it should be in the same units
        as the 't0' column in starlist.
    startable : StarTable
        Startable that needs to be inferred.
    motion_models : list of MotionModel classes or strings, optional
        The motion models to check for in the startable, by default None.
    fixed_params_dict : dict, optional
        Values for motion-model parameters that are held fixed rather than
        fit (e.g. 't0', 'obsLocation'). Takes precedence over columns of the
        same name on the startable, by default None.
    return_errors : boolean, optional
        Whether to return the inferred position errors. If True, then the function returns x, y, xe, ye. If False, then it just returns x, y, by default False.

    Returns
    -------
    x, y, (xe, ye) : tuple
        Inferred position (and errors) at time t
    """
    if ('motion_model_used' in startable.colnames):
        x, y, xe, ye = startable.predict_positions(t, fixed_params_dict=fixed_params_dict)
        if return_errors:
            return x, y, xe, ye
        else:
            return x, y

    # Convert motion_models from strings to MotionModel classes if needed.
    if motion_models is None:
        # Setting the default to None to avoid mutable default argument issue
        # See https://stackoverflow.com/questions/15189245/assigning-class-variable-as-default-value-to-class-method-argument
        motion_models = [motion_model.Empty, motion_model.Fixed]
    all_mm_map = motion_model.motion_model_map()
    if all(isinstance(mm, str) for mm in motion_models):
        mm_names = motion_models
        motion_models = [all_mm_map[mm] for mm in motion_models]
    else:
        mm_names = [mm.name for mm in motion_models]

    # Always add Empty and Fixed in motion models
    if 'Fixed' not in mm_names:
        motion_models.insert(0, motion_model.Fixed)
    if 'Empty' not in mm_names:
        motion_models.insert(0, motion_model.Empty)

    # Otherwise, infer positions using the most complex motion model with the existing columns, until it reaches Fixed or Empty
    # Sort motion models inversely by mm.n_params
    motion_models = sorted(motion_models, key=lambda mm: mm.n_params, reverse=True)
    for mm in motion_models:
        if mm.name == 'Empty':
            x = startable['x']
            y = startable['y']
            return x, y

        required_columns = mm.fit_param_names + mm.fixed_param_names
        if all([param in startable.colnames for param in required_columns]):
            # Check if the values are finite for non-string columns in the required columns for this motion model. If not, skip to the next motion model.
            if not all([np.isfinite(startable[param]).all() for param in required_columns if startable[param].dtype.kind in 'if']):
                continue

            # If we have error columns for all fit parameters, then use them in the model inference. Otherwise, just use the fit parameters without errors.
            x, y = mm().predict_positions(
                t=t,
                fit_params=np.array([startable[param] for param in mm.fit_param_names]).T,
                fixed_params_dict={param: startable[param] for param in mm.fixed_param_names}
            )
            break

    return x, y


def get_predicted_positions(t, startable, motion_models=None, fixed_params_dict=None, return_errors=False):
    """
    Deprecated alias of :func:`predict_positions`.

    Parameters
    ----------
    t, startable, motion_models, fixed_params_dict, return_errors
        Passed through unchanged; see :func:`predict_positions`.

    Returns
    -------
    x, y, (xe, ye) : tuple
        Whatever :func:`predict_positions` returns.
    """
    warnings.warn(
        "align.get_predicted_positions is deprecated; use align.predict_positions "
        "(or StarTable.predict_positions) instead.",
        DeprecationWarning, stacklevel=2
    )
    return predict_positions(t, startable, motion_models=motion_models,
                             fixed_params_dict=fixed_params_dict,
                             return_errors=return_errors)


def determine_motion_models(startable, motion_models=None, fixed_params_dict=None, processes=1, chunksize=None, verbose=True):
    """Determine, per star, which motion model to use.

    Thin wrapper kept for backward compatibility -- the implementation lives in
    motion_model.determine_motion_models, so that startables (which align
    imports) can use it too. See there for the precedence rules.

    The `processes`/`chunksize` arguments are unused; the implementation is
    vectorized. They are accepted so existing calls keep working.

    Parameters
    ----------
    startable : StarTable
        The table whose stars are to be classified.
    motion_models : list of MotionModel classes or strings, optional
        The models a star may be assigned. None lets each star take the most
        complex model its own parameters support, by default None.
    fixed_params_dict : dict, optional
        Motion-model parameters supplied by the caller rather than read from
        the table, by default None.
    processes : int, optional
        Unused; accepted for backward compatibility, by default 1.
    chunksize : int, optional
        Unused; accepted for backward compatibility, by default None.
    verbose : bool, optional
        Unused; accepted for backward compatibility, by default True.

    Returns
    -------
    motion_model_used : numpy.ndarray of str
        The chosen model name for each star.
    n_params : numpy.ndarray of int
        The number of fitted parameters that model implies, per star.
    """
    return motion_model.determine_motion_models(
        startable, motion_models=motion_models, fixed_params_dict=fixed_params_dict
    )


def get_all_epochs(t):
    """
    Helper function to get times of all epochs from a ref table.
    This is required because our previous approach
    of simply taking the time array of the star with the most detections
    fails for mosaicked catalogs, because it is then possible that
    no star is detected in all fields.

    Parameters
    ----------
    t : numpy.ndarray
        The table's 2D 't' column, shape (N_stars, N_lists). Undetected
        entries are non-finite.

    Returns
    -------
    numpy.ndarray
        One time per list, taken from whichever star was detected in it.
    """
    nepochs = len(t['t'][0])

    # Loop through each time entry and get year
    # from a non-masked source
    all_epochs = []
    for ii in range(nepochs):
        tcol = t['t'][:,ii]

        good = np.where(np.isfinite(tcol))[0][0]

        all_epochs.append(t['t'][good,ii])

    all_epochs = np.array(all_epochs)
    return all_epochs


def setup_ref_table_from_starlist(star_list, motion_models):
    """
    Start with the reference list.... this will change and grow
    over time, so make a copy that we will keep updating.
    The reference table will contain one column for every named
    array in the original reference star list.

    Parameters
    ----------
    star_list : StarList
        The starlist to seed the reference table with.
    motion_models : list of MotionModel classes or strings
        Which motion models are in play. Their parameter columns are kept
        1D (one value per star) rather than being given a per-list axis.

    Returns
    -------
    StarTable
        The seeded reference table, with one per-list column filled in from
        ``star_list`` and matching '<col>_orig' columns for the
        untransformed values.
    """
    col_arrays = {}
    motion_model_col_names = motion_model.motion_model_param_names(motion_models, with_errors=True)
    for col_name in star_list.colnames:
        if col_name == 'name':
            # 1D "name", plus "idx_in_list" carrying per-list identity as a
            # row index rather than a copy of the name. See the method of the
            # same name on MosaicSelfRef.
            col_arrays['name'] = star_list[col_name].data
            col_arrays['idx_in_list'] = np.arange(
                len(star_list), dtype=np.int32)[:, np.newaxis]
            continue
        else:
            new_col_name = col_name

        # Make every column's 2D arrays except "name" and those
        # columns used for the motion model.
        if col_name in motion_model_col_names:
            col_arrays[new_col_name] = star_list[col_name].data
        else:
            new_col_data = np.array([star_list[col_name].data]).T
            col_arrays[new_col_name] = new_col_data

    # Use the columns from the ref list to make the ref_table.
    ref_table = StarTable(**col_arrays)

    # Make new columns to hold original values. These will be copies
    # of the old columns and will only include x, y, m, xe, ye, me.
    # The columns we have already created will hold transformed values.
    trans_col_names = ['x', 'y', 'm', 'xe', 'ye', 'me', 'w']
    for tt in range(len(trans_col_names)):
        old_name = trans_col_names[tt]

        if old_name in ref_table.colnames:
            new_col = ref_table[old_name].copy()
            new_col.name = old_name + '_orig'
            ref_table.add_column(new_col)

    # Make sure ref_table has the necessary x0, y0, m0 and associated
    # error columns. If they don't exist, then add them as a copy of
    # the original x,y,m etc columns.
    new_cols_arr = ['x0', 'x0_err', 'y0', 'y0_err', 'm0', 'm0_err']
    orig_cols_arr = ['x', 'xe', 'y', 'ye', 'm', 'me']
    assert len(new_cols_arr) == len(orig_cols_arr)
    ref_cols = ref_table.keys()

    for new_col, orig_col in zip(new_cols_arr, orig_cols_arr):
        if new_col not in ref_cols:
            # Some munging to convert data shape from (N,1) to (N,),
            # since these are all 1D cols
            vals = np.array(ref_table[orig_col]).flatten()

            # Now add to ref_table
            ref_table.add_column(vals, name=new_col)

    if 'use_in_trans' not in ref_table.colnames:
        ref_table.add_column(np.ones(len(ref_table), dtype=bool), name='use_in_trans')

    # Now reset the original values to invalids... they will be filled in
    # at later times. Preserve content only in the columns: name, x0, y0, m0 (and 0e).
    # Note that these are all the 1D columns.
    for col_name in ref_table.colnames:
        if np.ndim(ref_table[col_name].data) == 2:      # Find the 2D columns
            ref_table._set_invalid_list_values(col_name, -1)

    return ref_table

def copy_over_values(ref_table, star_list, star_list_T, idx_epoch, idx_ref, idx_lis):
    """
    Copy values from an individual starlist (both untransformed and transformed)
    into the reference table we carry around and that is the final output product.
    Copy only those values for stars that match.

    Copy all columns that are in both ref_table and star_list_T.
    Copy all columns that are also in star_list but copy them into <col>_orig.

    Parameters
    ----------
    ref_table : StarTable
        The table we will be copying values into. Note the columns with the appropriate
        names and dimensions must already exist.
    star_list : StarList
        The astropy table to copy values from. These should be untransformed (orig) values.
    star_list_T : StarList
        The astropy table to copy values from. These should be transformed values.
    idx_epoch : int
        Which per-list (2D) column to write into, i.e. the position of this
        starlist in the stack.
    idx_ref : list or array
        The indices into the ref_table where values are copied to.
    idx_lis : list or array
        The indices into the star_list or star_list_T where values are copied from.
    """
    idx_lis = np.array(idx_lis)
    for col_name in ref_table.colnames:
        if col_name == 'n_detect':
            # 'n_detect' in ref_table is the 1D aggregate computed by
            # detections()/update_n_detect(), not a per-list column -- a
            # starlist's own 'n_detect' (used by inherit_n_detect) is
            # handled separately below via 'n_detect_list', never here.
            continue
        if col_name in star_list_T.colnames:
            if col_name == 'name':
                # Record which row of this starlist each star came from. The
                # name itself is recoverable from that index, and unlike a
                # copy of the name it needs no dtype widening as new lists
                # bring in longer names.
                ref_table['idx_in_list'][idx_ref, idx_epoch] = idx_lis
            elif np.ndim(ref_table[col_name]) != 2:
                # Only per-list (2D) columns can take a per-epoch write. A
                # shared name whose ref_table column is 1D is an aggregate or a
                # per-star flag -- 'use_in_trans', 'x0', 'n_params' and so on --
                # and has no epoch axis to index. Writing it here raised
                # "too many indices for array", so simply supplying a
                # 'use_in_trans' column on an input starlist crashed the run.
                # Leave those columns to whoever owns them.
                continue
            else:
                ref_table[col_name][idx_ref, idx_epoch] = star_list_T[col_name][idx_lis]

            orig_col_name = col_name + '_orig'
            if orig_col_name in ref_table.colnames:
                ref_table[orig_col_name][idx_ref, idx_epoch] = star_list[col_name][idx_lis]

    # Special case for n_detect_list (used by inherit_n_detect): the source
    # column is named 'n_detect' (not 'n_detect_list'), so the by-name loop
    # above never touches it -- copy it explicitly here. A starlist that's
    # itself the output of a previous, lower-level align pass has its own
    # 'n_detect'; one without it still contributes a weight of 1 per
    # detection.
    if 'n_detect_list' in ref_table.colnames:
        if 'n_detect' in star_list.colnames:
            ref_table['n_detect_list'][idx_ref, idx_epoch] = star_list['n_detect'][idx_lis]
        else:
            ref_table['n_detect_list'][idx_ref, idx_epoch] = 1

    # Special case for list_time
    if 't' not in star_list.colnames:
        ref_table['t'][idx_ref, idx_epoch] = star_list.meta['list_time']
    # Add list_times in meta
    if 'list_times' not in ref_table.meta:
        ref_table.meta['list_times'] = [star_list.meta['list_time']]
    else:
        ref_table.meta['list_times'].append(star_list.meta['list_time'])

    return

def reset_ref_values(ref_table):
    """
    Reset all the 2D arrays in the reference table. This is the action
    we take at the beginning of each new iteration. We don't preserve matching
    results from the prior iterations.

    Parameters
    ----------
    ref_table : StarTable
        The reference table to clear. Modified in place; only the per-list
        (2D) columns are touched, so the aggregated 1D columns survive.

    Returns
    -------
    None
    """
    # All 2D columns should be reset.
    for col_name in ref_table.colnames:
        if np.ndim(ref_table[col_name].data) == 2:      # Find the 2D columns
            # Loop through epochs for this array.
            for cc in range(ref_table[col_name].shape[1]):
                ref_table._set_invalid_list_values(col_name, cc)

    return

def add_rows_for_new_stars(ref_table, star_list, idx_list, motion_model_name='Fixed', fixed_params_dict=None):
    """
    For each star that is in star_list and NOT in idx_list, make a
    new row in the reference table. The values will be empty (None, NAN, etc.).

    Parameters
    ----------
    ref_table : StarTable
        The reference table that the rows will be added to.
    star_list : StarList
        The starlist that will be used to estimate how many new stars there are.
    idx_list : array or list
        The indices of the non-new stars (those that matched already). The complement
        of this array will be used as the new stars.
    motion_model_name : str, optional
        The motion model name to assign to the new stars, by default 'Fixed'.
    fixed_params_dict : dict, optional
        The default fixed parameters to assign to the new stars, by default None.

    Notes
    -----
    New stars always receive update_ref_motion=True (refittable).  The
    generic boolean-column fallback would assign False (frozen), so
    update_ref_motion is handled explicitly before that fallback.

    Returns
    -------
    ref_table : StarTable
        The reference table with rows added into.
    idx_lis_new : list
        The list of indices into the star_list object for the "new" stars.
    idx_ref_new : list
        The list of indices into the ref_table object for the "new" stars.

    """
    last_star_idx = len(ref_table)

    # Which stars in star_list did NOT match anything in the reference table.
    # A boolean mask rather than set(range(N)) - set(idx_list): the set form
    # builds a Python int object per star, which at a million-row starlist is
    # ~100x slower and allocates far more than the mask does.
    is_new = np.ones(len(star_list), dtype=bool)
    is_new[np.asarray(idx_list, dtype=np.intp)] = False
    idx_lis_new = np.where(is_new)[0]
    N_newstars = len(idx_lis_new)

    mm_map = motion_model.motion_model_map()
    mm = mm_map[motion_model_name]

    # Add optional fixed params default values into fixed params dict, prioritizing values in fixed_params_dict
    if fixed_params_dict is not None:
        fixed_params_dict.update({k: v for k, v in mm.optional_fixed_params.items() if k not in fixed_params_dict})
    else:
        fixed_params_dict = mm.optional_fixed_params.copy()

    if N_newstars > 0:
        # Build each column's new rows and concatenate them onto the
        # existing column data one column at a time, dropping the old
        # column's reference immediately afterward -- instead of building a
        # whole parallel StarTable for the new rows and then vstack()-ing
        # it onto ref_table, which transiently holds the old table, the new
        # (parallel) table, AND vstack's own freshly-concatenated result all
        # in memory simultaneously (every column, all at once). That
        # transient roughly doubles peak memory on every single "add new
        # stars" step, which dominates total memory use for a mosaic that
        # grows into the millions of rows across many starlists. Building
        # concatenated arrays directly (and letting each old column's array
        # be freed as soon as it's replaced) avoids ever needing a second
        # full copy of the whole table at once.
        colnames = list(ref_table.colnames)
        new_col_arrays = {}
        for col_name in colnames:
            old_col = ref_table[col_name]
            dtype = old_col.dtype

            if col_name in fixed_params_dict.keys():
                new_col_empty = fixed_params_dict[col_name]
            elif col_name=='n_params':
                new_col_empty = mm.n_params
            elif col_name=='motion_model_input':
                new_col_empty = motion_model_name
            elif col_name=='motion_model_used':
                new_col_empty = 'Empty'
            elif col_name == 'n_detect_list':
                # Unlike other int columns, 0 (not -1) is the correct "no
                # data" value here -- it lets n_detect (the aggregate) be
                # computed as a direct sum(n_detect_list, axis=1) instead of
                # a masked sum against x/y.
                new_col_empty = 0
            elif col_name in ['xe', 'ye', 'me'] or col_name.endswith('_err'):
                new_col_empty = np.inf
            elif dtype.kind == 'f':
                new_col_empty = np.nan
            elif dtype.kind in 'iu':
                new_col_empty = -1
            elif col_name == 'update_ref_motion':
                # New stars discovered during alignment are refittable by default.
                # The generic boolean fallback below would freeze them (False),
                # so this explicit case must come first.
                new_col_empty = True
            elif dtype.kind == 'b':
                new_col_empty = False
            elif dtype.kind in 'US':
                new_col_empty = ''
            else:
                new_col_empty = np.nan

            if np.ndim(old_col.data) == 1:
                new_col_shape = N_newstars
            else:
                new_col_shape = (N_newstars, old_col.shape[1])

            new_rows = np.full(new_col_shape, new_col_empty, dtype=dtype)
            new_col_arrays[col_name] = np.concatenate([old_col.data, new_rows], axis=0)

            # Drop ref_table's reference to the old column now, before
            # moving on to the next one, so it can be freed immediately
            # rather than staying alive until every column has been
            # processed.
            del ref_table[col_name]
            del old_col, new_rows

        ref_table_nstars = ref_table.meta['n_stars'] + N_newstars
        ref_table_meta = dict(ref_table.meta)
        ref_table_meta['n_stars'] = ref_table_nstars
        del ref_table

        # Build the new table directly from the already-concatenated,
        # already-correctly-shaped/typed arrays with copy=False, so
        # StarTable.__init__ uses them as-is instead of silently copying
        # the whole (now full-size) table all over again right at the end.
        ref_table = StarTable(**new_col_arrays, copy=False)
        ref_table.meta.update(ref_table_meta)

    idx_ref_new = np.arange(last_star_idx, len(ref_table))

    return ref_table, idx_lis_new, idx_ref_new

"""
Functions specific to OB120169 moved to align_old_functions,py
"""

def calc_mag_avg_all_stars(d):
    """
    Add a flux-averaged magnitude column to a table of per-epoch magnitudes.

    Magnitudes are converted to fluxes, averaged over the epochs in which the
    star was detected, and converted back. Averaging in flux rather than in
    magnitude is what makes the result the mean brightness rather than the
    mean of a logarithm. Entries equal to 0 are treated as "not detected" and
    are left out of the average.

    Parameters
    ----------
    d : astropy.table.Table
        Table with one 'm_<epoch>' column per epoch, and a matching set of
        'name<...>' columns from which the number of epochs is counted.

    Returns
    -------
    None
        ``d`` is modified in place, gaining a 'mag' column.
    """
    # Determine how many stars there are.
    N_stars = len(d)

    # Determine how many epochs there are.
    N_epochs = len([n for n, c in enumerate(d.colnames) if c.startswith('name')])

    # 2D mag array
    mag_all = np.zeros((N_epochs, N_stars), dtype=float)

    for ee in range(N_epochs):
        mag_all[ee, :] = d['m_{0:d}'.format(ee)]

    mag_all_masked = np.ma.masked_equal(mag_all, 0)
    flux_all_masked = 10**(-mag_all_masked / 2.5)

    flux_avg = flux_all_masked.mean(axis=0)
    mag_avg = -2.5 * np.log10(flux_avg)

    d['mag'] = mag_avg

    return



def initial_align(table1, table2, briteN=100, transformModel=transforms.PolyTransform, order=1):
    """
    Calculates an initial (unweighted) transformation from table1 starlist into
    table2 starlist (i.e., table2 is the reference starlist). Matching is done using
    a blind triangle-matching algorithm of the brightest briteN stars in both starlists.
    Transformation is done using the transformModel in the input parameter.

    Starlists must be astropy tables with standard column headers. All
    positions must be at the same epoch, and +x must be in the same
    direction.

    Standard column headers:
    name: name
    x: x position
    y: y position
    xe: error in x position
    ye: error in y position

    vx: proper motion in x direction
    vy proper motion in y direction
    vxe: error in x proper motion
    vye: error in y proper motion

    m: magnitude
    me: magnitude error

    t0: linear motion time zero point

    use: specify use in transformation


    Parameters
    ----------
    table1 : astropy.table
        contains name,m,x,y,xe,ye,vx,vy,vxe,vye,t0.
    table2 : astropy.table
        contains name,m,x,y,xe,ye.
        this is the reference template
    briteN : int, optional
        The number of brightest stars used to match two starlists, by default 100.
    transformModel : flystar.transforms.Transform, optional
        The transformation model class that will be instantiated to find the
        best-fit transformation parameters between matched table1 and table2.
        eg : transforms.four_paramNW, transforms.PolyTransform, by default transforms.PolyTransform.
    order : int, optional
         Order of the transformation. Not relevant for 4 parameter or spline fit, by default 1.

    Returns
    -------
    Transformation object

    """
    # Extract necessary information from tables (x, y, m)
    x1 = table1['x']
    y1 = table1['y']
    m1 = table1['m']
    x2 = table2['x']
    y2 = table2['y']
    m2 = table2['m']

    # Run the blind triangle-matching algorithm to find the matches between the starlists
    print(( 'Attempting match with {0} and {1} stars from starlist1 and starlist2'.format(len(table1), len(table2))))
    print( 'Begin initial match')

    N, x1m, y1m, m1m, x2m, y2m, m2m = match.miracle_match_briteN(x1, y1, m1, x2, y2, m2, briteN)
    #assert len(x1m) >= req_match, 'Failed to find at least '+str(req_match)+' (only ' + str(len(x1m)) + ') matches, giving up'
    print(( '{0} stars matched between starlist1 and starlist2'.format(N)))

    # Calculate transformation based on matches
    t = transformModel.derive_transform(x1m, y1m ,x2m, y2m, order=order, weights=None)

    print( 'End initial match \n')
    return t



def transform_and_match(table1, table2, transform, dr_tol=1.0, dm_tol=None, workers=1, verbose=True,
                        matching='chi2', dchi2_tol=9.0, sigma_pos=None, sigma_mag=None):
    """
    apply transformation to starlist1 and
    match stars to given radius and magnitude tolerance.

    Starlists must be astropy tables with standard columns names as specified
    in initial_align.

    Parameters
    ----------
    table1 : astropy.table
        contains name,m,x,y,xe,ye,vx,vy,vxe,vye,t0.
    table2 : astropy.table
        contains name,m,x,y,xe,ye.
        this is the reference template
    transform : transforms.Transform2D
        The transformation applied to table1 before matching.
    dr_tol : float (default=1.0), optional
        The search radius for the matching algorithm, in the same units as the
        starlist file positions, by default 1.0.
    dm_tol : float or None, optional
        Magnitude tolerance for a match, in magnitudes. None accepts a match
        regardless of the brightness difference, by default None.
    workers : int (default=1), optional
        Number of worker threads for the KDTree neighbor search. -1 uses all
        available CPU cores. See match.match() for details.
        By default 1.
    verbose : bool, optional
        Prints on screen information on the matching, by default True.
    matching : {'chi2', 'legacy'}, optional
        How a star with more than one candidate inside the tolerances is
        resolved. See match.match() for details. By default 'chi2'.
    dchi2_tol : float, optional
        matching='chi2' only. Required chi^2 margin over the runner-up,
        by default 9.0.
    sigma_pos, sigma_mag : float or None, optional
        matching='chi2' only. Position and magnitude scales for the chi^2.
        None (default) measures them from the unambiguous pairs.

    Returns
    -------
    idx1 : numpy.ndarray of int
        Indices of the matched stars in table1.
    idx2 : numpy.ndarray of int
        Indices of the matched stars in table2, in the same order.
    """

    # Extract necessary information from tables (x, y, m)
    x1 = table1['x']
    y1 = table1['y']
    m1 = table1['m']
    x2 = table2['x']
    y2 = table2['y']
    m2 = table2['m']

    # Transform x, y coordinates from starlist 1 into starlist 2
    x1t, y1t = transform.evaluate(x1, y1)

    # Match starlist 1 and 2
    idx1, idx2, dr, dm = match.match(x1t, y1t, m1, x2, y2, m2, dr_tol, dm_tol, workers=workers, verbose=verbose,
                                     matching=matching, dchi2_tol=dchi2_tol, sigma_pos=sigma_pos,
                                     sigma_mag=sigma_mag)

    if verbose:
        print(( '{0} of {1} stars matched'.format(len(idx1), len(x1t))))

    return idx1, idx2


def find_transform(table1, table1_trans, table2, transModel=transforms.PolyTransform, order=1,
                weights=None, verbose=True):
    """
    Given a matched starlist, derive a new transform. This transformation is
    calculated for starlist 1 into starlist 2

    Parameters
    ----------
    table1 : astropy table
        Table which we have calculated the transformation for, trimmed to only
        stars which match with table2. Original coords, not transformed into
        reference frame.

    table1_trans : astropy table
        Table which we calculated the transformation fo, trimmed to only
        stars which match with table2. Contains transformed coords. Only
        used when calculating weights.

    table2 : astropy table
        Table with the reference starlist. Trimmed to only stars which
        match table1.

    transModel : transformation class, optional
        Desired transform to apply to matched stars, e.g. four_paramNW or
        PolyTransform. If PolyTransform is selected, ``order`` defines the
        order of polynomial used. By default transforms.PolyTransform.

    order : int, optional
        Order of polynomial to use in the transformation. Only active if
        PolyTransform is selected, by default 1.

    weights : str or None, optional
        Which uncertainties to weight the fit by:

        - 'both' -- position errors from both the transformed starlist and
          the reference starlist; the weight is the reciprocal of the
          combined uncertainty.
        - 'starlist' -- position errors from the transformed starlist only.
        - 'reference' -- position errors from the reference starlist only.
        - None -- unweighted.

        By default None.

    verbose : bool, optional
        Prints on screen information on the matching, by default True.

    Returns
    -------
    transform : transforms.Transform2D
        The derived transformation, taking table1 onto table2.
    N_trans : int
        Number of stars used to derive it.
    """
    # First, check that desired transform is supported
    if ( (transModel != transforms.four_paramNW) &
         (transModel != transforms.PolyTransform) &
         (transModel != transforms.Shift) &
         (transModel != transforms.LegTransform) ):
        print(( '{0} not supported yet!'.format(transModel)))
        return

    # Extract *untransformed* coordinates from starlist 1
    # and the matching coordinates from starlist 2
    x1 = table1['x']
    y1 = table1['y']
    m1 = table1['m']
    x2 = table2['x']
    y2 = table2['y']
    m2 = table2['m']

    # calculate weights from *transformed* coords. This is where we use the
    # transformation object
    if (table1_trans is not None) and ('xe' in table1_trans.colnames):
        x1e = table1_trans['xe']
        y1e = table1_trans['ye']

    if 'xe' in table2.colnames:
        x2e = table2['xe']
        y2e = table2['ye']

    # Calculate weights as to user specification
    if weights=='both':
        weight = 1/np.sqrt( x1e**2 + y1e**2 + x2e**2 + y2e**2)
    elif weights=='starlist':
        weight = 1/np.sqrt( x1e**2 + y1e**2 )
    elif weights=='reference':
        weight = 1/np.sqrt( x2e**2 +  y2e**2)
    else:
        weight = None

    # Calculate transform based on the matched stars
    t = transModel.derive_transform(x1, y1, x2, y2, order, m=m1, mref=m2, weights=weight)

    N_trans = len(x1)
    if verbose:
        print(( '{0} stars used in transform\n'.format(N_trans)))

    # Ret3urn transformation object and number of stars used in transform
    return t, N_trans


def find_transform_new(table1_mat, table2_mat,
                       transModel=transforms.four_paramNW, order=1,
                       weights=None, transInit=None, verbose=True):
    """
    Given a matched starlist, derive a new transform. This transformation is
    calculated for starlist 1 into starlist 2

    Parameters
    ----------
    table1_mat : astropy table
        Table with matched stars from starlist 1, with original positions
        (not transformed into starlist 2 frame)

    table2_mat : astropy table
        Table with matched stars from starlist 2, in starlist 2 frame.

    transModel : transformation class, optional
        Specify desired transform, e.g. four_paramNW or PolyTransform. If
        PolyTransform is selected, ``order`` defines the order of polynomial
        used. By default transforms.four_paramNW.

    order : int, optional
        Order of polynomial to use in the transformation. Only active if
        PolyTransform is selected, by default 1.

    weights : str or None, optional
        Which uncertainties to weight the fit by:

        - 'both' -- position errors from both the transformed starlist and
          the reference starlist; the weight is the reciprocal of the
          combined uncertainty.
        - 'starlist' -- position and velocity errors from the transformed
          starlist only.
        - 'reference' -- position errors from the reference starlist only.
        - None -- unweighted.

        By default None.

    transInit : transforms.Transform2D, optional
        If ``weights`` is 'both' or 'starlist', the positions in table1 are
        first transformed using this object. This is necessary when the plate
        scales of table1 and the reference list differ greatly, since the
        uncertainties have to be compared in a common frame. By default None.

    verbose : bool, optional
        Prints on screen information on the matching, by default True.

    Returns
    -------
    transform : transforms.Transform2D
        The derived transformation, taking table1_mat onto table2_mat.
    N_trans : int
        Number of stars used to derive it.
    """
    # First, check that desired transform is supported
    if ( (transModel != transforms.four_paramNW) & (transModel != transforms.PolyTransform) ):
        print(( '{0} not supported yet!'.format(transModel)))
        return

    # Extract *untransformed* coordinates from starlist 1
    # and the matching coordinates from starlist 2
    x1 = table1_mat['x']
    y1 = table1_mat['y']
    x2 = table2_mat['x']
    y2 = table2_mat['y']

    # Get the uncertainties (if needed) and calculate the weights.
    if weights is not None:
        x1e = table1_mat['xe']
        y1e = table1_mat['ye']
        x2e = table2_mat['xe']
        y2e = table2_mat['ye']

        if transInit is not None:
            table1T_mat = table1_mat.copy()
            table1T_mat = transform_from_object(table1T_mat, transInit)

            x1e = table1T_mat['xe']
            y1e = table1T_mat['ye']

        # Calculate weights as to user specification
        if weights == 'both':
            weight = 1.0 / ( x1e**2 + x2e**2 + y1e**2 + y2e**2 )
        elif weights == 'starlist':
            weight = 1.0 / ( x1e**2 + y1e**2 )
        elif weights == 'reference':
            weight = 1.0 / ( x2e**2 +  y2e**2 )
        else:
            weight = None

    # Calculate transform based on the matched stars
    t = transModel(x1, y1, x2, y2, order=order, weights=weight)

    N_trans = len(x1)
    if verbose:
        print(( '{0} stars used in transform\n'.format(N_trans)))

    # Return transformation object and number of stars used in transform
    return t, N_trans


def write_transform(transform, starlist, reference, N_trans, deltaMag=0, restrict=False, weights=None,
                    outFile='outTrans.txt'):
    """
    Given a transformation object, write out the coefficients in a java align
    readable format. Outfile name is specified by user.

    Coefficients are output in file in the following way:
    x' = a0 + a1*x + a2*y + a3*x**2. + a4*x*y  + a5*y**2. + ...
    y' = b0 + b1*x + b2*y + b3*x**2. + b4*x*y  + b5*y**2. + ...

    Parameters
    ----------
    transform : transformation object
        Transformation object we want to feed into java align
    starlist : string
        File name of starlist; this is the starlist the transformation should
        be applied to. For output purposes only
    reference : string
        File name of reference; this is what the starlist is transformed to.
        For output purposes only
    N_trans : int
        Number of stars used in the transformation
    deltaMag : float (default = 0), optional
        Average magnitude difference between reference and starlist
        (reference - starlist), by default 0.
    restrict : boolean (default=False), optional
        Set to True if transformation restricted to stars with use > 2. Purely
        for output purposes, by default False.
    weights : string (default=None), optional
        if weights=='both', we use both position error and velocity error in transformed
        starlist and reference starlist as uncertanties. And weights is the reciprocal
        of this uncertanty.
        if weights=='starlist', we only use postion error and velocity error in transformed
        starlist as uncertainty.
        if weights=='reference', we only use position error in reference starlist as uncertainty
        if weights==None, we don't use weights, by default None.
    outFile : string (default: 'outTrans.txt'), optional
        Name of output text file

    Returns
    -------
    txt file with the file name outFile, by default 'outTrans.txt'.
    """
    # Extract info about transformation
    trans_name = transform.__class__.__name__
    trans_order = transform.order

    # Extract X, Y coefficients from transform
    if trans_name == 'four_paramNW':
        Xcoeff = transform.px
        Ycoeff = transform.py
    elif trans_name == 'PolyTransform':
        Xcoeff = transform.px.parameters
        Ycoeff = transform.py.parameters
    else:
        raise Exception(f'{trans_name} not yet supported!')

    # Write output
    _out = open(outFile, 'w')

    # Write the header. DO NOT CHANGE, HARDCODED IN JAVA ALIGN
    _out.write('## Date: {0}\n'.format(datetime.date.today()) )
    _out.write('## File: {0}, Reference: {1}\n'.format(starlist, reference) )
    _out.write('## Directory: {0}\n'.format(os.getcwd()) )
    _out.write('## Transform Class: {0}\n'.format(transform.__class__.__name__))
    _out.write('## Order: {0}\n'.format(transform.order))
    _out.write('## Restrict: {0}\n'.format(restrict))
    _out.write('## Weights: {0}\n'.format(weights))
    _out.write('## N_coeff: {0}\n'.format(len(Xcoeff)))
    _out.write('## N_trans: {0}\n'.format(N_trans))
    _out.write('## Delta Mag: {0}\n'.format(deltaMag))
    _out.write('{0:16s} {1:16s}\n'.format('# Xcoeff', 'Ycoeff'))

    # Write the coefficients such that the orders are together as defined in
    # documentation. This is a pain because PolyTransform output is weird.
    # (see astropy Polynomial2D documentation)
    if (trans_name == 'four_paramNW'):
        for i in range(len(Xcoeff)):
            _out.write('{0:16.6e}  {1:16.6e}\n'.format(Xcoeff[i], Ycoeff[i]) )
    elif (trans_name == 'PolyTransform'):
        # CODE TO GET INDICIES
        N = trans_order - 1
        idx_list = list()

        # when trans_order=1, N=0
        idx_list.append(0)
        idx_list.append(1)
        idx_list.append(N+2)

        if trans_order >= 2:
            for k in range(2, N+2):
                idx_list.append(k)
                for j in range(1, k):
                    i = k-j
                    idx_list.append(int(2*N +2 +j + (2*N+2-i)*(i-1)/2.))
                idx_list.append(N+1+k)

        for i in idx_list:
            _out.write('{0:16.6e}  {1:16.6e}\n'.format(Xcoeff[i], Ycoeff[i]) )


    _out.close()

    return


# Transform_from_file original version moved to align_old_functions.py
# This version makes the transFile an object and uses transform_from_object
def transform_from_file(starlist, transFile):
    """
    Apply transformation from transFile to starlist. Returns astropy table with
    added columns with the transformed coordinates. NOTE: Transforms
    positions/position errors, plus velocities and velocity errors if they
    are present in starlist.

    WARNING: THIS CODE WORKS FOR POLYTRANSFORM

    Parameters
    ----------
    starlist : astropy table
         Starlist we want to apply the transformation too. Must already
         have standard column headers
    transFile : ascii file
        File with the transformation coefficients. Assumed to be output of
        write_transform, with coefficients specified as code documents

    Returns
    -------
    Copy of starlist astropy table with transformed coordinates.
    """
    # Make transform object
    trans_table = Table.read(transFile, format='ascii.commented_header', header_start=-1)
    Xcoeff = trans_table['Xcoeff']
    Ycoeff = trans_table['Ycoeff']
    # First determine the order based on the number of terms
    # Comes from Nterms = (N+1)*(N+2) / 2.
    order = (np.sqrt(1 + 8*len(Xcoeff)) - 3) / 2.
    if order%1 != 0:
        print( 'Incorrect number of coefficients for polynomial')
        print( 'Stopping')
        return
    order = int(order)
    # Do transform
    transform = transforms.PolyTransform(order, Xcoeff, Ycoeff)
    return transform_from_object(starlist, transform)



def transform_from_object(starlist, transform):
    """
    Apply transformation to starlist. Returns astropy table with
    transformed positions/position errors, velocities and velocity errors
    if they are present in starlits. If a more complex motion_model is
    implemented, the motion parameters are set to nan, as we need the full time
    series to refit.

    Parameters
    ----------
    starlist : astropy table
         Starlist we want to apply the transformation too. Must already
         have standard column headers
         x0, y0, x0e, y0e, vx, vy, vxe, vye, x, y, xe, ye
    transform : transformation object

    Returns
    -------
    Copy of starlist astropy table with transformed x0, y0, x0e, y0e,
    vx, vy, vxe, vye, x, y, xe, ye

    """
    # Make a copy of starlist. This is what we will eventually modify with
    # the transformed coordinates
    starlist_f = StarList(starlist, copy=True)
    keys = list(starlist.keys())

    # Check to see if velocities or motion_model are present in starlist.
    vel = ('vx' in keys) and ("motion_model_input" not in keys)
    mot = ("motion_model_input" in keys)
    # If the only motion models used are Fixed and Linear, we can still transform velocities.
    if mot:
        motion_models_unique = list(np.unique(starlist_f['motion_model_input']))
        if 'Linear' in motion_models_unique:
            motion_models_unique.remove('Linear')
        if 'Fixed' in motion_models_unique:
            motion_models_unique.remove('Fixed')
        if len(motion_models_unique)==0:
            vel=True
            mot=False

    # Prior code before motion_model implementation
    # Can still be used as shortcut for Linear+Fixed motion_model only
    err = 'xe' in keys

    # Extract needed information from starlist
    x = starlist_f['x']
    y = starlist_f['y']

    if err:
        xe = starlist_f['xe']
        ye = starlist_f['ye']
    else:
        xe = np.zeros(len(starlist_f))
        ye = np.zeros(len(starlist_f))

    if vel:
        x0 = starlist_f['x0']
        y0 = starlist_f['y0']
        x0e = starlist_f['x0_err']
        y0e = starlist_f['y0_err']
        vx = starlist_f['vx']
        vy = starlist_f['vy']
        vxe = starlist_f['vx_err']
        vye = starlist_f['vy_err']

    # calculate the transformed position and velocity
    x_new, y_new, xe_new, ye_new = position_transform_from_object(x, y, xe, ye, transform)

    # update transformed coords to copy of astropy table
    starlist_f['x'] = x_new
    starlist_f['y'] = y_new
    starlist_f['xe'] = xe_new
    starlist_f['ye'] = ye_new

    if vel:
        x0_new, y0_new, x0e_new, y0e_new = position_transform_from_object(x0, y0, x0e, y0e, transform)
        vx_new, vy_new, vxe_new, vye_new = velocity_transform_from_object(x0, y0, x0e, y0e, vx, vy, vxe, vye, transform)
        starlist_f['x0'] = x0_new
        starlist_f['y0'] = y0_new
        starlist_f['x0_err'] = x0e_new
        starlist_f['y0_err'] = y0e_new
        starlist_f['vx'] = vx_new
        starlist_f['vy'] = vy_new
        starlist_f['vx_err'] = vxe_new
        starlist_f['vy_err'] = vye_new

    # For more complicated motion_models,
    #  we can't easily transform them, set the values to nans and refit later.
    if mot:
        motion_model_params = motion_model.motion_model_param_names()
        for param in motion_model_params:
            if param in keys:
                starlist_f[param] = np.nan

    return starlist_f


def position_transform_from_object(x, y, xe, ye, transform):
    """
    given the orginal position and position error, calculate the transformed
    position and position error based on transformation object from
    astropy.modeling.models.polynomial2D.

    Parameters
    ----------
    x, y : array-like
        Original positions.
    xe, ye : array-like
        Uncertainties on the original positions.
    transform : transforms.Transform2D
        The transformation to apply. Its polynomial coefficients are
        differentiated to propagate the uncertainties.

    Returns
    -------
    x_new, y_new : numpy.ndarray
        Transformed positions.
    xe_new, ye_new : numpy.ndarray
        Transformed position uncertainties.
    """

    # Read transformation: Extract X, Y coefficients from transform
    if transform.__class__.__name__ == 'four_paramNW':
        Xcoeff = transform.px
        Ycoeff = transform.py
        order = 1
    elif (transform.__class__.__name__ == 'PolyTransform'):
        Xcoeff = transform.px.parameters
        Ycoeff = transform.py.parameters
        order = transform.order
    else:
        txt = 'Transform not yet supported by position_transform_from_object'
        raise Exception(txt)

    # How the transformation is applied depends on the type of transform.
    # This can be determined by the length of Xcoeff, Ycoeff
    N = order - 1

    x_new = 0
    for i in range(0, N+2):
        x_new += Xcoeff[i] * (x**i)
    for j in range(1, N+2):
        x_new += Xcoeff[N+1+j] * (y**j)
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = int(2*N + 2 + j + (2*N+2-i) * (i-1)/2.)
            x_new += Xcoeff[sub] * (x**i) * (y**j)

    y_new = 0
    for i in range(0, N+2):
        y_new += Ycoeff[i] * (x**i)
    for j in range(1, N+2):
        y_new += Ycoeff[N+1+j] * (y**j)
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = int(2*N + 2 + j + (2*N+2-i) * (i-1)/2.)
            y_new += Ycoeff[sub] * (x**i) * (y**j)

    """
    THIS IS WRONG BELOW! - NOTE: I don't think this is wrong any more

    Currently doing:
    ((A + B + C) * xe)**2

    Should be doing:
    ((A**2 + B**2 + C**2) * xe**2)
    """

    # xe_new & ye_new in (x,y,xe,ye)
    xe_new = 0
    temp1 = 0
    temp2 = 0
    for i in range(1, N+2):
        temp1 += i * Xcoeff[i] * (x**(i-1))
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = int(2*N + 2 + j + (2*N+2-i) * (i-1)/2.)
            temp1 += i * Xcoeff[sub] * (x**(i-1)) * (y**j)
    for j in range(1, N+2):
        temp2 += j * Xcoeff[N+1+j] * (y**(j-1))
    for i in range(1, N+1):
        for j in range(N+2-i):
            sub = int(2*N + 2 + j + (2*N+2-i) * (i-1)/2.)
            temp2 += j * Xcoeff[sub] * (x**i) * (y**(j-1))
    xe_new = np.sqrt((temp1*xe)**2 + (temp2*ye)**2)

    ye_new = 0
    temp1 = 0
    temp2 = 0
    for i in range(1, N+2):
        temp1 += i * Ycoeff[i] * (x**(i-1))
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = int(2*N + 2 + j + (2*N+2-i) * (i-1)/2.)
            temp1 += i * Ycoeff[sub] * (x**(i-1)) * (y**j)
    for j in range(1, N+2):
        temp2 += j * Ycoeff[N+1+j] * (y**(j-1))
    for i in range(1, N+1):
        for j in range(N+2-i):
            sub = int(2*N + 2 + j + (2*N+2-i) * (i-1)/2.)
            temp2 += j * Ycoeff[sub] * (x**i) * (y**(j-1))
    ye_new = np.sqrt((temp1*xe)**2 + (temp2*ye)**2)

    return x_new, y_new, xe_new, ye_new


def velocity_transform_from_object(x0, y0, x0e, y0e, vx, vy, vxe, vye, transform):
    """
    given the orginal position & position error & velocity & veolicty error,
    calculat the transformed velocity and velocity error based on transformation
    from astropy.modeling.models.polynomial2D.

    The transformation is in general position dependent, so the velocity at a
    star's own position is transformed using the local derivative of the
    polynomial there -- hence the positions are needed as well as the
    velocities.

    Parameters
    ----------
    x0, y0 : array-like
        Original positions, at which the transformation's local derivative
        is evaluated.
    x0e, y0e : array-like
        Uncertainties on the original positions.
    vx, vy : array-like
        Original velocities.
    vxe, vye : array-like
        Uncertainties on the original velocities.
    transform : transforms.Transform2D
        The transformation to apply.

    Returns
    -------
    vx_new, vy_new : numpy.ndarray
        Transformed velocities.
    vxe_new, vye_new : numpy.ndarray
        Transformed velocity uncertainties.
    """

    # Read transformation: Extract X, Y coefficients from transform
    if transform.__class__.__name__ == 'four_paramNW':
        Xcoeff = transform.px
        Ycoeff = transform.py
        order = 1
    elif transform.__class__.__name__ == 'PolyTransform':
        Xcoeff = transform.px.parameters
        Ycoeff = transform.py.parameters
        order = transform.order
    else:
        txt = 'Transform not yet supported by velocity_transform_from_object'
        raise Exception(txt)

    # How the transformation is applied depends on the type of transform.
    # This can be determined by the length of Xcoeff, Ycoeff
    N = order - 1

    # vx_new & vy_new
    vx_new = 0
    for i in range(1, N+2):
        vx_new += i * Xcoeff[i] * (x0**(i-1)) * vx
    for j in range(1, N+2):
        vx_new += j * Xcoeff[N+1+j] * (y0**(j-1)) * vy
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            vx_new += i * Xcoeff[int(sub)] * (x0**(i-1)) * (y0**j) * vx
            vx_new += j * Xcoeff[int(sub)] * (x0**i) * (y0**(j-1)) * vy

    vy_new = 0
    for i in range(1, N+2):
        vy_new += i * Ycoeff[i] * (x0**(i-1)) * vx
    for j in range(1, N+2):
        vy_new += j * Ycoeff[N+1+j] * (y0**(j-1)) * vy
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            vy_new += i * Ycoeff[int(sub)] * (x0**(i-1)) * (y0**j) * vx
            vy_new += j * Ycoeff[int(sub)] * (x0**i) * (y0**(j-1)) * vy

    # vxe_new & vye_new
    vxe_new = 0
    temp1 = 0
    temp2 = 0
    temp3 = 0
    temp4 = 0
    for i in range(2, N+2):
        temp1 += i * (i-1) * Xcoeff[i] * (x0**(i-2)) * vx
    for i in range(2, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp1 += i * (i-1) * Xcoeff[int(sub)] * (x0**(i-2)) * (y0**j) * vx
    for i in range(1,N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp1 += i * j * Xcoeff[int(sub)] * (x0**(i-1)) * (y0**(j-1)) * vy

    for j in range(2, N+2):
        temp2 += j * (j-1) * Xcoeff[N+1+j] * (y0**(j-2)) * vy
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp2 += i * j * Xcoeff[int(sub)] * (x0**(i-1)) * (y0**(j-1)) * vx
    for i in range(1, N+1):
        for j in range(2, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp2 += j * (j-1) * Xcoeff[int(sub)] * (x0**i) * (y0**(j-2)) * vy

    for i in range(1, N+2):
        temp3 += i * Xcoeff[i] * (x0**(i-1))
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp3 += i * Xcoeff[int(sub)] * (x0**(i-1)) * (y0**j)

    for j in range(1, N+2):
        temp4 += j * Xcoeff[N+1+j] * (y0**(j-1))
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp4 += j * Xcoeff[int(sub)] * (x0**i) * (y0**(j-1))

    vxe_new = np.sqrt((temp1*x0e)**2 + (temp2*y0e)**2 + (temp3*vxe)**2 + (temp4*vye)**2)

    vye_new = 0
    temp1 = 0
    temp2 = 0
    temp3 = 0
    temp4 = 0
    for i in range(2, N+2):
        temp1 += i * (i-1) * Ycoeff[i] * (x0**(i-2)) * vx
    for i in range(2, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp1 += i * (i-1) * Ycoeff[int(sub)] * (x0**(i-2)) * (y0**j) * vx
    for i in range(1,N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp1 += j * i * Ycoeff[int(sub)] * (x0**(i-1)) * (y0**(j-1)) * vy

    for j in range(2, N+2):
        temp2 += j * (j-1) * Ycoeff[N+1+j] * (y0**(j-2)) * vy
    for i in range(1, N+1):
        for j in range(2, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp2 += j * (j-1) * Ycoeff[int(sub)] * (x0**i) * (y0**(j-2)) * vy
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp2 += i * j * Ycoeff[int(sub)] * (x0**(i-1)) * (y0**(j-1)) * vx

    for i in range(1, N+2):
        temp3 += i * Ycoeff[i] * (x0**(i-1))
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp3 += i * Ycoeff[int(sub)] * (x0**(i-1)) * (y0**j)

    for j in range(1, N+2):
        temp4 += j * Ycoeff[N+1+j] * (y0**(j-1))
    for i in range(1, N+1):
        for j in range(1, N+2-i):
            sub = 2*N + 2 + j + (2*N+2-i) * (i-1)/2.
            temp4 += j * Ycoeff[int(sub)] * (x0**i) * (y0**(j-1))

    vye_new = np.sqrt((temp1*x0e)**2 + (temp2*y0e)**2 + (temp3*vxe)**2 + (temp4*vye)**2)

    return vx_new, vy_new, vxe_new, vye_new


def check_trans_input(list_of_starlists, trans_input, mag_trans):
    """
    Validate initial transformations supplied by the caller.

    Checks that there is one transformation per starlist and, when magnitudes
    are being transformed, that each one carries a ``mag_offset``. A
    transformation missing that attribute has it set to 0.0 rather than
    raising, since a purely positional transformation is a reasonable thing
    to pass in.

    Parameters
    ----------
    list_of_starlists : list of StarList
        The starlists the transformations correspond to.
    trans_input : list of transforms.Transform2D or None
        One initial transformation per starlist, in the same order. Entries
        may be None. Nothing is checked when this is None.
    mag_trans : bool
        Whether magnitudes are being transformed too, which is what makes
        ``mag_offset`` required.

    Returns
    -------
    None
        ``trans_input`` may be modified in place, gaining ``mag_offset``
        attributes where they were missing.

    Raises
    ------
    AssertionError
        If ``trans_input`` is not the same length as ``list_of_starlists``.
    """
    # Check trans_input
    # If we are transforming magnitudes and their are input transformations,
    # then they need to have a mag_offset on them.
    if trans_input is not None:
        assert len(trans_input) == len(list_of_starlists), f'trans_input (len={len(trans_input)}) must have the same length as list_of_starlists (len={len(list_of_starlists)})!'

        if mag_trans:
            for ii, trans in enumerate(trans_input):
                if (trans is not None) and (not hasattr(trans, 'mag_offset')):
                    print('Missing trans.mag_offset on trans_input[{0:d}], setting to 0.'.format(ii))
                    trans.mag_offset = 0.0

    return

def trans_initial_guess(
    ref_list,
    star_list,
    trans_args,
    mode='miracle',
    indices=None,
    order=1,
    briteN=None,
    n_req_match=3,
    polygon_reflist=None,
    polygon_starlist=None,
    buffer=0,
    motion_models=None,
    fixed_params_dict=None,
    ignore_contains='star',
    mag_trans=True,
    verbose=True
):
    """
    Take two starlists and perform an initial matching and transformation.

    This is the bootstrap step: before any transformation is known, the two
    lists have to be matched by something other than position agreement.
    Which "something" is chosen by ``mode``.

    Parameters
    ----------
    ref_list : StarList
        The reference stars, in the reference coordinate system. Needs 'x',
        'y' and 'm' (or 'x0'/'y0'/'m0'), and 'name' for mode='name'.
    star_list : StarList
        The starlist to be brought onto the reference frame.
    trans_args : dict
        Extra keywords for the transformation class, e.g. {'order': 1}.
        Only 'order' is consulted here, and only as a fallback for ``order``.
    mode : str, optional
        How to make the initial match:

        - 'miracle' (default) -- blind triangle matching on the brightest
          ``briteN`` stars. Needs no names, but needs enough overlap.
        - 'name' -- match stars that share a name. Cheap and exact when the
          names are stable identifiers across lists; see ``ignore_contains``.
        - 'indices' -- the caller already knows the correspondence and
          passes it in via ``indices``.

    indices : tuple of array, optional
        ``(idx_ref, idx_star)``, the already-known correspondence. Required
        for mode='indices' and ignored otherwise, by default None.
    order : int, optional
        Polynomial order of the initial transformation, by default 1.
    briteN : int, optional
        mode='miracle' only. How many of the brightest stars to attempt the
        triangle match on. By default min(50, len(star_list)).
    n_req_match : int, optional
        Minimum number of matched stars required before a transformation is
        derived. Below this the function raises rather than fitting to noise,
        by default 3.
    polygon_reflist : shapely.Polygon, optional
        mode='miracle' only. Restricts the reference stars considered to
        those inside this footprint, by default None.
    polygon_starlist : shapely.Polygon, optional
        mode='miracle' only. Restricts the starlist stars considered to those
        inside this footprint. Combined with ``polygon_reflist`` this limits
        the blind match to the region the two lists actually share, which is
        what makes it tractable on a mosaic, by default None.
    buffer : float, optional
        Slack, in reference coordinate units, allowed when testing the
        polygon footprints, by default 0.
    motion_models : list of MotionModel classes or strings, optional
        mode='miracle' only. Used to propagate the reference stars to the
        starlist's epoch before matching, by default None.
    fixed_params_dict : dict, optional
        Motion-model parameters held fixed during that propagation, by
        default None.
    ignore_contains : str or None, optional
        mode='name' only. Names containing this substring are left out of the
        name match, because auto-detected sources are conventionally labelled
        star_1, star_2, ... per list -- those indices are per-list detection
        numbers, not stable identities. Pass None to match on every name.
        '' is rejected rather than treated as "off", since every name
        contains the empty string. By default 'star'.
    mag_trans : bool, optional
        Whether to also solve for a magnitude zeropoint offset, by default
        True.
    verbose : bool or int, optional
        Print diagnostics about the match, by default True.

    Returns
    -------
    transforms.PolyTransform
        The initial transformation taking ``star_list`` onto ``ref_list``.

    Raises
    ------
    AssertionError
        If fewer than ``n_req_match`` stars could be matched. A diagnostic
        scatter plot of the two lists is drawn first, on a best-effort basis,
        to show why.
    ValueError
        If ``mode`` is not one of the values above, if ``ignore_contains``
        is '', or if mode='miracle' and the starlist has neither a 't'
        column nor a 'list_time' meta key.
    """
    warnings.filterwarnings('ignore', category=AstropyUserWarning)
    if motion_models is None:
        motion_models = []

    # Only the 'miracle' branch computes these; the failure diagnostic below
    # falls back to the reference list's own columns when they are unset.
    xref = yref = None

    # Match by name
    if mode == 'name':
        # Trim both lists to names that don't contain the "ignore_contains"
        # string. The point is to skip auto-detected labels (star_1, star_2,
        # ... are per-epoch detection indices, so the same label means
        # different objects in different lists) and match only on genuinely
        # named sources. ignore_contains=None skips the trim entirely, for
        # catalogs whose names really are stable across epochs.
        #
        # Note '' is not a way to disable it: every name contains the empty
        # string, so np.char.find returns 0 everywhere and the trim would
        # discard everything. None is the off switch.
        if ignore_contains is None:
            idx_r = np.arange(len(ref_list))
            idx_s = np.arange(len(star_list))
        else:
            if ignore_contains == '':
                raise ValueError(
                    "trans_initial_guess: ignore_contains='' would discard every star "
                    '(every name contains the empty string). Pass None to match on all names.'
                )
            idx_r = np.flatnonzero(np.char.find(ref_list['name'].astype(str), ignore_contains) == -1)
            idx_s = np.flatnonzero(np.char.find(star_list['name'].astype(str), ignore_contains) == -1)

            # Do not drop stars silently: this filter is the reason a name
            # match "mysteriously" finds nothing when sources are called
            # star_0, star_1, ...
            n_cut_s = len(star_list) - len(idx_s)
            n_cut_r = len(ref_list) - len(idx_r)
            if n_cut_s or n_cut_r:
                msg = (f'trans_initial_guess: ignore_contains={ignore_contains!r} excluded '
                       f'{n_cut_s} of {len(star_list)} star_list and '
                       f'{n_cut_r} of {len(ref_list)} ref_list names from the name match.')
                if len(idx_s) == 0 or len(idx_r) == 0:
                    msg += ' Nothing is left to match on -- pass ignore_contains=None if these names are stable across epochs.'
                warnings.warn(msg, stacklevel=2)

        # Match the star names
        name_matches, ndx_r, ndx_s = np.intersect1d(ref_list['name'][idx_r],
                                                    star_list['name'][idx_s],
                                                    assume_unique=True,
                                                    return_indices=True)

        x1m = star_list['x'][idx_s][ndx_s]
        y1m = star_list['y'][idx_s][ndx_s]
        m1m = star_list['m'][idx_s][ndx_s]
        x2m = ref_list['x'][idx_r][ndx_r]
        y2m = ref_list['y'][idx_r][ndx_r]
        m2m = ref_list['m'][idx_r][ndx_r]
        N = len(x1m)

    # Default is miracle match.
    elif mode == 'miracle':
        if briteN is None:
            briteN = min(50, len(star_list))
        else:
            assert (type(briteN) == int) and (briteN > 0), f'briteN must be a positive integer, but got {briteN}.'

        # If there are velocities in the reference list, use them.
        # We assume velocities are in the same units as the positions.
        if 't' in ref_list.colnames:
            epoch = star_list['t'][0]
        elif 'list_time' in star_list.meta:
            epoch = star_list.meta['list_time']
        else:
            raise ValueError('star_list must have either a "t" column or a "list_time" meta key to use miracle matching.')

        xref, yref = predict_positions(epoch, ref_list, motion_models, fixed_params_dict=fixed_params_dict)
        if 'm' in ref_list.colnames:
            mref = ref_list['m']
        else:
            mref = ref_list['m0']

        N, x1m, y1m, m1m, x2m, y2m, m2m = match.miracle_match_briteN(
            star_list['x'],
            star_list['y'],
            star_list['m'],
            xref,
            yref,
            mref,
            briteN,
            polygon_reflist,
            polygon_starlist,
            buffer=buffer
        )
    elif mode == 'indices':
        idx_r, idx_s = indices
        x1m = star_list['x'][idx_s]
        y1m = star_list['y'][idx_s]
        m1m = star_list['m'][idx_s]
        x2m = ref_list['x'][idx_r]
        y2m = ref_list['y'][idx_r]
        m2m = ref_list['m'][idx_r]
        N = len(indices)

    else:
        raise ValueError(f'flystar.align.trans_initial_guess: Unknown mode: {mode}. Must be one of ["name", "miracle"].')

    if len(x1m) < n_req_match:
        # Diagnostic plot, best-effort only. xref/yref are computed by the
        # 'miracle' branch alone, so for mode='name'/'indices' fall back to the
        # reference list's own columns. Guarded because this block exists to
        # explain a failure -- it must never replace the AssertionError below
        # with an error of its own (it used to raise UnboundLocalError on
        # xref for every non-miracle mode, hiding the real message).
        try:
            if xref is None:
                xref = ref_list['x'] if 'x' in ref_list.colnames else ref_list['x0']
                yref = ref_list['y'] if 'y' in ref_list.colnames else ref_list['y0']
            fig, ax = plt.subplots()
            ax.scatter(star_list['x'], star_list['y'], s=1, label='star_list')
            ax.scatter(xref, yref, s=1, label='ref_list')
            ax.legend()
            ax.set_aspect('equal')
            plt.show()
        except Exception as err:
            warnings.warn(f'trans_initial_guess: could not draw the diagnostic plot ({err}).',
                          stacklevel=2)
        # Only blame ignore_contains when it actually removed something --
        # otherwise the note points at a cause that isn't one, which is the
        # same wrong-turn this message exists to prevent.
        hint = ''
        if mode == 'name':
            n_cut = len(star_list) - len(idx_s)
            if n_cut:
                hint = (f" Note that ignore_contains={ignore_contains!r} excluded {n_cut} of "
                        f'{len(star_list)} star_list names from the match; pass '
                        'ignore_contains=None if those names are stable across epochs.')
            else:
                hint = (' ignore_contains excluded nothing, so the lists simply have too few '
                        'names in common; init_guess_mode=\'miracle\' does not need names.')
        raise AssertionError(
            f'Failed to find more than {n_req_match} (only {len(x1m)}) matches, giving up. '
            f'mode={mode!r}.' + hint
        )

    if verbose > 1:
        print('Initial_guess: {0:d} stars matched between starlist and reference list'.format(N))

    # Calculate position transformation based on matches
    if ('order' in trans_args) and (trans_args['order'] == 0):
        order = 0
    else:
        order = order

    trans = transforms.PolyTransform.derive_transform(x1m, y1m ,x2m, y2m, order=order, weights=None)

    # Calculate flux transformation based on matches. If desired, should be applied as
    #     m' = m + mag_offset
    # where m is the original magnitude and m' is in the reference frame mag system.
    if mag_trans:
        trans.mag_offset = np.mean(m2m - m1m)
    else:
        trans.mag_offset = 0

    if verbose > 1:
        print('Initial guess:')
        print(f'{trans.px.parameters=}')
        print(f'{trans.py.parameters=}')
        print(f'{trans.mag_offset=}')

    warnings.filterwarnings('default', category=AstropyUserWarning)

    return trans


def names_in_list(ref_table, star_lists, list_index=None):
    """
    Recover the per-list star names that 'idx_in_list' indexes into.

    The reference table stores each star's identity in each starlist as a row
    index rather than a copy of the name (see setup_ref_table_from_starlist),
    so recovering the name needs the starlists that were aligned.

    Parameters
    ----------
    ref_table : StarTable
        A reference table carrying an 'idx_in_list' column.
    star_lists : list of StarList
        The starlists that were passed to the aligner, in the same order.
    list_index : int, optional
        Return names for this starlist only. By default None, which returns
        the full (N_stars, N_lists) array.

    Returns
    -------
    numpy.ndarray of str
        Names, with '' wherever the star was not detected in that list.
    """
    idx = np.asarray(ref_table['idx_in_list'])

    def _one(jj):
        col = idx[:, jj]
        names = np.asarray(star_lists[jj]['name'])
        out = np.full(len(col), '', dtype=names.dtype)
        found = col >= 0
        out[found] = names[col[found].astype(np.intp)]
        return out

    if list_index is not None:
        return _one(list_index)

    return np.column_stack([_one(jj) for jj in range(idx.shape[1])])


def detection_weights(star_list):
    """
    Each detection's transformation weight, from the 'w' and 'use_in_trans'
    columns of a starlist.

    Parameters
    ----------
    star_list : StarList
        The list. Reads 'w' (finite, >= 0) and 'use_in_trans' (bool) if
        present.

    Returns
    -------
    w : numpy array of float, shape = [len(star_list)]
        'w', or 1 where the list has none, and 0 where 'use_in_trans' is
        False.

    Raises
    ------
    ValueError
        If 'w' has a negative or non-finite value.
    """
    n_stars = len(star_list)

    # The weight column, or 1 everywhere.
    if 'w' in star_list.colnames:
        w = np.array(np.ma.filled(np.ma.asarray(star_list['w'], dtype=float), np.nan), dtype=float)
        if w.ndim != 1:
            raise ValueError(f"starlist column 'w' must be 1D, got shape {w.shape}")
        if not np.all(np.isfinite(w) & (w >= 0)):
            raise ValueError("starlist column 'w' must be finite and >= 0")
    else:
        w = np.ones(n_stars, dtype=float)

    # use_in_trans is an alias for w in {0, 1}.
    if 'use_in_trans' in star_list.colnames:
        use = np.asarray(star_list['use_in_trans'], dtype=bool)
        w = np.where(use, w, 0.0)

    return w


def _points_in_hulls(x, y, hulls, tol=1e-9):
    """
    Whether each point lies inside at least one convex hull.

    Parameters
    ----------
    x, y : array_like, shape = [N]
        The points. Non-finite points are never inside.
    hulls : list of numpy arrays, each shape = [N_facets, 3]
        Facet equations, as scipy.spatial.ConvexHull.equations gives them.
    tol : float, optional
        How far outside a facet a point may sit and still count as inside,
        in the units of x and y, by default 1e-9.

    Returns
    -------
    inside : numpy array, dtype=bool, shape = [N]
        True where the point is inside (or on the edge of) any hull.
    """
    # Shape of pts: [N, 2]
    pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    inside = np.zeros(len(pts), dtype=bool)

    for eq in hulls:
        # Signed distance of each point from each facet: [N, N_facets].
        # NaN comparisons are False, so NaN points stay outside.
        dist = pts @ eq[:, :2].T + eq[:, 2]
        inside |= np.all(dist <= tol, axis=1)

    return inside


def _rows_with_prefix(names, prefix):
    """
    Find the names that start with a given prefix, quickly.

    Parameters
    ----------
    names : numpy array, dtype=str (unicode), shape = [N]
        The names to search.
    prefix : str
        The prefix to look for.

    Returns
    -------
    rows : numpy array, dtype=int
        Indices of the names that start with ``prefix``.

    Notes
    -----
    Compares the first ``len(prefix)`` characters as integer code points, on
    a view of the fixed-width unicode array. That is much faster than
    np.char.startswith on the millions of rows of a large reference table.
    """
    names = np.ascontiguousarray(names, dtype=str)
    n_pre = len(prefix)

    # Width of the fixed-width strings, in characters.
    width = names.dtype.itemsize // np.dtype('U1').itemsize
    if len(names) == 0 or width < n_pre:
        return np.zeros(0, dtype=np.intp)

    # Shape of codes: [N, n_pre]. One UCS-4 code point per character.
    codes = names.view(np.uint32).reshape(len(names), width)[:, :n_pre]
    want = np.array([ord(cc) for cc in prefix], dtype=np.uint32)

    rows = np.flatnonzero((codes == want).all(axis=1))

    return rows


def _unique_new_names(old_names, idx_ref_new, new_names, prefix):
    """
    Add a "_<n>" suffix to new reference-table names that would collide.

    Parameters
    ----------
    old_names : numpy array, dtype=str, shape = [N_rows]
        The table's current 'name' column. Rows ``idx_ref_new`` are the new
        rows themselves and are not counted as existing names.
    idx_ref_new : array of int
        Rows of the table being named now.
    new_names : list of str, length = len(idx_ref_new)
        Proposed names, each starting with ``prefix``.
    prefix : str
        The list-index prefix every new name starts with.

    Returns
    -------
    unique_names : list of str
        ``new_names`` with the smallest ``"_<n>"`` suffix (n >= 1) added to
        any name already taken, by another row or earlier in the batch.

    Notes
    -----
    A name can only collide with an existing name that has the same
    prefix, so only those rows are put into the set of taken names.
    """
    # Existing names with this prefix, excluding the rows being named.
    rows = _rows_with_prefix(old_names, prefix)
    rows = np.setdiff1d(rows, np.asarray(idx_ref_new, dtype=np.intp))
    taken = set(old_names[rows].tolist())

    unique_names = []
    for name in new_names:
        # Keep the name if it is free; otherwise find the first free suffix.
        candidate = name
        nn = 1
        while candidate in taken:
            candidate = f"{name}_{nn}"
            nn += 1

        taken.add(candidate)
        unique_names.append(candidate)

    return unique_names


def update_old_and_new_names(ref_table, star_list, list_index, idx_ref_new):
    """
    Name the stars that a starlist has just added to the reference table.

    New stars are named ``"<list_index>_<name in that starlist>"``, so a
    star's name records which list first contributed it. The per-list
    identity is stored in the table as an index rather than a copy of the
    name (see :func:`names_in_list`), so the names are read out of
    ``star_list`` here.

    Names are unique. If a new name is already in the table, or occurs
    twice in this batch, it gets the smallest suffix ``"_<n>"`` (n = 1, 2,
    ...) that makes it unique, e.g. ``"  3_S0-2"`` -> ``"  3_S0-2_1"``.
    That happens when a detection that created a row in one iteration fails
    to match that row in the next. Names that don't collide are unchanged.
    Take a star's identity from 'idx_in_list', not by parsing 'name':
    ``"  3_S0-2_1"`` reads the same as an added star whose starlist name was
    ``"S0-2_1"``. Nor from 'name_key', which is blank on a row whose name
    another row already held when it was added (see set_name_keys).

    The 'name' column's dtype is widened when, and only when, the incoming
    names are longer than it can hold, so that nothing is silently truncated.

    Parameters
    ----------
    ref_table : StarTable
        The reference table being grown. Read-only here; the caller assigns
        the returned array back onto it.
    star_list : StarList
        The starlist the new stars came from, supplying their names.
    list_index : int
        Index of that starlist, used as the name prefix.
    idx_ref_new : array of int
        Rows of ``ref_table`` holding the newly added stars.

    Returns
    -------
    numpy.ndarray of str
        The full 'name' column, with the new rows filled in -- widened to a
        larger unicode dtype if the new names required it.
    """
    # Make new ref_list names for the new stars. Their per-list identity is
    # stored as an index into star_list, so read the names from there.
    idx_lis_new = np.asarray(ref_table['idx_in_list'][idx_ref_new, list_index],
                             dtype=np.intp)
    src_names = np.asarray(star_list['name'])

    prefix = f"{list_index:3d}_"
    new_names = [f"{prefix}{name}" for name in src_names[idx_lis_new]]

    old_names = ref_table['name']

    # Make the new names unique against the rest of the table and each other.
    new_names = _unique_new_names(np.asarray(old_names), idx_ref_new,
                                  new_names, prefix)

    new_name_len_max = np.max([len(new_name) for new_name in new_names])
    # old_names is a fixed-width numpy unicode array, so its dtype already
    # encodes the longest string it can hold without truncation -- no need to
    # loop over every element (up to millions of rows) to find the max length.
    old_name_len_max = old_names.dtype.itemsize // np.dtype('U1').itemsize

    if new_name_len_max > old_name_len_max:
        all_names = old_names.astype('U{0:d}'.format(new_name_len_max))
    else:
        all_names = old_names

    all_names[idx_ref_new] = new_names

    return all_names

_NEW_ROW_PREFIX = re.compile(r'^\s*\d+_')


def ref_name_keys(ref_table):
    """
    Plain star names for reference-table rows (initial 'name_key').

    Rows added during an alignment are named ``"<list_index:3d>_<name>"``
    (:func:`update_old_and_new_names`); their key is ``<name>``. Original
    reference rows (``ref_orig``) keep their names. Normally called once,
    before any row has been added.

    Parameters
    ----------
    ref_table : StarTable
        Reference table with 'name' (and optionally 'ref_orig').

    Returns
    -------
    numpy.ndarray of str
        One key per row.
    """
    names = np.char.strip(np.asarray(ref_table['name']).astype(str))
    if 'ref_orig' in ref_table.colnames:
        new = ~np.asarray(ref_table['ref_orig'], dtype=bool)
    else:
        new = np.zeros(len(names), dtype=bool)
    keys = names.copy()
    keys[new] = [_NEW_ROW_PREFIX.sub('', nm, count=1) for nm in names[new]]

    return keys


def set_name_keys(name_key, idx_ref_new, new_names):
    """
    Fill 'name_key' for new rows, widening the string dtype if needed.

    A new row gets its plain starlist name as its key, unless another row
    already carries that key or the name occurs more than once among the new
    rows. Then its key is blank, so each name is the key of at most one row
    and name matching never has to choose between rows.

    Parameters
    ----------
    name_key : array-like of str
        Current 'name_key' column.
    idx_ref_new : array of int
        Rows to fill.
    new_names : array of str
        Plain starlist names for those rows.

    Returns
    -------
    numpy.ndarray of str
        The updated column.

    Notes
    -----
    A blank key is anonymous (match.is_named), so the row is matched by
    position only. This happens when a named detection fails to pair with
    its own row (e.g. it lies beyond name_match_dr_tol) and is added as a
    new row: later detections of that name then pair with the original row,
    not with whichever row is nearer.
    """
    keys = np.asarray(name_key).astype(str)
    new_names = np.char.strip(np.asarray(new_names).astype(str))
    idx_ref_new = np.asarray(idx_ref_new, dtype=int)

    # Widen the dtype so long names aren't truncated.
    u1 = np.dtype('U1').itemsize
    width = max(keys.dtype.itemsize, new_names.dtype.itemsize) // u1
    keys = keys.astype(f'U{max(width, 1)}')

    # Keys already held by the other rows.
    others = np.ones(len(keys), dtype=bool)
    others[idx_ref_new] = False
    taken = np.char.strip(keys[others])
    taken = taken[np.char.str_len(taken) > 0]

    # Blank names that are taken, or repeated among the new rows.
    uniq, counts = np.unique(new_names, return_counts=True)
    repeated = uniq[counts > 1]
    collide = np.isin(new_names, taken) | np.isin(new_names, repeated)
    keys[idx_ref_new] = np.where(collide, '', new_names)

    return keys


def copy_and_rename_for_ref(star_list):
    """
    Make a deep copy of the starlist and rename the columns to include
    "0". This only applies to x, y, m and xe, ye, me (if they exist)
    columns.

    Parameters
    ----------
    star_list : StarList
        The starlist to copy.
    """
    old_cols = ['x', 'y', 'm']
    new_cols = ['x0', 'y0', 'm0']

    if 'xe' in star_list.colnames:
        old_cols += ['xe']
        new_cols += ['x0_err']
    if 'ye' in star_list.colnames:
        old_cols += ['ye']
        new_cols += ['y0_err']
    if 'me' in star_list.colnames:
        old_cols += ['me']
        new_cols += ['m0_err']
    if 'w' in star_list.colnames:
        old_cols += ['w']
        new_cols += ['w']

    ref_list = StarList(star_list, copy=True)

    for ii in range(len(old_cols)):
        ref_list.rename_column(old_cols[ii], new_cols[ii])

    return ref_list

def check_transform_finite(trans, n_stars, context):
    """
    Raise if a freshly derived transformation contains non-finite parameters.

    derive_transform / find_transform run a least-squares fit that returns NaN
    coefficients instead of raising when it is underdetermined -- most often
    because it was handed fewer stars than the transformation has free
    parameters, or none at all. The NaNs then propagate into transformed
    positions and only announce themselves much later, and far from the cause,
    as 'x1 does not contain any finite values!' out of match.match. Check here
    so the error names the fit that actually failed.

    Parameters
    ----------
    trans : Transform2D
        The transformation just derived.
    n_stars : int
        Number of stars the fit was given, for the error message.
    context : str
        Where this fit came from, for the error message.

    Raises
    ------
    ValueError
        If any x or y parameter of the transformation is not finite.
    """
    bad_x = not np.isfinite(np.asarray(trans.px.parameters)).all()
    bad_y = not np.isfinite(np.asarray(trans.py.parameters)).all()

    if not (bad_x or bad_y):
        return

    raise ValueError(
        f'{context}: the derived transformation has non-finite parameters '
        f'(px={np.asarray(trans.px.parameters)}, '
        f'py={np.asarray(trans.py.parameters)}) after being fit to '
        f'{n_stars} star(s). The fit was underdetermined -- with too few '
        f'matched stars for the transformation order, the least-squares '
        f'solve returns NaN rather than raising. Loosen dr_tol / dm_tol, '
        f'widen mag_lim, or lower the transformation order.'
    )


def min_stars_for_transform(trans_args):
    """
    The minimum number of matched stars needed to constrain a transformation.

    A 2D polynomial (or Legendre) transformation of a given order has
    (order+1)(order+2)/2 free coefficients per axis -- 3 for order 1, 6 for
    order 2 -- and order 0 is the special case of a pure shift, 1 coefficient
    per axis. Handed fewer stars than that, derive_transform runs a degenerate
    least-squares fit and returns NaN coefficients without raising.

    Parameters
    ----------
    trans_args : dict
        The keyword arguments passed to trans_class.derive_transform for this
        iteration. Only 'order' is consulted; if it is absent we assume the
        linear case, the smallest order with more than one free parameter.

    Returns
    -------
    n_req : int
        The minimum usable number of stars.
    """
    order = trans_args.get('order', 1) if trans_args is not None else 1

    if order == 0:
        return 1

    return (order + 1) * (order + 2) // 2


def outlier_rejection_indices(star_list, ref_list, outlier_tol, motion_models, fixed_params_dict=None, verbose=True):
    """
    Determine the outliers based on the residual positions between two different
    starlists and some threshold (in sigma). Return the indices of the stars
    to keep (that shouldn't be rejected as outliers).

    Note that we assume that the star_list and ref_list are already transformed and
    matched.

    Parameters
    ----------
    star_list : StarList
        starlist with 'x', 'y'
    ref_list : StarList
        starlist with 'x0', 'y0'
    outlier_tol : float
        Number of sigma inside which we keep stars and outside of which we
        reject stars as outliers.
    motion_models : list of motion_model objects
        The motion models to use in the star_list
    fixed_params_dict : dict or None, optional
        Dictionary of fixed parameters for motion models, by default None
    verbose : bool, optional
        If True, print information about the outlier rejection process, by default True

    Returns
    -------
    keepers : bool array
        The boolean array of the stars to keep.
    """
    # Optionally propogate the reference positions forward in time.
    xref, yref = predict_positions(star_list['t'][0], ref_list, motion_models, fixed_params_dict=fixed_params_dict)

    # Residuals
    x_resid_on_old_trans = star_list['x'] - xref
    y_resid_on_old_trans = star_list['y'] - yref
    resid_on_old_trans = np.hypot(x_resid_on_old_trans, y_resid_on_old_trans)

    # Centre the threshold on the median residual, as
    # MosaicSelfRef.outlier_rejection_indices does. Without the median term a
    # tight cluster of residuals around a nonzero offset is rejected wholesale,
    # and the '<' rejects everything when the std is 0 (all residuals equal).
    threshold = np.median(resid_on_old_trans) + (outlier_tol * resid_on_old_trans.std())
    keepers = resid_on_old_trans <= threshold

    if verbose > 0:
        msg = '  Outlier Rejection: Keeping {0:d} of {1:d}'
        print(msg.format(sum(keepers), len(resid_on_old_trans)))

    return keepers

def setup_trans_info(trans_input, trans_args, N_lists, iters):
    """
    Setup transformation info into a usable format.

    Parameters
    ----------
    trans_input : list or None
        One initial transformation per starlist, or None to start each
        starlist with no transformation (it is then derived from an initial
        guess on the first iteration).
    trans_args : dict or list of dict
        Extra keywords for the transformation class. A single dict is
        replicated for every iteration; a list must have one entry per
        iteration.
    N_lists : int
        Number of starlists being aligned.
    iters : int
        Number of matching/transformation iterations.

    Returns
    -------
    trans_list : list
        One entry per starlist, holding the initial transformation or None.
    trans_args : list of dict
        One dict per iteration.
    """
    trans_list = [None for ii in range(N_lists)]
    if trans_input is not None:
        trans_list = [trans_input[ii] for ii in range(N_lists)]

    # Keep a list of trans_args, one for each starlist. If only
    # a single is passed in, replicate for all star lists, all loop iterations.
    if type(trans_args) == dict:
        tmp = trans_args
        trans_args = [tmp for ii in range(iters)]

    return trans_list, trans_args

def apply_mag_lim(star_list, mag_lim):
    """ Apply a magnitude limit to the list. If no magnitude limit is
    specified, then return a copy of the list.  This works on a
    reference list (with 'm0') or a star_list ('m') with 'm0' taking
    priority.

    Parameters
    ----------
    star_list : StarList
        The list to cut. Its 'm0' column is used if present, otherwise 'm'.
    mag_lim : 2 element array or None
        The minimum and maximum magnitude to keep. None applies no cut.

    Returns
    -------
    StarList
        A copy of the input holding only the stars inside the limits (a
        plain copy when ``mag_lim`` is None).
    """
    star_list_T = StarList(star_list, copy=True)

    if (mag_lim is not None):
        # Support 'm0' (primary) or 'm' column name.
        if 'm0' in star_list_T.colnames:
            mcol = 'm0'
        else:
            mcol = 'm'

        conditions = {}

        cond_key = '{0:s}_min'.format(mcol)
        conditions[cond_key] = mag_lim[0]

        cond_key = '{0:s}_max'.format(mcol)
        conditions[cond_key] = mag_lim[1]

        star_list_T.restrict_by_value(**conditions)

    return star_list_T

def get_weighting_scheme(weights, ref_list, star_list):
    """
    Build per-star fit weights from a weighting-scheme name.

    The free-function equivalent of
    :meth:`MosaicSelfRef.get_weights_for_lists`, for callers that are not
    working through a mosaic object.

    Parameters
    ----------
    weights : str or None
        Which uncertainties to use and how. One of 'both,var', 'both,std',
        'ref,var', 'ref,std', 'list,var', 'list,std' -- the first part
        selecting the reference list, the starlist, or both, and the second
        selecting inverse variance or inverse standard deviation. None means
        an unweighted fit.
    ref_list : StarList
        Reference stars, matched row-for-row with ``star_list``. Uses its
        'xe'/'ye' columns if they exist.
    star_list : StarList
        Starlist stars, matched row-for-row with ``ref_list``. Uses its
        'xe'/'ye' columns if they exist.

    Returns
    -------
    numpy.ndarray or None
        One weight per matched star, or None when ``weights`` is None or
        neither list carries uncertainties.
    """
    if 'xe' in ref_list.colnames:
        var_xref = ref_list['xe']**2
        var_yref = ref_list['ye']**2
    else:
        var_xref = 0.0
        var_yref = 0.0

    if 'xe' in star_list.colnames:
        var_xlis = star_list['xe']**2
        var_ylis = star_list['ye']**2
    else:
        var_xlis = 0.0
        var_ylis = 0.0

    if weights is not None:
        if weights == 'both,var':
            weight = 1.0 / (var_xref + var_xlis + var_yref + var_ylis)
        if weights == 'both,std':
            weight = 1.0 / np.sqrt(var_xref + var_xlis + var_yref + var_ylis)
        if weights == 'ref,var':
            weight = 1.0 / (var_xref + var_yref)
        if weights == 'ref,std':
            weight = 1.0 / np.sqrt(var_xref + var_yref)
        if weights == 'list,var':
            weight = 1.0 / (var_xlis, var_ylis)
        if weights == 'list,std':
            weight = 1.0 / np.sqrt(var_xlis, var_ylis)
    else:
        weight = None

    # One last check to make sure we had weights at all.
    # Technically, this is mis-use; but lets handle it anyhow.
    if ('xe' not in ref_list.colnames) and ('ye' not in star_list.colnames):
        weight = None

    return weight


def logger(logfile, message, verbose = 9):
    """
    Write a message to a log file, and to stdout when verbose enough.

    Parameters
    ----------
    logfile : file object
        An open, writable file. A newline is appended to each message.
    message : str
        The line to log.
    verbose : int, optional
        The message is also printed to stdout when this is greater than 4.
        By default 9, i.e. print.

    Returns
    -------
    None
    """
    if verbose > 4:
        print(message)
    logfile.write(message + '\n')
    return


def generic_match(sl1, sl2, init_mode='triangle',
                  model=transforms.PolyTransform, order_dr=(1, 1.0),
                  dr_final=1.0,
                  xy_match=(None, None, None, None, None, None, None, None),
                  m_match=(None, None, None, None), sigma_match=None,
                  n_bright=100, verbose=True, matching='chi2', dchi2_tol=9.0,
                  match_sigma_pos=None, match_sigma_mag=None, **kwargs):
    """
    Finds the transformation between two starlists using the first one
    as reference frame. Different matching methods can be used. If no
    transformation is found, it returns an error message.


    Parameters
    ----------
    sl1 : StarList
        starlist used for reference frame
    sl2 : StarList
        starlist transformed
    init_mode : str, optional
        Initial matching method.
        If 'triangle', uses the blind triangle method.
        If 'match_name', uses match by name
        If 'load', uses the transformation from a loaded file, by default 'triangle'.
    model : str, optional
        Transformation model to be used with the 'triangle' initial mode, by default transforms.PolyTransform.
    poly_order : int, optional
        Order of the transformation model. Passed through ``**kwargs``.
    order_dr : int, float [n, 2], optional
        Combinations of polinomial order (first column) and search radius
        (second column) to refine the transformation. Rows are executed in
        orders, by default (1, 1.0).
    dr_final : float, optional
        Search radius used for the final matching, by default 1.0.
    n_bright : int, optional
        Number of bright stars used in the initial blind triangles matching, by default 100.
    xy_match : array, optional
        Area of the images to remove in the matching [reference catalog min x,
        reference catalog max x, reference catalog min y, reference catalog max y,
        transformed catalog min x, transformed catalog max x,
        transformed catalog min y, transformed catalog max y]. Use None for values not used.
        By default (None, None, None, None, None, None, None, None).
    m_match : array, optional
        Magnitude limits of matching stars used to find transformations
        [reference catalog min mag, reference catalog max mag, transformed
        catalog min mag, transformed catalog max mag]. Use None for values not
        used, by default (None, None, None, None).
    sigma_match : array, optional
        Number of Deltap movement sigmas [0] used for sigma-cutting matched
        stars for a number of times [1]. Use None for no sigma-cut. The last
        polynomial order and search radius in 'order_dr' are used, by default None.
    transf_file : str, optional
        File name and path of the transformation file used with the 'load'
        init_mode. Passed through ``**kwargs``.
    verbose : bool, optional
        Prints on screen information on the matching, by default True.
    matching : {'chi2', 'legacy'}, optional
        How a star with more than one candidate inside the search radius is
        resolved, in every matching step. See match.match() for details.
        By default 'chi2'.
    dchi2_tol : float, optional
        matching='chi2' only. Required chi^2 margin over the runner-up,
        by default 9.0.
    match_sigma_pos, match_sigma_mag : float or None, optional
        matching='chi2' only. Position and magnitude scales for the chi^2.
        None (default) measures them from the unambiguous pairs.

    Returns
    -------
    transf : Transform2D
        Transformation of the second starlist respect to the first
    st : StarTable
        Startable of the two matched catalogs

    """
    from flystar import starlists, startables

    # order_dr is documented as (n, 2): one (order, dr_tol) row per refinement
    # loop. A single pair may be passed flat, e.g. (1, 1.0) -- as the default
    # does -- so normalize to 2D. Without this, len(order_dr) is 2 for a flat
    # pair and the refinement loop runs twice for one requested pass.
    order_dr = np.atleast_2d(order_dr)
    match_kwargs = dict(matching=matching, dchi2_tol=dchi2_tol,
                        sigma_pos=match_sigma_pos, sigma_mag=match_sigma_mag)

    #  Check the input StarLists and transform them into astropy Tables
    if not isinstance(sl1, starlists.StarList):
        raise TypeError("The first catalog has to be a StarList")
    if not isinstance(sl2, starlists.StarList):
        raise TypeError("The second catalog has to be a StarList")

    #  Find the initial transformation
    if init_mode == 'triangle': #  Blind triangles method

        #  Prepare the reduced starlists for matching
        sl1_cut = StarList(sl1, copy=True)
        sl2_cut = StarList(sl2, copy=True)
        sl1_cut.restrict_by_value(x_min=xy_match[0], x_max=xy_match[1],
                                  y_min=xy_match[2], y_max=xy_match[3])
        sl2_cut.restrict_by_value(x_min=xy_match[4], x_max=xy_match[5],
                                  y_min=xy_match[6], y_max=xy_match[7])
        sl1_cut.restrict_by_value(m_min=m_match[0], m_max=m_match[1])
        sl2_cut.restrict_by_value(m_min=m_match[2], m_max=m_match[3])

        # Find the transformation
        # TODO: test 'initial_align' with StarList input
        transf = initial_align(sl1_cut, sl2_cut, briteN=n_bright, transformModel=model,
                               order=int(order_dr[0][0]))

    elif init_mode == 'match_name': #  Name match
        sl1_idx_init, sl2_idx_init, _ = starlists.restrict_by_name(sl1, sl2)
        # derive_transform, not the constructor: model(...) is the old calling
        # convention and PolyTransform.__init__ now takes (order, px, py)
        # coefficients, so passing positions to it raises TypeError.
        transf = model.derive_transform(sl2['x'][sl2_idx_init], sl2['y'][sl2_idx_init],
                                        sl1['x'][sl1_idx_init], sl1['y'][sl1_idx_init],
                                        int(order_dr[0][0]),
                                        m=sl2['m'][sl2_idx_init],
                                        mref=sl1['m'][sl1_idx_init])
        check_transform_finite(
            transf, len(sl1_idx_init),
            f'align.generic_match: match_name initial guess '
            f'(order={int(order_dr[0][0])})'
        )

    elif init_mode == 'load': #  Load a transformation file
        transf = transforms.Transform2D.from_file(kwargs['transf_file'])

    else: #  None of the above
        raise TypeError("Unrecognized initial matching method")

    # Restrict the matching catalogs
    sl1_match = StarList(sl1, copy=True)
    sl2_match = StarList(sl2, copy=True)
    sl1_match.restrict_by_value(m_min=m_match[0], m_max=m_match[1])
    sl2_match.restrict_by_value(m_min=m_match[2], m_max=m_match[3])

    #  Refine the transformation
    if sigma_match:
        order_dr_len = len(order_dr)

        for i_loop in range(sigma_match[1]):
            order_dr = np.vstack((np.array(order_dr), np.array(order_dr[-1])))

    for i_loop in range(len(order_dr)):

        #  Transform and match the catalog to the reference frame
        sl2_idx, sl1_idx = transform_and_match(sl2_match, sl1_match, transf,
                                                     dr_tol=order_dr[i_loop][1],
                                                     verbose=verbose, **match_kwargs)

        #  Transform the catalog to the reference frame
        sl2_transf_match = transform_from_object(sl2_match, transf)

        # Sigma-rejection
        if sigma_match and (i_loop >= order_dr_len):
            resid = np.sqrt((sl1_match['x'][sl1_idx] -
                            sl2_transf_match['x'][sl2_idx])**2 +
                            (sl1_match['y'][sl1_idx] -
                            sl2_transf_match['y'][sl2_idx])**2)
            sl1_idx = sl1_idx[resid <= (sigma_match[0] * np.std(resid))]
            sl2_idx = sl2_idx[resid <= (sigma_match[0] * np.std(resid))]

        # Test section to observe the matching catalogs before refining the transformation
        """
        from matplotlib import pyplot

        _, axarr = pyplot.subplots(nrows=1, ncols=1, figsize=(10,10))
        axarr.scatter(sl1_match['x'][sl1_idx], sl1_match['y'][sl1_idx])
        xlim = axarr.get_xlim()
        ylim = axarr.get_ylim()

        _, axarr = pyplot.subplots(nrows=1, ncols=1, figsize=(10, 10))
        axarr.scatter(sl2_transf_match['x'][sl2_idx], sl2_transf_match['y'][sl2_idx])
        axarr.set_xlim(xlim)
        axarr.set_ylim(ylim)
        """

        #  Find a better transformation
        transf, _ = find_transform(
            sl2_match[sl2_idx],
            sl2_transf_match[sl2_idx],
            sl1_match[sl1_idx], transModel=model,
            order=int(order_dr[i_loop][0]), verbose=verbose
        )
        check_transform_finite(
            transf, len(sl1_idx),
            f'align.generic_match: refinement loop {i_loop} '
            f'(order={int(order_dr[i_loop][0])}, dr_tol={order_dr[i_loop][1]})'
        )

        # This section was used for testing transformations with normalized
        # coordinates. Only several catalogs had reduced residuals when using
        # high order polynomials (>3), some of them became unstable
        """sl1_match_norm = sl1_match[sl1_idx]
        sl2_match_norm = sl2_match[sl2_idx]
        sl2_transf_match_norm = sl2_transf_match[sl2_idx]
        mm = max(max(sl1_match_norm['x']), max(sl1_match_norm['y']),
                 max(sl2_transf_match_norm['x']), max(sl2_transf_match_norm['y']))
        sl1_match_norm['x'] = sl1_match_norm['x'] / mm
        sl1_match_norm['y'] = sl1_match_norm['y'] / mm
        sl2_match_norm['x'] = sl2_match_norm['x'] / mm
        sl2_match_norm['y'] = sl2_match_norm['y'] / mm
        sl2_transf_match_norm['x'] = sl2_transf_match_norm['x'] / mm
        sl2_transf_match_norm['y'] = sl2_transf_match_norm['y'] / mm
        transf, _ = align.find_transform(sl2_match_norm, sl2_transf_match_norm,
                                         sl1_match_norm, transModel=model,
                                         order=poly_order, verbose=verbose)
        c_exp = np.zeros(len(transf.px._parameters))

        for i_c in range(len(transf.px._parameters)):
            c_exp[i_c] = int(transf.px._param_names[i_c][1:].split('_')[0]) +\
                         int(transf.px._param_names[i_c][1:].split('_')[1])

        c_corr = mm ** (1 - c_exp)
        transf.px._parameters = transf.px._parameters * c_corr
        transf.py._parameters = transf.py._parameters * c_corr"""

    # Do the final transformation and matching using
    sl2_idx, sl1_idx = transform_and_match(sl2, sl1, transf, dr_tol=dr_final, verbose=verbose, **match_kwargs)
    #  StarTable output
    sl2_transf = transform_from_object(sl2, transf)
    unames = np.array(range(len(sl1_idx)))
    st = startables.StarTable(name=unames,
         x=np.column_stack((np.array(sl1['x'][sl1_idx]), np.array(sl2_transf['x'][sl2_idx]))),
         y=np.column_stack((np.array(sl1['y'][sl1_idx]), np.array(sl2_transf['y'][sl2_idx]))),
         m=np.column_stack((np.array(sl1['m'][sl1_idx]), np.array(sl2_transf['m'][sl2_idx]))),
         ep_name=np.column_stack((np.array(sl1['name'][sl1_idx]), np.array(sl2_transf['name'][sl2_idx])))
    )

    for col in sl1.colnames:
        if col in sl2.colnames:
            if col not in ['name', 'x', 'y', 'm']:
                st.add_column(Column(np.column_stack((np.array(sl1[col][sl1_idx]),np.array(sl2_transf[col][sl2_idx]))), name=col))

    return transf, st


def suppress_meta_warnings(table):
    """
    Build a copy of a table's meta dict with over-long keys renamed, so
    writing it to FITS does not warn.

    A FITS header keyword is limited to 8 characters; astropy will write a
    longer one using the HIERARCH convention but warns each time it does.
    Prefixing those keys with 'HIERARCH ' up front asks for the same result
    explicitly, which suppresses the warning without changing what is
    written.

    This returns a new dict rather than renaming ``table.meta`` in place:
    the HIERARCH prefix is only meaningful to the FITS writer, so baking it
    into the table's real meta keys would break plain key lookups (e.g.
    ``ref_table.meta['list_times']``) for every other consumer -- including
    a later, unrelated save in a different format.

    Parameters
    ----------
    table : astropy.table.Table
        Table to read ``meta`` from. Not modified.

    Returns
    -------
    dict
        A new meta dict with long keys HIERARCH-prefixed, suitable for
        assigning onto a table (or a copy of one) that is about to be
        written as FITS.
    """
    return {
        (f'HIERARCH {k}' if len(k) > 8 else k): v
        for k, v in table.meta.items()
    }