"""
Measure the runtime and memory of a FlyStar alignment, for the performance
check and the final performance testing in docs/plans/gc_issues_plan.md.

One ``run`` is one alignment of one data set with one configuration. It writes
one JSON line: wall time, peak memory, time per stage (from cProfile), the
number of calls of the main steps, the size of the reference table, and the
number of output rows. Run each configuration in its own process, so that the
peak memory belongs to that run alone:

    python docs/benchmark_alignment.py run synthetic out.jsonl \\
        --n-lists 35 --n-stars 100000
    python docs/benchmark_alignment.py run synthetic out.jsonl \\
        --mode toref --ref-area 4 --keep-ref-rows all
    python docs/benchmark_alignment.py run gaia_example out.jsonl
    python docs/benchmark_alignment.py run pickle out.jsonl --pickle f146.pkl
    python docs/benchmark_alignment.py run synthetic out.jsonl \\
        --n-extra 20 --opt keep_columns="'all'" --opt model_selection="'bic'"

``--opt KEY=VALUE`` passes any constructor argument (VALUE is read as a Python
literal, else as a string), on top of the data set's own arguments.

``estimate`` uses a reference table saved by ``run --save-table``. It times one
count-rule motion-model fit against one fit per candidate model (the cost of
one information-criterion comparison), and the per-star time span that a
baseline gate needs:

    python docs/benchmark_alignment.py estimate table.pkl out.jsonl

Data sets:

- ``synthetic``: a mosaic of moving stars with per-list offsets, incomplete
  detection, spurious detections and optional extra columns. ``--mode selfref``
  aligns with MosaicSelfRef; ``--mode toref`` aligns to a catalog covering
  ``--ref-area`` times the lists' area with MosaicToRef.
- ``gaia_example``: the OB150029 NIRC2 lists and Gaia catalog in
  docs/examples/flystar_mosaic_to_gaia, aligned as in that notebook.
- ``pickle``: a pickled dict written by an external driver, with keys
  'class' ('MosaicSelfRef' or 'MosaicToRef'), 'lists', 'kwargs' and, for
  MosaicToRef, 'ref'. Used for data that does not live in this repository,
  such as the Roman F146 stack and the GC AO v1 run.
"""
import argparse
import ast
import contextlib
import cProfile
import json
import pickle
import platform
import pstats
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Stages reported from the profile: label -> function names whose cumulative
# time is summed. They overlap: the final pass includes some matching, and
# the motion-model fits include their table updates.
STAGES = {
    'matching': ['match'],
    'initial_guess': ['trans_initial_guess'],
    'transform_fits': ['derive_transform'],
    'predict_reference': ['get_ref_list_from_table'],
    'motion_model_fits': ['update_ref_table_aggregates'],
    'table_growth': ['add_starlist', 'add_rows_for_new_stars', 'copy_over_values',
                     'reset_ref_values'],
    'final_pass': ['match_lists'],
    'bootstrap': ['calc_bootstrap_errors'],
    'gc_collect': ['<built-in method gc.collect>'],
}

# Calls counted from the profile.
COUNTED = ['update_ref_table_aggregates', 'fit_motion_models', 'match',
           'add_rows_for_new_stars']


def peak_rss_mb():
    """
    Peak resident memory of this process so far.

    Returns
    -------
    float
        Peak RSS in MB. ru_maxrss is in bytes on macOS and in kB on Linux.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Convert to MB for the platform's unit.
    scale = 1.0 if sys.platform == 'darwin' else 1024.0
    peak_mb = peak * scale / 1024.0**2

    return peak_mb


def make_synthetic(n_lists=35, n_stars=10_000, n_extra=0, mode='selfref',
                   ref_area=1.0, years=5.0, seed=1):
    """
    Build a synthetic mosaic of moving stars.

    Parameters
    ----------
    n_lists : int, optional
        Number of starlists (epochs).
    n_stars : int, optional
        Number of true stars inside the lists' field.
    n_extra : int, optional
        Number of extra float columns on every starlist (not used by the
        alignment; item 8 of the plan).
    mode : {'selfref', 'toref'}, optional
        'toref' also returns a reference catalog for MosaicToRef.
    ref_area : float, optional
        For 'toref', the catalog covers this many times the lists' area.
    years : float, optional
        Time span of the epochs, in years.
    seed : int, optional
        Random seed.

    Returns
    -------
    lists : list of StarList
        One per epoch, with 'list_time' in meta.
    ref : StarList or None
        The reference catalog at the first epoch, with Linear motions, for
        'toref'; None for 'selfref'.

    Notes
    -----
    Units are arbitrary, with a mean star separation of about 1. Positions
    carry 0.005 of noise, motions are ~0.01 per year, each list has its own
    small offset, 90% of stars are detected in each list, and 2% of each
    list's detections are spurious.
    """
    from flystar.starlists import StarList

    rng = np.random.default_rng(seed)

    # Field side for a mean separation of about 1.
    side = np.sqrt(n_stars)

    # The catalog field is ref_area times larger; the lists see the middle.
    n_all = int(round(n_stars * (ref_area if mode == 'toref' else 1.0)))
    side_all = side * np.sqrt(n_all / n_stars)
    x_true = rng.uniform(-side_all / 2, side_all / 2, n_all)
    y_true = rng.uniform(-side_all / 2, side_all / 2, n_all)
    m_true = rng.uniform(12, 20, n_all)
    vx = rng.normal(0, 0.01, n_all)
    vy = rng.normal(0, 0.01, n_all)
    names = np.array([f's{i:07d}' for i in range(n_all)])
    in_field = (np.abs(x_true) < side / 2) & (np.abs(y_true) < side / 2)

    epochs = 2020.0 + np.linspace(0, years, n_lists)
    lists = []
    for ee, tt in enumerate(epochs):
        # Detected stars: in the field, 90% complete.
        det = in_field & (rng.random(n_all) < 0.9)
        dt = tt - epochs[0]
        x = x_true[det] + vx[det] * dt + rng.normal(0, 0.005, det.sum())
        y = y_true[det] + vy[det] * dt + rng.normal(0, 0.005, det.sum())
        m = m_true[det] + rng.normal(0, 0.02, det.sum())
        nm = names[det]

        # Spurious detections, 2% of the list, with names of their own.
        n_fake = int(0.02 * det.sum())
        x = np.concatenate([x, rng.uniform(-side / 2, side / 2, n_fake)])
        y = np.concatenate([y, rng.uniform(-side / 2, side / 2, n_fake)])
        m = np.concatenate([m, rng.uniform(12, 20, n_fake)])
        nm = np.concatenate([nm, [f'f{ee:03d}_{i:06d}' for i in range(n_fake)]])

        # Each list has its own small offset from the reference frame.
        x = x + rng.normal(0, 0.05)
        y = y + rng.normal(0, 0.05)

        n_here = len(x)
        sl = StarList(name=nm, x=x, y=y, m=m, xe=np.full(n_here, 0.005),
                      ye=np.full(n_here, 0.005), me=np.full(n_here, 0.02))
        sl.meta['list_time'] = float(tt)

        # Extra columns, carried but never read by the alignment.
        for kk in range(n_extra):
            sl[f'extra_{kk}'] = rng.random(n_here)

        lists.append(sl)

    if mode != 'toref':
        return lists, None

    # Reference catalog: every star, at the first epoch, with its motion.
    ref = StarList(name=names, x=x_true, y=y_true, m=m_true,
                   xe=np.full(n_all, 0.002), ye=np.full(n_all, 0.002),
                   me=np.full(n_all, 0.02))

    # Catalog motion model: Linear, at the first epoch.
    ref['x0'] = x_true
    ref['y0'] = y_true
    ref['m0'] = m_true
    ref['x0_err'] = np.full(n_all, 0.002)
    ref['y0_err'] = np.full(n_all, 0.002)
    ref['m0_err'] = np.full(n_all, 0.02)
    ref['vx'] = vx
    ref['vy'] = vy
    ref['vx_err'] = np.full(n_all, 0.001)
    ref['vy_err'] = np.full(n_all, 0.001)
    ref['t0'] = np.full(n_all, epochs[0])
    ref['motion_model_input'] = np.full(n_all, 'Linear')
    ref.meta['list_time'] = float(epochs[0])

    return lists, ref


def load_gaia_example():
    """
    Load the OB150029 NIRC2 lists and Gaia catalog, as in the notebook.

    Returns
    -------
    lists : list of StarList
        The nine NIRC2 epochs.
    ref : StarList
        The Gaia catalog prepared for FlyStar (gnomonic, Parallax default).
    """
    from astropy import table
    from flystar import analysis, starlists

    ex = HERE / 'examples' / 'flystar_mosaic_to_gaia'

    # Gaia catalog, projected about the target.
    gaia = table.Table.read(ex / 'gaia_ob150029.ecsv')
    targets = {'ob150029': [0.0, 0.0], 'S11_15_3.9': [1.13982, 3.73524],
               'S13_13_4.5': [-4.42878, 0.03100]}
    ref = analysis.prepare_gaia_for_flystar(
        gaia, '17:59:46.60', '-28:38:41.8', targets_dict=targets,
        projection='gnomonic', default_motion_model='Parallax',
        correct_bright_pm=True)

    # NIRC2 lists, in epoch order.
    epochs = ['15jun07', '15jul23', '16may24', '16jul14', '17may21', '17jul14',
              '17jul19', '18aug21', '19apr17']
    lists = [starlists.StarList.from_lis_file(ex / f'mag{ep}_ob150029_kp_rms_named.lis')
             for ep in epochs]

    return lists, ref


def parse_opts(items):
    """
    Parse ``--opt KEY=VALUE`` items into constructor arguments.

    Parameters
    ----------
    items : list of str
        The ``KEY=VALUE`` strings.

    Returns
    -------
    dict
        KEY -> VALUE, with VALUE read as a Python literal if it is one, else
        kept as a string.
    """
    opts = {}
    for item in items:
        key, _, text = item.partition('=')

        # A literal if possible ('all' needs its quotes), else the text.
        try:
            opts[key] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            opts[key] = text

    return opts


def build_aligner(args):
    """
    Build the aligner for the chosen data set and configuration.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line of ``run``.

    Returns
    -------
    msc : MosaicSelfRef or MosaicToRef
        The aligner, not yet fit.
    info : dict
        Description of the data set, for the output row.
    """
    from flystar import align, transforms

    if args.dataset == 'synthetic':
        lists, ref = make_synthetic(args.n_lists, args.n_stars, args.n_extra,
                                    args.mode, args.ref_area, seed=args.seed)
        kw = dict(dr_tol=[0.3, 0.1], dm_tol=[1.0, 1.0], outlier_tol=[None, 3.0],
                  trans_class=transforms.PolyTransform, trans_args={'order': 1},
                  motion_models=['Fixed', 'Linear'], init_guess_mode='name',
                  verbose=0)

        # Per-detection transformation weights, if asked.
        if args.with_w:
            rng_w = np.random.default_rng(args.seed + 1)
            for sl in lists:
                sl['w'] = rng_w.uniform(0.5, 1.5, len(sl))
        kw.update(args.opts)

        # MosaicToRef against the larger catalog, or MosaicSelfRef on list 0.
        if args.mode == 'toref':
            msc = align.MosaicToRef(ref, lists, update_ref_orig=args.update_ref_orig,
                                    **kw)
        else:
            msc = align.MosaicSelfRef(lists, ref_index=0, **kw)

        info = dict(n_lists=args.n_lists, n_stars=args.n_stars,
                    n_extra=args.n_extra, mode=args.mode, ref_area=args.ref_area)

    elif args.dataset == 'gaia_example':
        lists, ref = load_gaia_example()
        msc = align.MosaicToRef(
            ref, lists, dr_tol=[0.2, 0.1], dm_tol=[2, 2],
            trans_class=transforms.PolyTransform,
            trans_args=[{'order': 1}, {'order': 1}], motion_models=['Linear'],
            use_ref_new=False, update_ref_orig=args.update_ref_orig,
            mag_trans=True, init_guess_mode='name', verbose=0, **args.opts)
        info = dict(n_lists=len(lists), n_ref=len(ref))

    else:
        # External data set: class, lists, kwargs (and ref) from a pickle.
        with open(args.pickle, 'rb') as fh:
            spec = pickle.load(fh)
        cls = getattr(align, spec['class'])
        kwargs = dict(spec['kwargs'])
        kwargs['verbose'] = 0
        kwargs.update(args.opts)
        if spec['class'] == 'MosaicToRef':
            msc = cls(spec['ref'], spec['lists'], **kwargs)
        else:
            msc = cls(spec['lists'], **kwargs)
        info = dict(pickle=str(args.pickle), n_lists=len(spec['lists']),
                    stars_per_list=[int(min(len(sl) for sl in spec['lists'])),
                                    int(max(len(sl) for sl in spec['lists']))])

    return msc, info


@contextlib.contextmanager
def keep_reference_rows(how, footprint=None):
    """
    Emulate plan item 4: the cleanup never removes reference rows.

    Parameters
    ----------
    how : {'off', 'all', 'footprint'}
        'all' spares every 'ref_orig' row; 'footprint' spares only those
        inside ``footprint``; 'off' changes nothing.
    footprint : tuple of float or None, optional
        (xmin, xmax, ymin, ymax) of the lists, for 'footprint'.

    Yields
    ------
    counts : dict
        'spared' and 'removed_ref' totals, filled in during the run.

    Notes
    -----
    Patches StarTable.remove_rows, which FlyStar's alignment calls only for
    the n_detect == 0 cleanup. For measurement only; it does not restore
    catalog values the way item 4 will.
    """
    from flystar.startables import StarTable

    counts = {'spared': 0, 'removed_ref': 0}
    original = StarTable.remove_rows

    def patched(self, row_specifier):
        # Rows the cleanup wants to remove.
        idx = np.atleast_1d(np.asarray(row_specifier, dtype=int))
        ref = np.zeros(len(idx), dtype=bool)
        if 'ref_orig' in self.colnames and len(idx) > 0:
            ref = np.asarray(self['ref_orig'], dtype=bool)[idx]
        counts['removed_ref'] += int(ref.sum())

        # Which reference rows to spare.
        spare = np.zeros(len(idx), dtype=bool)
        if how == 'all':
            spare = ref
        elif how == 'footprint':
            x0 = np.asarray(self['x0'])[idx]
            y0 = np.asarray(self['y0'])[idx]
            inside = ((x0 >= footprint[0]) & (x0 <= footprint[1]) &
                      (y0 >= footprint[2]) & (y0 <= footprint[3]))
            spare = ref & inside
        counts['spared'] += int(spare.sum())

        return original(self, idx[~spare])

    if how != 'off':
        StarTable.remove_rows = patched
    try:
        yield counts
    finally:
        StarTable.remove_rows = original

    return None


def stage_times(prof):
    """
    Cumulative time and call counts of the stages, from a profile.

    Parameters
    ----------
    prof : cProfile.Profile
        Profile of one fit.

    Returns
    -------
    times : dict
        Stage label -> seconds (summed cumulative time of its functions).
    calls : dict
        Function name -> number of primitive calls.
    """
    stats = pstats.Stats(prof)
    times = {label: 0.0 for label in STAGES}
    calls = {name: 0 for name in COUNTED}

    # stats.stats: (file, line, func) -> (cc, nc, tt, ct, callers).
    for (fname, _, func), (cc, _, _, ct, _) in stats.stats.items():
        # FlyStar functions, plus the built-in gc.collect it calls per list.
        if 'flystar' not in fname and 'gc.collect' not in func:
            continue
        for label, funcs in STAGES.items():
            if func in funcs:
                times[label] += ct
        if func in calls:
            calls[func] += cc

    return times, calls


def run(args):
    """
    Fit one configuration and append its results to the output file.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line of ``run``.

    Returns
    -------
    None
    """
    import flystar

    warnings.simplefilter('ignore')

    # Build the aligner; this includes loading or generating the data.
    t_load = time.perf_counter()
    msc, info = build_aligner(args)
    t_load = time.perf_counter() - t_load
    rss_loaded = peak_rss_mb()

    # The lists' bounding box, for the footprint variant of item 4.
    xs = np.concatenate([np.asarray(sl['x']) for sl in msc.star_lists])
    ys = np.concatenate([np.asarray(sl['y']) for sl in msc.star_lists])
    footprint = (xs.min(), xs.max(), ys.min(), ys.max())

    # Fit, profiled, with the item 4 emulation if asked.
    prof = cProfile.Profile() if args.profile else None
    with keep_reference_rows(args.keep_ref_rows, footprint) as counts:
        t_fit = time.perf_counter()
        if prof is not None:
            prof.enable()
        msc.fit(processes=args.processes, match_workers=args.match_workers)
        if args.n_boot > 0:
            msc.calc_bootstrap_errors(n_boot=args.n_boot, calc_vel_in_bootstrap=True,
                                      processes=args.processes, verbose=False)
        if prof is not None:
            prof.disable()
        t_fit = time.perf_counter() - t_fit

    tab = msc.ref_table
    times, calls = stage_times(prof) if prof is not None else ({}, {})

    # Size of the output table.
    nbytes = int(sum(np.asarray(tab[c]).nbytes for c in tab.colnames))
    n_ref_orig = int(np.sum(tab['ref_orig'])) if 'ref_orig' in tab.colnames else None

    commit = subprocess.run(['git', '-C', str(Path(flystar.__file__).parent), 'rev-parse',
                             '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    row = dict(
        dataset=args.dataset, label=args.label, **info,
        keep_ref_rows=args.keep_ref_rows, update_ref_orig=args.update_ref_orig,
        opts={k: repr(v) for k, v in args.opts.items()}, with_w=bool(args.with_w),
        processes=args.processes, match_workers=args.match_workers, n_boot=args.n_boot,
        profiled=bool(args.profile), load_s=round(t_load, 3), fit_s=round(t_fit, 3),
        peak_rss_loaded_mb=round(rss_loaded, 1), peak_rss_mb=round(peak_rss_mb(), 1),
        stage_s={k: round(v, 3) for k, v in times.items()}, calls=calls,
        n_rows=len(tab), n_ref_orig=n_ref_orig, n_cols=len(tab.colnames),
        table_mb=round(nbytes / 1024.0**2, 1), iters=int(msc.iters),
        ref_rows_removed=counts['removed_ref'], ref_rows_spared=counts['spared'],
        commit=commit, python=platform.python_version(), numpy=np.__version__,
        machine=platform.node())

    with open(args.out, 'a') as fh:
        fh.write(json.dumps(row) + '\n')
    print(json.dumps(row, indent=1))

    # Keep the table for `estimate`.
    if args.save_table:
        with open(args.save_table, 'wb') as fh:
            pickle.dump(dict(table=tab, motion_models=[mm.name for mm in msc.motion_models],
                             fixed_params_dict=msc.fixed_params_dict), fh)

    return None


def estimate(args):
    """
    Time one count-rule motion-model fit against one fit per candidate model,
    and the per-star time span, on a saved reference table.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line of ``estimate``.

    Returns
    -------
    None

    Notes
    -----
    One information-criterion comparison fits every candidate model, so its
    cost is about the sum of the per-model fits. The count rule fits each
    star once, with its chosen model. The difference, times the number of
    comparisons per alignment (iters + 1 or 1), is the extra cost.
    """
    warnings.simplefilter('ignore')

    with open(args.table, 'rb') as fh:
        saved = pickle.load(fh)
    tab0 = saved['table']
    models = saved['motion_models']
    fpd = saved['fixed_params_dict']

    def timed_fit(model=None):
        # Fresh copy; force every star onto one model if asked.
        tab = tab0.copy()
        if 'motion_model_input' in tab.colnames:
            tab.remove_column('motion_model_input')
        if model is not None:
            tab['motion_model_input'] = np.full(len(tab), model)
        t0 = time.perf_counter()
        tab.fit_motion_models(motion_models=models, fixed_params_dict=fpd)
        return time.perf_counter() - t0

    # The count rule, then each candidate on its own.
    t_count = min(timed_fit() for _ in range(args.repeat))
    t_models = {mm: min(timed_fit(mm) for _ in range(args.repeat))
                for mm in models if mm not in ('Empty',)}

    # Baseline gate: span of valid epochs per star.
    t_span = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        valid = np.isfinite(np.asarray(tab0['x'])) & np.isfinite(np.asarray(tab0['y']))
        tt = np.where(valid, np.asarray(tab0['t']), np.nan)
        with np.errstate(invalid='ignore'):
            span = np.nanmax(tt, axis=1) - np.nanmin(tt, axis=1)
        t_span.append(time.perf_counter() - t0)

    row = dict(table=str(args.table), n_rows=len(tab0), n_lists=int(tab0['x'].shape[1]),
               models=models, count_rule_s=round(t_count, 4),
               per_model_s={k: round(v, 4) for k, v in t_models.items()},
               comparison_s=round(sum(t_models.values()), 4),
               comparison_over_count=round(sum(t_models.values()) / t_count, 2),
               span_s=round(min(t_span), 5), span_finite=int(np.isfinite(span).sum()))

    with open(args.out, 'a') as fh:
        fh.write(json.dumps(row) + '\n')
    print(json.dumps(row, indent=1))

    return None


def main():
    """
    Command line entry point.

    Returns
    -------
    None
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    # run: one alignment.
    pr = sub.add_parser('run', help='fit one configuration')
    pr.add_argument('dataset', choices=['synthetic', 'gaia_example', 'pickle'])
    pr.add_argument('out', help='JSON-lines file to append to')
    pr.add_argument('--label', default='')
    pr.add_argument('--pickle', help="for dataset 'pickle'")
    pr.add_argument('--n-lists', type=int, default=35)
    pr.add_argument('--n-stars', type=int, default=10_000)
    pr.add_argument('--n-extra', type=int, default=0)
    pr.add_argument('--mode', choices=['selfref', 'toref'], default='selfref')
    pr.add_argument('--ref-area', type=float, default=1.0)
    pr.add_argument('--seed', type=int, default=1)
    pr.add_argument('--update-ref-orig', default='False',
                    help="False, True, 'periter' or 'atend'")
    pr.add_argument('--keep-ref-rows', choices=['off', 'all', 'footprint'],
                    default='off',
                    help='emulation of item 4 for code before it; on newer code use '
                         '--opt keep_ref_orig=...')
    pr.add_argument('--processes', type=int, default=1)
    pr.add_argument('--match-workers', type=int, default=1)
    pr.add_argument('--n-boot', type=int, default=0)
    pr.add_argument('--no-profile', dest='profile', action='store_false')
    pr.add_argument('--save-table', help='pickle the output table here')
    pr.add_argument('--opt', action='append', default=[], metavar='KEY=VALUE',
                    help='extra constructor argument; repeatable')
    pr.add_argument('--with-w', action='store_true',
                    help="synthetic: give each detection a 'w' weight in [0.5, 1.5]")

    # estimate: costs of the motion-model gates on a saved table.
    pe = sub.add_parser('estimate', help='time model comparison and span on a saved table')
    pe.add_argument('table')
    pe.add_argument('out')
    pe.add_argument('--repeat', type=int, default=3)

    args = ap.parse_args()

    # update_ref_orig: booleans from the command line.
    if args.cmd == 'run':
        args.update_ref_orig = {'False': False, 'True': True}.get(args.update_ref_orig,
                                                                 args.update_ref_orig)
        args.opts = parse_opts(args.opt)
        run(args)
    else:
        estimate(args)

    return None


if __name__ == '__main__':
    main()
