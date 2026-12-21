"""Unit tests for name matching (override and tiebreak modes)."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from flystar import align, match

KW = dict(verbose=0, sigma_pos=0.1, sigma_mag=0.2)


def pairs(i1, i2):
    return dict(zip(np.asarray(i1).tolist(), np.asarray(i2).tolist()))


def ambiguous_setup():
    # List star 0 at x=0.32: nearest in position is ref 1 (dr 0.28), nearest
    # in magnitude is ref 0 (dm 0.0 vs 0.1). Legacy: ambiguous. chi2 with
    # these scales: chi2 = 10.24 vs 7.84 + 0.25 -> margin < 9, ambiguous.
    x2 = np.array([0.0, 0.6, 10.0])
    y2 = np.zeros(3)
    m2 = np.array([15.0, 15.1, 12.0])
    x1 = np.array([0.32, 10.01])
    y1 = np.zeros(2)
    m1 = np.array([15.0, 12.0])
    return x1, y1, m1, x2, y2, m2


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_tiebreak_ambiguous_star_is_tie_broken_by_name(mode):
    x1, y1, m1, x2, y2, m2 = ambiguous_setup()
    n2 = np.array(["S0-35", "S0-36", "irs16C"])
    n1 = np.array(["S0-35", "irs16C"])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode, **KW)
    assert 0 not in i1
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                               names1=n1, names2=n2, name_dr_tol=1.0, name_mode="tiebreak", **KW)
    assert pairs(i1, i2) == {0: 0, 1: 2}


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_tiebreak_unambiguous_position_beats_name(mode):
    # Ref 1 is nearest in position AND magnitude; the list star's name says
    # ref 0. java rule: the positional match stands.
    x2 = np.array([0.0, 0.6]); y2 = np.zeros(2); m2 = np.array([16.0, 15.0])
    x1 = np.array([0.58]); y1 = np.zeros(1); m1 = np.array([15.0])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                               names1=np.array(["S0-35"]),
                               names2=np.array(["S0-35", "S0-36"]),
                               name_dr_tol=1.0, name_mode="tiebreak", **KW)
    assert pairs(i1, i2) == {0: 1}


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_tiebreak_single_candidate_with_other_name_is_kept(mode):
    x2 = np.array([0.0, 5.0]); y2 = np.zeros(2); m2 = np.array([15.0, 15.0])
    x1 = np.array([0.1]); y1 = np.zeros(1); m1 = np.array([15.0])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                               names1=np.array(["S1-1"]),
                               names2=np.array(["S1-2", "S1-1"]),
                               name_dr_tol=10.0, name_mode="tiebreak", **KW)
    assert pairs(i1, i2) == {0: 0}


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_tiebreak_name_gate(mode):
    # Same ambiguous star, but its namesake (ref 0, dr 0.32) is beyond the gate.
    x1, y1, m1, x2, y2, m2 = ambiguous_setup()
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                               names1=np.array(["S0-35", "irs16C"]),
                               names2=np.array(["S0-35", "S0-36", "irs16C"]),
                               name_dr_tol=0.3, name_mode="tiebreak", **KW)
    assert 0 not in i1


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_tiebreak_startswith_exclusion(mode):
    x1, y1, m1, x2, y2, m2 = ambiguous_setup()
    n2 = np.array(["star_7", "S0-36", "irs16C"])
    # 'star_7' is anonymous: no tie-break.
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                              names1=np.array(["star_7", "irs16C"]), names2=n2,
                              name_dr_tol=1.0, name_mode="tiebreak", **KW)
    assert 0 not in i1
    # A name that merely CONTAINS 'star' still counts (startswith rule).
    n2b = np.array(["S0-35star", "S0-36", "irs16C"])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                               names1=np.array(["S0-35star", "irs16C"]), names2=n2b,
                               name_dr_tol=1.0, name_mode="tiebreak", **KW)
    assert pairs(i1, i2)[0] == 0
    # Custom exclusion list.
    n2c = np.array(["unc_S0-35", "S0-36", "irs16C"])
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                              names1=np.array(["unc_S0-35", "irs16C"]), names2=n2c,
                              name_dr_tol=1.0, name_exclude=("star", "unc_"), name_mode="tiebreak", **KW)
    assert 0 not in i1


def test_is_named():
    out = match.is_named(np.array(["star_1", " star_2", "S0-2", "S0-2star", "", "irs16C"]))
    assert out.tolist() == [False, False, True, True, False, True]


def test_tiebreak_legacy_duplicate_claim_resolved_by_name():
    # Two list stars, each with the single candidate ref 0. Star 0 is nearer,
    # star 1 is closer in magnitude -> confused. Star 1 carries ref 0's name.
    x2 = np.array([0.0]); y2 = np.zeros(1); m2 = np.array([15.0])
    x1 = np.array([0.1, -0.2]); y1 = np.zeros(2); m1 = np.array([15.5, 15.05])
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, verbose=0)
    assert len(i1) == 0
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, verbose=0,
                               names1=np.array(["star_9", "S2-5"]),
                               names2=np.array(["S2-5"]), name_dr_tol=1.0,
                               name_mode="tiebreak")
    assert pairs(i1, i2) == {1: 0}


def test_prefer_original_row_and_availability():
    x2 = np.array([0.0, 0.3]); y2 = np.zeros(2)
    n2 = np.array(["S0-2", "S0-2"]); pref = np.array([True, False])
    j = match.same_name_candidates([0], np.array(["S0-2"]), n2, np.array([0.25]),
                                   np.array([0.0]), x2, y2, 1.0, prefer2=pref)
    assert j.tolist() == [0]
    j = match.same_name_candidates([0], np.array(["S0-2"]), n2, np.array([0.25]),
                                   np.array([0.0]), x2, y2, 1.0, prefer2=pref,
                                   avail2=np.array([False, True]))
    assert j.tolist() == [1]


def test_duplicate_list_names_not_used():
    j = match.same_name_candidates([0, 1], np.array(["S0-2", "S0-2"]),
                                   np.array(["S0-2"]), np.array([0.0, 0.1]),
                                   np.zeros(2), np.array([0.0]), np.zeros(1), 1.0)
    assert j.tolist() == [-1, -1]


def test_names_require_gate():
    with pytest.raises(ValueError):
        match.match(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                    np.zeros(1), np.zeros(1), 1.0, names1=np.array(["a"]),
                    names2=np.array(["a"]), verbose=0)


def test_name_keys():
    t = Table({"name": [" S0-6", " 21_S0-35", "  3_star_9", "1_ab"],
               "ref_orig": [True, False, False, True]})
    assert align.ref_name_keys(t).tolist() == ["S0-6", "S0-35", "star_9", "1_ab"]
    keys = align.set_name_keys(np.array(["ab", "cd"]), [1], np.array(["S0-1234567"]))
    assert keys.tolist() == ["ab", "S0-1234567"]


def test_fix_name_match_dr_tol():
    fix = align.MosaicSelfRef.fix_name_match_dr_tol
    ns = SimpleNamespace(name_match=True, name_match_dr_tol=0.04, iters=3)
    fix(ns)
    assert ns.name_match_dr_tol == [0.04] * 3
    ns = SimpleNamespace(name_match=True, name_match_dr_tol=[0.04, 0.02], iters=3)
    with pytest.raises(ValueError):
        fix(ns)
    ns = SimpleNamespace(name_match=True, name_match_dr_tol=None, iters=3)
    with pytest.raises(ValueError):
        fix(ns)
    ns = SimpleNamespace(name_match=False, name_match_dr_tol=None, iters=3)
    fix(ns)
    assert ns.name_match_dr_tol is None


# --------------------------------------------------------------------------
# name_mode=override (default).
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_override_name_beats_nearer_positional_candidate(mode):
    # Ref 1 is nearest in position AND magnitude (unambiguous), but the list
    # star is named after ref 0, 0.58 away, inside the gate: name wins.
    x2 = np.array([0.0, 0.6]); y2 = np.zeros(2); m2 = np.array([16.0, 15.0])
    x1 = np.array([0.58]); y1 = np.zeros(1); m1 = np.array([15.0])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, matching=mode,
                               names1=np.array(["S0-35"]),
                               names2=np.array(["S0-35", "S0-36"]),
                               name_dr_tol=1.0, **KW)
    assert pairs(i1, i2) == {0: 0}


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_override_beyond_dr_tol_inside_gate(mode):
    x2 = np.array([0.0, 10.0]); y2 = np.zeros(2); m2 = np.array([15.0, 12.0])
    x1 = np.array([0.03, 10.0]); y1 = np.zeros(2); m1 = np.array([15.0, 12.0])
    n1 = np.array(["S0-2", "irs16C"]); n2 = np.array(["S0-2", "irs16C"])
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 0.02, matching=mode, **KW)
    assert 0 not in i1
    i1, i2, dr, _ = match.match(x1, y1, m1, x2, y2, m2, 0.02, matching=mode,
                                names1=n1, names2=n2, name_dr_tol=0.04, **KW)
    assert pairs(i1, i2) == {0: 0, 1: 1}
    assert dr[np.flatnonzero(i1 == 0)[0]] == pytest.approx(0.03)


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_override_ignores_dm(mode):
    x2 = np.array([0.0]); y2 = np.zeros(1); m2 = np.array([15.0])
    x1 = np.array([0.01]); y1 = np.zeros(1); m1 = np.array([17.5])
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 0.1, dm_tol=0.5,
                              matching=mode, **KW)
    assert len(i1) == 0
    i1, i2, _, dm = match.match(x1, y1, m1, x2, y2, m2, 0.1, dm_tol=0.5,
                                matching=mode, names1=np.array(["S1-1"]),
                                names2=np.array(["S1-1"]), name_dr_tol=0.1, **KW)
    assert pairs(i1, i2) == {0: 0} and dm[0] == pytest.approx(-2.5)


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_override_rejected_outside_gate_falls_back_to_position(mode):
    # Namesake (ref 0) is 0.5 away, gate 0.3: no name pair. Positional
    # matching then takes the unnamed-but-nearest ref 1.
    x2 = np.array([0.0, 0.52]); y2 = np.zeros(2); m2 = np.array([15.0, 15.0])
    x1 = np.array([0.5]); y1 = np.zeros(1); m1 = np.array([15.0])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 0.1, matching=mode,
                               names1=np.array(["S0-35"]),
                               names2=np.array(["S0-35", "star_4"]),
                               name_dr_tol=0.3, **KW)
    assert pairs(i1, i2) == {0: 1}


@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_override_removes_pairs_from_positional_pool(mode):
    # Ref 0 is taken by name; anonymous list star 1 sits on ref 0 too, so
    # positionally it can only get ref 1 (inside dr_tol) -- not ref 0.
    x2 = np.array([0.0, 0.08]); y2 = np.zeros(2); m2 = np.array([15.0, 15.0])
    x1 = np.array([0.05, 0.01]); y1 = np.zeros(2); m1 = np.array([15.0, 15.0])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 0.1, matching=mode,
                               names1=np.array(["S0-35", "star_1"]),
                               names2=np.array(["S0-35", "star_9"]),
                               name_dr_tol=0.1, **KW)
    assert pairs(i1, i2) == {0: 0, 1: 1}


def test_override_exclusion_and_duplicates():
    x2 = np.array([0.0, 1.0]); y2 = np.zeros(2); m2 = np.array([15.0, 15.0])
    x1 = np.array([0.5, 0.6]); y1 = np.zeros(2); m1 = np.array([15.0, 15.0])
    # Anonymous names are never paired, even with a far gate.
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 0.01,
                              names1=np.array(["star_1", "star_2"]),
                              names2=np.array(["star_1", "star_2"]),
                              name_dr_tol=2.0, verbose=0)
    assert len(i1) == 0
    # Names duplicated in the list are not paired.
    i1, _, _, _ = match.match(x1, y1, m1, x2, y2, m2, 0.01,
                              names1=np.array(["S0-2", "S0-2"]),
                              names2=np.array(["S0-2", "S0-3"]),
                              name_dr_tol=2.0, verbose=0)
    assert len(i1) == 0
    # Duplicate ref rows: the original (preferred) row wins over the nearer.
    i1, i2, _, _ = match.match(x1[:1], y1[:1], m1[:1], x2, y2, m2, 0.01,
                               names1=np.array(["S0-2"]),
                               names2=np.array(["S0-2", "S0-2"]),
                               name_prefer2=np.array([False, True]),
                               name_dr_tol=2.0, verbose=0)
    assert pairs(i1, i2) == {0: 1}


def test_bad_name_mode():
    with pytest.raises(ValueError):
        match.match(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                    np.zeros(1), np.zeros(1), 1.0, names1=np.array(["a"]),
                    names2=np.array(["a"]), name_dr_tol=1.0, name_mode="x",
                    verbose=0)


# --------------------------------------------------------------------------
# End-to-end: name matching through MosaicSelfRef.fit / MosaicToRef.fit.
# --------------------------------------------------------------------------
def _name_match_lists(n=30, n_ep=3, offset=0.15, seed=7):
    """
    Build a reference list and per-epoch starlists for a name-match fit.

    Every list carries the same stable names. Star 0 ('S0-2') sits at its
    reference position in epoch 0 but is shifted by ``offset`` in x in every
    later epoch, so it is beyond a dr_tol of 0.1 yet inside a
    name_match_dr_tol of 0.3: only a name pair can join it to its reference
    row.

    Parameters
    ----------
    n : int, optional
        Number of stars per list.
    n_ep : int, optional
        Number of epochs (starlists).
    offset : float, optional
        Shift of 'S0-2' in x in epochs 1 and later.
    seed : int, optional
        Random seed for positions, magnitudes and noise.

    Returns
    -------
    ref : StarList
        Reference list at the epoch-0 positions (for MosaicToRef).
    lists : list of StarList
        One starlist per epoch, with 'list_time' set in meta.
    """
    from flystar.starlists import StarList

    rng = np.random.default_rng(seed)

    # True positions and magnitudes, spread out so that no two stars are
    # within name_match_dr_tol of each other.
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 19, n)
    names = ['S0-2'] + [f'irs{i:02d}' for i in range(1, n)]
    errs = dict(xe=np.full(n, .01), ye=np.full(n, .01), me=np.full(n, .01))

    ref = StarList(name=names, x=x0, y=y0, m=m0, **errs)
    ref.meta['list_time'] = 2020.0

    lists = []
    for ee in range(n_ep):
        # Small positional noise in every epoch.
        x = x0 + rng.normal(0, .005, n)
        y = y0 + rng.normal(0, .005, n)

        # Shift S0-2 off its reference position after the first epoch.
        if ee > 0:
            x[0] += offset

        sl = StarList(name=names, x=x, y=y, m=m0 + rng.normal(0, .01, n), **errs)
        sl.meta['list_time'] = 2020.0 + ee
        lists.append(sl)

    return ref, lists


@pytest.mark.parametrize("mosaic", ["MosaicSelfRef", "MosaicToRef"])
def test_mosaic_fit_with_name_match(mosaic):
    """
    name_match must work through a full fit() for both mosaic classes.

    MosaicToRef.fit overrides MosaicSelfRef.fit, so the 'name_key' column
    that MosaicSelfRef.fit builds before its iteration loop must also exist
    in MosaicToRef.fit; otherwise the first starlist raises
    ``KeyError: 'name_key'``. Beyond not crashing, the name pairing must
    take effect: S0-2, shifted beyond dr_tol in later epochs, ends up as a
    single row detected in every epoch, while without name_match it splits
    into two rows.
    """
    ref, lists = _name_match_lists()
    n, n_ep = len(ref), len(lists)
    kw = dict(dr_tol=[0.1, 0.1], dm_tol=[1, 1], outlier_tol=[None, None],
              motion_models=['Fixed'], init_guess_mode='name', verbose=0)

    def run(**extra):
        # Fresh copies each run: fit() modifies the input lists.
        star_lists = [sl.copy() for sl in lists]
        if mosaic == 'MosaicToRef':
            msc = align.MosaicToRef(ref.copy(), star_lists, **kw, **extra)
        else:
            msc = align.MosaicSelfRef(star_lists, **kw, **extra)
        msc.fit()

        return msc.ref_table

    # Control: without names, S0-2's later epochs miss its reference row
    # and are added as a separate star. This checks that the setup really
    # needs name matching.
    tab = run()
    keys = align.ref_name_keys(tab)
    assert len(tab) == n + 1
    assert sorted(tab['n_detect'][keys == 'S0-2'].tolist()) == [1, n_ep - 1]

    # With names, S0-2 is paired by name in every epoch: no extra row.
    tab = run(name_match=True, name_match_dr_tol=0.3)
    assert 'name_key' in tab.colnames
    keys = np.asarray(tab['name_key']).astype(str)
    assert len(tab) == n
    assert tab['n_detect'][keys == 'S0-2'].tolist() == [n_ep]

    return None


@pytest.mark.parametrize("name_mode", ["override", "tiebreak"])
@pytest.mark.parametrize("mode", ["legacy", "chi2"])
def test_same_name_prefers_original_row(mode, name_mode):
    """
    A name carried by an original row and a nearer added row pairs with the
    original row.

    Parameters
    ----------
    mode : str
        Positional matching, 'legacy' or 'chi2'.
    name_mode : str
        Name matching, 'override' or 'tiebreak'.

    Returns
    -------
    None

    Notes
    -----
    name_key gives an original reference row and the rows added during a
    run the same plain name. In ambiguous_setup() the list star at x=0.32 is
    ambiguous between ref 0 (dr 0.32) and ref 1 (dr 0.28), so both name
    modes reach the name step. Both rows are 'S0-2'; ref 0 is the original.
    """
    x1, y1, m1, x2, y2, m2 = ambiguous_setup()
    n1 = np.array(["S0-2", "irs16C"])
    n2 = np.array(["S0-2", "S0-2", "irs16C"])
    kw = dict(matching=mode, names1=n1, names2=n2, name_dr_tol=1.0,
              name_mode=name_mode, **KW)

    # Without a preference, the nearer same-name row (ref 1) wins.
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0, **kw)
    assert pairs(i1, i2)[0] == 1

    # With the original row preferred, it wins although it is farther.
    prefer = np.array([True, False, True])
    i1, i2, _, _ = match.match(x1, y1, m1, x2, y2, m2, 1.0,
                               name_prefer2=prefer, **kw)
    assert pairs(i1, i2) == {0: 0, 1: 2}

    return None


@pytest.mark.parametrize("mosaic", ["MosaicSelfRef", "MosaicToRef"])
def test_mosaic_fit_prefers_original_row(mosaic):
    """
    Through a full fit, a named star rejoins its original row, not a nearer
    row added for the same name earlier in the run.

    Parameters
    ----------
    mosaic : str
        'MosaicSelfRef' or 'MosaicToRef'.

    Returns
    -------
    None

    Notes
    -----
    S0-2 is at its reference position in epoch 0. In epoch 1 it is 0.5 off,
    beyond name_match_dr_tol (0.3), so it gets an added row whose name_key
    is also 'S0-2'. In epoch 2 it is 0.28 off: inside the gate of both rows
    and nearer the added one (0.22 away). It must pair with the original
    row, which then holds epochs 0 and 2.
    """
    ref, lists = _name_match_lists(offset=0.0)
    n_ep = len(lists)
    x_ref = ref['x'][0]

    # Place S0-2 per epoch: on its row, far off, then nearer the added row.
    lists[1]['x'][0] = x_ref + 0.5
    lists[2]['x'][0] = x_ref + 0.28

    kw = dict(dr_tol=[0.1], dm_tol=[1], outlier_tol=[None],
              motion_models=['Fixed'], init_guess_mode='name', verbose=0,
              name_match=True, name_match_dr_tol=0.3)

    # Fresh copies: fit() modifies the input lists.
    star_lists = [sl.copy() for sl in lists]
    if mosaic == 'MosaicToRef':
        msc = align.MosaicToRef(ref.copy(), star_lists, **kw)
    else:
        msc = align.MosaicSelfRef(star_lists, **kw)
    msc.fit()
    tab = msc.ref_table

    # Two rows carry the key 'S0-2': the original and the added one.
    keys = np.asarray(tab['name_key']).astype(str)
    rows = np.flatnonzero(keys == 'S0-2')
    assert len(rows) == 2

    # The original row holds epochs 0 and 2; the added row only epoch 1.
    orig = rows[np.asarray(tab['ref_orig'][rows], dtype=bool)][0]
    added = rows[~np.asarray(tab['ref_orig'][rows], dtype=bool)][0]
    detected = np.isfinite(tab['x'])
    assert detected[orig].tolist() == [True, False, True]
    assert detected[added].tolist() == [False, True, False]
    assert n_ep == 3

    return None
