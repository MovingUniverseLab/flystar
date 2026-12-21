import itertools
import numpy as np
from collections import Counter
from scipy.spatial import KDTree as KDT


def miracle_match_briteN(xin1, yin1, min1, xin2, yin2, min2, Nbrite,
                         polygon1=None, polygon2=None, buffer=0, Nbins_vmax=200, Nbins_angle=360,verbose=False):
    """
    Take two input starlists and select the <Nbrite> brightest stars from
    each. Then perform a triangle matching algorithm along the lines of
    Groth 1986.

    For every possible triangle (combination of 3 stars) in a starlist,
    compute the ratio of two sides and the angle between those sides.
    These quantities are invariant under scale and rotation transformations.
    Use a histogram of these quantities to vote for possible matching
    triangles between the two star lists. Then take the vote winners
    as actual matches.

    There may be some sensitivity to the bin sizes used in the histogram
    for vmax (ratio of two sides) and the angles. The larger the positional
    and brightness uncertainties, the more bigger the bin sizes should really
    be. But this isn't well tested.
    """

    if verbose:
        print( '')
        print( '  miracle_match_briteN: use brightest {0}'.format(Nbrite))
        print( '  miracle_match_briteN:  ')
        print( '  miracle_match_briteN:  ')

    xin1 = np.array(xin1)
    yin1 = np.array(yin1)
    min1 = np.array(min1)
    xin2 = np.array(xin2)
    yin2 = np.array(yin2)
    min2 = np.array(min2)

    if (polygon1 is not None) and (polygon2 is not None):
        import shapely
        points1 = shapely.points(xin1, yin1)
        points2 = shapely.points(xin2, yin2)
        overlap = polygon1.intersection(polygon2).buffer(buffer)
        in_poly1 = shapely.contains(overlap, points1)
        in_poly2 = shapely.contains(overlap, points2)
        xin1 = xin1[in_poly1]
        yin1 = yin1[in_poly1]
        min1 = min1[in_poly1]
        xin2 = xin2[in_poly2]
        yin2 = yin2[in_poly2]
        min2 = min2[in_poly2]
    # else:
    #     # Only look for matches within overlapping minimum-bounding-boxes of the 2 lists
    #     valid1 = (np.isfinite(xin1)) & (np.isfinite(yin1)) & (np.isfinite(min1))
    #     valid2 = (np.isfinite(xin2)) & (np.isfinite(yin2)) & (np.isfinite(min2))
    #     if (sum(valid1) < Nbrite) or (sum(valid2) < Nbrite):
    #         raise ValueError(
    #             f'Not enough valid stars to find matches! Need at least {Nbrite} valid stars.\n' +
    #             f'Valid stars in list 1: {sum(valid1)}\n' +
    #             f'Valid stars in list 2: {sum(valid2)}\n'
    #         )

    #     xin1 = xin1[valid1]
    #     yin1 = yin1[valid1]
    #     min1 = min1[valid1]
    #     xin2 = xin2[valid2]
    #     yin2 = yin2[valid2]
    #     min2 = min2[valid2]

    #     xmin1, xmax1 = np.min(xin1), np.max(xin1)
    #     ymin1, ymax1 = np.min(yin1), np.max(yin1)
    #     xmin2, xmax2 = np.min(xin2), np.max(xin2)
    #     ymin2, ymax2 = np.min(yin2), np.max(yin2)

    #     # Find the overlapping minimum bounding box
    #     x_overlap = (max(xmin1, xmin2), min(xmax1, xmax2))
    #     y_overlap = (max(ymin1, ymin2), min(ymax1, ymax2))
    #     if x_overlap[0] >= x_overlap[1] or y_overlap[0] >= y_overlap[1]:
    #         fig, ax = plt.subplots()
    #         ax.scatter(xin1, yin1, s=1, label='List 1')
    #         ax.scatter(xin2, yin2, s=1, label='List 2')
    #         ax.set_aspect('equal')
    #         ax.legend()
    #         plt.show()
    #         raise ValueError('The two star lists do not have an overlapping region!')

    #     # Select overlapping regions
    #     in_overlap1 = (xin1 >= x_overlap[0]) & (xin1 <= x_overlap[1]) & (yin1 >= y_overlap[0]) & (yin1 <= y_overlap[1])
    #     in_overlap2 = (xin2 >= x_overlap[0]) & (xin2 <= x_overlap[1]) & (yin2 >= y_overlap[0]) & (yin2 <= y_overlap[1])
    #     if sum(in_overlap1) < Nbrite or sum(in_overlap2) < Nbrite:
    #         raise ValueError(
    #             'Not enough stars in the overlapping region to find matches!\n' +
    #             f'Stars in overlap for list 1: {sum(in_overlap1)}\n' +
    #             f'Stars in overlap for list 2: {sum(in_overlap2)}\n'
    #         )

    #     from matplotlib.patches import Rectangle
    #     fig, ax = plt.subplots()
    #     polygon1 = Rectangle((xmin1, ymin1), xmax1-xmin1, ymax1-ymin1, fill=True, edgecolor='C0', facecolor='C0', alpha=0.5, label='MBB List 1')
    #     polygon2 = Rectangle((xmin2, ymin2), xmax2-xmin2, ymax2-ymin2, fill=True, edgecolor='C2', facecolor='C2', alpha=0.5, label='MBB List 2')
    #     polygon_overlap = Rectangle((x_overlap[0], y_overlap[0]), x_overlap[1]-x_overlap[0], y_overlap[1]-y_overlap[0], fill=True, edgecolor='red', facecolor='C3', alpha=0.5, label='Overlap Region')
    #     ax.scatter(xin1, yin1, s=1, label='List 1')
    #     ax.scatter(xin2, yin2, s=1, label='List 2')
    #     ax.add_patch(polygon1)
    #     ax.add_patch(polygon2)
    #     ax.add_patch(polygon_overlap)
    #     ax.set_aspect('equal')
    #     ax.legend()
    #     plt.show()

    #     xin1 = xin1[in_overlap1]
    #     yin1 = yin1[in_overlap1]
    #     min1 = min1[in_overlap1]
    #     xin2 = xin2[in_overlap2]
    #     yin2 = yin2[in_overlap2]
    #     min2 = min2[in_overlap2]

    # Get/check the lengths of the two starlists
    nin1 = len(xin1)
    nin2 = len(xin2)

    if (nin1 < Nbrite) or (nin2 < Nbrite):
        raise ValueError(
            f'Not enough stars in the overlapping region to find matches! Need at least {Nbrite} valid stars.\n' +
            f'Stars in overlap for list 1: {nin1}\n' +
            f'Stars in overlap for list 2: {nin2}\n'
        )
        # print(f'WARNING: You need at least {Nbrite} to find the matches...')
        # print(f'NIN1: {nin1}')
        # print(f'NIN2: {nin2}')
        # # Nbrite = min(nin1, nin2)
        # # print(f'Updating Nbrite to {Nbrite}...')
        # return (0, None, None, None, None, None, None)

    # Take the Nbrite brightest stars from each list and order by brightness.
    if verbose:
        print( '  miracle_match_briteN: ')
        print( '  miracle_match_briteN: ORD_BRITE: ')
        print( '  miracle_match_briteN: ')
    x1, y1, m1 = order_by_brite(xin1, yin1, min1, Nbrite, verbose=verbose)
    x2, y2, m2 = order_by_brite(xin2, yin2, min2, Nbrite, verbose=verbose)

    ####################
    #
    # Triangle Matching
    #
    ####################
    if verbose:
        print( '  miracle_match_briteN: ')
        print( '  miracle_match_briteN: DO Matching Triangles search...')
        print( '  miracle_match_briteN: ')

    # These are the bins for the 2D (vmax, angle) array we will be making later.
    bins_vmax = np.arange(-1.0, 1.01, 2.0 / Nbins_vmax)
    bins_angle = np.arange(0, 360+1, 360.0 / Nbins_angle)


    ##########
    # List 1
    ##########
    # Make triangles for all combinations within the first starlist.
    stars_in_tri1, vmax1, angle1 = calc_triangles_vmax_angle(x1, y1)

    # Over 2D (vmax, angle) space, decide where everything goes.
    # We only care about the first instance in any bin.
    idx1_vmax_hist = np.digitize(vmax1, bins_vmax)  # indices into the 2D array
    idx1_angl_hist = np.digitize(angle1, bins_angle)

    # Make a 2D array and every position is a 3 element vector containing the indicies
    # for the points in this triangle. At each 2D position, we only have a single
    # triangle recorded. We want the first insance. So we just go in reverse order
    # of the triangles and the last updates are the first entries in the original
    # array.
    stars1_at_hist = np.ones((len(bins_vmax) + 1, len(bins_angle) + 1, 3), dtype=np.int16) * -1
    stars1_at_hist[idx1_vmax_hist[::-1], idx1_angl_hist[::-1], :] = stars_in_tri1[::-1]

    ##########
    # List 2
    ##########
    # Make triangles for all combinations within the second starlist.
    stars_in_tri2, vmax2, angle2 = calc_triangles_vmax_angle(x2, y2)

    # Over 2D (vmax, angle) space, decide where everything goes.
    # We only care about the first instance in any bin.
    idx2_vmax_hist = np.digitize(vmax2, bins_vmax)  # indices into the 2D arraya
    idx2_angl_hist = np.digitize(angle2, bins_angle)

    ##########
    # Trim out stars outside our histogram. This only occurs for nan cases.
    # Note, this is a result of digitize not rejecting values outside the specified
    # range. Instead it drops them into bin ii=0 or bin ii=len(bins).
    ##########
    good_idx2 = np.where((idx2_vmax_hist > 0) & (idx2_vmax_hist < len(bins_vmax)) &
                         (idx2_angl_hist > 0) & (idx2_angl_hist < len(bins_angle)))[0]
    idx2_vmax_hist = idx2_vmax_hist[good_idx2]
    idx2_angl_hist = idx2_angl_hist[good_idx2]

    ##########
    # Possible Matches
    ##########
    # Find the triangles that have the same vmax and angle in list 1 and list 2.
    # Make sure to trim out the stuff that fell outside the range (typically nan).
    stars_in1_matches2 = stars1_at_hist[idx2_vmax_hist, idx2_angl_hist, :]

    ##########
    # Tally Votes
    ##########
    # Now vote for all stars in the triangles that have possible matches (same vmax, angle)
    # between the first and second lists.
    votes = np.zeros((Nbrite, Nbrite))

    matches = np.where(stars_in1_matches2[:,0] >= 0)[0]
    match_stars1 = stars_in1_matches2[matches,:]
    match_stars2 = stars_in_tri2[matches,:]
    # Ideally I would like to do:
    #votes[match_stars1[:,0], match_stars2[:,0]] += 1   # vote for 1st star in triangle
    #votes[match_stars1[:,1], match_stars2[:,1]] += 1   # vote for 2nd star in triangle
    #votes[match_stars1[:,2], match_stars2[:,2]] += 1   # vote for 3rd star in triangle
    # But python doesn't handle this properly... repeat occurences don't respond to +1

    add_votes(votes, match_stars1[:,0], match_stars2[:,0])
    add_votes(votes, match_stars1[:,1], match_stars2[:,1])
    add_votes(votes, match_stars1[:,2], match_stars2[:,2])

    ##########
    # Find matching triangles with most votes (and that pass threshold)
    ##########
    # Reverse sort along the columns. Each column is a star in list #2.
    # For each star in list #2, sort the votes over all the different stars in list #1.
    votes_sdx = votes.argsort(axis=0)[::-1]
    tmp = votes[votes_sdx, list(range(votes.shape[1]))]

    # For each star in list #2, figure out if the number of matches exceeds our threshold.
    # The threshold is that for each star in list #2, the highest voted list #1 stars has
    # votes that are 2 * higher than the second highest voted list #1 star.
    good = np.where(tmp[0, :] > (2 * tmp[1, :]))[0]  # good #2 stars

    ##########
    # Return the good matches
    ##########
    if verbose:
        print( '  miracle_match_briteN: ')
        print( '  miracle_match_briteN: found {0} matches '.format(len(good)))
        print( '  miracle_match_briteN: ')

    x2_mat = x2[good]
    y2_mat = y2[good]
    m2_mat = m2[good]
    x1_mat = x1[votes_sdx[0, good]]
    y1_mat = y1[votes_sdx[0, good]]
    m1_mat = m1[votes_sdx[0, good]]
    return len(x1_mat), x1_mat, y1_mat, m1_mat, x2_mat, y2_mat, m2_mat


def order_by_brite(xi, yi, mi, Nout, verbose=True):
    # Length of the input starlists.
    Nin = len(xi)
    if verbose:
        print(( 'order_by_brite: nstars in =', Nin))
        print(( 'order_by_brite: desired nstars out =', Nout))

    if Nout > Nin:
        Nout = Nin

    if verbose:
        print(( 'order_by_brite: return nstars out =', Nout))

    sdx = mi.argsort()
    brite = sdx[:Nout]

    if verbose:
        print(( 'order_by_brite: faintest star m =', mi[brite[-1]]))

    xo = xi[brite]
    yo = yi[brite]
    mo = mi[brite]

    return xo, yo, mo


def robust_sigma(values):
    """
    Gaussian-consistent robust scatter, 1.4826 * median absolute deviation.

    Used to measure the real offset scatter between two matched catalogs
    without trusting any per-star error columns. NaNs are ignored; returns NaN
    if nothing finite is left.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]

    if len(v) == 0:
        return np.nan

    return 1.4826 * np.median(np.abs(v - np.median(v)))


def best_and_runner_up(keys, score, n_keys):
    """
    For each key, find its lowest-scoring pair and the score of the runner-up.

    Parameters
    ----------
    keys : int array
        Group label of every candidate pair -- the catalog-1 index when ranking
        each list star's candidates, the catalog-2 index when ranking each
        reference star's suitors.
    score : float array
        The score (chi^2) of every candidate pair. Same length as keys.
    n_keys : int
        Size of the catalog the keys index into, so the returned arrays can be
        addressed directly by catalog index.

    Returns
    ----------
    best_pair : int array, length n_keys
        Index into keys/score of each key's best pair, or -1 if the key has no
        candidate pairs at all.
    delta : float array, length n_keys
        score(runner-up) - score(best) for each key: how decisively the best
        pair wins. inf when the key has exactly one candidate (nothing to be
        confused with), and 0.0 for keys with no candidates.
    """
    best_pair = np.full(n_keys, -1, dtype=int)
    delta = np.zeros(n_keys, dtype=float)

    if len(keys) == 0:
        return best_pair, delta

    # Sort by key, then by score within each key, so each group's best pair is
    # its first element and the runner-up is the one right after it.
    order = np.lexsort((score, keys))
    k_sorted = keys[order]
    s_sorted = score[order]

    is_first = np.ones(len(k_sorted), dtype=bool)
    is_first[1:] = k_sorted[1:] != k_sorted[:-1]
    i_first = np.flatnonzero(is_first)

    best_pair[k_sorted[i_first]] = order[i_first]

    # The runner-up exists only if the next entry belongs to the same key.
    i_next = np.minimum(i_first + 1, len(k_sorted) - 1)
    has_runner_up = (i_first + 1 < len(k_sorted)) & (k_sorted[i_next] == k_sorted[i_first])
    runner_up = np.where(has_runner_up, s_sorted[i_next], np.inf)

    delta[k_sorted[i_first]] = runner_up - s_sorted[i_first]

    return best_pair, delta


def calibrate_match_scales(pair_i, dx, dy, dm, n_stars, dr_tol, dm_tol,
                           verbose=True, min_pairs=10):
    """
    Measure the position and magnitude scatter between two catalogs from the
    catalogs themselves, so the chi^2 needs no per-star error columns.

    A star with exactly one candidate inside the tolerances needs no
    tie-breaking, so the spread of those offsets is a clean estimate of how far
    apart the same star lands in the two catalogs -- centroiding error,
    transformation error and any systematic, all folded in. That is precisely
    the scale needed to judge whether one candidate is decisively closer than
    another.

    Three tiers, in order of preference:

    1. Unambiguous (single-candidate) pairs. Cleanest, and what any real
       catalog pairing supplies in bulk.
    2. Each star's nearest candidate. Contains some wrong pairs, which inflates
       the scale and so errs toward calling things ambiguous.
    3. dr_tol / 10, with the magnitude term switched off. Reached only when
       there are barely any candidates to learn from. dr_tol is a search
       radius, chosen with room to spare, so the true scatter sits well inside
       it; anchoring the scale AT the tolerance would make a candidate 20x
       closer than its rival look like a coin toss.

    The magnitude term is used only if its scale was actually measured (tier 1
    or 2). Without a measured scale there is no defensible exchange rate
    between arcseconds and magnitudes, and inventing one from the ratio of the
    two tolerances is the very mistake this is meant to remove -- dm_tol keeps
    working as a hard gate regardless.

    Parameters
    ----------
    pair_i : int array
        Catalog-1 index of every candidate pair that passed the tolerances.

    dx, dy, dm : float array
        Offsets of those pairs.
    n_stars : int
        Length of catalog 1.
    dr_tol : float
        Match radius, for the tier-3 fallback.
    dm_tol : float or None
        Magnitude tolerance. None means magnitudes are not compared at all.
    min_pairs : int, optional
        Fewest pairs a tier needs before its scatter is trusted, by default 10.

    Returns
    ----------
    sigma_pos : float
        Per-axis position scatter.
    sigma_mag : float or None
        Magnitude scatter, or None to score on position alone.
    """
    n_cand = np.bincount(pair_i, minlength=n_stars)

    def scales_from(mask):
        if int(mask.sum()) < min_pairs:
            return np.nan, np.nan
        sx = robust_sigma(dx[mask])
        sy = robust_sigma(dy[mask])
        s_pos = np.sqrt(0.5 * (sx**2 + sy**2)) if np.isfinite(sx) and np.isfinite(sy) else np.nan
        s_mag = robust_sigma(dm[mask]) if dm_tol is not None else np.nan
        return s_pos, s_mag

    # Tier 1: pairs belonging to a star that had exactly one candidate.
    tier = 'unambiguous pairs'
    sigma_pos, sigma_mag = scales_from(n_cand[pair_i] == 1)

    # Tier 2: each star's nearest candidate, ambiguous stars included.
    if not np.isfinite(sigma_pos) or sigma_pos <= 0:
        dr = np.hypot(dx, dy)
        nearest = np.zeros(len(pair_i), dtype=bool)
        order = np.lexsort((dr, pair_i))
        i_sorted = pair_i[order]
        is_first = np.ones(len(i_sorted), dtype=bool)
        is_first[1:] = i_sorted[1:] != i_sorted[:-1]
        nearest[order[is_first]] = True
        tier = 'nearest candidates'
        sigma_pos, sigma_mag = scales_from(nearest)

    # Tier 3: nothing to learn from.
    if not np.isfinite(sigma_pos) or sigma_pos <= 0:
        tier = 'dr_tol/10 fallback'
        sigma_pos = dr_tol / 10.0
        sigma_mag = np.nan

    if dm_tol is None or not np.isfinite(sigma_mag) or sigma_mag <= 0:
        sigma_mag = None

    if verbose > 2:
        mag_msg = 'position only' if sigma_mag is None else f'sigma_mag={sigma_mag:.4f}'
        print(f'    Match scales from {tier}: sigma_pos={sigma_pos:.6f}, {mag_msg}')

    return sigma_pos, sigma_mag


def is_named(names, exclude=('star',)):
    """
    Flag names that identify a star across lists (i.e. are not anonymous).

    Parameters
    ----------
    names : array-like of str
        Star names. Leading/trailing blanks are ignored.
    exclude : tuple of str, optional
        A name that STARTS WITH any of these strings is anonymous. By default
        ('star',), the convention for unlabeled starfinder/calibrate stars
        (e.g. 'star_123').

    Returns
    -------
    numpy.ndarray of bool
        True where the name is non-empty and starts with none of ``exclude``.
    """
    names = np.char.strip(np.asarray(names).astype(str))
    named = np.char.str_len(names) > 0
    for prefix in exclude:
        named &= ~np.char.startswith(names, prefix)

    return named


def same_name_candidates(i1, names1, names2, x1, y1, x2, y2, name_dr_tol,
                         exclude=('star',), prefer2=None, avail2=None,
                         m1=None, m2=None, dm_tol=None):
    """
    For catalog-1 stars ``i1``, find the catalog-2 star with the same name.

    Only names that are not anonymous (:func:`is_named`) and that occur once
    in catalog 1 take part. A catalog-2 star qualifies if it carries the same
    name, lies within ``name_dr_tol`` (and ``dm_tol``, if given) and is
    flagged in ``avail2``. If several qualify, ``prefer2`` rows win, then the
    nearest.

    Parameters
    ----------
    i1 : array of int
        Catalog-1 indices that need a tie-breaker.
    names1, names2 : array-like of str
        Names in catalog 1 and 2.
    x1, y1, x2, y2 : array-like of float
        Positions on a common system.
    name_dr_tol : float
        Largest separation for a same-name candidate, in the units of x1.
    exclude : tuple of str, optional
        Anonymous-name prefixes, by default ('star',).
    prefer2 : array-like of bool or None, optional
        Catalog-2 rows preferred among same-name candidates, by default None.
    avail2 : array-like of bool or None, optional
        Catalog-2 rows still free to be matched, by default None (all).
    m1, m2 : array-like of float or None, optional
        Magnitudes, used only with ``dm_tol``.
    dm_tol : float or None, optional
        Magnitude tolerance for a same-name candidate, by default None.

    Returns
    -------
    numpy.ndarray of int
        Catalog-2 index for each entry of ``i1``, -1 where there is none.
    """
    i1 = np.asarray(i1, dtype=int)
    out = np.full(len(i1), -1, dtype=int)
    if len(i1) == 0:
        return out

    names1 = np.char.strip(np.asarray(names1).astype(str))
    names2 = np.char.strip(np.asarray(names2).astype(str))
    ok2 = is_named(names2, exclude)
    if avail2 is not None:
        ok2 &= np.asarray(avail2, dtype=bool)
    pref = (np.zeros(len(names2), dtype=bool) if prefer2 is None
            else np.asarray(prefer2, dtype=bool))

    # Names that are unique (and not anonymous) in catalog 1.
    named1 = is_named(names1, exclude)
    u1, cnt1 = np.unique(names1[named1], return_counts=True)
    unique1 = set(u1[cnt1 == 1])

    i2_all = np.flatnonzero(ok2)
    srt = np.argsort(names2[i2_all], kind='stable')
    i2_srt = i2_all[srt]
    n2_srt = names2[i2_srt]
    lo = np.searchsorted(n2_srt, names1[i1], side='left')
    hi = np.searchsorted(n2_srt, names1[i1], side='right')

    for kk, (ii, aa, bb) in enumerate(zip(i1, lo, hi)):
        if (bb == aa) or (names1[ii] not in unique1):
            continue
        jj = i2_srt[aa:bb]
        dr = np.hypot(x2[jj] - x1[ii], y2[jj] - y1[ii])
        good = np.isfinite(dr) & (dr <= name_dr_tol)
        if (dm_tol is not None) and (m1 is not None) and (m2 is not None):
            good &= np.abs(m2[jj] - m1[ii]) < dm_tol
        if not good.any():
            continue
        jj, dr = jj[good], dr[good]
        if pref[jj].any():
            dr = np.where(pref[jj], dr, np.inf)
        out[kk] = jj[np.argmin(dr)]

    return out


# Per-star match status, as match(return_status=True) reports it.
MATCH_STATUS = ('matched', 'ambiguous', 'unmatched')


def candidate_mask(x1, y1, m1, x2, y2, m2, i2_match, dm_tol):
    """
    Which catalog-1 stars have at least one candidate inside the hard gates.

    Parameters
    ----------
    x1, y1, m1, x2, y2, m2 : numpy arrays of float
        The two catalogs, on a common system.
    i2_match : list of lists
        Catalog-2 indices within dr_tol of each catalog-1 star, from the
        KD-tree radius query.
    dm_tol : float or None
        Magnitude gate; None places none.

    Returns
    -------
    has_candidate : numpy array, dtype=bool, shape = [len(x1)]
        True where some candidate has finite offsets and, with dm_tol,
        ``abs(dm) < dm_tol``.
    """
    n_cand = np.array([len(c) for c in i2_match], dtype=int)
    has_candidate = np.zeros(len(x1), dtype=bool)
    if n_cand.sum() == 0:
        return has_candidate

    # Every (catalog-1, catalog-2) candidate pair.
    pair_i = np.repeat(np.arange(len(x1)), n_cand)
    pair_j = np.fromiter(itertools.chain.from_iterable(i2_match), dtype=int,
                         count=int(n_cand.sum()))

    # The same gates match_chi2 applies before scoring.
    good = np.isfinite(x2[pair_j] - x1[pair_i]) & np.isfinite(y2[pair_j] - y1[pair_i])
    if dm_tol is not None:
        dm = m2[pair_j] - m1[pair_i]
        good &= np.isfinite(dm) & (np.abs(dm) < dm_tol)

    has_candidate[pair_i[good]] = True

    return has_candidate


def match_status(n1, idxs1, has_candidate):
    """
    Label each catalog-1 star matched, ambiguous or unmatched.

    Parameters
    ----------
    n1 : int
        Number of catalog-1 stars.
    idxs1 : numpy array of int
        Matched catalog-1 indices.
    has_candidate : numpy array, dtype=bool, shape = [n1]
        Stars with a candidate inside the hard gates (see candidate_mask).

    Returns
    -------
    status : numpy array of str, shape = [n1]
        'matched' for the stars in idxs1; 'ambiguous' for the others that
        had a candidate (it went to another star, or no candidate won
        clearly); 'unmatched' for stars with no candidate.
    """
    status = np.where(has_candidate, 'ambiguous', 'unmatched').astype('U9')
    status[np.asarray(idxs1, dtype=int)] = 'matched'

    return status


def match_chi2(x1, y1, m1, x2, y2, m2, i2_match, dr_tol, dm_tol,
               dchi2_tol=9.0, sigma_pos=None, sigma_mag=None, verbose=True,
               names=None, return_status=False):
    r"""
    Resolve candidate matches by chi^2, keeping only reciprocal best pairs.

    Scores every candidate pair as

    .. math::

        \chi^2 = \frac{\Delta x^2 + \Delta y^2}{\sigma_\mathrm{pos}^2}
                 + \frac{\Delta m^2}{\sigma_\mathrm{mag}^2}

    and matches a pair when it is BOTH stars' lowest-chi^2 candidate and wins
    by at least dchi2_tol over each star's runner-up.

    This replaces two rules that were losing good matches in crowded fields.
    The first required a star's nearest candidate in position to also be its
    nearest in magnitude, which discarded a 3.6 mas match because a star 83 mas
    away happened to be 0.06 mag closer -- position and magnitude were compared
    as equals no matter how lopsided the evidence. Scoring in units of the
    measured scatter lets each carry the weight it has earned: a 20x closer
    candidate produces a chi^2 difference in the hundreds, while a fraction of
    a magnitude produces a few, so magnitude only decides when the positions
    are genuinely coincident. Second, one-to-one was enforced by resolving
    duplicates after the fact with the same both-must-agree rule; requiring the
    match to be reciprocal is symmetric by construction and needs no
    arbitration.

    Parameters
    ----------
    x1, y1, m1, x2, y2, m2 : float array
        The two catalogs, already on a common system.
    i2_match : list of lists
        Candidate catalog-2 indices within dr_tol of each catalog-1 star, as
        returned by the KD-tree radius query.

    dr_tol, dm_tol : float, float or None
        Hard search tolerances, already applied to i2_match for dr.
    dchi2_tol : float, optional
        How much better the best candidate must be than the runner-up, in
        chi^2. The default 9 is a 3-sigma margin. Below it the pair is treated
        as genuinely ambiguous and left unmatched.

    sigma_pos, sigma_mag : float or None
        Scales for the chi^2. None (the default) measures them from the
        unambiguous pairs of these two catalogs -- no error columns needed, by default 9.0.
    names : dict or None, optional
        Name tie-breaker settings from :func:`match` (keys names1, names2,
        name_dr_tol, name_exclude, name_prefer2). None (default) disables it.
    return_status : bool, optional
        Also return each catalog-1 star's status, by default False.

    Returns
    ----------
    idxs1, idxs2, dr, dm : arrays
        As match().
    status : numpy array of str, shape = [len(x1)]
        Only with return_status=True: 'matched', 'ambiguous' (a candidate
        passed the gates, but no pair was kept: the contested stars) or
        'unmatched' (no candidate). See :func:`match_status`.

    Notes
    -----
    Name tie-breaker (``names`` given), the chi^2 version of java align's
    rule. A pair kept by the reciprocal-best-with-margin test is
    unambiguous and stands, even if a same-name candidate exists. A
    catalog-1 star that had at least one candidate within dr_tol but was
    left unmatched is ambiguous -- its best pair lost the dchi2_tol margin
    on either side, or was not reciprocal (its best candidate preferred
    another star). Only such a star is tie-broken: it takes the catalog-2
    star with the same name within name_dr_tol, if that star is still
    unmatched.
    """
    n_cand = np.array([len(c) for c in i2_match])
    n_pairs_total = int(n_cand.sum())

    # No candidates: nothing matched, every star unmatched.
    empty_i = np.zeros(0, dtype=int)
    empty_f = np.zeros(0, dtype=float)
    no_match = (empty_i, empty_i, empty_f, empty_f)
    if return_status:
        no_match = no_match + (np.full(len(x1), 'unmatched', dtype='U9'),)

    if n_pairs_total == 0:
        return no_match

    pair_i = np.repeat(np.arange(len(x1)), n_cand)
    pair_j = np.fromiter(itertools.chain.from_iterable(i2_match), dtype=int,
                         count=n_pairs_total)

    dx = x2[pair_j] - x1[pair_i]
    dy = y2[pair_j] - y1[pair_i]
    dm = m2[pair_j] - m1[pair_i]

    # Apply the hard gates. A non-finite offset can never be a match, and the
    # KD-tree was built with non-finite catalog-2 coordinates replaced by 0, so
    # those rows must be dropped here rather than scored.
    good = np.isfinite(dx) & np.isfinite(dy)
    if dm_tol is not None:
        good &= np.isfinite(dm) & (np.abs(dm) < dm_tol)

    pair_i, pair_j = pair_i[good], pair_j[good]
    dx, dy, dm = dx[good], dy[good], dm[good]

    if len(pair_i) == 0:
        return no_match

    # Stars with a candidate inside the gates, for the status.
    has_candidate = np.zeros(len(x1), dtype=bool)
    has_candidate[pair_i] = True

    if sigma_pos is None or sigma_mag is None:
        auto_pos, auto_mag = calibrate_match_scales(
            pair_i, dx, dy, dm, len(x1), dr_tol, dm_tol, verbose=verbose
        )
        if sigma_pos is None:
            sigma_pos = auto_pos
        if sigma_mag is None:
            sigma_mag = auto_mag

    chi2 = (dx**2 + dy**2) / sigma_pos**2
    if dm_tol is not None and sigma_mag is not None:
        chi2 = chi2 + dm**2 / sigma_mag**2

    best_of_i, delta_i = best_and_runner_up(pair_i, chi2, len(x1))
    best_of_j, delta_j = best_and_runner_up(pair_j, chi2, len(x2))

    # Keep a pair only if each star prefers the other, and each prefers it
    # decisively. The reciprocity makes the result independent of which catalog
    # is which; the margin is what used to be called "confused".
    p = np.arange(len(pair_i))
    keep = ((best_of_i[pair_i] == p) & (best_of_j[pair_j] == p) &
            (delta_i[pair_i] >= dchi2_tol) & (delta_j[pair_j] >= dchi2_tol))

    if verbose > 2:
        n_contested = int(((best_of_i[pair_i] == p) & (best_of_j[pair_j] == p)).sum())
        mag_msg = 'off' if sigma_mag is None else f'{sigma_mag:.3f}'
        print(f'    chi2 matching: sigma_pos={sigma_pos:.5f}, sigma_mag={mag_msg}, '
              f'dchi2_tol={dchi2_tol}')
        print(f'    {int(keep.sum())} matched; {n_contested - int(keep.sum())} '
              f'reciprocal pairs dropped as ambiguous')

    idxs1 = pair_i[keep]
    idxs2 = pair_j[keep]

    if names is not None:
        # Ambiguous = had a candidate within dr_tol, but no unambiguous pair.
        contested = np.zeros(len(x1), dtype=bool)
        contested[pair_i] = True
        contested[idxs1] = False
        avail2 = np.ones(len(x2), dtype=bool)
        avail2[idxs2] = False
        i_amb = np.flatnonzero(contested)
        j_nm = same_name_candidates(
            i_amb, names['names1'], names['names2'], x1, y1, x2, y2,
            names['name_dr_tol'], exclude=names['name_exclude'],
            prefer2=names['name_prefer2'], avail2=avail2, m1=m1, m2=m2,
            dm_tol=dm_tol)
        tb = j_nm >= 0
        if verbose > 2:
            print(f'    chi2 name tie-breaker: {int(tb.sum())} of {len(i_amb)} '
                  f'ambiguous stars matched by name')
        idxs1 = np.concatenate([idxs1, i_amb[tb]]).astype(int)
        idxs2 = np.concatenate([idxs2, j_nm[tb]]).astype(int)

        out = (idxs1, idxs2, np.hypot(x2[idxs2] - x1[idxs1], y2[idxs2] - y1[idxs1]),
               m2[idxs2] - m1[idxs1])
    else:
        out = (idxs1, idxs2, np.hypot(dx[keep], dy[keep]), dm[keep])

    if return_status:
        out = out + (match_status(len(x1), out[0], has_candidate),)

    return out


def match_name_override(x1, y1, m1, x2, y2, m2, dr_tol, names1, names2,
                        name_dr_tol, name_exclude=('star',), name_prefer2=None,
                        dm_tol=None, workers=1, verbose=True, matching='chi2',
                        dchi2_tol=9.0, sigma_pos=None, sigma_mag=None,
                        return_status=False):
    """
    Pair same-name stars first, then match the rest by position.

    A catalog-1 star whose name is not anonymous (:func:`is_named`) and is
    unique in catalog 1 is paired with the same-name catalog-2 star within
    ``name_dr_tol`` (``name_prefer2`` rows first, then the nearest). These
    name pairs ignore dr_tol and dm_tol. They are removed from both
    catalogs, and :func:`match` matches the remaining stars by position.

    Parameters
    ----------
    x1, y1, m1, x2, y2, m2 : array-like of float
        The two catalogs, on a common system.
    dr_tol : float
        Positional matching radius for the stars not paired by name.
    names1, names2 : array-like of str
        Star names in catalog 1 and 2.
    name_dr_tol : float
        Largest separation for a name pair, in the units of x1.
    name_exclude : tuple of str, optional
        Anonymous-name prefixes, by default ('star',).
    name_prefer2 : array-like of bool or None, optional
        Preferred catalog-2 rows among same-name candidates, by default None.
    dm_tol, workers, verbose, matching, dchi2_tol, sigma_pos, sigma_mag
        Passed to :func:`match` for the positional matching only.
    return_status : bool, optional
        Also return each catalog-1 star's status, by default False.

    Returns
    -------
    idx1, idx2, dr, dm : arrays
        As :func:`match`; the name pairs come first.
    status : numpy array of str, shape = [len(x1)]
        Only with return_status=True: 'matched' for name pairs and positional
        matches; for the rest, the status of the positional matching.
    """
    x1 = np.asarray(x1, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    m1 = np.asarray(m1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    m2 = np.asarray(m2, dtype=float)

    i_named = np.flatnonzero(is_named(names1, name_exclude))
    j_nm = same_name_candidates(i_named, names1, names2, x1, y1, x2, y2,
                                name_dr_tol, exclude=name_exclude,
                                prefer2=name_prefer2)
    ok = j_nm >= 0
    in1, in2 = i_named[ok], j_nm[ok]

    r1 = np.setdiff1d(np.arange(len(x1)), in1)
    r2 = np.setdiff1d(np.arange(len(x2)), in2)
    p1 = p2 = np.zeros(0, dtype=int)

    # Stars left after the name pairs start unmatched.
    status = np.full(len(x1), 'unmatched', dtype='U9')
    status[in1] = 'matched'

    # Match the rest by position.
    if np.isfinite(x1[r1]).any() and np.isfinite(x2[r2]).any():
        out = match(x1[r1], y1[r1], m1[r1], x2[r2], y2[r2], m2[r2],
                    dr_tol, dm_tol=dm_tol, workers=workers,
                    verbose=verbose, matching=matching,
                    dchi2_tol=dchi2_tol, sigma_pos=sigma_pos,
                    sigma_mag=sigma_mag, return_status=True)
        p1, p2 = out[0], out[1]
        status[r1] = out[4]
    if verbose > 2:
        print(f'    name override: {len(in1)} name pairs (gate {name_dr_tol:.5f}), '
              f'{len(p1)} positional matches')

    idx1 = np.concatenate([in1, r1[p1]]).astype(int)
    idx2 = np.concatenate([in2, r2[p2]]).astype(int)
    dr = np.hypot(x2[idx2] - x1[idx1], y2[idx2] - y1[idx1])
    dm = m2[idx2] - m1[idx1]

    if return_status:
        return idx1, idx2, dr, dm, status

    return idx1, idx2, dr, dm


def match(x1, y1, m1, x2, y2, m2, dr_tol, dm_tol=None, workers=1, verbose=True,
          matching='chi2', dchi2_tol=9.0, sigma_pos=None, sigma_mag=None,
          names1=None, names2=None, name_dr_tol=None, name_exclude=('star',),
          name_prefer2=None, name_mode='override', return_status=False):
    """
    Finds matches between two different catalogs. No transformations are done and it
    is assumed that the two catalogs are already on the same coordinate system
    and magnitude system.

    For two stars to be matched, they must be within a specified radius (dr_tol) and
    delta-magnitude (dm_tol). A star with more than 1 neighbor (within the tolerances)
    is resolved as set by ``matching``: by default, the pair with the lowest chi^2 is
    kept if each star prefers the other and it wins by dchi2_tol; otherwise the star
    is ambiguous and no match is returned for it.


    Parameters
    ----------
    x1 : array-like
        X coordinate in the first catalog
    y1 : array-like
        Y coordinate in the first catalog (shape of array must match `x1`)
    m1 : array-like
        Magnitude in the first catalog. Must have the same shape as x1.
    x2 : array-like
        X coordinate in the second catalog
    y2 : array-like
        Y coordinate in the second catalog (shape of array must match `x2`)
    m2 : array-like
        Magnitude in the second catalog. Must have the same shape as x2.
    dr_tol : float
        How close (in units of the first catalog) a match has to be to count as a match.
        Stars with more than one neighbor inside it are resolved as set by ``matching``.
    dm_tol : float or None, optional
        How close in delta-magnitude a match has to be to count as a match.
        If None, then any delta-magnitude is allowed, by default None.
    workers : int, optional
        Number of jobs to schedule for parallel processing. If -1 is given all processors are used. Default: 1.
        By default 1.
    verbose : bool or int, optional
        Prints on screen information on the matching. Higher verbose values
        (up to 9) provide more detail, by default True.
    matching : {'legacy', 'chi2'}, optional
        How to resolve a star with more than one candidate, and how to enforce
        one-to-one.

        'chi2' (default) scores each candidate as (dr/sigma_pos)^2 +
        (dm/sigma_mag)^2 and keeps reciprocal best pairs that win by
        dchi2_tol. See match_chi2().

        'legacy' keeps the historical rules: a multi-candidate star
        is matched only if its nearest candidate in position is also its
        nearest in magnitude, and duplicates are arbitrated afterwards by the
        same both-must-agree test. In a crowded field this discards good
        matches -- a candidate 20x closer loses to one a few hundredths of a
        magnitude nearer in brightness -- and every discarded star then becomes
        a duplicate reference entry that makes the next catalog ambiguous too.
        By default 'chi2'.
    dchi2_tol : float, optional
        matching='chi2' only. Required chi^2 margin over the runner-up.
        Default 9.0, a 3-sigma margin, by default 9.0.
    sigma_pos : float or None, optional
        matching='chi2' only. Position scale for the chi^2, in the units of
        x1/y1. None (default) measures it from the unambiguous pairs of these
        two catalogs, so no per-star error columns are needed, by default None.
    sigma_mag : float or None, optional
        matching='chi2' only. Magnitude scale for the chi^2. None (default)
        measures it the same way, by default None.
    names1, names2 : array-like of str or None, optional
        Star names in catalog 1 and 2. When both are given, same-name stars
        are matched as set by ``name_mode`` (see Notes). By default None
        (positions and magnitudes only).
    name_dr_tol : float or None, optional
        Largest separation for a same-name candidate to count, in the units
        of x1, independent of (and possibly larger than) dr_tol. Required
        when names are given.
    name_exclude : tuple of str, optional
        Names starting with any of these strings are anonymous and never
        matched by name, by default ('star',).
    name_prefer2 : array-like of bool or None, optional
        Catalog-2 rows preferred when several share a name (e.g. original
        reference rows), by default None.
    name_mode : {'override', 'tiebreak'}, optional
        'override' (default): name pairs are made first and override the
        dr_tol/dm_tol checks. 'tiebreak': java align's rule, names only
        decide ambiguous matches. See Notes.
    return_status : bool, optional
        Also return one status per catalog-1 star, by default False.

    Returns
    -------
    idx1 : int array
        Indicies into the first catalog of the matches. Will never be
        larger than `x1`/`y1`.
    idx2 : int array
        Indicies into the second catalog of the matches. Will never be
        larger than `x1`/`y1`.
    dr : float array
        Distance between the matches.
    dm : float array
        Delta-mag between the matches. (m1 - m2)
    status : str array, shape = [len(x1)]
        Only with return_status=True. For each catalog-1 star:

        'matched'
            In idx1.
        'ambiguous'
            At least one catalog-2 star passed the hard gates (dr_tol,
            and dm_tol if set), but no match was kept. With 'chi2' the star
            had no reciprocal best pair that won by dchi2_tol (the contested
            stars of :func:`match_chi2`). With 'legacy' its nearest candidate
            in position was not its nearest in magnitude, or it lost a
            catalog-2 star claimed by several catalog-1 stars (the confused
            duplicates).
        'unmatched'
            No candidate passed the hard gates.

        Name pairs count as matched. See :data:`MATCH_STATUS`.

    Raises
    ------
    ValueError
        If the input arrays do not have the same shape or if they do not contain any finite values.
        Or when no match is found between the two catalogs.

    Notes
    -----
    name_mode='override': every catalog-1 star whose name is not anonymous
    and is unique in catalog 1 is paired with the same-name catalog-2 star
    within name_dr_tol (preferred rows first, then the nearest) BEFORE any
    positional matching, whatever dr_tol, dm_tol or the ambiguity of the
    positions say: there is no magnitude check on name pairs. Name pairs are
    removed from both catalogs and the rest are matched by position with
    ``matching``, unchanged.

    name_mode='tiebreak', ported from java align (Align.java match_data): a
    same-name candidate counts only within name_dr_tol. The positional
    choice is taken whenever it is unambiguous, even if a same-name
    candidate exists; the name decides only when position and magnitude do
    not. For 'legacy', ambiguous means (a) a star with >= 2 candidates whose
    nearest in position is not its nearest in magnitude, or (b) a catalog-2
    star claimed by several catalog-1 stars with no claimant nearest in both.
    In (a) the star takes its same-name candidate; in (b) the same-name
    claimant keeps the catalog-2 star if there is exactly one. For 'chi2',
    see :func:`match_chi2`.
    """
    use_names = (names1 is not None) and (names2 is not None)
    if use_names:
        if name_dr_tol is None:
            raise ValueError('name_dr_tol is required when names1/names2 are given')
        names1 = np.char.strip(np.asarray(names1).astype(str))
        names2 = np.char.strip(np.asarray(names2).astype(str))
        if name_mode == 'override':
            return match_name_override(
                x1, y1, m1, x2, y2, m2, dr_tol, names1, names2, name_dr_tol,
                name_exclude=name_exclude, name_prefer2=name_prefer2,
                dm_tol=dm_tol, workers=workers, verbose=verbose,
                matching=matching, dchi2_tol=dchi2_tol, sigma_pos=sigma_pos,
                sigma_mag=sigma_mag, return_status=return_status)
        elif name_mode != 'tiebreak':
            raise ValueError("name_mode must be 'override' or 'tiebreak', got "
                             f"{name_mode!r}")
        name_opts = {'names1': names1, 'names2': names2,
                     'name_dr_tol': name_dr_tol,
                     'name_exclude': tuple(name_exclude),
                     'name_prefer2': name_prefer2}
    else:
        name_opts = None

    x1 = np.array(x1, copy=False)
    y1 = np.array(y1, copy=False)
    m1 = np.array(m1, copy=False)
    x2 = np.array(x2, copy=False)
    y2 = np.array(y2, copy=False)
    m2 = np.array(m2, copy=False)

    for val, name in zip([x1, y1, m1, x2, y2, m2], ['x1', 'y1', 'm1', 'x2', 'y2', 'm2']):
        if not np.isfinite(val).any():
            raise ValueError(f'{name} does not contain any finite values!')

    assert x1.shape == y1.shape, 'x1 and y1 do not match!'
    assert x2.shape == y2.shape, 'x2 and y2 do not match!'

    # Setup coords1 pairs and coords 2 pairs
    # this is equivalent to, but faster than just doing np.array([x1, y1])
    coords1 = np.empty((x1.size, 2))
    coords1[:, 0] = x1
    coords1[:, 1] = y1

    # this is equivalent to, but faster than just doing np.array([x1, y1])
    coords2 = np.empty((x2.size, 2))
    coords2[:, 0] = x2
    coords2[:, 1] = y2

    # Utimately we will generate arrays of indices.
    # idxs1 is the indices for matches into catalog 1. This
    # is just a place holder for which stars actually
    # have matches.
    idxs1 = np.ones(x1.size, dtype=int) * -1
    idxs2 = np.ones(x1.size, dtype=int) * -1

    # The matching will be done using a KDTree.
    #kdt = KDT(coords2, balanced_tree=False)
    #KDTree handling of NaNs throws error in scipy v1.10.1 and newer.
    #Replace NaNs in coords2 with zero (0). -SKT
    kdt = KDT(np.where(np.isfinite(coords2), coords2, 0), balanced_tree=False)

    # This returns the number of neighbors within the specified
    # radius. We will use this to find those stars that have no or one
    # match and deal with them easily. The more complicated conflict
    # cases will be dealt with afterward.
    i2_match = kdt.query_ball_point(coords1, dr_tol, workers=workers)

    if matching == 'chi2':
        return match_chi2(x1, y1, m1, x2, y2, m2, i2_match, dr_tol, dm_tol,
                          dchi2_tol=dchi2_tol, sigma_pos=sigma_pos,
                          sigma_mag=sigma_mag, verbose=verbose,
                          names=name_opts, return_status=return_status)
    elif matching != 'legacy':
        raise ValueError(f"matching must be 'legacy' or 'chi2', got {matching!r}")

    Nmatch = np.array([len(idxs) for idxs in i2_match])
    amb1 = []  # legacy ambiguous multi-candidate stars (name tie-breaker)

    # What is the largest number of matches we have for a given star?
    Nmatch_max = Nmatch.max()
    # Loop through and handle all the different numbers of matches.
    # This turns out to be the most efficient so we can use numpy
    # array operations. Remember, skip the Nmatch=0 objects... they
    # already have indices set to -1.
    for nn in range(1, Nmatch_max+1):
        i1_nn = np.where(Nmatch == nn)[0]

        if len(i1_nn) == 0:
            continue

        if nn == 1:
            i2_nn = np.array([i2_match[mm][0] for mm in i1_nn])
            if dm_tol is not None:
                dm = np.abs(m1[i1_nn] - m2[i2_nn])
                keep = dm < dm_tol
                idxs1[i1_nn[keep]] = i1_nn[keep]
                idxs2[i1_nn[keep]] = i2_nn[keep]
            else:
                idxs1[i1_nn] = i1_nn
                idxs2[i1_nn] = i2_nn
        else:
            i2_tmp = np.array([i2_match[mm] for mm in i1_nn])

            x1_nn = x1[i1_nn]
            y1_nn = y1[i1_nn]
            m1_nn = m1[i1_nn]

            # Get out star list 2 positions and magnitudes
            x2_nn = x2[i2_tmp]
            y2_nn = y2[i2_tmp]
            m2_nn = m2[i2_tmp]
            dr = np.hypot(x2_nn - x1_nn[:, np.newaxis], y2_nn - y1_nn[:, np.newaxis])
            dm = np.abs(m2_nn - m1_nn[:, np.newaxis])

            if dm_tol is not None:
                # Don't even consider stars that exceed our
                # delta-mag threshold.
                dr_msk = np.ma.masked_where(dm > dm_tol, dr)
                dm_msk = np.ma.masked_where(dm > dm_tol, dm)

                # Remember that argmin on masked arrays can find
                # one of the masked array elements if ALL are masked.
                # But our subsequent "keep" check should get rid of all
                # of these.
                dm_min = dm_msk.argmin(axis=1)
                dr_min = dr_msk.argmin(axis=1)

                # Double check that "min" choice is still within our
                # detla-mag tolerence.
                dm_tmp = np.array([dm.T[dm_min[I]][I] for I in np.ndindex(dm_min.shape)])

                keep = (dm_min == dr_min) & (dm_tmp < dm_tol)
                n_ok = (dm <= dm_tol).sum(axis=1)
            else:
                dm_min = dm.argmin(axis=1)
                dr_min = dr.argmin(axis=1)

                keep = (dm_min == dr_min)
                n_ok = np.full(len(i1_nn), nn)

            if use_names:
                # Ambiguous: >= 2 usable candidates, nearest in position is
                # not nearest in magnitude.
                amb1.append(i1_nn[(~keep) & (n_ok >= 2)])

            i2_keep_2D = i2_tmp[keep]
            dr_keep = dr_min[keep]  # which i2 star for a given i1 star
            ii_keep = np.arange(len(dr_keep))  # a running index for the i2 keeper stars.

            idxs1[i1_nn[keep]] = i1_nn[keep]
            idxs2[i1_nn[keep]] = i2_keep_2D[ii_keep, dr_keep]

    if use_names and len(amb1) > 0:
        i_amb = np.concatenate(amb1).astype(int)
        j_nm = same_name_candidates(i_amb, names1, names2, x1, y1, x2, y2,
                                    name_dr_tol, exclude=name_exclude,
                                    prefer2=name_prefer2, m1=m1, m2=m2,
                                    dm_tol=dm_tol)
        tb = j_nm >= 0
        idxs1[i_amb[tb]] = i_amb[tb]
        idxs2[i_amb[tb]] = j_nm[tb]
        if verbose > 2:
            print(f'    legacy name tie-breaker: {int(tb.sum())} of {len(i_amb)} '
                  f'ambiguous stars matched by name')

    idxs1 = idxs1[idxs1 >= 0]
    idxs2 = idxs2[idxs2 >= 0]

    dr = np.hypot(x2[idxs2] - x1[idxs1], y2[idxs2] - y1[idxs1])
    dm = m2[idxs2] - m1[idxs1]

    # Deal with duplicates
    duplicates = [item for item, count in list(Counter(idxs2).items()) if count > 1]
    if verbose > 2:
        print(( '    Found {0:d} duplicates out of {1:d} matches'.format(len(duplicates), len(dm))))
    keep = np.ones(len(idxs1), dtype=bool)
    for dd in range(len(duplicates)):
        # Index into the idxs1, idxs2 array of this duplicate.
        dups = np.where(idxs2 == duplicates[dd])[0]

        # Assume the duplicates are confused first... see if we can resolve the confusion below.
        keep[dups] = False
        best_dm = np.abs(m2[idxs2[dups]] - m1[idxs1[dups]]).argmin()
        best_dr = np.hypot(x2[idxs2[dups]] - x1[idxs1[dups]], y2[idxs2[dups]] - y1[idxs1[dups]]).argmin()

        # If there is a clearly preferred match (closest in distance and brightness), then
        # keep it and dump the other duplicates. Otherwise, drop the match as confused.
        if best_dm == best_dr:
            keep[dups[best_dm]] = True
        elif use_names:
            j_dup = duplicates[dd]
            i_dup = idxs1[dups]
            same = (names1[i_dup] == names2[j_dup]) & \
                is_named(names1[i_dup], name_exclude) & \
                (np.hypot(x2[j_dup] - x1[i_dup], y2[j_dup] - y1[i_dup]) <= name_dr_tol)
            if same.sum() == 1:
                keep[dups[same]] = True
            elif verbose > 3:
                print('    confused, dropping star at', x2[j_dup], y2[j_dup])
        elif verbose > 3:
            print('    confused, dropping star at',x2[idxs2[dups]][0],y2[idxs2[dups]][0])

    # Clean up the duplicates
    idxs1 = idxs1[keep]
    idxs2 = idxs2[keep]
    dr = dr[keep]
    dm = dm[keep]

    # Status: stars with a candidate that kept no match are ambiguous.
    if return_status:
        has_candidate = candidate_mask(x1, y1, m1, x2, y2, m2, i2_match, dm_tol)
        return idxs1, idxs2, dr, dm, match_status(len(x1), idxs1, has_candidate)

    return idxs1, idxs2, dr, dm

def calc_triangles_vmax_angle(x, y):
    idx = np.arange(len(x), dtype=np.int16)

    # Option 1 -- this takes 0.217 seconds for 50 objects
    # t1 = time.time()
    # combo_iter1 = itertools.combinations(idx1, 3)
    # combo_idx1_1 = np.array(list(combo_iter1), dtype=np.int16)
    # t2 = time.time()
    # print( 'Finished Option 1: ', t2 - t1)
    # print( combo_idx1_1.shape)
    # print( combo_idx1_1)

    # Option 2 -- this takes 0.016 seconds for 50 objects
    combo_iter = itertools.combinations(idx, 3)
    combo_dt = np.dtype('i2,i2,i2')
    combo_idx_tmp = np.fromiter(combo_iter, dtype=combo_dt)
    combo_idx = combo_idx_tmp.view(np.int16).reshape(-1, 3)

    ii0 = combo_idx[:,0]
    ii1 = combo_idx[:,1]
    ii2 = combo_idx[:,2]

    dxab = x[ii1] - x[ii0]
    dyab = y[ii1] - y[ii0]
    dxac = x[ii2] - x[ii0]
    dyac = y[ii2] - y[ii0]

    dab = np.hypot(dxab, dyab)
    dac = np.hypot(dxac, dyac)

    dmax = np.max([dab, dac], axis=0)
    dmin = np.min([dab, dac], axis=0)

    vmax = dmin ** 2 / dmax ** 2
    vmax[dab < dac] *= -1

    vdprod = dxab * dxac + dyab * dyac
    vcprod = dxab * dyac - dyab * dxac

    angle = np.degrees( np.arctan2( vdprod, vcprod) )
    angle[angle < 0] += 360.0
    angle[angle > 360] -= 360.0

    return combo_idx, vmax, angle

def add_votes(votes, match1, match2):
    # Construct a histogram of how often a bin is matched... then add the delta
    flat_idx = np.ravel_multi_index((match1, match2), dims=votes.shape)

    # extract the unique indices and their position
    unique_idx, idx_idx = np.unique(flat_idx, return_inverse=True)

    # aggregate the repeated indices
    deltas = np.bincount(idx_idx)

    # Sum them to the array
    votes.flat[unique_idx] += deltas

    return
