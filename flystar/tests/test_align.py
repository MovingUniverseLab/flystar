import pytest
import flystar
import copy
import numpy as np
from astropy.table import Table
from flystar import align, starlists, transforms, motion_model

test_data_path = f'{flystar.__path__[0]}/tests/test_data'

def test_MosaicSelfRef():
    """
    Cross-match and align 4 starlists using the OO version of mosaic lists.
    """
    list_files = [f'{test_data_path}/{f}' for f in ['A.lis', 'B.lis', 'C.lis', 'D.lis']]
    lists = [starlists.StarList.from_lis_file(lf) for lf in list_files]

    ##########
    # Test instantiation and basic fitting.
    ##########
    msc = align.MosaicSelfRef(lists, ref_index=0,
                              dr_tol=[3, 3], dm_tol=[1, 1],
                              trans_class=transforms.PolyTransform,
                              verbose=False,
                              trans_args={'order': 2})

    msc.fit()

    # Check some of the output quantities on the final table.
    assert 'x0' in msc.ref_table.colnames
    assert 'x0_err' in msc.ref_table.colnames
    assert 'y0' in msc.ref_table.colnames
    assert 'y0_err' in msc.ref_table.colnames
    assert 'm0' in msc.ref_table.colnames
    assert 'm0_err' in msc.ref_table.colnames
    assert 'use_in_trans' in msc.ref_table.colnames
    assert 'used_in_trans' in msc.ref_table.colnames
    assert 'ref_orig' in msc.ref_table.colnames

    assert msc.ref_table['use_in_trans'].shape == msc.ref_table['x0'].shape
    assert msc.ref_table['used_in_trans'].shape == msc.ref_table['x'].shape

    # Check that we have some matched stars... should be at least 35 stars
    # that are detected in all 4 starlists.
    idx = np.where(msc.ref_table['n_detect'] == 4)[0]
    assert len(idx) > 35

    # Check that the transformation error isn't too big
    valid_err = np.isfinite(msc.ref_table['x0_err']) & np.isfinite(msc.ref_table['y0_err']) & np.isfinite(msc.ref_table['m0_err'])
    assert (msc.ref_table['x0_err'][valid_err] < 3.0).all() # less than 1 pix
    assert (msc.ref_table['y0_err'][valid_err] < 3.0).all()
    assert (msc.ref_table['m0_err'][valid_err] < 1.5).all() # less than 0.5 mag
    # Check that the transformation lists aren't too wacky
    for ii in range(4):
        np.testing.assert_allclose(msc.trans_list[ii].px.c1_0, 1.0, rtol=1e-2)
        np.testing.assert_allclose(msc.trans_list[ii].py.c0_1, 1.0, rtol=1e-2)
    # We didn't do any velocity fitting, so make sure nothing got created.
    assert 'vx' not in msc.ref_table.colnames
    assert 'vy' not in msc.ref_table.colnames
    assert 'vx_err' not in msc.ref_table.colnames
    assert 'vy_err' not in msc.ref_table.colnames

    return


@pytest.mark.parametrize('ref_index', [1, 3])
def test_MosaicSelfRef_nonzero_ref_index(ref_index):
    """
    A non-zero ref_index runs and matches moving that list to the front.

    Parameters
    ----------
    ref_index : int
        Which of the four test lists (A, B, C, D) sets the reference frame.

    Returns
    -------
    None

    Notes
    -----
    ref_index > 0 used to crash on the first table update with
    "IndexError: index k is out of bounds for axis 1 with size k": the
    reference list was skipped when growing the per-list columns. Once that
    was fixed, the reference list was still matched in index order, so its
    own measurements only reached the aggregates after the lists before it
    had already moved the frame. Both runs below must now agree exactly,
    with the per-list columns in each run's own input order.
    """
    list_files = [f'{test_data_path}/{f}' for f in ['A.lis', 'B.lis', 'C.lis', 'D.lis']]
    lists = [starlists.StarList.from_lis_file(lf) for lf in list_files]
    n_lists = len(lists)

    # Same lists with the reference moved to the front.
    order = [ref_index] + [ii for ii in range(n_lists) if ii != ref_index]
    lists_front = [lists[ii] for ii in order]

    # Same settings for both runs; only the list order and ref_index differ.
    kwargs = dict(dr_tol=[3, 3], dm_tol=[1, 1],
                  trans_class=transforms.PolyTransform,
                  verbose=False, trans_args={'order': 2})

    msc = align.MosaicSelfRef(lists, ref_index=ref_index, **kwargs)
    msc.fit()

    msc_front = align.MosaicSelfRef(lists_front, ref_index=0, **kwargs)
    msc_front.fit()

    tab = msc.ref_table
    tab_front = msc_front.ref_table

    # One column per input list, recorded as the reference.
    assert tab['x'].shape == (len(tab), n_lists)
    assert tab.meta['ref_list'] == ref_index

    # Same stars, same aggregate positions and magnitudes.
    assert len(tab) == len(tab_front)
    for col in ['x0', 'y0', 'm0']:
        np.testing.assert_allclose(tab[col], tab_front[col], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(tab['n_detect'], tab_front['n_detect'])

    # Column ii of tab is list ii; in tab_front that list is at order.index(ii).
    for ii in range(n_lists):
        jj = order.index(ii)
        np.testing.assert_allclose(tab['x'][:, ii], tab_front['x'][:, jj],
                                   rtol=0, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(msc.trans_list[ii].px.parameters,
                                   msc_front.trans_list[jj].px.parameters,
                                   rtol=0, atol=1e-8)

    # The reference list maps onto itself.
    np.testing.assert_allclose(msc.trans_list[ref_index].px.c1_0, 1.0, rtol=1e-3)
    np.testing.assert_allclose(msc.trans_list[ref_index].px.c0_0, 0.0, atol=0.5)

    return None


def test_MosaicSelfRef_vel_tconst():
    """
    Cross-match and align 4 starlists using the OO version of mosaic lists.
    The 4 lists are all taken at the same time (so 0 velocities should result).

    """
    list_files = [f'{test_data_path}/{f}' for f in ['A.lis', 'B.lis', 'C.lis', 'D.lis']]
    lists = [starlists.StarList.from_lis_file(lf) for lf in list_files]

    ##########
    # Test instantiation and basic fitting.
    # Note these star lists are ALL at the same date.
    ##########
    msc = align.MosaicSelfRef(lists, ref_index=0,
                              dr_tol=[3, 3], dm_tol=[1, 1],
                              trans_class=transforms.PolyTransform,
                              trans_args={'order': 2},
                              motion_models=['Empty', 'Fixed', 'Linear'],
                              verbose=False)

    msc.fit()

    # Check some of the output quantities on the final table.
    assert 'x0' in msc.ref_table.colnames
    assert 'x0_err' in msc.ref_table.colnames
    assert 'y0' in msc.ref_table.colnames
    assert 'y0_err' in msc.ref_table.colnames
    assert 'm0' in msc.ref_table.colnames
    assert 'm0_err' in msc.ref_table.colnames
    assert 't0' in msc.ref_table.colnames

    # Check that we have some matched stars... should be at least 35 stars
    # that are detected in all 4 starlists.
    idx = np.where(msc.ref_table['n_detect'] == 4)[0]
    assert len(idx) > 35

    # Check that the transformation error isn't too big
    valid_err = np.isfinite(msc.ref_table['x0_err']) & np.isfinite(msc.ref_table['y0_err']) & np.isfinite(msc.ref_table['m0_err'])
    assert (msc.ref_table['x0_err'][valid_err] < 3.0).all() # less than 1 pix
    assert (msc.ref_table['y0_err'][valid_err] < 3.0).all()
    # A star detected in only 1 epoch now correctly gets a finite m0_err
    # from that single epoch's own 'me' (weighted average of 1 point)
    # instead of being silently excluded via an inf from the unweighted
    # fallback -- so its (legitimately large, single-detection) uncertainty
    # is included here rather than skipped by the isfinite() filter above.
    assert (msc.ref_table['m0_err'][valid_err] < 1.5).all()

    # Check that the transformation lists aren't too wacky
    for ii in range(4):
        np.testing.assert_allclose(msc.trans_list[ii].px.c1_0, 1.0, rtol=1e-2)
        np.testing.assert_allclose(msc.trans_list[ii].py.c0_1, 1.0, rtol=1e-2)
    return

def test_MosaicSelfRef_vel():
    """
    Cross-match and align 4 starlists using the OO version of mosaic lists.
    """
    list_files = [f'{test_data_path}/{f}' for f in ['A.lis', 'B.lis', 'C.lis', 'D.lis']]
    lists = [starlists.StarList.from_lis_file(lf) for lf in list_files]

    # Modify the times so that we get velocities out.
    lists[0].meta['list_times'] = 2001.4
    lists[0]['t'] = 2001.4

    lists[1].meta['list_times'] = 2002.4
    lists[1]['t'] = 2002.4

    lists[2].meta['list_times'] = 2003.4
    lists[2]['t'] = 2003.4

    lists[3].meta['list_times'] = 2004.4
    lists[3]['t'] = 2004.4


    ##########
    # Test instantiation and basic fitting.
    ##########
    msc = align.MosaicSelfRef(lists, ref_index=0,
                              dr_tol=[5, 3, 3], dm_tol=[1, 1, 0.5], outlier_tol=None, briteN=30,
                              trans_class=transforms.PolyTransform,
                              trans_args={'order': 2}, motion_models=['Empty', 'Fixed', 'Linear'],
                              verbose=False)

    msc.fit()

    # Check some of the output quantities on the final table.
    assert 'x0' in msc.ref_table.colnames
    assert 'x0_err' in msc.ref_table.colnames
    assert 'y0' in msc.ref_table.colnames
    assert 'y0_err' in msc.ref_table.colnames
    assert 'm0' in msc.ref_table.colnames
    assert 'm0_err' in msc.ref_table.colnames
    assert 'vx' in msc.ref_table.colnames
    assert 'vx_err' in msc.ref_table.colnames
    assert 'vy' in msc.ref_table.colnames
    assert 'vy_err' in msc.ref_table.colnames
    assert 't0' in msc.ref_table.colnames

    # Check that we have some matched stars... should be at least 35 stars
    # that are detected in all 4 starlists.
    idx = np.where(msc.ref_table['n_detect'] == 4)[0]
    assert len(idx) >= 35, f"Expected at least 35 stars detected in all 4 starlists, but only found {len(idx)}"

    # Check that the transformation error isn't too big
    valid_err = np.isfinite(msc.ref_table['x0_err']) & np.isfinite(msc.ref_table['y0_err']) & np.isfinite(msc.ref_table['m0_err'])
    assert (msc.ref_table['x0_err'][valid_err] < 3.0).all() # less than 1 pix
    assert (msc.ref_table['y0_err'][valid_err] < 3.0).all()
    # A star detected in only 1 epoch now correctly gets a finite m0_err
    # from that single epoch's own 'me' (weighted average of 1 point)
    # instead of being silently excluded via an inf from the unweighted
    # fallback -- so its (legitimately large, single-detection) uncertainty
    # is included here rather than skipped by the isfinite() filter above.
    assert (msc.ref_table['m0_err'][valid_err] < 1.5).all()

    # Check that the transformation lists aren't too wacky
    for ii in range(4):
        np.testing.assert_allclose(msc.trans_list[ii].px.c1_0, 1.0, rtol=2e-2)
        np.testing.assert_allclose(msc.trans_list[ii].py.c0_1, 1.0, rtol=2e-2)

    return

def test_MosaicToRef(tmp_path):
    make_fake_starlists_poly1(tmp_path, seed=42)

    ref_file = f'{tmp_path}/random_ref.fits'
    list_files = [f'{tmp_path}/random_{i}.fits' for i in range(8)]

    ref_list = Table.read(ref_file)

    # Switch our list to a "increasing to the West" list.
    ref_list['x0'] *= -1.0

    lists = [starlists.StarList.read(lf) for lf in list_files]

    msc = align.MosaicToRef(ref_list, lists,
                              dr_tol=[0.2, 0.1], dm_tol=[1, 0.5],
                              trans_class=transforms.PolyTransform,
                              trans_args={'order': 2}, motion_models=['Empty', 'Fixed'],
                              update_ref_orig=False, verbose=False)

    msc.fit()

    # Check our status columns
    assert 'use_in_trans' in msc.ref_table.colnames
    assert 'used_in_trans' in msc.ref_table.colnames
    assert 'ref_orig' in msc.ref_table.colnames
    assert msc.ref_table['use_in_trans'].shape == msc.ref_table['x0'].shape
    assert msc.ref_table['used_in_trans'].shape == msc.ref_table['x'].shape

    # The velocities should be almost the same as the input
    # velocities since update_ref_orig == False.
    np.testing.assert_allclose(msc.ref_table['x0'], ref_list['x0'], rtol=1e-5)
    np.testing.assert_allclose(msc.ref_table['y0'], ref_list['y0'], rtol=1e-5)

    ##########
    # Align and let velocities be free.
    ##########
    msc.update_ref_orig = 'periter'
    msc.fit()

    # The velocities should be almost the same (but not as close as before)
    # as the input velocities since update_ref == False.
    np.testing.assert_allclose(msc.ref_table['x0'], ref_list['x0'], rtol=1e-1)
    np.testing.assert_allclose(msc.ref_table['y0'], ref_list['y0'], rtol=1e-1)

    # Also double check that they aren't exactly the same for the reference stars.
    assert np.not_equal(msc.ref_table['x0'], ref_list['x0']).all()
    assert np.not_equal(msc.ref_table['y0'], ref_list['y0']).all()

    return

def test_MosaicToRef_p0_vel(tmp_path):
    make_fake_starlists_poly0_vel(tmp_path, seed=42)

    ref_file = f'{tmp_path}/random_vel_ref.fits'
    list_files = [f'{tmp_path}/random_vel_p0_{i}.fits' for i in range(4)]

    ref_list = Table.read(ref_file)

    # Convert velocities to arcsec/yr
    ref_list['vx'] *= 1e-3
    ref_list['vy'] *= 1e-3
    ref_list['vx_err'] *= 1e-3
    ref_list['vy_err'] *= 1e-3

    # Switch our list to a "increasing to the West" list.
    ref_list['x0'] *= -1.0
    ref_list['vx'] *= -1.0

    lists = [starlists.StarList.read(lf) for lf in list_files]

    msc = align.MosaicToRef(ref_list, lists,
                              dr_tol=[0.2, 0.1], dm_tol=[1, 0.5],
                              outlier_tol=[None, None],
                              trans_class=transforms.PolyTransform,
                              trans_args={'order': 1}, motion_models=['Empty', 'Fixed', 'Linear'],
                              update_ref_orig=False, verbose=False)
    msc.fit()

    # Check our status columns
    assert 'use_in_trans' in msc.ref_table.colnames
    assert 'used_in_trans' in msc.ref_table.colnames
    assert 'ref_orig' in msc.ref_table.colnames
    assert msc.ref_table['use_in_trans'].shape == msc.ref_table['x0'].shape
    assert msc.ref_table['used_in_trans'].shape == msc.ref_table['x'].shape

    # The velocities should be almost the same as the input
    # velocities since update_ref_orig == False.
    assert (msc.ref_table['name']==ref_list['name']).all()
    np.testing.assert_allclose(msc.ref_table['vx'], ref_list['vx'], rtol=1e-5)
    np.testing.assert_allclose(msc.ref_table['vy'], ref_list['vy'], rtol=1e-5)

    ##########
    # Align and let velocities be free.
    ##########
    msc.update_ref_orig = 'periter'
    msc.fit()

    # The velocities should be almost the same (but not as close as before)
    # as the input velocities since update_ref == True.
    assert (msc.ref_table['name']==ref_list['name']).all()
    np.testing.assert_allclose(msc.ref_table['vx'], ref_list['vx'], rtol=1e-1, atol=3e-4)
    np.testing.assert_allclose(msc.ref_table['vy'], ref_list['vy'], rtol=1e-1, atol=3e-4)

    # Also double check that they aren't exactly the same for the reference stars.
    assert np.not_equal(msc.ref_table['vx'], ref_list['vx']).any()

    return

def test_MosaicToRef_vel(tmp_path):
    make_fake_starlists_poly1_vel(tmp_path, seed=42)

    ref_file = f'{tmp_path}/random_vel_ref.fits'
    list_files = [f'{tmp_path}/random_vel_{i}.fits' for i in range(4)]

    ref_list = Table.read(ref_file)

    # Convert velocities to arcsec/yr
    ref_list['vx'] *= 1e-3
    ref_list['vy'] *= 1e-3
    ref_list['vx_err'] *= 1e-3
    ref_list['vy_err'] *= 1e-3

    # Switch our list to a "increasing to the West" list.
    ref_list['x0'] *= -1.0
    ref_list['vx'] *= -1.0

    lists = [starlists.StarList.read(lf) for lf in list_files]

    msc = align.MosaicToRef(ref_list, lists,
                              dr_tol=[0.2, 0.1], dm_tol=[1, 0.5],
                              outlier_tol=[None, None],
                              trans_class=transforms.PolyTransform,
                              trans_args={'order': 1}, motion_models=['Empty', 'Fixed', 'Linear'],
                              update_ref_orig=False, verbose=False)
    msc.fit()

    # Check our status columns
    assert 'use_in_trans' in msc.ref_table.colnames
    assert 'used_in_trans' in msc.ref_table.colnames
    assert 'ref_orig' in msc.ref_table.colnames
    assert msc.ref_table['use_in_trans'].shape == msc.ref_table['x0'].shape
    assert msc.ref_table['used_in_trans'].shape == msc.ref_table['x'].shape

    # The velocities should be almost the same as the input
    # velocities since update_ref_orig == False.
    assert (msc.ref_table['name']==ref_list['name']).all()
    np.testing.assert_allclose(msc.ref_table['vx'], ref_list['vx'], rtol=1e-5)
    np.testing.assert_allclose(msc.ref_table['vy'], ref_list['vy'], rtol=1e-5)

    ##########
    # Align and let velocities be free.
    ##########
    msc.update_ref_orig = 'periter'
    msc.fit()

    # The velocities should be almost the same (but not as close as before)
    # as the input velocities since update_ref == True.
    assert (msc.ref_table['name']==ref_list['name']).all()
    np.testing.assert_allclose(msc.ref_table['vx'], ref_list['vx'], rtol=1e-1, atol=3e-4)
    np.testing.assert_allclose(msc.ref_table['vy'], ref_list['vy'], rtol=1e-1, atol=3e-4)

    # Also double check that they aren't exactly the same for the reference stars.
    assert np.not_equal(msc.ref_table['vx'], ref_list['vx']).any()

    return

def test_MosaicToRef_acc(tmp_path):
    make_fake_starlists_poly1_acc(tmp_path, seed=42)

    ref_file = f'{tmp_path}/random_acc_ref.fits'
    list_files = [f'{tmp_path}/random_acc_{i}.fits' for i in range(8)]

    ref_list = Table.read(ref_file)

    # Convert velocities to arcsec/yr
    ref_list['vx0'] *= 1e-3
    ref_list['vy0'] *= 1e-3
    ref_list['vx0_err'] *= 1e-3
    ref_list['vy0_err'] *= 1e-3

    # Convert accelerations to arcsec/yr**2
    ref_list['ax'] *= 1e-3
    ref_list['ay'] *= 1e-3
    ref_list['ax_err'] *= 1e-3
    ref_list['ay_err'] *= 1e-3

    # Switch our list to a "increasing to the West" list.
    ref_list['x0'] *= -1.0
    ref_list['vx0'] *= -1.0
    ref_list['ax'] *= -1.0

    lists = [starlists.StarList.read(lf) for lf in list_files]

    msc = align.MosaicToRef(ref_list, lists,
                              dr_tol=[0.4, 0.2], dm_tol=[1, 0.5],
                              trans_class=transforms.PolyTransform,
                              trans_args={'order': 2},
                              motion_models=['Acceleration'],
                              update_ref_orig=False, verbose=False)

    msc.fit()

    # Check our status columns
    assert 'use_in_trans' in msc.ref_table.colnames
    assert 'used_in_trans' in msc.ref_table.colnames
    assert 'ref_orig' in msc.ref_table.colnames
    assert msc.ref_table['use_in_trans'].shape == msc.ref_table['x0'].shape
    assert msc.ref_table['used_in_trans'].shape == msc.ref_table['x'].shape

    # The velocities should be almost the same as the input
    # velocities since update_ref_orig == False.
    i_orig, i_fit = [],[]
    for i,star in enumerate(ref_list["name"]):
        if star in msc.ref_table["name"]:
            i_fit.append(np.where(msc.ref_table["name"]==star)[0][0])
            i_orig.append(i)
    np.testing.assert_allclose(msc.ref_table['ax'][i_fit], ref_list['ax'][i_orig], rtol=1e-5)
    np.testing.assert_allclose(msc.ref_table['ay'][i_fit], ref_list['ay'][i_orig], rtol=1e-5)

    ##########
    # Align and let velocities be free.
    ##########
    msc.update_ref_orig = 'periter'
    msc.fit()

    # The velocities should be almost the same (but not as close as before)
    # as the input velocities since update_ref == False.
    i_orig, i_fit = [],[]
    for i,star in enumerate(ref_list["name"]):
        if star in msc.ref_table["name"]:
            ix_fit = np.where(msc.ref_table["name"]==star)[0][0]
            if ~np.isnan(msc.ref_table['ax'][ix_fit]):
                i_orig.append(i)
                i_fit.append(ix_fit)
    # Accelerations all too small, rtol doesn't work well here. atol is
    # loosened slightly beyond the fit noise floor (individual ax_err/ay_err
    # are themselves ~2-3e-4 for the most weakly-constrained stars) since
    # correctly weighting the magnitude combination by 'me' (rather than the
    # previous unweighted average) nudges the mag-based transform fit enough
    # to shift the most marginal star's acceleration by a comparable amount.
    atol = 6e-4
    np.testing.assert_allclose(msc.ref_table['ax'][i_fit], ref_list['ax'][i_orig], atol=atol)
    np.testing.assert_allclose(msc.ref_table['ay'][i_fit], ref_list['ay'][i_orig], atol=atol)

    # Also double check that they aren't exactly the same for the reference stars.
    assert np.any(np.not_equal(msc.ref_table['ax'][i_fit], ref_list['ax'][i_orig]))
    return

def test_MosaicToRef_hst_me():
    """
    Test Casey's issue with 'me' not getting propogated
    from the input starlists to the output table.

    Use data from MB10-364 microlensing target for the test.
    """
    # Target RA and Dec (MOA data download)
    # ra = '17:57:05.401'
    # dec = '-34:27:05.01'

    # Load up a Gaia catalog (queried around the RA/Dec above)
    my_gaia = Table.read(f'{test_data_path}/mb10364_data/my_gaia.fits')
    my_gaia['me'] = 0.01

    my_gaia.rename_columns(
        ['x0e', 'y0e', 'vxe', 'vye'],
        ['x0_err', 'y0_err', 'vx_err', 'vy_err']
    )
    # Gather the list of starlists. For first pass, don't modify the starlists.
    # Loop through the observations and read them in, in prep for alignment with Gaia
    epochs = [2011.83, 2012.73, 2013.81]
    starlist_names = [f'{test_data_path}/mb10364_data/2011_10_31_F606W_MATCHUP_XYMEEE_final.calib',
                      f'{test_data_path}/mb10364_data/2012_09_25_F606W_MATCHUP_XYMEEE_final.calib',
                      f'{test_data_path}/mb10364_data/2013_10_24_F606W_MATCHUP_XYMEEE_final.calib']

    list_of_starlists = []

    # Just using the F606W filters first.
    for ee in range(len(starlist_names)):
        lis = starlists.StarList.from_lis_file(starlist_names[ee])

        # # Add additive error term. MAYBE YOU DON'T NEED THIS
        # lis['xe'] = np.hypot(lis['xe'], 0.01)  # Adding 0.01 pix (0.1 mas) in quadrature.
        # lis['ye'] = np.hypot(lis['ye'], 0.01)

        lis['t'] = epochs[ee]

        # Lets dump the faint stars.
        idx = np.where(lis['m'] < 20.0)[0]
        lis = lis[idx]

        list_of_starlists.append(lis)

    msc = align.MosaicToRef(
        my_gaia, list_of_starlists,
        dr_tol=[0.1], dm_tol=[5],
        outlier_tol=[None], mag_lim=[13, 21],
        trans_class=transforms.PolyTransform,
        trans_args=[{'order': 1}],
        motion_models=['Empty', 'Fixed'],
        use_ref_new=False,
        update_ref_orig=False,
        mag_trans=False,
        trans_weights='both,std',
        init_guess_mode='miracle',
        # save_path=f'{test_data_path}/mb10364_data/test_MosaicToRef_hst_me.pkl',
        verbose=False
    )
    msc.fit()

    assert 'me' in msc.ref_table.colnames
    return

def test_bootstrap():
    """
    Test to make sure calc_bootstrap_error() call is working
    properly (e.g., only called when user calls calc_bootstrap_error,
    n_boot param for calc_bootstrap_error only, boot_epochs_min working,
    etc.)
    """
    # Read in starlists for MosaicToRef
    ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
    list1 = Table.read(f'{test_data_path}/E.lis', format='ascii')
    list2 = Table.read(f'{test_data_path}/F.lis', format='ascii')

    list1 = starlists.StarList.from_table(list1)
    list2 = starlists.StarList.from_table(list2)

    # Set parameters for alignment
    transModel = transforms.PolyTransform
    trans_args = {'order':2}
    dr_tol = 0.08
    dm_tol = 99
    outlier_tol = None
    mag_lim = None
    ref_mag_lim = None
    trans_weights = 'both,var'
    mag_trans = False

    n_boot = 15
    boot_epochs_min=-1

    # Run FLYSTAR, no bootstraps yet!
    match1 = align.MosaicToRef(ref, [list1, list2], dr_tol=dr_tol,
                                  dm_tol=dm_tol, outlier_tol=outlier_tol,
                                  trans_class=transModel,
                                  trans_args=trans_args,
                                  mag_trans=mag_trans,
                                  mag_lim=mag_lim,
                                  ref_mag_lim=ref_mag_lim,
                                  trans_weights=trans_weights,
                                  motion_models=['Linear'],
                                  use_ref_new=False,
                                  update_ref_orig=False,
                                  init_guess_mode='name',
                                  verbose=False)
    match1.fit()

    # Make sure no bootstrap columns exist
    assert 'xe_boot' not in match1.ref_table.keys()
    assert 'ye_boot' not in match1.ref_table.keys()
    assert 'vxe_boot' not in match1.ref_table.keys()
    assert 'vye_boot' not in match1.ref_table.keys()

    # Run bootstrap: no boot_epochs_min
    match1.calc_bootstrap_errors(n_boot=n_boot, boot_epochs_min=boot_epochs_min, seed=42)
    # Make sure columns exist, and none of them are nan values
    assert np.sum(np.isnan(match1.ref_table['xe_boot'])) == 0
    assert np.sum(np.isnan(match1.ref_table['ye_boot'])) == 0
    assert np.sum(np.isnan(match1.ref_table['vx_err_boot'])) == 0
    assert np.sum(np.isnan(match1.ref_table['vy_err_boot'])) == 0

    # Test 2: make sure boot_epochs_min is working
    # Eliminate some rows to list2, so some stars are only in 1 epoch.
    # Rerun align. Some stars should only be detected in 1 epoch
    list3 = list2[0:60]

    match2 = align.MosaicToRef(ref, [list1, list3], dr_tol=dr_tol,
                                  dm_tol=dm_tol, outlier_tol=outlier_tol,
                                  trans_class=transModel,
                                  trans_args=trans_args,
                                  mag_trans=mag_trans,
                                  mag_lim=mag_lim,
                                  ref_mag_lim=ref_mag_lim,
                                  trans_weights=trans_weights,
                                  motion_models=['Linear'],
                                  use_ref_new=False,
                                  update_ref_orig=False,
                                  init_guess_mode='name',
                                  verbose=False)
    match2.fit()

    # Now run_calc_bootstrap_error, with boot_epochs_min engaged
    boot_epochs_min2 = 2
    match2.calc_bootstrap_errors(n_boot=n_boot, boot_epochs_min=boot_epochs_min2, seed=42)

    # Make sure boot_epochs_min cut worked as intended
    out = match2.ref_table
    bad = np.where( (out['n_detect'] == 1) & (out['use_in_trans'] == False) )
    good = np.where(out['n_detect'] == 2)

    # Some stars must exist in both "good" and "bad" criteria,
    # otherwise this test isn't as useful as intended.
    assert len(bad[0]) > 0
    assert len(good[0]) > 0

    # For "good" stars: all bootstrap vals should be present
    assert np.sum(~np.isfinite(out['xe_boot'][good])) == 0
    assert np.sum(~np.isfinite(out['ye_boot'][good])) == 0
    assert np.sum(~np.isfinite(out['vx_err_boot'][good])) == 0
    assert np.sum(~np.isfinite(out['vy_err_boot'][good])) == 0

    # For "bad" stars, all bootstrap vals should be nans
    assert np.sum(np.isfinite(out['xe_boot'][bad])) == 0
    assert np.sum(np.isfinite(out['ye_boot'][bad])) == 0
    assert np.sum(np.isfinite(out['vx_err_boot'][bad])) == 0
    assert np.sum(np.isfinite(out['vy_err_boot'][bad])) == 0

    return

def test_bootstrap_errors_far_from_origin():
    """
    Bootstrap errors do not depend on where the reference frame's origin is.

    calc_bootstrap_errors used to sum the raw transformed positions and their
    squares, so the variance was the small difference of two large sums: with
    the field 10^4 units from the origin, rounding turned some errors into 0
    or NaN. Summing the differences from the first iteration avoids that.
    """
    def run(shift):
        ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
        ref['x'] += shift
        ref['y'] += shift
        lists = [starlists.StarList.from_table(Table.read(f'{test_data_path}/{name}.lis', format='ascii'))
                 for name in ('E', 'F')]
        msc = align.MosaicToRef(ref, lists, dr_tol=0.08, dm_tol=99, trans_class=transforms.PolyTransform,
                                trans_args={'order': 2}, mag_trans=False, trans_weights='both,var',
                                motion_models=['Linear'], use_ref_new=False, update_ref_orig=False,
                                init_guess_mode='name', verbose=False)
        msc.fit()
        msc.calc_bootstrap_errors(n_boot=15, seed=42, verbose=False)
        return msc.ref_table

    near, far = run(0.0), run(1e4)
    for col in ('xe_boot', 'ye_boot', 'x0_err_boot', 'y0_err_boot'):
        a, b = np.asarray(far[col], dtype=float), np.asarray(near[col], dtype=float)
        ok = np.isfinite(b)
        assert np.all(np.isfinite(a[ok])) and np.all(a[ok] > 0), col
        np.testing.assert_allclose(a[ok], b[ok], rtol=1e-3, err_msg=col)

    return

@pytest.mark.parametrize('calc_vel', [False, True])
def test_bootstrap_does_not_depend_on_processes(calc_vel):
    """The same seed gives identical bootstrap errors whatever processes is."""
    ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
    lists = [starlists.StarList.from_table(Table.read(f'{test_data_path}/{name}.lis', format='ascii'))
             for name in ('E', 'F')]
    msc = align.MosaicToRef(ref, lists, dr_tol=0.08, dm_tol=99, trans_class=transforms.PolyTransform,
                            trans_args={'order': 2}, mag_trans=False, trans_weights='both,var',
                            motion_models=['Linear'], use_ref_new=False, update_ref_orig=False,
                            init_guess_mode='name', verbose=False)
    msc.fit()

    tables = []
    for processes in (1, 3):
        m = copy.deepcopy(msc)
        m.calc_bootstrap_errors(n_boot=10, seed=42, calc_vel_in_bootstrap=calc_vel, processes=processes, verbose=False)
        tables.append(m.ref_table)
    cols = [c for c in tables[0].colnames if c.endswith('_boot')]
    assert 'xe_boot' in cols and np.any(np.asarray(tables[0]['xe_boot']) > 0)
    for col in cols:
        np.testing.assert_array_equal(np.asarray(tables[0][col]), np.asarray(tables[1][col]), err_msg=col)

    with pytest.raises(ValueError, match='processes'):
        msc.calc_bootstrap_errors(n_boot=2, processes=0, verbose=False)

    return


@pytest.mark.parametrize('boot_epochs_min', [-1, 2])
def test_bootstrap_with_fixed_t0(boot_epochs_min):
    """
    The velocity bootstrap runs when the fit fixed t0 itself.

    calc_bootstrap_errors left its fixed-parameter dict unset when
    fixed_params_dict already held 't0', and failed with UnboundLocalError.
    Each draw holds t0 at the star's output t0, which differs by star here:
    reference stars keep the reference list's t0.
    """
    ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
    lists = [starlists.StarList.from_table(Table.read(f'{test_data_path}/{name}.lis', format='ascii'))
             for name in ('E', 'F')]
    msc = align.MosaicToRef(ref, lists, dr_tol=0.08, dm_tol=99,
                            trans_class=transforms.PolyTransform, trans_args={'order': 2},
                            mag_trans=False, trans_weights='both,var',
                            motion_models=['Linear'], use_ref_new=False,
                            update_ref_orig=False, init_guess_mode='name',
                            fixed_params_dict={'t0': 2015.0}, verbose=False)
    msc.fit()
    t0_before = np.array(msc.ref_table['t0'])

    # Runs, fills the velocity errors, and leaves the run's dict alone.
    msc.calc_bootstrap_errors(n_boot=5, seed=42, boot_epochs_min=boot_epochs_min,
                              verbose=False)
    tab = msc.ref_table
    assert msc.fixed_params_dict == {'t0': 2015.0}
    np.testing.assert_array_equal(tab['t0'], t0_before)
    assert np.any(np.isfinite(tab['vx_err_boot']))
    assert np.any(np.isfinite(tab['x0_err_boot']))

    return None


@pytest.mark.parametrize('to_ref', [False, True])
def test_fit_freezes_gc_only_while_it_runs(to_ref):
    """
    fit() freezes the objects that exist when it starts, so the gc.collect()
    after each list skips them, and unfreezes them before it returns.
    """
    import gc

    # Record the freeze count each time the fit hands back the table.
    counts = []

    def callback(tab, it):
        counts.append(gc.get_freeze_count())
        return None

    if to_ref:
        # MosaicToRef on the test data the bootstrap test uses.
        ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
        lists = [starlists.StarList.from_table(Table.read(f'{test_data_path}/{name}.lis',
                                                          format='ascii'))
                 for name in ('E', 'F')]
        msc = align.MosaicToRef(ref, lists, dr_tol=0.08, dm_tol=99,
                                trans_class=transforms.PolyTransform,
                                trans_args={'order': 1}, mag_trans=False,
                                motion_models=['Fixed'], use_ref_new=False,
                                update_ref_orig=False, init_guess_mode='name',
                                iter_callback=callback, verbose=False)
    else:
        # MosaicSelfRef on three jittered copies of one synthetic field.
        n = 30
        rng = np.random.default_rng(4)
        x0, y0 = rng.uniform(20, 180, (2, n))
        names = [f's{i:03d}' for i in range(n)]
        lists = []
        for e in range(3):
            sl = starlists.StarList(name=names, x=x0 + rng.normal(0, .01, n),
                                    y=y0 + rng.normal(0, .01, n),
                                    m=np.full(n, 15.0), xe=np.full(n, .01),
                                    ye=np.full(n, .01), me=np.full(n, .01))
            sl.meta['list_time'] = 2020.0 + e
            lists.append(sl)
        msc = align.MosaicSelfRef(lists, dr_tol=[8.0, 8.0], dm_tol=[3, 3],
                                  outlier_tol=[None, None], motion_models=['Fixed'],
                                  init_guess_mode='name', iter_callback=callback,
                                  verbose=0)

    # Nothing is frozen before or after; everything made before the fit is
    # frozen while it runs.
    gc.unfreeze()
    msc.fit()
    assert len(counts) > 0
    assert all(c > 0 for c in counts)
    assert gc.get_freeze_count() == 0

    return None


def test_boot_fixed_params_follow_the_bootstrapped_rows():
    """Per-star fixed parameters are cut to the rows the bootstrap keeps."""
    msc = align.MosaicSelfRef.__new__(align.MosaicSelfRef)
    msc.ref_table = Table({'x': np.zeros(4)})
    msc.fixed_params_dict = {'t0': 2000.0, 'pa': np.arange(4.0),
                             'obsLocation': 'earth', 'pair': [1.0, 2.0]}
    idx_good = np.array([True, False, True, True])
    t0_arr = np.array([1.0, 2.0, 3.0])

    out = msc.boot_fixed_params(idx_good, t0_arr)

    np.testing.assert_array_equal(out['pa'], [0.0, 2.0, 3.0])
    np.testing.assert_array_equal(out['t0'], t0_arr)
    assert out['obsLocation'] == 'earth'
    assert out['pair'] == [1.0, 2.0]
    assert msc.fixed_params_dict['t0'] == 2000.0

    return None


def test_calc_vel_in_bootstrap():
    """
    Check calc_vel_in_bootstrap performance in calc_bootstrap_errors()

    Only calculate velocity bootstrap (e.g., bootstrap over epochs and
    calculating proper motions) if calc_vel_in_bootstrap=True.

    """
    import copy

    # Define match parameters
    ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
    list1 = Table.read(f'{test_data_path}/E.lis', format='ascii')
    list2 = Table.read(f'{test_data_path}/F.lis', format='ascii')

    list1 = starlists.StarList.from_table(list1)
    list2 = starlists.StarList.from_table(list2)

    # Set parameters for alignment
    transModel = transforms.PolyTransform
    trans_args = {'order':2}
    dr_tol = 0.08
    dm_tol = 99
    outlier_tol = None
    mag_lim = None
    ref_mag_lim = None
    trans_weights = 'both,var'
    mag_trans = False

    n_boot = 15
    boot_epochs_min=-1

    # Run match
    match = align.MosaicToRef(ref, [list1, list2], dr_tol=dr_tol,
                                  dm_tol=dm_tol, outlier_tol=outlier_tol,
                                  trans_class=transModel,
                                  trans_args=trans_args,
                                  mag_trans=mag_trans,
                                  mag_lim=mag_lim,
                                  ref_mag_lim=ref_mag_lim,
                                  trans_weights=trans_weights,
                                  motion_models=['Linear'],
                                  use_ref_new=False,
                                  update_ref_orig=False,
                                  init_guess_mode='name',
                                  verbose=False)
    match.fit()

    # Make 2 copies of match object: one to test
    # each case of calc_vel_in_bootstrap
    match_vel = copy.deepcopy(match)

    # Run calc_bootstrap_error function with calc_vel_in_bootstrap=True.
    # Make sure bootstrap velocity errors are calculated and valid
    n_boot = 50
    match_vel.calc_bootstrap_errors(n_boot=n_boot, calc_vel_in_bootstrap=True, seed=42)

    assert 'xe_boot' in match_vel.ref_table.keys()
    assert np.sum(np.isnan(match_vel.ref_table['xe_boot'])) == 0
    assert 'vx_err_boot' in match_vel.ref_table.keys()
    assert np.sum(np.isnan(match_vel.ref_table['vx_err_boot'])) == 0

    # Run without calc_vel_in_bootstrap, make sure velocities are NOT calculated
    match.calc_bootstrap_errors(n_boot=n_boot, calc_vel_in_bootstrap=False, seed=42)

    assert 'xe_boot' in match.ref_table.keys()
    assert np.sum(np.isnan(match.ref_table['xe_boot'])) == 0
    assert 'vx_err_boot' not in match.ref_table.keys()

    return

def test_transform_xym():
    """
    Test to make sure transforms are being done to mags only
    if mag_trans = True. This can cause subtle bugs
    otherwise
    """
    #---Align 1: self.mag_Trans = False---#
    ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
    list1 = Table.read(f'{test_data_path}/E.lis', format='ascii')
    list2 = Table.read(f'{test_data_path}/F.lis', format='ascii')

    list1 = starlists.StarList.from_table(list1)
    list2 = starlists.StarList.from_table(list2)

    # Set parameters for alignment
    transModel = transforms.PolyTransform
    trans_args = {'order':2}
    dr_tol = 0.08
    dm_tol = 99
    outlier_tol = None
    mag_lim = None
    ref_mag_lim = None
    trans_weights = 'both,var'
    n_boot = 15

    mag_trans = False

    # Run FLYSTAR, with bootstraps
    match1 = align.MosaicToRef(ref, [list1, list2], dr_tol=dr_tol,
                                  dm_tol=dm_tol, outlier_tol=outlier_tol,
                                  trans_class=transModel,
                                  trans_args=trans_args,
                                  mag_trans=mag_trans,
                                  mag_lim=mag_lim,
                                  ref_mag_lim=ref_mag_lim,
                                  trans_weights=trans_weights,
                                  motion_models=['Fixed'],
                                  use_ref_new=False,
                                  update_ref_orig=False,
                                  init_guess_mode='name',
                                  verbose=False)

    match1.fit()
    match1.calc_bootstrap_errors(n_boot=n_boot, seed=42)

    # Make sure all transformations have mag_offset = 0
    trans_list = match1.trans_list

    for ii in trans_list:
        assert ii.mag_offset == 0

    # Check that no mag transformation has been applied to m col in ref_table
    tab1 = match1.ref_table
    assert np.all(tab1['m'] == tab1['m_orig'])

    # Check me_boost == 0 or really small (should be the case
    # since we don't transform mags)
    assert np.isclose(np.max(tab1['me_boot']), 0, rtol=10**-5)

    #---Align 2: self.mag_Trans = True---#
    # Repeat, this time with mag_trans = False
    mag_trans = True
    match2 = align.MosaicToRef(ref, [list1, list2], dr_tol=dr_tol,
                                  dm_tol=dm_tol, outlier_tol=outlier_tol,
                                  trans_class=transModel,
                                  trans_args=trans_args,
                                  mag_trans=mag_trans,
                                  mag_lim=mag_lim,
                                  ref_mag_lim=ref_mag_lim,
                                  trans_weights=trans_weights,
                                  motion_models=['Fixed'],
                                  use_ref_new=False,
                                  update_ref_orig=False,
                                  init_guess_mode='name',
                                  verbose=False)

    match2.fit()
    match2.calc_bootstrap_errors(n_boot=n_boot, seed=42)


    # Make sure all transformations have correct mag offset
    trans_list2 = match2.trans_list

    for ii in trans_list2:
        assert ii.mag_offset > 20

    # Make sure final table mags have transform applied (i.e,
    tab2 = match2.ref_table
    assert np.all(tab2['m'] != tab2['m_orig'])

    # Check me_boost > 0
    assert np.min(tab2['me_boot']) > 10**-3


    return

def test_MosaicToRef_mag_bug(tmp_path):
    """
    Bug found by Tuan Do on 2020-04-12.
    """
    make_fake_starlists_poly1_vel(tmp_path, seed=42)

    ref_list = starlists.StarList.read(f'{tmp_path}/random_vel_0.fits')
    lists = [ref_list]

    msc = align.MosaicToRef(ref_list, lists,
                              mag_trans=True,
                              dr_tol=[0.2], dm_tol=[1],
                              outlier_tol=None,
                              trans_class=transforms.PolyTransform,
                              trans_args=[{'order': 1}],
                              motion_models=['Fixed'],
                              use_ref_new=False,
                              update_ref_orig=False,
                              verbose=True)

    msc.fit()

    out_tab = msc.ref_table

    # The issue is that in the initial guess with
    #   mag_trans = True
    # somehow the transformed magnitudes are nan.
    # This causes zero matches to occur.
    assert len(out_tab) == len(ref_list)

    return

def make_fake_starlists_poly1(out_dir, seed=-1):
    # If seed >=0, then set random seed to that value
    if seed >= 0:
        np.random.seed(seed=seed)

    N_stars = 200

    x0  = np.random.rand(N_stars) * 10.0     # arcsec (increasing to East)
    y0  = np.random.rand(N_stars) * 10.0     # arcsec
    x0e = np.random.randn(N_stars) * 5.0e-4  # arcsec
    y0e = np.random.randn(N_stars) * 5.0e-4  # arcsec
    m0  = (np.random.rand(N_stars) * 8) + 9  # mag
    m0e = np.random.randn(N_stars) * 0.05    # mag
    t0 = np.ones(N_stars) * 2019.5

    # Make all the errors positive
    x0e = np.abs(x0e)
    y0e = np.abs(y0e)
    m0e = np.abs(m0e)

    name = ['star_{0:03d}'.format(ii) for ii in range(N_stars)]

    # Make an StarList
    lis = starlists.StarList([name, m0, m0e, x0, x0e, y0, y0e, t0],
                             names = ('name', 'm0', 'm0_err', 'x0', 'x0_err', 'y0', 'y0_err', 't0'))

    sdx = np.argsort(m0)
    lis = lis[sdx]

    # Save original positions as reference (1st) list
    # in a StarList format (with velocities).
    lis.write(f'{out_dir}/random_ref.fits', overwrite=True)

    ##########
    # Shifts
    ##########
    # Make 4 new starlists with different shifts.
    times = [2018.5, 2019.0, 2019.5, 2020.0, 2020.5, 2021.0, 2021.5, 2022.0]
    xy_trans = [[[ 6.5, 0.99, 1e-5], [  10.1, 1e-5, 0.99]],
               [[100.3, 0.98, 1e-5], [  50.5, 9e-6, 1.001]],
               [[  0.0, 1.00,  0.0], [   0.0,  0.0, 1.0]],
               [[250.0, 0.97, 2e-5], [-250.0, 1e-5, 1.001]],
               [[ 50.0, 1.01, 1e-5], [ -31.0, 1e-5, 1.000]],
               [[ 78.0, 0.98, 0.0 ], [  45.0, 9e-6, 1.001]],
               [[-13.0, 0.99, 1e-5], [  150, 2e-5, 1.002]],
               [[ 94.0, 1.00, 9e-6], [-182.0, 0.0, 0.99]]]
    mag_trans = [0.1, 0.4, 0.0, -0.3, 0.2, 0.0, -0.1, -0.3]

    # Convert into pixels (undistorted) with the following info.
    scale = 0.01  # arcsec / pix
    shift = [1.0, 1.0]  # pix

    for ss in range(len(times)):
        dt = times[ss] - lis['t0']

        x = lis['x0']
        y = lis['y0']
        t = np.ones(N_stars) * times[ss]

        # Convert into pixels
        xp = (x / -scale) + shift[0]  # -1 from switching to increasing to West (right)
        yp = (y /  scale) + shift[1]
        xpe = lis['x0_err'] / scale
        ype = lis['y0_err'] / scale

        # Distort the positions
        trans = transforms.PolyTransform(1, xy_trans[ss][0], xy_trans[ss][1], mag_offset=mag_trans[ss])
        xd, yd = trans.evaluate(xp, yp)
        md = trans.evaluate_mag(lis['m0'])

        # Perturb with small errors (0.1 pix)
        xd += np.random.randn(N_stars) * 0.1
        yd += np.random.randn(N_stars) * 0.1
        md += np.random.randn(N_stars) * 0.02
        xde = xpe
        yde = ype
        mde = lis['m0_err']

        # Save the new list as a starlist.
        new_lis = starlists.StarList([lis['name'], md, mde, xd, xde, yd, yde, t],
                                     names=('name', 'm', 'me', 'x', 'xe', 'y', 'ye', 't'))

        new_lis.write(f'{out_dir}/random_{ss}.fits', overwrite=True)

    return (xy_trans,mag_trans)

def make_fake_starlists_poly0_vel(out_dir, seed=-1):
    # If seed >=0, then set random seed to that value
    if seed >= 0:
        np.random.seed(seed=seed)

    N_stars = 200

    x0  = np.random.rand(N_stars) * 10.0     # arcsec (increasing to East)
    y0  = np.random.rand(N_stars) * 10.0     # arcsec
    x0e = np.ones(N_stars) * 1.0e-4  # arcsec
    y0e = np.ones(N_stars) * 1.0e-4  # arcsec
    vx  = np.random.randn(N_stars) * 5.0     # mas / yr
    vy  = np.random.randn(N_stars) * 5.0     # mas / yr
    vxe = np.ones(N_stars) * 0.05    # mas / yr
    vye = np.ones(N_stars) * 0.05    # mas / yr
    m0  = (np.random.rand(N_stars) * 8) + 9  # mag
    m0e = np.random.randn(N_stars) * 0.05    # mag
    t0 = np.ones(N_stars) * 2019.5

    # Make all the errors positive
    x0e = np.abs(x0e)
    y0e = np.abs(y0e)
    m0e = np.abs(m0e)
    vxe = np.abs(vxe)
    vye = np.abs(vye)

    name = [f'star_{ii:03d}' for ii in range(N_stars)]

    # Make an StarList
    lis = starlists.StarList([name, m0, m0e, x0, x0e, y0, y0e, vx, vxe, vy, vye, t0],
                             names = ('name', 'm0', 'm0_err', 'x0', 'x0_err', 'y0', 'y0_err',
                                          'vx', 'vx_err', 'vy', 'vy_err', 't0'))

    sdx = np.argsort(m0)
    lis = lis[sdx]

    # Save original positions as reference (1st) list
    # in a StarList format (with velocities).
    lis.write(f'{out_dir}/random_vel_ref.fits', overwrite=True)

    ##########
    # Propogate to new times and distort.
    ##########
    # Make 4 new starlists with different epochs and transformations.
    times = [2018.5, 2019.0, 2019.5, 2020.0, 2020.5, 2021.0, 2021.5, 2022.0]
    xy_trans = [[[ 6.5], [  10.1]],
               [[100.3], [  50.5]],
               [[  0.0], [   0.0]],
               [[250.0], [-250.0]],
               [[ 50.0], [ -31.0]],
               [[ 78.0], [  45.0]],
               [[-13.0], [   150]],
               [[ 94.0], [-182.0]]]
    mag_trans = [0.1, 0.4, 0.0, -0.3, 0.2, 0.0, -0.1, -0.3]

    # Convert into pixels (undistorted) with the following info.
    scale = 0.01  # arcsec / pix
    shift = [1.0, 1.0]  # pix

    for ss in range(len(times)):
        dt = times[ss] - lis['t0']

        x = lis['x0'] + (lis['vx']/1e3) * dt
        y = lis['y0'] + (lis['vy']/1e3) * dt
        t = np.ones(N_stars) * times[ss]

        # Convert into pixels
        xp = (x / -scale) + shift[0]  # -1 from switching to increasing to West (right)
        yp = (y /  scale) + shift[1]
        xpe = lis['x0_err'] / scale
        ype = lis['y0_err'] / scale

        # Distort the positions
        trans = transforms.PolyTransform(0, xy_trans[ss][0], xy_trans[ss][1], mag_offset=mag_trans[ss])
        xd, yd = trans.evaluate(xp, yp)
        md = trans.evaluate_mag(lis['m0'])

        # Perturb with small errors (0.1 pix)
        xd += np.random.randn(N_stars) * xpe
        yd += np.random.randn(N_stars) * ype
        md += np.random.randn(N_stars) * 0.02
        xde = xpe
        yde = ype
        mde = lis['m0_err']

        # Save the new list as a starlist.
        new_lis = starlists.StarList([lis['name'], md, mde, xd, xde, yd, yde, t],
                                     names=('name', 'm', 'me', 'x', 'xe', 'y', 'ye', 't'))

        new_lis.write(f'{out_dir}/random_vel_p0_{ss}.fits', overwrite=True)

    return (xy_trans, mag_trans)


def make_fake_starlists_poly1_vel(out_dir, seed=-1):
    # If seed >=0, then set random seed to that value
    if seed >= 0:
        np.random.seed(seed=seed)

    N_stars = 200

    x0  = np.random.rand(N_stars) * 10.0     # arcsec (increasing to East)
    y0  = np.random.rand(N_stars) * 10.0     # arcsec
    x0e = np.ones(N_stars) * 1.0e-4  # arcsec
    y0e = np.ones(N_stars) * 1.0e-4  # arcsec
    vx  = np.random.randn(N_stars) * 5.0     # mas / yr
    vy  = np.random.randn(N_stars) * 5.0     # mas / yr
    vxe = np.ones(N_stars) * 0.05    # mas / yr
    vye = np.ones(N_stars) * 0.05    # mas / yr
    m0  = (np.random.rand(N_stars) * 8) + 9  # mag
    m0e = np.random.randn(N_stars) * 0.05    # mag
    t0 = np.ones(N_stars) * 2019.5

    # Make all the errors positive
    x0e = np.abs(x0e)
    y0e = np.abs(y0e)
    m0e = np.abs(m0e)
    vxe = np.abs(vxe)
    vye = np.abs(vye)

    name = [f'star_{ii:03d}' for ii in range(N_stars)]

    # Make an StarList
    lis = starlists.StarList([name, m0, m0e, x0, x0e, y0, y0e, vx, vxe, vy, vye, t0],
                             names = ('name', 'm0', 'm0_err', 'x0', 'x0_err', 'y0', 'y0_err',
                                          'vx', 'vx_err', 'vy', 'vy_err', 't0'))

    sdx = np.argsort(m0)
    lis = lis[sdx]

    # Save original positions as reference (1st) list
    # in a StarList format (with velocities).
    lis.write(f'{out_dir}/random_vel_ref.fits', overwrite=True)

    ##########
    # Propogate to new times and distort.
    ##########
    # Make 4 new starlists with different epochs and transformations.
    times = [2018.5, 2019.0, 2019.5, 2020.0, 2020.5, 2021.0, 2021.5, 2022.0]
    xy_trans = [[[ 6.5, 0.99, 1e-5], [  10.1, 1e-5, 0.99]],
               [[100.3, 0.98, 1e-5], [  50.5, 9e-6, 1.001]],
               [[  0.0, 1.00,  0.0], [   0.0,  0.0, 1.000]],
               [[250.0, 1.01, 2e-5], [-250.0, 1e-5, 0.98]],
               [[ 50.0, 1.01, 1e-5], [ -31.0, 1e-5, 1.000]],
               [[ 78.0, 0.98, 0.0 ], [  45.0, 9e-6, 1.001]],
               [[-13.0, 0.99, 1e-5], [  150, 2e-5, 1.002]],
               [[ 94.0, 1.00, 9e-6], [-182.0, 0.0, 0.99]]]
    mag_trans = [0.1, 0.4, 0.0, -0.3, 0.2, 0.0, -0.1, -0.3]

    # Convert into pixels (undistorted) with the following info.
    scale = 0.01  # arcsec / pix
    shift = [1.0, 1.0]  # pix

    for ss in range(len(times)):
        dt = times[ss] - lis['t0']

        x = lis['x0'] + (lis['vx']/1e3) * dt
        y = lis['y0'] + (lis['vy']/1e3) * dt
        t = np.ones(N_stars) * times[ss]

        # Convert into pixels
        xp = (x / -scale) + shift[0]  # -1 from switching to increasing to West (right)
        yp = (y /  scale) + shift[1]
        xpe = lis['x0_err'] / scale
        ype = lis['y0_err'] / scale

        # Distort the positions
        trans = transforms.PolyTransform(1, xy_trans[ss][0], xy_trans[ss][1], mag_offset=mag_trans[ss])
        xd, yd = trans.evaluate(xp, yp)
        md = trans.evaluate_mag(lis['m0'])

        # Perturb with small errors (0.1 mas)
        xd += np.random.randn(N_stars) * xpe
        yd += np.random.randn(N_stars) * ype
        md += np.random.randn(N_stars) * 0.02
        xde = xpe
        yde = ype
        mde = lis['m0_err']

        # Save the new list as a starlist.
        new_lis = starlists.StarList([lis['name'], md, mde, xd, xde, yd, yde, t],
                                     names=('name', 'm', 'me', 'x', 'xe', 'y', 'ye', 't'))

        new_lis.write(f'{out_dir}/random_vel_{ss}.fits', overwrite=True)

    return (xy_trans, mag_trans)

def make_fake_starlists_poly1_acc(out_dir, seed=-1):
    # If seed >=0, then set random seed to that value
    if seed >= 0:
        np.random.seed(seed=seed)

    N_stars = 200

    x0  = np.random.rand(N_stars) * 10.0     # arcsec (increasing to East)
    y0  = np.random.rand(N_stars) * 10.0     # arcsec
    x0e = np.ones(N_stars) * 1.0e-4  # arcsec
    y0e = np.ones(N_stars) * 1.0e-4  # arcsec
    vx  = np.random.randn(N_stars) * 5.0     # mas / yr
    vy  = np.random.randn(N_stars) * 5.0     # mas / yr
    vxe = np.ones(N_stars) * 0.1     # mas / yr
    vye = np.ones(N_stars) * 0.1     # mas / yr
    ax  = np.random.randn(N_stars) * 0.5     # mas / yr^2
    ay  = np.random.randn(N_stars) * 0.5     # mas / yr^2
    axe = np.ones(N_stars) * 0.01    # mas / yr^2
    aye = np.ones(N_stars) * 0.01    # mas / yr^2
    m0  = (np.random.rand(N_stars) * 8) + 9  # mag
    m0e = np.random.randn(N_stars) * 0.05    # mag
    t0 = np.ones(N_stars) * 2019.5

    # Make all the errors positive
    x0e = np.abs(x0e)
    y0e = np.abs(y0e)
    m0e = np.abs(m0e)
    vxe = np.abs(vxe)
    vye = np.abs(vye)
    axe = np.abs(axe)
    aye = np.abs(aye)

    name = ['star_{0:03d}'.format(ii) for ii in range(N_stars)]

    # Make an StarList
    lis = starlists.StarList([name, m0, m0e,
                              x0, x0e, y0, y0e,
                              vx, vxe, vy, vye,
                              ax, axe, ay, aye,
                              t0],
                             names = ('name', 'm0', 'm0_err',
                                      'x0', 'x0_err', 'y0', 'y0_err',
                                      'vx0', 'vx0_err', 'vy0', 'vy0_err',
                                      'ax', 'ax_err', 'ay', 'ay_err',
                                      't0'))

    sdx = np.argsort(m0)
    lis = lis[sdx]

    # Save original positions as reference (1st) list
    # in a StarList format (with velocities).
    lis.write(f'{out_dir}/random_acc_ref.fits', overwrite=True)

    ##########
    # Propogate to new times and distort.
    ##########
    # Make 4 new starlists with different epochs and transformations.
    times = [2018.5, 2019.0, 2019.5, 2020.0, 2020.5, 2021.0, 2021.5, 2022.0]
    xy_trans = [[[ 6.5, 0.99, 1e-5], [  10.1, 1e-5, 0.99]],
               [[100.3, 0.98, 1e-5], [  50.5, 9e-6, 1.001]],
               [[  0.0, 1.00,  0.0], [   0.0,  0.0, 1.000]],
               [[250.0, 0.97, 2e-5], [-250.0, 1e-5, 1.001]],
               [[ 50.0, 1.01, 1e-5], [ -31.0, 1e-5, 1.000]],
               [[ 78.0, 0.98, 0.0 ], [  45.0, 9e-6, 1.001]],
               [[-13.0, 0.99, 1e-5], [  150, 2e-5, 1.002]],
               [[ 94.0, 1.00, 9e-6], [-182.0, 0.0, 0.99]]]
    mag_trans = [0.1, 0.4, 0.0, -0.3, 0.2, 0.0, -0.1, -0.3]

    # Convert into pixels (undistorted) with the following info.
    scale = 0.01  # arcsec / pix
    shift = [1.0, 1.0]  # pix

    for ss in range(len(times)):
        dt = times[ss] - lis['t0']

        x = lis['x0'] + (lis['vx0']/1e3) * dt + 0.5*(lis['ax']/1e3) * dt**2
        y = lis['y0'] + (lis['vy0']/1e3) * dt + 0.5*(lis['ay']/1e3) * dt**2
        t = np.ones(N_stars) * times[ss]

        # Convert into pixels
        xp = (x / -scale) + shift[0]  # -1 from switching to increasing to West (right)
        yp = (y /  scale) + shift[1]
        xpe = lis['x0_err'] / scale
        ype = lis['y0_err'] / scale

        # Distort the positions
        trans = transforms.PolyTransform(1, xy_trans[ss][0], xy_trans[ss][1], mag_offset=mag_trans[ss])
        xd, yd = trans.evaluate(xp, yp)
        md = trans.evaluate_mag(lis['m0'])

        # Perturb with small errors (0.1 pix)
        xd += np.random.randn(N_stars) * xpe
        yd += np.random.randn(N_stars) * ype
        md += np.random.randn(N_stars) * 0.02
        xde = xpe
        yde = ype
        mde = lis['m0_err']

        # Save the new list as a starlist.
        new_lis = starlists.StarList([lis['name'], md, mde, xd, xde, yd, yde, t],
                                     names=('name', 'm', 'me', 'x', 'xe', 'y', 'ye', 't'))

        new_lis.write(f'{out_dir}/random_acc_{ss}.fits', overwrite=True)

    return (xy_trans, mag_trans)


def _bruteforce_determine_motion_models(startable, motion_models, fixed_params_dict, verbose=False):
    """
    Reference implementation of align.determine_motion_models(), kept here only
    as ground truth for test_determine_motion_models_vectorized: a plain,
    unambiguous per-star Python loop (the same algorithm the vectorized version
    in align.py replaced, for performance, with whole-column numpy ops).
    """
    if all(isinstance(mm, str) for mm in motion_models):
        mm_map = motion_model.motion_model_map()
        motion_models = [mm_map[mm] for mm in motion_models]

    motion_models_possible = []
    for mm in motion_models:
        required_columns = mm.fit_param_names + mm.fixed_param_names
        req_col_in_table = [col for col in required_columns if (col in startable.colnames)]
        req_col_in_dict = [col for col in required_columns if (col in fixed_params_dict.keys())]
        req_cols = startable[req_col_in_table]
        if all((col in startable.colnames) or (col in fixed_params_dict.keys()) for col in required_columns):
            motion_models_possible.append((mm, req_col_in_table, req_cols, req_col_in_dict))

    motion_model_used = []
    n_params = []
    for k in range(len(startable)):
        for mm, req_col_in_table, req_cols, req_col_in_dict in motion_models_possible[::-1]:
            if all(np.isfinite(req_cols[col][k]) for col in req_col_in_table if np.issubdtype(req_cols[col].dtype, np.number)) \
            and all(np.isfinite(fixed_params_dict[col]) for col in req_col_in_dict if np.issubdtype(np.array(fixed_params_dict[col]).dtype, np.number)):
                motion_model_used.append(mm.name)
                n_params.append(mm.n_params)
                break

    return motion_model_used, n_params


def test_determine_motion_models_vectorized():
    """
    align.determine_motion_models() was rewritten to use whole-column numpy
    operations instead of a Python loop over every star (a major bottleneck
    for large mosaics). Check the vectorized version against a brute-force
    per-star reference on a table that exercises: an always-finite fallback
    model (Empty), a model needing table columns to be finite (Fixed), and a
    model needing both table columns and a fixed_params_dict entry to be
    finite (Linear, gated on 't0').
    """
    rng = np.random.default_rng(42)
    n_stars = 200

    x0 = rng.uniform(-10, 10, n_stars)
    y0 = rng.uniform(-10, 10, n_stars)
    vx = rng.uniform(-1, 1, n_stars)
    vy = rng.uniform(-1, 1, n_stars)

    # Sprinkle in some non-finite values so all three models get exercised.
    x0[::7] = np.nan          # these rows can only ever be 'Empty'
    vx[::5] = np.inf          # these rows (minus the ones above) can only be 'Fixed'
    vy[1::11] = np.nan

    table = Table({'x0': x0, 'y0': y0, 'vx': vx, 'vy': vy})

    for fixed_params_dict in [{'t0': 2020.0}, {'t0': np.inf}, {}]:
        motion_models = ['Empty', 'Fixed', 'Linear']

        got_used, got_n = align.determine_motion_models(
            table, motion_models=motion_models, fixed_params_dict=dict(fixed_params_dict), verbose=False
        )
        want_used, want_n = _bruteforce_determine_motion_models(
            table, motion_models=motion_models, fixed_params_dict=dict(fixed_params_dict), verbose=False
        )

        assert got_used == want_used
        assert got_n == want_n
        # Sanity check: with fixed_params_dict containing a finite t0, at least
        # some stars should have resolved to each of the three models.
        if fixed_params_dict.get('t0') == 2020.0:
            assert set(got_used) == {'Empty', 'Fixed', 'Linear'}


def test_update_old_and_new_names():
    """
    align.update_old_and_new_names() reads each new star's per-list name via
    the 'idx_in_list' index into the starlist it came from, and widens the
    'name' column's dtype only when the new names need it. Check both the
    "no widening needed" and "widening needed" branches against the original
    per-row logic.
    """
    n_old = 50
    old_names = np.array([f'{i:03d}_star' for i in range(n_old)])  # 8 chars each
    list_names = np.array([f'star_{i}' for i in range(n_old)])     # 6-7 chars
    idx_in_list = np.arange(n_old, dtype=np.int32).reshape(-1, 1)

    star_list = starlists.StarList(name=list_names,
                                   x=np.zeros(n_old), y=np.zeros(n_old),
                                   m=np.zeros(n_old))
    ref_table = Table({'name': old_names, 'idx_in_list': idx_in_list})
    idx_ref_new = np.array([5, 12, 30])
    list_index = 0

    def _bruteforce(ref_table, star_list, list_index, idx_ref_new):
        names = [star_list['name'][k]
                 for k in ref_table['idx_in_list'][idx_ref_new, list_index]]
        new_names = [f"{list_index:3d}_{name}" for name in names]
        new_name_len_max = np.max([len(new_name) for new_name in new_names])
        old_names = ref_table['name']
        old_name_len_max = np.max([len(old_name) for old_name in old_names])
        if new_name_len_max > old_name_len_max:
            all_names = old_names.astype('U{0:d}'.format(new_name_len_max))
        else:
            all_names = old_names
        all_names[idx_ref_new] = new_names
        return all_names

    # Case 1: new names are no longer than existing ones -- no widening needed.
    got = align.update_old_and_new_names(ref_table.copy(), star_list, list_index, idx_ref_new)
    want = _bruteforce(ref_table.copy(), star_list, list_index, idx_ref_new)
    assert list(got) == list(want)

    # Case 2: one new name is longer than any existing name -- dtype must widen.
    long_names = list_names.astype('U40')
    long_names[idx_ref_new[0]] = 'a_much_much_longer_star_name'
    star_list2 = starlists.StarList(name=long_names,
                                    x=np.zeros(n_old), y=np.zeros(n_old),
                                    m=np.zeros(n_old))
    got2 = align.update_old_and_new_names(ref_table.copy(), star_list2, list_index, idx_ref_new)
    want2 = _bruteforce(ref_table.copy(), star_list2, list_index, idx_ref_new)
    assert list(got2) == list(want2)
    assert 'a_much_much_longer_star_name' in got2[idx_ref_new[0]]


def test_new_names_are_unique():
    """
    update_old_and_new_names adds "_<n>" to a new name that is taken.

    Returns
    -------
    None

    Notes
    -----
    Covers a name already in the table twice ("  0_irs1" and "  0_irs1_1"),
    a duplicate within one batch ('S0-5' twice), a free name that must stay
    unchanged ('S0-7'), and the same base name from another list
    ("  1_irs1"), which does not collide.
    """
    old = ['S0-2', '  0_irs1', '  0_irs1_1', '  1_irs1']
    list_names = np.array(['irs1', 'S0-5', 'S0-5', 'S0-7'])

    # New rows 4-7 hold list-0 stars 0-3; old rows have no list-0 entry.
    names = np.array(old + ['', '', '', ''], dtype='U12')
    idx_in_list = np.array([-1] * 4 + [0, 1, 2, 3], dtype=np.int32).reshape(-1, 1)
    ref_table = Table({'name': names, 'idx_in_list': idx_in_list})
    star_list = starlists.StarList(name=list_names, x=np.zeros(4),
                                   y=np.zeros(4), m=np.zeros(4))
    idx_ref_new = np.array([4, 5, 6, 7])

    got = align.update_old_and_new_names(ref_table, star_list, 0, idx_ref_new)

    # Old rows are untouched; new rows get the first free suffix.
    assert list(got[:4]) == old
    assert list(got[4:]) == ['  0_irs1_2', '  0_S0-5', '  0_S0-5_1', '  0_S0-7']
    assert len(set(got.tolist())) == len(got)

    return None


def test_rows_with_prefix_matches_startswith():
    """
    _rows_with_prefix agrees with np.char.startswith.

    Returns
    -------
    None
    """
    rng = np.random.default_rng(3)
    prefixes = ['  0_', '  1_', ' 12_', 'S0-']
    stems = ['irs', 'S0-2', 'star_9', 'x']

    # Random mix of prefixed and plain names, including very short ones.
    names = np.array([rng.choice(prefixes) + rng.choice(stems)
                      if rng.random() < 0.7 else rng.choice(['a', 'S0', ''])
                      for _ in range(500)])

    for prefix in prefixes + ['', 'nothing_like_this_at_all']:
        want = np.flatnonzero(np.char.startswith(names, prefix))
        got = align._rows_with_prefix(names, prefix)
        np.testing.assert_array_equal(got, want)

    return None


def _readded_star_lists(seed=11):
    """
    Starlists in which one star is added in two iterations.

    Parameters
    ----------
    seed : int, optional
        Random seed for the anchor stars.

    Returns
    -------
    lists : list of StarList
        Four lists. List 0 (the reference) lacks star 'X'. Lists 1, 2 and 3
        see 'X' at x offsets 0, 0.24 and 0.12 from its true position.

    Notes
    -----
    With dr_tol=[0.3, 0.1]: in iteration 1, list 1 adds a row for 'X' and
    lists 2 and 3 match it, so its x0 ends at +0.12. In iteration 2, list
    1's detection is 0.12 from that row, beyond 0.1, so it is added again,
    as "  1_X" once more. List 3 still matches the first row, so both rows
    survive the cleanup.
    """
    rng = np.random.default_rng(seed)
    n = 30

    # Anchor stars, well separated, seen in every list.
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 18, n)
    names = [f'irs{i:02d}' for i in range(n)]
    x_new, y_new, m_new = 100.5, 100.5, 15.0

    lists = []
    for ee, dx in enumerate([None, 0.0, 0.24, 0.12]):
        x, y, m, nm = list(x0), list(y0), list(m0), list(names)

        # Star 'X' is in every list but the reference.
        if dx is not None:
            x.append(x_new + dx)
            y.append(y_new)
            m.append(m_new)
            nm.append('X')

        n_here = len(x)
        sl = starlists.StarList(name=nm, x=np.array(x), y=np.array(y),
                                m=np.array(m), xe=np.full(n_here, 0.01),
                                ye=np.full(n_here, 0.01),
                                me=np.full(n_here, 0.01))
        sl.meta['list_time'] = 2020.0 + ee
        lists.append(sl)

    return lists


def test_readded_star_gets_unique_name():
    """
    A star added in two iterations gets two distinct names, and the output
    is accepted as a MosaicToRef reference list.

    Returns
    -------
    None
    """
    lists = _readded_star_lists()
    msc = align.MosaicSelfRef([sl.copy() for sl in lists], ref_index=0,
                              dr_tol=[0.3, 0.1], dm_tol=[1, 1],
                              outlier_tol=[None, None], motion_models=['Fixed'],
                              init_guess_mode='name', verbose=0)
    msc.fit()
    tab = msc.ref_table
    names = np.asarray(tab['name']).astype(str).tolist()

    # Both rows for 'X' from list 1 survive, under distinct names.
    assert '  1_X' in names
    assert '  1_X_1' in names
    assert len(set(names)) == len(names)

    # The output passes MosaicToRef's duplicate-name check as a reference.
    ref = starlists.StarList(name=tab['name'], x=tab['x0'], y=tab['y0'],
                             m=tab['m0'])
    ref.meta['list_time'] = 2020.0
    align.MosaicToRef(ref, [sl.copy() for sl in lists[1:]], dr_tol=[0.1],
                      verbose=0)

    return None


def test_setup_name_keys_refuses_added_rows():
    """
    setup_name_keys raises if rows were already added to ref_table.

    Returns
    -------
    None

    Notes
    -----
    ref_name_keys would key "  1_X_1" as "X_1", so keys must come from the
    reference rows only, before any row is added.
    """
    lists = _readded_star_lists()
    msc = align.MosaicSelfRef([sl.copy() for sl in lists], ref_index=0,
                              dr_tol=[0.3], motion_models=['Fixed'],
                              init_guess_mode='name', verbose=0,
                              name_match=True, name_match_dr_tol=0.05)
    msc.fit()

    # Drop the keys and try to rebuild them on a table with added rows.
    msc.ref_table.remove_column('name_key')
    with pytest.raises(RuntimeError, match='added during the alignment'):
        msc.setup_name_keys()

    return None


def test_names_in_list_round_trip():
    """
    The per-list identity is stored as an index, so align.names_in_list() has
    to hand back exactly the names the starlists carry -- and '' wherever a
    star was not detected in that list.
    """
    lists = []
    for jj in range(3):
        n = 6
        lists.append(starlists.StarList(
            name=np.array([f'L{jj}_star{i}' for i in range(n)]),
            x=np.arange(n, dtype=float), y=np.arange(n, dtype=float),
            m=np.zeros(n)))

    ref_table = Table({'idx_in_list': np.array([[0, 2, -1],
                                                [1, -1, 4],
                                                [-1, 3, 5]], dtype=np.int32)})

    got = align.names_in_list(ref_table, lists)
    assert got.shape == (3, 3)
    assert got[0, 0] == 'L0_star0'
    assert got[0, 1] == 'L1_star2'
    assert got[0, 2] == ''          # not detected in list 2
    assert got[2, 0] == ''
    assert got[2, 2] == 'L2_star5'

    # Single-list form matches the corresponding column.
    for jj in range(3):
        assert list(align.names_in_list(ref_table, lists, list_index=jj)) == list(got[:, jj])


def test_ref_velocity_propagation_independent_of_motion_models():
    """
    align's `motion_models` says which models to FIT for the observed stars.
    It must NOT limit how a reference star is PROPAGATED to an observed epoch:
    a reference imported from an external catalog can carry vx/vy/t0 that were
    never fit here, and those have to be used even when motion_models=['Fixed']
    -- otherwise the velocities sit unused in the table and the reference stays
    frozen at its catalog epoch.
    """
    from flystar.align import MosaicToRef, determine_motion_models
    from flystar.starlists import StarList

    n, T0 = 25, 2020.0
    rng = np.random.default_rng(3)
    names = [f'r{i:03d}' for i in range(n)]
    x0 = rng.uniform(40, 160, n)
    y0 = rng.uniform(40, 160, n)
    # per-star (not uniform) velocities -- a uniform proper motion is
    # degenerate with the per-epoch transformation, which would absorb it and
    # make this test pass vacuously
    vx = rng.normal(0, 0.8, n)
    vy = rng.normal(0, 0.8, n)
    m0 = rng.uniform(13, 18, n)

    # NOTE: StarList.__init__ only accepts x/y/m/xe/ye/me/corr as keywords and
    # silently drops anything else, so the Linear params go on as columns.
    ref = StarList(name=names, x=x0, y=y0, m=m0, xe=np.full(n, .01),
                   ye=np.full(n, .01), me=np.full(n, .01))
    for col, val in [('vx', vx), ('vy', vy), ('t0', np.full(n, T0)),
                     ('vx_err', np.full(n, .001)), ('vy_err', np.full(n, .001)),
                     ('x0_err', np.full(n, .01)), ('y0_err', np.full(n, .01))]:
        ref[col] = val

    lists = []
    for e in range(4):
        t = T0 + e
        sl = StarList(name=names,
                      x=x0 + vx * (t - T0) + rng.normal(0, .01, n),
                      y=y0 + vy * (t - T0) + rng.normal(0, .01, n),
                      m=m0 + rng.normal(0, .01, n),
                      xe=np.full(n, .01), ye=np.full(n, .01), me=np.full(n, .01))
        sl.meta['list_time'] = t
        lists.append(sl)

    for models in (['Fixed'], ['Linear']):
        mtr = MosaicToRef(ref, lists, motion_models=models,
                          update_ref_orig=False, dr_tol=[6.],
                          dm_tol=[3], outlier_tol=[None],
                          init_guess_mode='name', verbose=False)
        mtr.fit()
        tab = mtr.ref_table

        # the reference's Linear params must survive into ref_table
        assert 'vx' in tab.colnames, f'{models}: vx column lost'
        assert 't0' in tab.colnames, f'{models}: t0 column lost'

        # propagation picks the most complex model each star supports...
        mm_prop, _ = determine_motion_models(tab, None, mtr.fixed_params_dict)
        assert set(np.asarray(mm_prop)) == {'Linear'}, \
            f'{models}: propagation model should be Linear, got {set(mm_prop)}'

        # ...and align's own propagation path really moves the stars at the
        # reference's per-star velocity
        r0 = mtr.get_ref_list_from_table(T0)
        r5 = mtr.get_ref_list_from_table(T0 + 5.0)
        slope = (np.asarray(r5['x']) - np.asarray(r0['x'])) / 5.0
        np.testing.assert_allclose(
            slope[:n], vx, rtol=1e-6, atol=1e-8,
            err_msg=f'{models}: reference not propagated at its own vx')

        slope_y = (np.asarray(r5['y']) - np.asarray(r0['y'])) / 5.0
        np.testing.assert_allclose(
            slope_y[:n], vy, rtol=1e-6, atol=1e-8,
            err_msg=f'{models}: reference not propagated at its own vy')

    # motion_model_used says which model the ROW'S PARAMETERS constitute, not
    # which one the fitting configuration asked for. These reference stars are
    # frozen (update_ref_orig=False) and hold catalog x0/vx/t0, so the row is a
    # Linear model and must be labeled as one -- labeling it 'Fixed' because
    # motion_models=['Fixed'] would describe a row holding Linear parameters as
    # Fixed with n_params=1, which is what this used to do.
    mtr_fixed = MosaicToRef(ref, lists, motion_models=['Fixed'],
                            update_ref_orig=False, dr_tol=[6.],
                            dm_tol=[3], outlier_tol=[None],
                            init_guess_mode='name', verbose=False)
    mtr_fixed.fit()
    tab_f = mtr_fixed.ref_table
    ref_rows = np.asarray(tab_f['ref_orig'])
    assert set(np.asarray(tab_f['motion_model_used'])[ref_rows]) == {'Linear'}, \
        'frozen reference rows hold Linear params and must be labeled Linear'
    assert set(np.asarray(tab_f['n_params'])[ref_rows]) == {2}, \
        'n_params must agree with the label'
    assert np.isfinite(np.asarray(tab_f['vx'])[ref_rows]).all(), \
        'the Linear label must point at finite parameters'


def test_propagation_honors_motion_model_input():
    """
    determine_motion_models(tab, None) honors a caller-supplied 'motion_model_input'
    column as an explicit per-star propagation request, and otherwise falls
    back to the most complex model each star's own finite parameters support.

    The subtlety worth pinning: 'motion_model_input' must NOT be auto-filled
    by setup_ref_table_from_starlist. It used to be populated with
    motion_models[-1].name whenever the input lacked it, which made the column
    always present and so indistinguishable from a real request -- tying
    propagation back to `motion_models` and re-freezing a reference that
    carries velocities, exactly what
    test_ref_velocity_propagation_independent_of_motion_models forbids.
    """
    from flystar.align import MosaicToRef
    from flystar.starlists import StarList

    n, T0 = 25, 2020.0
    rng = np.random.default_rng(3)
    names = [f'r{i:03d}' for i in range(n)]
    x0 = rng.uniform(40, 160, n)
    y0 = rng.uniform(40, 160, n)
    vx = rng.normal(0, 0.8, n)
    vy = rng.normal(0, 0.8, n)
    m0 = rng.uniform(13, 18, n)

    def build(mm_input=None):
        ref = StarList(name=names, x=x0, y=y0, m=m0, xe=np.full(n, .01),
                       ye=np.full(n, .01), me=np.full(n, .01), vx=vx, vy=vy,
                       t0=np.full(n, T0), vx_err=np.full(n, .001),
                       vy_err=np.full(n, .001), x0_err=np.full(n, .01),
                       y0_err=np.full(n, .01))
        if mm_input is not None:
            ref['motion_model_input'] = np.array(mm_input, dtype='U20')
        lists = []
        for e in range(4):
            t = T0 + e
            sl = StarList(name=names, x=x0 + vx * (t - T0), y=y0 + vy * (t - T0),
                          m=m0, xe=np.full(n, .01), ye=np.full(n, .01),
                          me=np.full(n, .01))
            sl.meta['list_time'] = t
            lists.append(sl)
        return ref, lists

    def slopes(mm_input):
        ref, lists = build(mm_input)
        mtr = MosaicToRef(ref, lists, motion_models=['Fixed'],
                          update_ref_orig=False, dr_tol=[6.],
                          dm_tol=[3], outlier_tol=[None],
                          init_guess_mode='name', verbose=False)
        mtr.fit()
        r0 = mtr.get_ref_list_from_table(T0)
        r5 = mtr.get_ref_list_from_table(T0 + 5.0)
        return mtr, (np.asarray(r5['x']) - np.asarray(r0['x']))[:n] / 5.0

    # no column supplied -> it must not be invented, and the velocities stand
    mtr, sl_auto = slopes(None)
    assert 'motion_model_input' not in mtr.ref_table.colnames, \
        'motion_model_input was auto-filled; propagation can no longer tell a ' \
        'real per-star request from the fitting setting restated per row'
    np.testing.assert_allclose(sl_auto, vx, rtol=1e-6, atol=1e-8,
                               err_msg='reference velocities were suppressed')

    # explicit Fixed request -> honored, so the stars do NOT move
    mtr, sl_fixed = slopes(['Fixed'] * n)
    assert 'motion_model_input' in mtr.ref_table.colnames
    np.testing.assert_allclose(sl_fixed, 0.0, atol=1e-10,
                               err_msg='explicit Fixed request was not honored')

    # explicit Linear request -> honored, stars move at their own vx
    mtr, sl_linear = slopes(['Linear'] * n)
    np.testing.assert_allclose(sl_linear, vx, rtol=1e-6, atol=1e-8,
                               err_msg='explicit Linear request was not honored')

    # mixed per-star requests are resolved per star
    mixed = ['Fixed'] * 10 + ['Linear'] * 15
    mtr, sl_mixed = slopes(mixed)
    np.testing.assert_allclose(sl_mixed[:10], 0.0, atol=1e-10,
                               err_msg='per-star Fixed rows moved')
    np.testing.assert_allclose(sl_mixed[10:], vx[10:], rtol=1e-6, atol=1e-8,
                               err_msg='per-star Linear rows did not move at vx')

    # A usable per-star request outranks the motion_models list, so
    # motion_model_used follows the request rather than being clamped to
    # ['Fixed'] -- the same priority fit_motion_models gives the column. These
    # reference stars carry real vx/vy from the input catalog, so labeling the
    # requested rows 'Linear' points at parameters that genuinely exist.
    mmu = np.asarray(mtr.ref_table['motion_model_used'])[:n]
    assert set(mmu[:10]) == {'Fixed'}, f'Fixed-requested rows got {set(mmu[:10])}'
    assert set(mmu[10:]) == {'Linear'}, f'Linear-requested rows got {set(mmu[10:])}'


def test_determine_motion_models_precedence():
    """Unit-level precedence: a usable request wins; an unusable, unrecognized
    or absent one falls back to most-complex-available."""
    from astropy.table import Column
    from flystar.startables import StarTable
    from flystar.align import determine_motion_models

    n = 6
    tab = StarTable(name=[f's{i}' for i in range(n)],
                    x=np.zeros((n, 2)), y=np.zeros((n, 2)), m=np.zeros((n, 2)),
                    xe=np.ones((n, 2)) * .01, ye=np.ones((n, 2)) * .01,
                    me=np.ones((n, 2)) * .01, t=np.tile([2020., 2021.], (n, 1)))
    tab['x0'] = np.arange(n, dtype=float)
    tab['y0'] = np.arange(n, dtype=float)
    tab['vx'] = np.array([1., 2., np.nan, 4., 5., 6.])
    tab['vy'] = np.array([1., 2., np.nan, 4., 5., 6.])
    tab['t0'] = np.full(n, 2020.)

    # no request column -> pure finiteness fallback
    got, _ = determine_motion_models(tab, None)
    assert list(got) == ['Linear', 'Linear', 'Fixed', 'Linear', 'Linear', 'Linear']

    tab['motion_model_input'] = Column(
        ['Linear',    # usable          -> honored
         'Fixed',     # explicit downgrade despite finite vx -> honored
         'Linear',    # vx is nan       -> unusable, fallback
         'Bogus',     # unrecognized    -> fallback
         'Parallax',  # needs pi/ra/dec -> absent, fallback
         'Empty'],    # explicit        -> honored
        dtype='U20')
    got, _ = determine_motion_models(tab, None)
    assert list(got) == ['Linear', 'Fixed', 'Fixed', 'Linear', 'Linear', 'Empty']


def test_outlier_tol_second_pass_redoes_transform():
    """
    match_and_transform rejects outliers twice: once before deriving the
    transformation, and again against the derived transformation, re-deriving
    it without any star that is still an outlier.

    That second pass was dead code. Its guard read

        keepers = self.outlier_rejection_indices(...)   # a boolean MASK
        if len(keepers) < len(idx2):                    # len(mask) == len(idx2)

    so it could never fire, and the accompanying message always reported 0
    rejected. Every existing test passes outlier_tol=None, so nothing caught
    it. This one asserts the transformation is actually re-derived.
    """
    from flystar.align import MosaicSelfRef
    from flystar.starlists import StarList
    from flystar import transforms

    n, n_ep = 40, 3
    rng = np.random.default_rng(2)
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 19, n)
    names = [f's{i:03d}' for i in range(n)]

    lists = []
    for e in range(n_ep):
        x = x0 + rng.normal(0, .01, n)
        y = y0 + rng.normal(0, .01, n)
        if e > 0:
            x[:3] += 4.0          # three hard outliers, well outside the scatter
        sl = StarList(name=names, x=x, y=y, m=m0 + rng.normal(0, .01, n),
                      xe=np.full(n, .01), ye=np.full(n, .01), me=np.full(n, .01))
        sl.meta['list_time'] = 2020.0 + e
        lists.append(sl)

    def run(outlier_tol):
        calls = [0]
        original = transforms.PolyTransform.derive_transform

        @classmethod
        def counting(cls, *args, **kwargs):
            calls[0] += 1
            return original.__func__(cls, *args, **kwargs)

        transforms.PolyTransform.derive_transform = counting
        try:
            msc = MosaicSelfRef(lists, dr_tol=[8.], dm_tol=[3],
                                outlier_tol=outlier_tol, motion_models=['Fixed'],
                                init_guess_mode='name', verbose=0)
            msc.fit()
        finally:
            transforms.PolyTransform.derive_transform = original
        return calls[0]

    n_with = run([2.0])
    n_without = run([None])

    # With outliers present and a finite tolerance, at least one starlist must
    # trigger the second pass, which derives its transformation a second time.
    assert n_with > n_without, (
        f'outlier_tol did not re-derive any transformation: '
        f'{n_with} derive_transform calls with outlier_tol=2.0 vs '
        f'{n_without} with outlier_tol=None -- the second rejection pass is '
        f'not running'
    )


def test_outlier_rejection_keeps_identical_residuals():
    """
    Outlier rejection on a set of identical residuals must keep every star.

    The threshold is median + outlier_tol * sigma. With no scatter, sigma is 0
    and the threshold collapses onto the median, so a strict '<' comparison
    rejected 100% of the stars. That is not a corner case invented for a test:
    MosaicSelfRef matches the reference list's own starlist against a reference
    table built from it, under an identity transform, so on the first iteration
    every residual is exactly 0.
    """
    from flystar.align import MosaicSelfRef
    from flystar.starlists import StarList

    n = 25
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 100, n)
    m = rng.uniform(13, 18, n)
    sl = StarList(name=[f's{i:03d}' for i in range(n)], x=x, y=y, m=m)
    sl.meta['list_time'] = 2020.0

    # An unbound call: outlier_rejection_indices touches no instance state.
    keepers = MosaicSelfRef.outlier_rejection_indices(
        None, sl, sl, 5, verbose=False)
    assert np.count_nonzero(keepers) == n, (
        f'identical (zero) residuals: kept {np.count_nonzero(keepers)} of {n}, '
        f'expected all of them'
    )

    # A constant nonzero offset is also scatter-free, and equally must survive.
    sl_off = StarList(sl, copy=True)
    sl_off['x'] = sl['x'] + 0.3
    keepers = MosaicSelfRef.outlier_rejection_indices(
        None, sl_off, sl, 5, verbose=False)
    assert np.count_nonzero(keepers) == n, (
        f'identical (constant 0.3) residuals: kept '
        f'{np.count_nonzero(keepers)} of {n}, expected all of them'
    )

    # A genuine outlier must still be rejected -- the fix must not disable
    # rejection altogether.
    sl_bad = StarList(sl, copy=True)
    sl_bad['x'] = sl['x'] + rng.normal(0, .01, n)
    sl_bad['x'][0] += 10.0
    keepers = MosaicSelfRef.outlier_rejection_indices(
        None, sl_bad, sl, 3, verbose=False)
    assert not keepers[0], 'a 10-unit outlier at 3 sigma was not rejected'
    assert np.count_nonzero(keepers) == n - 1, (
        f'expected exactly 1 rejection, got {n - np.count_nonzero(keepers)}'
    )


def test_min_stars_for_transform():
    """Free-parameter counts per transformation order."""
    from flystar.align import min_stars_for_transform

    assert min_stars_for_transform({'order': 0}) == 1
    assert min_stars_for_transform({'order': 1}) == 3
    assert min_stars_for_transform({'order': 2}) == 6
    assert min_stars_for_transform({'order': 3}) == 10
    # No order given, and no trans_args at all, fall back to the linear case.
    assert min_stars_for_transform({}) == 3
    assert min_stars_for_transform(None) == 3


def test_outlier_tol_self_ref_transforms_are_finite():
    """
    A MosaicSelfRef fit with a finite outlier_tol must not produce NaN
    transformations, positions, or reference table entries.

    This is the end-to-end shape of the failure: on iteration 1 the reference
    starlist matched itself with exactly-zero residuals, outlier rejection threw
    away all of its matches, derive_transform quietly returned NaN coefficients
    for 0 stars, and the NaNs only announced themselves an iteration later as

        ValueError: x1 does not contain any finite values!

    raised from match.match. The same fit with outlier_tol=None worked, which is
    what made it look like a tolerance problem rather than a rejection bug.
    """
    from flystar.align import MosaicSelfRef
    from flystar.starlists import StarList
    from flystar import transforms

    n, n_ep = 60, 4
    rng = np.random.default_rng(11)
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 19, n)
    names = [f's{i:03d}' for i in range(n)]

    lists = []
    for e in range(n_ep):
        sl = StarList(name=names,
                      x=x0 + rng.normal(0, .01, n),
                      y=y0 + rng.normal(0, .01, n),
                      m=m0 + rng.normal(0, .01, n),
                      xe=np.full(n, .01), ye=np.full(n, .01), me=np.full(n, .01))
        sl.meta['list_time'] = 2020.0 + e
        lists.append(sl)

    # Two iterations with second-order transformations on the second pass --
    # the configuration that failed, scaled down.
    msc = MosaicSelfRef(lists, dr_tol=[1., .5], dm_tol=[.5, .5],
                        outlier_tol=[5, 5], trans_class=transforms.PolyTransform,
                        trans_args=[{'order': 1}, {'order': 2}],
                        trans_input=[transforms.PolyTransform(order=0, px=[0], py=[0])
                                     for _ in lists],
                        motion_models=['Fixed'], init_guess_mode='name',
                        mag_lim=[[(13, 19)] * n_ep] * 2, verbose=0)
    msc.fit()

    for ii, trans in enumerate(msc.trans_list):
        assert np.isfinite(trans.px.parameters).all(), (
            f'starlist {ii}: NaN in the x transformation parameters '
            f'{trans.px.parameters}'
        )
        assert np.isfinite(trans.py.parameters).all(), (
            f'starlist {ii}: NaN in the y transformation parameters '
            f'{trans.py.parameters}'
        )

    for col in ['x0', 'y0']:
        assert np.isfinite(msc.ref_table[col]).all(), (
            f'NaN in ref_table["{col}"] after fitting with outlier_tol'
        )


def test_chi2_matching_reduces_split_stars():
    """
    matching='chi2' must stop one physical star being recorded as several
    reference rows in a crowded field.

    With the legacy rules, a star whose nearest candidate was not also its
    nearest in magnitude was left unmatched and added to the reference table as
    a new row a few mas from the original. Every later starlist then saw two
    nearly coincident reference rows, was ambiguous by construction, and split
    again -- so one bad tie-break seeded the next. This builds a field dense
    enough to trigger it and asserts on the number of duplicate rows.

    Fewer duplicates must not come from matching the wrong stars. Every list
    keeps the stars in the same order, so a detection's idx_in_list is its true
    star: a correct row holds detections of one star only. On this field
    legacy matching leaves 429 rows, with 390 of the 400 stars whole (all 4
    detections in one row); chi2 leaves 400 rows with all 400 whole; neither
    combines detections of different stars.
    """
    from flystar.align import MosaicSelfRef
    from flystar.starlists import StarList
    from flystar import transforms
    from scipy.spatial import cKDTree

    n, n_ep = 400, 4
    rng = np.random.default_rng(17)
    # A crowded field: mean separation comparable to dr_tol, so most stars have
    # neighbours inside the match radius.
    x0 = rng.uniform(0, 4, n)
    y0 = rng.uniform(0, 4, n)
    m0 = rng.uniform(15, 20, n)

    lists = []
    for e in range(n_ep):
        sl = StarList(name=[f'e{e}_{i:04d}' for i in range(n)],
                      x=x0 + rng.normal(0, .004, n),
                      y=y0 + rng.normal(0, .004, n),
                      m=m0 + rng.normal(0, .08, n))
        sl.meta['list_time'] = 2020.0 + e
        lists.append(sl)

    def n_split(mode):
        msc = MosaicSelfRef(
            lists, dr_tol=[.1, .05], dm_tol=[.5, .5], matching=mode,
            trans_class=transforms.PolyTransform,
            trans_args=[{'order': 1}, {'order': 1}],
            trans_input=[transforms.PolyTransform(order=0, px=[0], py=[0]) for _ in lists],
            motion_models=['Fixed'], init_guess_mode='name', verbose=0)
        msc.fit()
        rt = msc.ref_table
        det = np.isfinite(np.asarray(rt['x']))
        # Against the truth: detections of another star than the row's
        # majority are wrong matches; a star is whole when one row holds all
        # n_ep of its detections and nothing else.
        idx = np.asarray(rt['idx_in_list'])
        wrong = whole = 0
        for row_idx, row_det in zip(idx, det):
            stars, counts = np.unique(row_idx[row_det], return_counts=True)
            if len(stars):
                wrong += int(counts.sum() - counts.max())
                whole += int(len(stars) == 1 and counts[0] == n_ep)
        pairs = cKDTree(np.c_[np.asarray(rt['x0']), np.asarray(rt['y0'])]).query_pairs(
            0.02, output_type='ndarray')
        if len(pairs) == 0:
            return len(rt), 0, wrong, whole
        # Two rows this close that never appear in the same exposure are one
        # star split in two, not two stars.
        disjoint = ~(det[pairs[:, 0]] & det[pairs[:, 1]]).any(axis=1)
        return len(rt), int(disjoint.sum()), wrong, whole

    rows_legacy, split_legacy, wrong_legacy, whole_legacy = n_split('legacy')
    rows_chi2, split_chi2, wrong_chi2, whole_chi2 = n_split('chi2')

    assert split_chi2 < split_legacy, (
        f'chi2 matching did not reduce split stars: {split_chi2} split pairs vs '
        f'{split_legacy} with legacy matching'
    )
    assert rows_chi2 <= rows_legacy, (
        f'chi2 matching grew the reference table: {rows_chi2} rows vs {rows_legacy}'
    )
    # The field really does have only n stars in it.
    assert rows_chi2 < n * 1.5, (
        f'{rows_chi2} reference rows for {n} stars -- still splitting badly'
    )
    # And the rows chi2 keeps are right: no detections of different stars
    # combined, and more stars whole than with legacy matching.
    assert wrong_chi2 == 0, (
        f'chi2 matching combined detections of different stars: {wrong_chi2} '
        f'wrong matches vs {wrong_legacy} with legacy matching'
    )
    assert whole_chi2 > whole_legacy, (
        f'chi2 matching kept {whole_chi2} of {n} stars whole vs {whole_legacy} '
        f'with legacy matching'
    )



def test_use_in_trans_on_input_starlist():
    """
    Supplying a 'use_in_trans' column on an input starlist used to crash:
    copy_over_values writes every column shared with ref_table at
    [idx_ref, idx_epoch], but ref_table's 'use_in_trans' is a 1D per-star flag
    with no epoch axis, so it raised

        IndexError: too many indices for array:
                    array is 1-dimensional, but 2 were indexed

    Only 2D (per-list) columns can take a per-epoch write; 1D ones are
    aggregates or per-star flags and are left to whoever owns them.

    A starlist's 'use_in_trans' is now an alias for w in {0, 1}: in the lists
    after the reference, the moved stars are flagged False and must take no
    part in those lists' transformations.
    """
    from flystar.align import MosaicSelfRef
    from flystar.starlists import StarList

    n, n_ep, n_out = 40, 3, 4
    rng = np.random.default_rng(11)
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 19, n)
    names = [f's{i:03d}' for i in range(n)]

    lists = []
    for e in range(n_ep):
        x = x0 + rng.normal(0, .01, n)
        y = y0 + rng.normal(0, .01, n)
        if e > 0:
            x[:n_out] += 4.0
        sl = StarList(name=names, x=x, y=y, m=m0 + rng.normal(0, .01, n),
                      xe=np.full(n, .01), ye=np.full(n, .01), me=np.full(n, .01))
        sl['use_in_trans'] = np.ones(n, dtype=bool)
        if e > 0:
            sl['use_in_trans'][:n_out] = False
        sl.meta['list_time'] = 2020.0 + e
        lists.append(sl)

    msc = MosaicSelfRef(lists, dr_tol=[8., 8.], dm_tol=[3, 3],
                        outlier_tol=[None, None], motion_models=['Fixed'],
                        init_guess_mode='name', verbose=0)
    msc.fit()      # must not raise

    tab = msc.ref_table
    assert 'use_in_trans' in tab.colnames
    assert np.ndim(tab['use_in_trans']) == 1, \
        "ref_table's use_in_trans must stay a 1D per-star flag"

    # other 1D aggregates shared by name are likewise left alone, not written
    # per-epoch -- x0 must remain 1D
    assert np.ndim(tab['x0']) == 1

    # The flagged detections (rows 0 to n_out - 1 of lists 1 and 2), on
    # whichever rows they landed, are never used in their lists'
    # transformations, and their weight in the per-list 'w' column is 0.
    for e in range(1, n_ep):
        flagged = (tab['idx_in_list'][:, e] >= 0) & (tab['idx_in_list'][:, e] < n_out)
        assert np.count_nonzero(flagged) == n_out
        assert not np.any(tab['used_in_trans'][flagged, e])
        np.testing.assert_array_equal(tab['w'][flagged, e], 0.0)

    return None


def test_iter_callback_indices_are_distinct():
    """
    iter_callback fires once per iteration and once more after the final
    re-matching pass. That last call used to reuse the last iteration's index,
    so a callback could not tell the two apart -- and one with side effects
    (accumulating outlier rejections, say) silently ran twice for the last
    iteration. The final call now reports `iters`, one past the last index.
    """
    from flystar.align import MosaicSelfRef
    from flystar.starlists import StarList

    n = 30
    rng = np.random.default_rng(4)
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 19, n)
    names = [f's{i:03d}' for i in range(n)]

    def make_lists():
        out = []
        for e in range(3):
            sl = StarList(name=names, x=x0 + rng.normal(0, .01, n),
                          y=y0 + rng.normal(0, .01, n), m=m0,
                          xe=np.full(n, .01), ye=np.full(n, .01),
                          me=np.full(n, .01))
            sl.meta['list_time'] = 2020.0 + e
            out.append(sl)
        return out

    for iters in (1, 2, 3):
        seen = []
        msc = MosaicSelfRef(make_lists(), dr_tol=[8.] * iters,
                            dm_tol=[3] * iters, outlier_tol=[None] * iters,
                            motion_models=['Fixed'], init_guess_mode='name',
                            verbose=0,
                            iter_callback=lambda tab, it: seen.append(it))
        msc.fit()

        assert len(seen) == len(set(seen)), \
            f'iters={iters}: callback saw a repeated index: {seen}'
        assert seen == list(range(iters + 1)), \
            f'iters={iters}: expected indices 0..{iters}, got {seen}'
        assert seen[-1] == iters, \
            f'iters={iters}: final call must be marked {iters}, got {seen[-1]}'


def test_iters_from_longest_schedule():
    """
    The number of iterations is the length of the longest schedule, not of
    dr_tol specifically. Any schedule given as a single value is broadcast up
    to that length, and two schedules of differing length are an error.
    """
    rng = np.random.default_rng(4)
    n = 40
    names = np.array([f's{i:03d}' for i in range(n)])
    x0 = rng.uniform(0, 100, n)
    y0 = rng.uniform(0, 100, n)
    m0 = rng.uniform(10, 15, n)

    lists = []
    for e in range(2):
        sl = starlists.StarList(name=names, x=x0 + rng.normal(0, .01, n),
                                y=y0 + rng.normal(0, .01, n), m=m0,
                                xe=np.full(n, .01), ye=np.full(n, .01),
                                me=np.full(n, .01))
        sl.meta['list_time'] = 2020.0 + e
        lists.append(sl)

    def build(**kwargs):
        return align.MosaicSelfRef(lists, motion_models=['Fixed'],
                                   init_guess_mode='name', verbose=0, **kwargs)

    # Each schedule in turn sets the count, with the others broadcast up.
    for kwargs, iters in (({'dr_tol': 8.}, 1),
                          ({'dr_tol': [8., 4.]}, 2),
                          ({'dr_tol': 8., 'dm_tol': [3, 2]}, 2),
                          ({'dr_tol': 8., 'outlier_tol': [None, 3, 3]}, 3),
                          ({'dr_tol': 8.,
                            'trans_args': [{'order': 1}, {'order': 2}]}, 2)):
        msc = build(**kwargs)
        assert msc.iters == iters, f'{kwargs}: iters={msc.iters} != {iters}'
        for name in ('dr_tol', 'dm_tol', 'outlier_tol', 'trans_args'):
            assert len(getattr(msc, name)) == iters, \
                f'{kwargs}: {name} was not broadcast to {iters}'

    # A single value really is used for every iteration, not just the first.
    msc = build(dr_tol=8., dm_tol=[3, 2])
    assert np.all(msc.dr_tol == 8.), f'dr_tol not broadcast: {msc.dr_tol}'

    # Two schedules that disagree stay an error rather than being guessed at.
    for kwargs in ({'dr_tol': [8., 4.], 'dm_tol': [3, 2, 1]},
                   {'dr_tol': [8., 4., 2.], 'outlier_tol': [None, 3]},
                   {'dr_tol': [8., 4.],
                    'trans_args': [{'order': 1}] * 3}):
        with pytest.raises(AssertionError):
            build(**kwargs)

    # mag_lim does not vote: its [min, max] form is a pair, not a schedule.
    msc = build(dr_tol=8., mag_lim=[10, 15])
    assert msc.iters == 1, f'mag_lim set the iteration count: iters={msc.iters}'


def test_trans_args_per_list_shape():
    """
    trans_args carries a per-list axis as well as a per-iteration one and is
    normalized to (N_iters, N_lists). A bare dict applies everywhere, a flat
    list indexes ITERATIONS -- never lists, even when its length happens to
    match the number of starlists -- and the nested form gives individual
    starlists their own transformation arguments, which the fit then uses.
    """
    rng = np.random.default_rng(5)
    n, n_lists = 40, 3
    names = np.array([f's{i:03d}' for i in range(n)])
    x0 = rng.uniform(0, 100, n)
    y0 = rng.uniform(0, 100, n)
    m0 = rng.uniform(10, 15, n)

    lists = []
    for e in range(n_lists):
        sl = starlists.StarList(name=names, x=x0 + rng.normal(0, .01, n),
                                y=y0 + rng.normal(0, .01, n), m=m0,
                                xe=np.full(n, .01), ye=np.full(n, .01),
                                me=np.full(n, .01))
        sl.meta['list_time'] = 2020.0 + e
        lists.append(sl)

    def build(**kwargs):
        return align.MosaicSelfRef(lists, motion_models=['Fixed'],
                                   init_guess_mode='name', verbose=0, **kwargs)

    # A bare dict: those arguments for every list, every iteration.
    msc = build(dr_tol=[8., 4.], trans_args={'order': 2})
    assert msc.trans_args == [[{'order': 2}] * n_lists] * 2, \
        f'a bare dict did not fill (2, {n_lists}): {msc.trans_args}'

    # A flat list of N_iters dicts: per iteration, the same for every list.
    msc = build(dr_tol=[8., 4.], trans_args=[{'order': 1}, {'order': 2}])
    assert msc.trans_args == [[{'order': 1}] * n_lists,
                              [{'order': 2}] * n_lists], \
        f'a flat list was not broadcast across lists: {msc.trans_args}'

    # The nested form is kept as given, one dict per list per iteration.
    nested = [[{'order': 1}, {'order': 1}, {'order': 2}],
              [{'order': 2}, {'order': 2}, {'order': 3}]]
    msc = build(dr_tol=[8., 4.], trans_args=nested)
    assert msc.trans_args == nested, \
        f'the nested form was not kept as given: {msc.trans_args}'

    # Per-list arguments for a single iteration are [[...]], outer length 1.
    row = [{'order': 1}, {'order': 2}, {'order': 2}]
    msc = build(dr_tol=8., trans_args=[row])
    assert msc.iters == 1, f'[[...]] claimed {msc.iters} iterations, not 1'
    assert msc.trans_args == [row], f'single-iteration row changed: {msc.trans_args}'

    # The single axis indexes iterations even when its length matches the
    # number of starlists, so that one axis means the same thing across every
    # schedule argument. Three dicts and three lists is three ITERATIONS.
    msc = build(dr_tol=8., trans_args=[{'order': 1}] * n_lists)
    assert msc.iters == n_lists, \
        f'a flat list of N_lists dicts gave iters={msc.iters}, not {n_lists}'
    assert len(msc.trans_args[0]) == n_lists

    # A row that is neither a dict nor one dict per starlist is an error.
    with pytest.raises(ValueError):
        build(dr_tol=8., trans_args=[[{'order': 1}, {'order': 2}]])
    with pytest.raises(ValueError):
        build(dr_tol=8., trans_args=[[{'order': 1}, {'order': 2}, 'order 3']])

    # The outer length is a schedule like any other, so it has to agree.
    with pytest.raises(AssertionError):
        build(dr_tol=[8., 4.], trans_args=[[{'order': 1}] * n_lists])

    # Each starlist is fitted with its own row. The fit ends on the last
    # iteration's row, which is the transformation trans_list holds.
    orders = [1, 1, 2]
    msc = build(dr_tol=[8., 4.], trans_class=transforms.PolyTransform,
                trans_args=[[{'order': 1}] * n_lists, [{'order': o} for o in orders]])
    msc.fit()
    assert [trans.order for trans in msc.trans_list] == orders


def _tiny_mosaic(update_ref_orig, fit_orbit=False, n_epochs=4, dr_tol=0.3,
                 detection_shift=0.0, include_zero=False):
    """Test data for a tiny mosaic with anchor stars 
    plus one frozen orbit, one optional fit orbit, and one Linear star.

    Parameters
    ----------
    update_ref_orig : bool or str
        Passed straight through to MosaicToRef.
    fit_orbit : bool
        When True, a second orbit row is marked ``update_ref_motion=True`` and
        its catalog elements are offset from the detections.
    n_epochs : int
        Number of science lists.
    dr_tol : float
        Matching radius, the same value for every star.
    detection_shift : float
        Added to the orbit and linear detections, not to the anchors.
    include_zero : bool
        Add an original orbit star that is in no science list.

    Returns
    -------
    mosaic : MosaicToRef
        After ``fit``.
    truth : dict
        Catalog elements and the linear slope the detections were drawn from.
    """
    # Define epochs and the anchor stars.
    epochs = 2010.0 + np.arange(n_epochs, dtype=float)
    anchor_x = np.array([5., 8., 12., 15., 6., 14., 9., 11.])
    anchor_y = np.array([5., 6., 7., 9., 12., 13., 15., 4.])
    n_anchor = anchor_x.size

    # Two different orbits. Sharing one sky track makes the match ambiguous
    # and the final pass drops both stars.
    # Frozen-orbit truth, catalog order:
    # P = 16 yr, t0 = 2010.0 (periapse), e = 0.3,
    # i = 50 deg, Omega = 20 deg, omega = 40 deg.
    orb_params_true = np.array([16.0, 2010.0, 0.3, 50.0, 20.0, 40.0])

    # S0-2-like. A short arc of a milder orbit does not pull P back.
    fit_true = np.array([16.0, 2010.0, 0.88, 134.7, 48.4, 246.7])
    orb_params_init = fit_true + np.array([0.15, 0.01, 0.005, 0.3, 0.3, -0.3])
    lin_x0, lin_y0 = 3.0, -2.0

    # Catalog slope is close to the data, so every epoch stays inside dr_tol
    # before the refit. The refit still has to move vx.
    lin_vx_cat, lin_vy_cat = 0.018, -0.008
    lin_vx, lin_vy = 0.02, -0.01
    names = [f'a{i}' for i in range(n_anchor)] + ['orb_fixed']
    mm = ['Fixed'] * n_anchor + ['Orbit']
    update_col = [True] * n_anchor + [False]  # anchors refit, orb_fixed frozen
    x_ref = list(anchor_x) + [0.0]
    y_ref = list(anchor_y) + [0.0]

    # Catalog x/y for the orbit is the initial-parameter prediction at the first epoch,
    # so the initial name match is near the detection.
    orb_params_init_fixed = orb_params_true

    # Orbit.predict_positions at the first epoch: FlyStar frame, x = -east and
    # y = +north, default mass and distance. The catalog position is
    # this prediction so the name match starts next to the detection.
    x0, y0 = motion_model.Orbit().predict_positions(
        epochs[0], np.asarray(orb_params_init_fixed, dtype=float),
        fixed_params_dict={'mass': 4.0e6, 'dist': 8.0e3},
    )
    x_ref[-1] = float(np.asarray(x0).reshape(-1)[0])
    y_ref[-1] = float(np.asarray(y0).reshape(-1)[0])
    elements_by_name = {'orb_fixed': orb_params_init_fixed}

    # Optional fit orbit.
    if fit_orbit:
        names.append('orb_fit')
        mm.append('Orbit')
        update_col.append(True)  # orb_fit refit
        # Same prediction for the offset orbit parameters, not the injected truth.
        # The initial match uses the catalog elements.
        x1, y1 = motion_model.Orbit().predict_positions(
            epochs[0], np.asarray(orb_params_init, dtype=float),
            fixed_params_dict={'mass': 4.0e6, 'dist': 8.0e3},
        )
        x_ref.append(float(np.asarray(x1).reshape(-1)[0]))
        y_ref.append(float(np.asarray(y1).reshape(-1)[0]))
        elements_by_name['orb_fit'] = orb_params_init

    # Linear star.
    names.append('lin')
    mm.append('Linear')
    update_col.append(True)
    x_ref.append(lin_x0)
    y_ref.append(lin_y0)

    # Optional zero-epoch orbit.
    if include_zero:
        names.append('orb_none')
        mm.append('Orbit')
        update_col.append(False)  # orb_none frozen
        x_ref.append(1.0)
        y_ref.append(1.0)
        elements_by_name['orb_none'] = orb_params_true.copy()

    # Build the reference starlist.
    n = len(names)
    x_ref = np.asarray(x_ref, dtype=float)
    y_ref = np.asarray(y_ref, dtype=float)
    ref = starlists.StarList(
        name=names, x=x_ref, y=y_ref, m=np.full(n, 15.0),
        xe=np.full(n, 0.001), ye=np.full(n, 0.001), me=np.full(n, 0.01),
    )

    # Set the motion model and update_ref_motion columns.
    ref['motion_model_input'] = np.array(mm, dtype='U12')
    ref['update_ref_motion'] = np.array(update_col, dtype=bool)
    ref['t0'] = np.full(n, 2010.0)

    # Set the initial position and velocity columns.
    ref['x0'] = x_ref.copy()
    ref['y0'] = y_ref.copy()
    ref['vx'] = np.zeros(n)
    ref['vy'] = np.zeros(n)
    ref['vx'][names.index('lin')] = lin_vx_cat
    ref['vy'][names.index('lin')] = lin_vy_cat
    ref['x0'][names.index('lin')] = lin_x0
    ref['y0'][names.index('lin')] = lin_y0

    # The transformations come from the Fixed anchors. The linear star is
    # there to test its own refit; it moves 0.02/yr, and as a reference star
    # it would shift the transformations by however its position is predicted
    # within an iteration (Fixed at its first epoch until a second one).
    ref['use_in_trans'] = np.array([name != 'lin' for name in names], dtype=bool)

    # Distinctive linear columns on the fit orbit, so a real fit is obvious.
    if fit_orbit:
        ref['x0'][names.index('orb_fit')] = 7.0
        ref['vx'][names.index('orb_fit')] = 0.5

    # Set the orbit elements columns.
    for key, idx_name in (
        ('orb_P', 0), ('orb_t0', 1), ('orb_e', 2),
        ('orb_i', 3), ('orb_Omega', 4), ('orb_omega', 5),
    ):
        column = np.full(n, np.nan)
        for star, elements in elements_by_name.items():
            column[names.index(star)] = elements[idx_name]
        ref[key] = column

    # A private search radius must not change who matches.
    ref['search'] = np.full(n, 1.0e-6)

    # Build the science starlists.
    lists = []
    for epoch in epochs:
        x_s = np.array(x_ref, dtype=float)
        y_s = np.array(y_ref, dtype=float)

        # Drop the never-detected star from the science lists.
        keep = np.array([name != 'orb_none' for name in names])

        # Science position of the frozen star: Orbit.predict_positions on the
        # true elements, FlyStar frame, same mass and distance.
        x_orb, y_orb = motion_model.Orbit().predict_positions(
            epoch, np.asarray(orb_params_true, dtype=float),
            fixed_params_dict={'mass': 4.0e6, 'dist': 8.0e3},
        )

        # Science position of the frozen star: Orbit.predict_positions on the
        # true elements, FlyStar frame, same mass and distance.
        x_s[names.index('orb_fixed')] = float(np.asarray(x_orb).reshape(-1)[0])
        y_s[names.index('orb_fixed')] = float(np.asarray(y_orb).reshape(-1)[0])

        if fit_orbit:
            # Detections follow the injected orbit, not the catalog initial parameters.
            x_fit, y_fit = motion_model.Orbit().predict_positions(
                epoch, np.asarray(fit_true, dtype=float),
                fixed_params_dict={'mass': 4.0e6, 'dist': 8.0e3},
            )
            x_s[names.index('orb_fit')] = float(np.asarray(x_fit).reshape(-1)[0])
            y_s[names.index('orb_fit')] = float(np.asarray(y_fit).reshape(-1)[0])

        # Science position of the linear star: Linear model.
        dt = epoch - 2010.0
        x_s[names.index('lin')] = lin_x0 + lin_vx * dt
        y_s[names.index('lin')] = lin_y0 + lin_vy * dt

        # Apply the detection shift.
        x_s[names.index('orb_fixed')] += detection_shift
        x_s[names.index('lin')] += detection_shift
        if fit_orbit:
            x_s[names.index('orb_fit')] += detection_shift

        # Build the science starlist.
        sl = starlists.StarList(
            name=np.array(names)[keep], x=x_s[keep], y=y_s[keep],
            m=np.full(int(keep.sum()), 15.0),
            xe=np.full(int(keep.sum()), 0.001),
            ye=np.full(int(keep.sum()), 0.001),
            me=np.full(int(keep.sum()), 0.01),
        )

        # Set the list time.
        sl.meta['list_time'] = float(epoch)
        lists.append(sl)

    # Build the mosaic.
    mosaic = align.MosaicToRef(
        ref, lists,
        dr_tol=[dr_tol], dm_tol=None, outlier_tol=[None],
        trans_class=transforms.PolyTransform, trans_args={'order': 1},
        init_guess_mode='name', mag_trans=False,
        motion_models=['Empty', 'Fixed', 'Linear', 'Orbit'],
        update_ref_orig=update_ref_orig,
        verbose=False,
    )
    mosaic.fit()

    # Return the mosaic and the truth.
    truth = {
        'orb_true': orb_params_true,
        'fit_true': fit_true,
        'orb_init': orb_params_init,
        'lin_vx': lin_vx,
        'lin_vx_cat': lin_vx_cat,
        'names': names,
    }
    
    return mosaic, truth


def _row(table, name):
    """Integer row of ``name`` in ``table``."""
    names = np.asarray(table['name']).astype(str)
    hits = np.flatnonzero(names == name)
    assert hits.size == 1, name
    return int(hits[0])


def test_mosaic_frozen_orbit_and_linear_share_dr_tol():
    """One frozen orbit and one Linear star match inside the same dr_tol."""
    # Test data for a tiny mosaic with anchor stars 
    # plus one frozen orbit, one optional fit orbit, and one Linear star.
    mosaic, truth = _tiny_mosaic(
        False, fit_orbit=False, n_epochs=3, dr_tol=0.08, detection_shift=0.03,
    )
    tab = mosaic.ref_table

    # Test that the dr_tol is set correctly.
    assert float(np.max(mosaic.dr_tol)) == pytest.approx(0.08)

    # Get the row indices of the frozen orbit and linear star.
    i_orb = _row(tab, 'orb_fixed')
    i_lin = _row(tab, 'lin')

    # Test that the number of detections is correct.
    assert tab['n_detect'][i_orb] == 3
    assert tab['n_detect'][i_lin] == 3
    assert 'orb_search' not in tab.colnames

    # The orbit reference at each epoch is the orbit, not a linear drift.
    elements = np.array([
        tab[name][i_orb]
        for name in ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')
    ])

    # Test that the orbit elements are correct.
    np.testing.assert_array_equal(elements, truth['orb_true'])

    # Test that the reference position is correct at each epoch.
    for epoch in (2010.0, 2011.0, 2012.0):
        # Get the reference list at the epoch.
        ref_at = mosaic.get_ref_list_from_table(epoch)
        j = _row(ref_at, 'orb_fixed')
        k = _row(ref_at, 'lin')
        # Expected reference position: Orbit.predict_positions on the catalog
        # elements. x = -east, y = +north, default mass and distance.
        x_orb, y_orb = motion_model.Orbit().predict_positions(
            epoch, np.asarray(truth['orb_true'], dtype=float),
            fixed_params_dict={'mass': 4.0e6, 'dist': 8.0e3},
        )

        # Test that the reference position is correct at each epoch.
        np.testing.assert_allclose(ref_at['x'][j], np.asarray(x_orb).reshape(-1)[0], atol=1e-8)
        np.testing.assert_allclose(ref_at['y'][j], np.asarray(y_orb).reshape(-1)[0], atol=1e-8)
        np.testing.assert_allclose(ref_at['x'][k], 3.0 + 0.018 * (epoch - 2010.0), atol=1e-6)
        np.testing.assert_allclose(ref_at['y'][k], -2.0 - 0.008 * (epoch - 2010.0), atol=1e-6)

    return None


def test_update_ref_orig_holds_or_refits_around_a_frozen_orbit():
    """Frozen orbit elements survive all four settings. Linear follows the setting."""
    for setting in (False, True, 'periter', 'atend'):
        mosaic, truth = _tiny_mosaic(
            setting, fit_orbit=True, n_epochs=8, dr_tol=0.03,
        )
        tab = mosaic.ref_table
        i_fix = _row(tab, 'orb_fixed')
        i_fit = _row(tab, 'orb_fit')
        i_lin = _row(tab, 'lin')
        fixed_el = np.array([
            tab[name][i_fix]
            for name in ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')
        ])

        # Test that the fixed orbit elements are correct.
        np.testing.assert_array_equal(fixed_el, truth['orb_true'])

        # Test that the motion model used is correct.
        assert tab['motion_model_used'][i_fix] == 'Orbit'

        # The frozen orbit carries catalog motion in every mode; the fit
        # orbit and the Linear star only under update_ref_orig=False.
        assert tab['motion_model_from_ref'][i_fix]
        assert tab['motion_model_from_ref'][i_fit] == (setting is False)
        assert tab['motion_model_from_ref'][i_lin] == (setting is False)

        # Test that the fit orbit elements are correct.
        fit_el = np.array([
                tab[name][i_fit]
            for name in ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')
        ])

        # Test that the fit orbit elements are correct.
        if setting is False:
            np.testing.assert_array_equal(fit_el, truth['orb_init'])
            assert tab['vx'][i_lin] == truth['lin_vx_cat']
            assert tab['x0'][i_fit] == 7.0
            assert tab['vx'][i_fit] == 0.5
        else:
            assert not np.array_equal(fit_el, truth['orb_init'])
            assert tab['vx'][i_lin] != truth['lin_vx_cat']
            assert tab['x0'][i_fit] != 7.0
    return None


def test_mosaic_fit_and_fixed_orbit_with_update_ref_orig():
    """update_ref_motion=False orbit stays put. True orbit is solved. Linear is refit."""

    mosaic, truth = _tiny_mosaic(
        True, fit_orbit=True, n_epochs=8, dr_tol=0.03,
    )
    tab = mosaic.ref_table

    # Get the row indices of the frozen orbit and fit orbit.
    i_fix = _row(tab, 'orb_fixed')
    i_fit = _row(tab, 'orb_fit')
    i_lin = _row(tab, 'lin')

    # Test that the number of detections is correct.
    assert tab['n_detect'][i_fix] == 8
    assert tab['n_detect'][i_fit] == 8
    assert tab['n_detect'][i_lin] == 8

    # Test that the fixed orbit elements are correct.
    fixed_el = np.array([tab[c][i_fix] for c in (
        'orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')])
    np.testing.assert_array_equal(fixed_el, truth['orb_true'])

    # Test that the fit orbit was refit and agrees with the truth. The initial
    # period is only 0.15 off, well inside the fit's error (about 0.8), so
    # require a change from the initial value and agreement within the error
    # rather than a closer value than the initial one.
    fit_el = np.array([tab[c][i_fit] for c in (
        'orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')])
    assert fit_el[0] != truth['orb_init'][0]
    assert abs(fit_el[0] - truth['fit_true'][0]) < tab['orb_P_err'][i_fit]

    # Test that the fit orbit errors are correct.
    for name in ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega'):
        err = tab[name + '_err'][i_fit]
        assert np.isfinite(err) and err > 0.0

    # Test that the fit orbit covariance matrix is correct.
    assert tab['orb_cov'][i_fit].shape == (6, 6)
    assert tab['orb_fit_converged'][i_fit]

    # Test that the fit orbit x0 is correct.
    assert tab['x0'][i_fit] != 7.0

    # Test that the fit orbit vx is correct.
    assert tab['vx'][i_fit] != 0.5

    # Test that the linear star velocity is correct.
    assert tab['vx'][i_lin] != truth['lin_vx_cat']

    # Only the frozen orbit carries catalog motion.
    assert tab['motion_model_from_ref'][i_fix]
    assert not tab['motion_model_from_ref'][i_fit]
    assert not tab['motion_model_from_ref'][i_lin]

    # Test data for a tiny mosaic with anchor stars 
    # plus one frozen orbit, one optional fit orbit, and one Linear star.
    held, _truth = _tiny_mosaic(
        False, fit_orbit=True, n_epochs=8, dr_tol=0.03,
    )
    htab = held.ref_table
    j = _row(htab, 'orb_fit')
    k = _row(htab, 'lin')
    held_el = np.array([htab[c][j] for c in (
        'orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')])
    np.testing.assert_array_equal(held_el, truth['orb_init'])
    assert htab['vx'][k] == truth['lin_vx_cat']
    assert htab['x0'][j] == 7.0
    assert htab['motion_model_from_ref'][j] and htab['motion_model_from_ref'][k]

    return None


@pytest.mark.parametrize('keep_ref_orig', [False, 'footprint', True])
def test_zero_detection_frozen_orbit_is_unchanged_then_dropped(keep_ref_orig):
    """
    Aggregates leave a never-matched frozen orbit alone. fit() then drops
    it, unless keep_ref_orig=True: the star sits outside every list, so
    'footprint' drops it too, and True keeps it with its frozen elements.
    """

    epochs = np.array([2010.0, 2012.0])
    elements = np.array([16.0, 2010.0, 0.2, 40.0, 10.0, 20.0])
    names = ['orb_none', 'a0', 'a1', 'a2', 'a3']

    # Build the reference starlist.
    x_ref = np.array([0.1, 5.0, 8.0, 12.0, 15.0])
    y_ref = np.array([0.1, 5.0, 6.0, 7.0, 9.0])
    ref = starlists.StarList(
        name=names, x=x_ref, y=y_ref, m=np.full(5, 15.0),
        xe=np.full(5, 0.001), ye=np.full(5, 0.001), me=np.full(5, 0.01),
    )

    # Set the motion model and fit motion columns.
    ref['motion_model_input'] = np.array(
        ['Orbit', 'Fixed', 'Fixed', 'Fixed', 'Fixed'], dtype='U12',
    )
    ref['x0'] = x_ref.copy()
    ref['vx'] = np.array([0.2, 0.0, 0.0, 0.0, 0.0])

    # Set the orbit elements columns.
    for key, value in zip(
        ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega'),
        elements,
    ):
        column = np.full(5, np.nan)
        column[0] = value
        ref[key] = column

    # Build the science starlists.
    lists = []
    for epoch in epochs:
        sl = starlists.StarList(
            name=names[1:], x=x_ref[1:], y=y_ref[1:], m=np.full(4, 15.0),
            xe=np.full(4, 0.001), ye=np.full(4, 0.001), me=np.full(4, 0.01),
        )
        sl.meta['list_time'] = float(epoch)
        lists.append(sl)

    # Mark the never-matched orbit star as frozen.
    ref['update_ref_motion'] = np.array([False, True, True, True, True])

    # Build the mosaic.
    mosaic = align.MosaicToRef(
        ref, lists, dr_tol=[0.2], dm_tol=None, outlier_tol=[None],
        trans_class=transforms.PolyTransform, trans_args={'order': 1},
        init_guess_mode='name', mag_trans=False,
        motion_models=['Empty', 'Fixed', 'Orbit'],
        update_ref_orig=True, keep_ref_orig=keep_ref_orig, verbose=False,
    )

    # Test that the orbit elements are correct.
    mosaic.ref_table = mosaic.setup_ref_table_from_starlist(mosaic.ref_list)
    assert mosaic.ref_table['orb_P'][0] == 16.0
    assert mosaic.ref_table['vx'][0] == 0.2
    mosaic.update_ref_table_aggregates()
    assert mosaic.ref_table['orb_P'][0] == 16.0
    assert mosaic.ref_table['orb_e'][0] == 0.2
    assert mosaic.ref_table['vx'][0] == 0.2
    assert mosaic.ref_table['x0'][0] == 0.1
    mosaic.fit()
    out_names = np.asarray(mosaic.ref_table['name']).astype(str)

    # Only keep_ref_orig=True keeps the never-matched orbit star.
    if keep_ref_orig is not True:
        assert 'orb_none' not in out_names
        assert 'orb_none' in mosaic.removed_rows[0]['name']
        return None

    # The kept star has no detections and its frozen orbit elements.
    row = mosaic.ref_table[np.where(out_names == 'orb_none')[0][0]]
    assert row['n_detect'] == 0
    assert row['motion_model_used'] == 'Orbit'
    assert row['motion_model_from_ref']
    for key, value in zip(
        ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega'),
        elements,
    ):
        assert row[key] == value
    assert row['x0'] == 0.1

    return None


def _catalog_with_unseen_stars(n_lists=3):
    """
    A Linear catalog and lists that miss two of its stars.

    'in_gap' lies inside the lists' footprint and 'far' outside it; no list
    detects either. The other stars sit at the corners and center of a
    20 x 20 field and move with the catalog motions.

    Returns
    -------
    ref : StarList
        The catalog, with x0, y0, vx, vy, t0 and their errors.
    lists : list of StarList
        The lists, at epochs 2010, 2012, ...
    """
    names = np.array(['in_gap', 'far', 'c0', 'c1', 'c2', 'c3', 'c4'])
    x0 = np.array([12.0, 40.0, 0.0, 20.0, 0.0, 20.0, 10.0])
    y0 = np.array([8.0, 40.0, 0.0, 0.0, 20.0, 20.0, 10.0])
    vx = np.array([0.01, 0.01, 0.02, -0.01, 0.0, 0.01, -0.02])
    vy = np.array([-0.02, 0.0, 0.01, 0.0, -0.01, 0.02, 0.01])
    t0 = 2012.0
    n_stars = len(names)

    # Build the catalog.
    ref = starlists.StarList(
        name=names, x=x0.copy(), y=y0.copy(), m=np.full(n_stars, 15.0),
        xe=np.full(n_stars, 0.001), ye=np.full(n_stars, 0.001),
        me=np.full(n_stars, 0.01),
    )
    ref['x0'] = x0
    ref['y0'] = y0
    ref['vx'] = vx
    ref['vy'] = vy
    ref['t0'] = np.full(n_stars, t0)
    for col in ('x0_err', 'y0_err', 'vx_err', 'vy_err'):
        ref[col] = np.full(n_stars, 0.001)

    # Build the lists: only the field stars, at their moved positions.
    seen = slice(2, None)
    lists = []
    for epoch in 2010.0 + 2.0 * np.arange(n_lists):
        dt = epoch - t0
        sl = starlists.StarList(
            name=names[seen], x=x0[seen] + vx[seen] * dt,
            y=y0[seen] + vy[seen] * dt, m=np.full(n_stars - 2, 15.0),
            xe=np.full(n_stars - 2, 0.001), ye=np.full(n_stars - 2, 0.001),
            me=np.full(n_stars - 2, 0.01),
        )
        sl.meta['list_time'] = float(epoch)
        lists.append(sl)

    return ref, lists


def _run_unseen(keep_ref_orig, update_ref_orig, iters=2):
    """
    Fit _catalog_with_unseen_stars with MosaicToRef.

    Parameters
    ----------
    keep_ref_orig : bool or str
        Passed to MosaicToRef.
    update_ref_orig : bool or str
        Passed to MosaicToRef.
    iters : int, optional
        Number of iterations, by default 2.

    Returns
    -------
    mosaic : MosaicToRef
        The fitted mosaic.
    snapshots : list of dict
        The 'in_gap' row after each iteration's cleanup, or None where it
        was gone: x0, vx, motion_model_used.
    """
    ref, lists = _catalog_with_unseen_stars()
    snapshots = []

    # Record the in_gap row at every callback.
    def callback(table, nn):
        names = np.asarray(table['name']).astype(str)
        if 'in_gap' not in names:
            snapshots.append(None)
            return None
        row = table[np.where(names == 'in_gap')[0][0]]
        snapshots.append({'x0': row['x0'], 'vx': row['vx'],
                          'motion_model_used': row['motion_model_used']})
        return None

    mosaic = align.MosaicToRef(
        ref, lists, dr_tol=[0.1] * iters, dm_tol=None,
        outlier_tol=[None] * iters, trans_class=transforms.PolyTransform,
        trans_args={'order': 1}, init_guess_mode='name', mag_trans=False,
        motion_models=['Empty', 'Fixed', 'Linear'],
        update_ref_orig=update_ref_orig, keep_ref_orig=keep_ref_orig,
        iter_callback=callback, verbose=False,
    )
    mosaic.fit()

    return mosaic, snapshots


@pytest.mark.parametrize('update_ref_orig', [True, 'periter', 'atend'])
def test_keep_ref_orig_restores_then_empties(update_ref_orig):
    """
    With the catalog refit, an unseen star in the footprint survives the
    iterations with its catalog values and comes out Empty.
    """
    mosaic, snapshots = _run_unseen('footprint', update_ref_orig)

    # After each iteration the row is back at its catalog values.
    for snap in snapshots[:-1]:
        assert snap['x0'] == 12.0
        assert snap['vx'] == 0.01
        assert snap['motion_model_used'] == 'Linear'

    # In the final catalog it is Empty, with no detections.
    names = np.asarray(mosaic.ref_table['name']).astype(str)
    row = mosaic.ref_table[np.where(names == 'in_gap')[0][0]]
    assert row['n_detect'] == 0
    assert row['motion_model_used'] == 'Empty'
    assert np.isnan(row['x0']) and np.isnan(row['vx'])
    assert np.isinf(row['x0_err']) and np.isinf(row['vx_err'])

    # The star outside the footprint is removed, and recorded as such.
    assert 'far' not in names
    assert 'far' in mosaic.removed_rows[0]['name']
    assert mosaic.ref_table.meta['n_kept_ref_orig'] == [1, 1, 1]
    assert mosaic.ref_table.meta['n_removed_ref_orig'] == [1, 0, 0]

    return None


def test_keep_ref_orig_off_drops_unseen_rows():
    """keep_ref_orig=False removes both unseen stars, as before."""
    mosaic, snapshots = _run_unseen(False, True)
    names = np.asarray(mosaic.ref_table['name']).astype(str)

    # Both are gone after the first iteration.
    assert snapshots[0] is None
    assert 'in_gap' not in names and 'far' not in names

    # The removal is recorded by name and counted.
    removed = mosaic.removed_rows[0]
    assert set(removed['name']) == {'in_gap', 'far'}
    assert np.all(removed['ref_orig'])
    assert mosaic.ref_table.meta['n_removed_ref_orig'] == [2, 0, 0]
    assert mosaic.ref_table.meta['n_kept_ref_orig'] == [0, 0, 0]

    return None


def test_keep_ref_orig_true_keeps_rows_outside_footprint():
    """keep_ref_orig=True keeps the unseen star outside every list too."""
    mosaic, _ = _run_unseen(True, True)
    names = np.asarray(mosaic.ref_table['name']).astype(str)

    assert 'in_gap' in names and 'far' in names
    assert mosaic.ref_table.meta['n_kept_ref_orig'] == [2, 2, 2]

    return None


def test_keep_ref_orig_with_held_catalog_keeps_catalog_values():
    """Under update_ref_orig=False a kept unseen star keeps its catalog values."""
    mosaic, _ = _run_unseen('footprint', False)
    names = np.asarray(mosaic.ref_table['name']).astype(str)
    row = mosaic.ref_table[np.where(names == 'in_gap')[0][0]]

    assert row['n_detect'] == 0
    assert row['motion_model_used'] == 'Linear'
    assert row['x0'] == 12.0 and row['y0'] == 8.0
    assert row['vx'] == 0.01 and row['vy'] == -0.02
    assert 'far' not in names

    return None


def test_points_in_hulls():
    """_points_in_hulls: inside, edge, outside and NaN points."""
    from scipy.spatial import ConvexHull

    square = ConvexHull(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float))
    far_square = ConvexHull(np.array([[5, 5], [6, 5], [5, 6], [6, 6]], dtype=float))
    x = np.array([0.5, 1.0, 1.5, np.nan, 5.5])
    y = np.array([0.5, 0.5, 0.5, 0.5, 5.5])

    inside = align._points_in_hulls(x, y, [square.equations, far_square.equations])
    np.testing.assert_array_equal(inside, [True, True, False, False, True])

    # No hulls: nothing is inside.
    assert not np.any(align._points_in_hulls(x, y, []))

    return None


def test_keep_ref_orig_rejects_bad_value():
    """keep_ref_orig accepts only False, True and 'footprint'."""
    ref, lists = _catalog_with_unseen_stars()

    with pytest.raises(ValueError, match='keep_ref_orig'):
        align.MosaicToRef(ref, lists, dr_tol=[0.1], keep_ref_orig='all')

    return None


def test_keep_ref_orig_defaults_to_false():
    """Both MosaicToRef and MosaicSelfRef default to keep_ref_orig=False."""
    ref, lists = _catalog_with_unseen_stars()

    # MosaicToRef against the catalog, and MosaicSelfRef on the lists alone.
    to_ref = align.MosaicToRef(ref, lists, dr_tol=[0.1])
    self_ref = align.MosaicSelfRef(lists, dr_tol=[0.1])

    assert to_ref.keep_ref_orig is False
    assert self_ref.keep_ref_orig is False

    return None


def _motion_rule_mosaic(update_ref_orig):
    """
    A Gaia-like Linear catalog for the item 9 rule, fit with MosaicToRef.

    Stars, besides the anchors c0-c4:
    'many' is detected in all four lists, moving 0.004 faster in x than its
    catalog motion; 'once' only in the first list; 'frozen' in all four,
    moving like 'many' but with update_ref_motion=False; 'unseen' in none,
    inside the lists' footprint.

    Parameters
    ----------
    update_ref_orig : bool or str
        Passed to MosaicToRef.

    Returns
    -------
    mosaic : MosaicToRef
        The fitted mosaic.
    catalog : StarList
        The catalog it was fit against.
    """
    names = np.array(['many', 'once', 'frozen', 'unseen',
                      'c0', 'c1', 'c2', 'c3', 'c4'])
    x0 = np.array([4.0, 16.0, 6.0, 12.0, 0.0, 20.0, 0.0, 20.0, 10.0])
    y0 = np.array([14.0, 4.0, 6.0, 8.0, 0.0, 0.0, 20.0, 20.0, 10.0])
    vx = np.array([0.01, -0.01, 0.005, 0.01, 0.02, -0.01, 0.0, 0.01, -0.02])
    vy = np.array([-0.01, 0.01, 0.0, -0.02, 0.01, 0.0, -0.01, 0.02, 0.01])
    t0 = 2013.0
    n_stars = len(names)

    # The catalog, with errors on every motion parameter.
    ref = starlists.StarList(
        name=names, x=x0.copy(), y=y0.copy(), m=np.full(n_stars, 15.0),
        xe=np.full(n_stars, 0.001), ye=np.full(n_stars, 0.001),
        me=np.full(n_stars, 0.01),
    )
    ref['x0'] = x0
    ref['y0'] = y0
    ref['vx'] = vx
    ref['vy'] = vy
    ref['t0'] = np.full(n_stars, t0)
    for col in ('x0_err', 'y0_err', 'vx_err', 'vy_err'):
        ref[col] = np.full(n_stars, 0.001)
    ref['update_ref_motion'] = names != 'frozen'

    # True motions: 'many' and 'frozen' move faster than the catalog says.
    vx_true = vx + np.where(np.isin(names, ['many', 'frozen']), 0.004, 0.0)

    # The lists: four epochs. 'once' is only in the first; 'unseen' in none.
    lists = []
    for kk, epoch in enumerate([2010.0, 2012.0, 2014.0, 2016.0]):
        dt = epoch - t0
        seen = names != 'unseen'
        if kk > 0:
            seen &= names != 'once'
        n_seen = int(seen.sum())
        sl = starlists.StarList(
            name=names[seen], x=(x0 + vx_true * dt)[seen],
            y=(y0 + vy * dt)[seen], m=np.full(n_seen, 15.0),
            xe=np.full(n_seen, 0.001), ye=np.full(n_seen, 0.001),
            me=np.full(n_seen, 0.01),
        )
        sl.meta['list_time'] = epoch
        lists.append(sl)

    mosaic = align.MosaicToRef(
        ref, lists, dr_tol=[0.1, 0.1], dm_tol=None, outlier_tol=[None, None],
        trans_class=transforms.PolyTransform, trans_args={'order': 1},
        init_guess_mode='name', mag_trans=False,
        motion_models=['Empty', 'Fixed', 'Linear'],
        update_ref_orig=update_ref_orig, keep_ref_orig='footprint',
        verbose=False,
    )
    mosaic.fit()

    return mosaic, ref


@pytest.mark.parametrize('update_ref_orig', [False, True, 'periter', 'atend'])
def test_catalog_motion_reaches_output_only_when_held(update_ref_orig):
    """
    Plan item 9: catalog motion models reach the MosaicToRef output only
    with update_ref_orig=False, or for frozen stars.
    """
    mosaic, ref = _motion_rule_mosaic(update_ref_orig)
    tab = mosaic.ref_table
    held = update_ref_orig is False
    i_many = _row(tab, 'many')
    i_once = _row(tab, 'once')
    i_frozen = _row(tab, 'frozen')
    i_unseen = _row(tab, 'unseen')

    # Catalog values of a star, by name.
    def cat(name, col):
        return ref[col][_row(ref, name)]

    # Detected in every list: the catalog vx, or a fit. The fit is not the
    # catalog value, though the transformations absorb part of the motion,
    # so it is not the true value either.
    assert tab['n_detect'][i_many] == 4
    assert tab['motion_model_used'][i_many] == 'Linear'
    if held:
        assert tab['vx'][i_many] == cat('many', 'vx')
    else:
        assert abs(tab['vx'][i_many] - cat('many', 'vx')) > 1e-3
        assert tab['vx_err'][i_many] != cat('many', 'vx_err')

    # Detected once: Fixed at the detection, unless the catalog is held.
    if held:
        assert tab['motion_model_used'][i_once] == 'Linear'
        assert tab['vx'][i_once] == cat('once', 'vx')
    else:
        assert tab['motion_model_used'][i_once] == 'Fixed'
        assert np.isnan(tab['vx'][i_once])

    # Never detected, kept by keep_ref_orig: Empty, unless held.
    assert tab['n_detect'][i_unseen] == 0
    if held:
        assert tab['motion_model_used'][i_unseen] == 'Linear'
        assert tab['vx'][i_unseen] == cat('unseen', 'vx')
    else:
        assert tab['motion_model_used'][i_unseen] == 'Empty'
        assert np.isnan(tab['x0'][i_unseen]) and np.isnan(tab['vx'][i_unseen])

    # Frozen: the catalog motion in every mode, despite four detections of
    # a faster motion.
    assert tab['motion_model_used'][i_frozen] == 'Linear'
    for col in ('x0', 'y0', 'vx', 'vy', 'vx_err'):
        assert tab[col][i_frozen] == cat('frozen', col)

    # motion_model_from_ref marks exactly the rows carrying catalog motion.
    expected = np.asarray(tab['ref_orig'], dtype=bool) if held else np.zeros(len(tab), dtype=bool)
    expected[i_frozen] = True
    np.testing.assert_array_equal(np.asarray(tab['motion_model_from_ref']), expected)

    return None


@pytest.mark.parametrize('update_ref_orig', [False, True, 'periter', 'atend'])
def test_held_orbit_with_few_epochs_is_demoted_unless_catalog_held(update_ref_orig):
    """
    An unfrozen Orbit star with catalog elements and too few epochs to fit
    keeps its catalog orbit only under update_ref_orig=False; otherwise it
    is demoted, with no catalog elements left.
    """
    mosaic, truth = _tiny_mosaic(update_ref_orig, fit_orbit=True, n_epochs=3, dr_tol=0.03)
    tab = mosaic.ref_table
    i_fit = _row(tab, 'orb_fit')
    i_fix = _row(tab, 'orb_fixed')
    elements = ('orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega')

    assert tab['n_detect'][i_fit] == 3
    fit_el = np.array([tab[name][i_fit] for name in elements])
    if update_ref_orig is False:
        assert tab['motion_model_used'][i_fit] == 'Orbit'
        np.testing.assert_array_equal(fit_el, truth['orb_init'])
        assert tab['motion_model_from_ref'][i_fit]
    else:
        assert tab['motion_model_used'][i_fit] == 'Linear'
        assert np.all(np.isnan(fit_el))
        assert not tab['motion_model_from_ref'][i_fit]

    # The frozen orbit keeps its elements in every mode.
    assert tab['motion_model_used'][i_fix] == 'Orbit'
    np.testing.assert_array_equal(
        np.array([tab[name][i_fix] for name in elements]), truth['orb_true'])
    assert tab['motion_model_from_ref'][i_fix]

    return None


def test_selfref_marks_only_frozen_rows_from_ref():
    """MosaicSelfRef refits every row, so only frozen rows come from the reference."""
    ref, lists = _catalog_with_unseen_stars()

    # Freeze one star in the reference list (the first list).
    first = lists[0]
    first['update_ref_motion'] = np.asarray(first['name']).astype(str) != 'c4'
    for col in ('x0', 'y0'):
        first[col] = np.array(first[col[0]])

    mosaic = align.MosaicSelfRef(
        lists, dr_tol=[0.1], dm_tol=None, outlier_tol=[None],
        trans_class=transforms.PolyTransform, trans_args={'order': 1},
        init_guess_mode='name', mag_trans=False,
        motion_models=['Empty', 'Fixed', 'Linear'], verbose=False,
    )
    mosaic.fit()

    names = np.asarray(mosaic.ref_table['name']).astype(str)
    np.testing.assert_array_equal(
        np.asarray(mosaic.ref_table['motion_model_from_ref']), names == 'c4')

    return None


def test_get_predicted_positions_is_deprecated_alias():
    """
    get_predicted_positions (align, StarTable, MotionModel) warns with
    DeprecationWarning and returns what predict_positions returns.
    """
    from flystar.startables import StarTable
    # A table with Linear motion columns but no fitted motion_model_used, so
    # both functions take the column-based path.
    tab = Table({'x': [1.0, 2.0], 'y': [3.0, 4.0],
                 'x0': [1.0, 2.0], 'y0': [3.0, 4.0],
                 'vx': [0.1, -0.2], 'vy': [0.0, 0.3], 't0': [2020.0, 2020.0]})
    x_new, y_new = align.predict_positions(2022.0, tab, motion_models=['Linear'])
    np.testing.assert_allclose(x_new, [1.2, 1.6])
    with pytest.warns(DeprecationWarning, match='predict_positions'):
        x_old, y_old = align.get_predicted_positions(2022.0, tab, motion_models=['Linear'])
    np.testing.assert_allclose(x_old, x_new)
    np.testing.assert_allclose(y_old, y_new)

    st = StarTable(Table({'name': ['a', 'b'], 'x0': [1.0, 2.0], 'y0': [3.0, 4.0], 'vx': [0.1, -0.2],
                          'vy': [0.0, 0.3], 't0': [2020.0, 2020.0], 'motion_model_used': ['Linear', 'Linear']}))
    new = st.predict_positions(2022.0)
    with pytest.warns(DeprecationWarning, match='StarTable.predict_positions'):
        old = st.get_predicted_positions(2022.0)
    for a, b in zip(old, new):
        np.testing.assert_allclose(a, b)

    mm = motion_model.Linear()
    params = np.array([[1.0, 0.1, 3.0, 0.0]])
    new = mm.predict_positions(2022.0, params, fixed_params_dict={'t0': 2020.0})
    with pytest.warns(DeprecationWarning, match='Linear.get_predicted_positions'):
        old = mm.get_predicted_positions(2022.0, params, fixed_params_dict={'t0': 2020.0})
    for a, b in zip(old, new):
        np.testing.assert_allclose(a, b)

    return None


def test_refit_from_one_epoch_drops_stale_motion():
    """
    In iterations after the first, the per-list columns are cleared and
    refilled one starlist at a time, so after the first list every matched
    star has a single epoch and goes through combine_lists_xym. It must come
    out as fit_motion_models would leave it, Fixed at the new position: if
    x0 is set to the new position while t0 and vx/vy stay from the previous
    iteration's fit, its predicted position for the next list is the new x0
    moved by the old velocity from the old t0. With epochs clustered in time
    and proper motions of a few mas/yr, that is enough to break the
    matching, and stars split into several reference rows.
    """
    rng = np.random.default_rng(11)
    n = 150
    names = np.array([f's{i:03d}' for i in range(n)])
    x0 = rng.uniform(-5, 5, n)                    # arcsec
    y0 = rng.uniform(-5, 5, n)
    vx = rng.normal(0, 0.005, n)                  # arcsec/yr
    vy = rng.normal(0, 0.005, n)
    m0 = rng.uniform(12, 18, n)
    t0 = 2017.0
    pos_err = 0.001
    # Three epochs within 46 days, then a sparser, longer baseline.
    times = [2015.43, 2015.49, 2015.56, 2016.33, 2016.53, 2017.43, 2018.36, 2019.49]

    lists = []
    for t in times:
        x = x0 + vx * (t - t0) + rng.normal(0, pos_err, n)
        y = y0 + vy * (t - t0) + rng.normal(0, pos_err, n)
        sl = starlists.StarList(name=names, x=x, y=y, m=m0 + rng.normal(0, 0.02, n),
                                xe=np.full(n, pos_err), ye=np.full(n, pos_err),
                                me=np.full(n, 0.02))
        sl.meta['list_time'] = t
        lists.append(sl)

    msc = align.MosaicSelfRef(lists, dr_tol=[0.2, 0.2, 0.1, 0.1, 0.08, 0.08], dm_tol=1,
                              motion_models=['Fixed', 'Linear'],
                              trans_class=transforms.PolyTransform, trans_args={'order': 1},
                              init_guess_mode='name', mag_trans=False,
                              save_plot=False, save_object=False, verbose=0)
    msc.fit()
    tab = msc.ref_table

    n_detect = np.isfinite(np.asarray(tab['x'], dtype=float)).sum(axis=1)
    assert len(tab) == n, f'{len(tab)} reference rows for {n} stars: stars were split'
    assert np.all(n_detect == len(times)), \
        f'{np.count_nonzero(n_detect < len(times))} stars missed at least one epoch'


def _ambiguous_star_lists(seed=5):
    """
    Starlists in which one detection is ambiguous between two reference rows.

    Parameters
    ----------
    seed : int, optional
        Random seed for the anchor stars.

    Returns
    -------
    lists : list of StarList
        Four lists. List 0 (the reference) has stars 'A' and 'B', 0.08
        apart in x. Lists 1-3 see neither, only 'X' midway between them,
        so with dr_tol=0.1 'X' is equally close to both. Lists 1 and 2
        also see 'N', which no other list has.
    """
    rng = np.random.default_rng(seed)
    n = 30

    # Anchor stars, well separated, seen in every list.
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 18, n)
    names = [f'irs{i:02d}' for i in range(n)]

    lists = []
    for ee in range(4):
        x, y, m, nm = list(x0), list(y0), list(m0), list(names)

        # The reference list has the pair; the others the star between.
        if ee == 0:
            extra = [('A', 100.0), ('B', 100.08)]
        else:
            extra = [('X', 100.04)]

        # 'N' only in lists 1 and 2.
        if ee in (1, 2):
            extra.append(('N', 60.0))

        for name, xx in extra:
            x.append(xx)
            y.append(100.0)
            m.append(15.0)
            nm.append(name)

        n_here = len(x)
        sl = starlists.StarList(name=nm, x=np.array(x), y=np.array(y),
                                m=np.array(m), xe=np.full(n_here, 0.01),
                                ye=np.full(n_here, 0.01),
                                me=np.full(n_here, 0.01))
        sl.meta['list_time'] = 2020.0 + ee
        lists.append(sl)

    return lists


def _fit_ambiguous(**kwargs):
    """
    Fit _ambiguous_star_lists with MosaicSelfRef and the given options.

    Parameters
    ----------
    **kwargs
        Extra MosaicSelfRef arguments (ambiguous, final_ambiguous, ...).

    Returns
    -------
    msc : MosaicSelfRef
        The fitted mosaic.
    """
    lists = _ambiguous_star_lists()
    msc = align.MosaicSelfRef([sl.copy() for sl in lists], ref_index=0,
                              dr_tol=[0.1, 0.1], dm_tol=None,
                              outlier_tol=[None, None], motion_models=['Fixed'],
                              init_guess_mode='name', match_sigma_pos=0.01,
                              verbose=0, **kwargs)
    msc.fit()

    return msc


def _rows_named(tab, plain):
    """Rows of ``tab`` whose name is ``plain`` or ends in ``_<plain>``."""
    names = np.char.strip(np.asarray(tab['name']).astype(str))
    hits = [ii for ii, nm in enumerate(names)
            if nm == plain or nm.endswith('_' + plain)]
    return hits


def _check_final_counts(msc):
    """Every detection is matched, a new row, or recorded as dropped."""
    meta = msc.ref_table.meta
    for ii, sl in enumerate(msc.star_lists):
        n_out = (meta['final_n_matched'][ii] + meta['final_n_new_unmatched'][ii]
                 + meta['final_n_new_ambiguous'][ii])
        n_drop = meta['final_n_dropped_unmatched'][ii] + meta['final_n_dropped_ambiguous'][ii]
        assert n_out + n_drop == len(sl)
        assert n_drop == np.count_nonzero(msc.dropped_detections['list_index'] == ii)

        # Every kept detection is in the table, in this list's column.
        assert np.count_nonzero(np.isfinite(msc.ref_table['x'][:, ii])) == n_out

    n_kept = sum(meta['final_n_matched']) + sum(meta['final_n_new_unmatched']) \
        + sum(meta['final_n_new_ambiguous'])
    assert np.sum(msc.ref_table['n_detect']) == n_kept

    return None


def test_match_return_status():
    """match.match(return_status=True) labels each catalog-1 star."""
    from flystar import match

    # 0 matches cleanly; 1 and 2 sit near the same catalog-2 star; 3 has
    # nothing near it.
    x1 = np.array([0.0, 10.0, 10.05, 50.0])
    y1 = np.zeros(4)
    m1 = np.array([15.0, 16.0, 16.0, 17.0])
    x2 = np.array([0.01, 10.02, 30.0])
    y2 = np.zeros(3)
    m2 = np.array([15.0, 16.0, 18.0])

    # chi2: both claimants of catalog-2 star 1 lose the margin.
    out = match.match(x1, y1, m1, x2, y2, m2, dr_tol=0.2, verbose=False,
                      sigma_pos=0.01, sigma_mag=0.1, return_status=True)
    assert len(out) == 5
    np.testing.assert_array_equal(out[4], ['matched', 'ambiguous', 'ambiguous', 'unmatched'])

    # legacy: the nearer claimant wins the duplicate; the other is ambiguous.
    out = match.match(x1, y1, m1, x2, y2, m2, dr_tol=0.2, verbose=False,
                      matching='legacy', return_status=True)
    np.testing.assert_array_equal(out[0], [0, 1])
    np.testing.assert_array_equal(out[4], ['matched', 'matched', 'ambiguous', 'unmatched'])

    # Name override: a name pair is matched; the rest are positional.
    out = match.match(x1, y1, m1, x2, y2, m2, dr_tol=0.2, verbose=False,
                      names1=['a', 'b', 'c', 'd'], names2=['a', 'x', 'd'],
                      name_dr_tol=100.0, return_status=True)
    np.testing.assert_array_equal(out[4], ['matched', 'ambiguous', 'ambiguous', 'matched'])

    # The default return is unchanged.
    assert len(match.match(x1, y1, m1, x2, y2, m2, dr_tol=0.2, verbose=False)) == 4

    return None


def test_loop_ambiguous_new_row_splits_star_by_default():
    """
    By default the loop adds the ambiguous detection as a row; the final
    pass then matches it there. With ambiguous='drop' there is no such row.
    """
    msc = _fit_ambiguous()
    tab = msc.ref_table
    rows_x = _rows_named(tab, 'X')
    assert len(rows_x) == 1
    assert tab['n_detect'][rows_x[0]] == 3
    assert 'from_ambiguous' not in tab.colnames
    _check_final_counts(msc)

    # With 'drop', 'X' gets no row, and the final pass drops it three times.
    msc = _fit_ambiguous(ambiguous='drop')
    tab = msc.ref_table
    assert _rows_named(tab, 'X') == []
    dropped = msc.dropped_detections
    is_x = dropped['name'] == 'X'
    assert np.count_nonzero(is_x) == 3
    assert np.all(dropped['reason'][is_x] == 'ambiguous')
    np.testing.assert_array_equal(np.sort(dropped['list_index'][is_x]), [1, 2, 3])
    assert msc.ref_table.meta['final_n_dropped_ambiguous'] == [0, 1, 1, 1]
    _check_final_counts(msc)

    return None


def test_final_ambiguous_new_row_makes_one_marked_row():
    """
    final_ambiguous='new_row' gives the ambiguous star one row, made from
    list 1 and matched by lists 2 and 3, marked from_ambiguous.
    """
    msc = _fit_ambiguous(ambiguous='drop', final_ambiguous='new_row')
    tab = msc.ref_table
    rows_x = _rows_named(tab, 'X')
    assert len(rows_x) == 1
    row = rows_x[0]
    assert tab['n_detect'][row] == 3
    assert tab['from_ambiguous'][row]
    assert np.count_nonzero(tab['from_ambiguous']) == 1
    assert tab['name'][row].strip() == '1_X'

    # Only list 1 made a row; nothing is recorded as dropped for 'X'.
    meta = tab.meta
    assert meta['final_n_new_ambiguous'] == [0, 1, 0, 0]
    assert not np.any(msc.dropped_detections['name'] == 'X')
    _check_final_counts(msc)

    # A and B, the two reference stars, are untouched.
    for name in ('A', 'B'):
        assert tab['n_detect'][_rows_named(tab, name)[0]] == 1

    return None


@pytest.mark.parametrize('name_match', [False, 'override'])
def test_final_unmatched_new_row_one_row_per_star(name_match):
    """
    A star missing from the reference at the final pass, seen in two
    lists, becomes one row with final_unmatched='new_row', and two
    'unmatched' records with 'drop'.
    """
    lists = _ambiguous_star_lists()
    msc = align.MosaicSelfRef([sl.copy() for sl in lists], ref_index=0,
                              dr_tol=[0.1], dm_tol=None, outlier_tol=[None],
                              motion_models=['Fixed'], init_guess_mode='name',
                              match_sigma_pos=0.01, name_match=name_match,
                              name_match_dr_tol=0.05, verbose=0)
    msc.fit()

    # Take the loop's row for 'N' out, so the final pass meets 'N' unmatched.
    tab = msc.ref_table
    tab.remove_rows(_rows_named(tab, 'N'))
    msc.reset_ref_values(exclude=['used_in_trans'])

    # 'drop': two records, no row.
    msc.match_lists(msc.dr_tol[-1], msc.dm_tol[-1])
    dropped = msc.dropped_detections
    is_n = dropped['name'] == 'N'
    assert np.count_nonzero(is_n) == 2
    assert np.all(dropped['reason'][is_n] == 'unmatched')
    assert _rows_named(msc.ref_table, 'N') == []

    # 'new_row': one row, detected in lists 1 and 2.
    msc.reset_ref_values(exclude=['used_in_trans'])
    msc.final_unmatched = 'new_row'
    msc.match_lists(msc.dr_tol[-1], msc.dm_tol[-1])
    tab = msc.ref_table
    rows_n = _rows_named(tab, 'N')
    assert len(rows_n) == 1
    row = rows_n[0]
    np.testing.assert_array_equal(np.isfinite(tab['x'][row]), [False, True, True, False])
    assert tab.meta['final_n_new_unmatched'] == [0, 1, 0, 0]
    assert not np.any(msc.dropped_detections['name'] == 'N')

    # The new row has a unique name and, with name matching, a name_key.
    names = np.asarray(tab['name']).astype(str).tolist()
    assert len(set(names)) == len(names)
    assert names[row].strip() == '1_N'
    if name_match:
        assert tab['name_key'][row] == 'N'

    return None


def test_unpaired_detection_options_reject_bad_values():
    """ambiguous, final_unmatched and final_ambiguous take 'new_row' or 'drop'."""
    lists = _ambiguous_star_lists()
    for key in ('ambiguous', 'final_unmatched', 'final_ambiguous'):
        with pytest.raises(ValueError, match=key):
            align.MosaicSelfRef(lists, dr_tol=[0.1], **{key: 'keep'})

    return None


def _weighted_catalog_case(seed=3, n=25):
    """
    A fixed catalog and three lists it maps into by a known affine transform.

    Parameters
    ----------
    seed : int, optional
        Random seed.
    n : int, optional
        Number of stars.

    Returns
    -------
    ref : StarList
        The catalog (no motion).
    lists : list of StarList
        Three lists: the catalog shifted, scaled and rotated a little, plus
        0.01 of noise per coordinate.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 100, n)
    m = rng.uniform(13, 18, n)
    names = np.array([f's{i:02d}' for i in range(n)])

    ref = starlists.StarList(name=names, x=x, y=y, m=m, xe=np.full(n, 0.01),
                             ye=np.full(n, 0.01), me=np.full(n, 0.01))

    lists = []
    for ee in range(3):
        # x_list = a0 + a1 x + a2 y, y_list = b0 + b1 x + b2 y.
        xl = 1.0 + ee + 1.001 * x + 0.002 * y + rng.normal(0, 0.01, n)
        yl = -2.0 - 0.002 * x + 0.999 * y + rng.normal(0, 0.01, n)
        sl = starlists.StarList(name=names, x=xl, y=yl, m=m,
                                xe=np.full(n, 0.01), ye=np.full(n, 0.01),
                                me=np.full(n, 0.01))
        sl.meta['list_time'] = 2020.0 + ee
        lists.append(sl)

    return ref, lists


def _fit_weighted(ref, lists, iters=1):
    """
    MosaicToRef with the catalog held, no outlier rejection, and fixed
    stars.

    Parameters
    ----------
    ref : StarList
        The catalog.
    lists : list of StarList
        The lists.
    iters : int, optional
        Number of iterations, by default 1.

    Returns
    -------
    mosaic : MosaicToRef
        The fitted mosaic.
    """
    mosaic = align.MosaicToRef(
        ref, [sl.copy() for sl in lists], dr_tol=[0.2] * iters, dm_tol=None,
        outlier_tol=[None] * iters, trans_class=transforms.PolyTransform,
        trans_args={'order': 1}, init_guess_mode='name', mag_trans=False,
        motion_models=['Fixed'], update_ref_orig=False, verbose=False,
    )
    mosaic.fit()

    return mosaic


def test_zero_weight_detections_take_no_part_in_the_transformation():
    """
    A detection with w = 0 in one list is never used_in_trans there, and
    moving it does not change that list's transformation.
    """
    ref, lists = _weighted_catalog_case()

    # Star s03 has w = 0 in list 1 only.
    for ee, sl in enumerate(lists):
        sl['w'] = np.ones(len(sl))
        if ee == 1:
            sl['w'][3] = 0.0

    mosaic = _fit_weighted(ref, lists, iters=2)
    tab = mosaic.ref_table
    row = _row(tab, 's03')
    np.testing.assert_array_equal(tab['used_in_trans'][row], [True, False, True])
    np.testing.assert_array_equal(tab['w'][row], [1.0, 0.0, 1.0])

    # Move the zero-weight detection; list 1's transformation is unchanged.
    moved = [sl.copy() for sl in lists]
    moved[1]['x'][3] += 0.1
    mosaic_moved = _fit_weighted(ref, moved, iters=2)
    for name in ('px', 'py'):
        np.testing.assert_array_equal(
            getattr(mosaic_moved.trans_list[1], name).parameters,
            getattr(mosaic.trans_list[1], name).parameters)

    # As a control, moving it with w = 1 does change the transformation.
    for sl in moved:
        sl['w'] = np.ones(len(sl))
    mosaic_w1 = _fit_weighted(ref, moved, iters=2)
    assert not np.array_equal(mosaic_w1.trans_list[1].px.parameters,
                              mosaic.trans_list[1].px.parameters)

    return None


def test_detection_weights_enter_the_fit():
    """
    Non-uniform w gives the transformation derive_transform gives with the
    same weights.
    """
    ref, lists = _weighted_catalog_case()
    rng = np.random.default_rng(8)
    for sl in lists:
        sl['w'] = rng.uniform(0.2, 3.0, len(sl))

    mosaic = _fit_weighted(ref, lists)

    # Every star matches its catalog counterpart by name, row for row.
    for ii, sl in enumerate(lists):
        expected = transforms.PolyTransform.derive_transform(
            sl['x'], sl['y'], ref['x'], ref['y'], order=1,
            weights=np.asarray(sl['w']))
        np.testing.assert_allclose(mosaic.trans_list[ii].px.parameters,
                                   expected.px.parameters, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(mosaic.trans_list[ii].py.parameters,
                                   expected.py.parameters, rtol=1e-9, atol=1e-9)

    # Unweighted, the transformation differs.
    unweighted = transforms.PolyTransform.derive_transform(
        lists[0]['x'], lists[0]['y'], ref['x'], ref['y'], order=1)
    assert not np.allclose(mosaic.trans_list[0].px.parameters,
                           unweighted.px.parameters, rtol=1e-9, atol=1e-9)

    return None


def test_use_in_trans_and_w_combine():
    """detection_weights: w where use_in_trans is True, 0 where False."""
    sl = starlists.StarList(name=['a', 'b', 'c'], x=[1.0, 2.0, 3.0],
                            y=[1.0, 2.0, 3.0], m=[15.0, 15.0, 15.0])
    np.testing.assert_array_equal(align.detection_weights(sl), [1.0, 1.0, 1.0])

    sl['w'] = [0.5, 2.0, 0.0]
    np.testing.assert_array_equal(align.detection_weights(sl), [0.5, 2.0, 0.0])

    sl['use_in_trans'] = [True, False, True]
    np.testing.assert_array_equal(align.detection_weights(sl), [0.5, 0.0, 0.0])

    # Negative or non-finite weights are refused.
    for bad in (-1.0, np.nan):
        sl['w'] = [0.5, bad, 1.0]
        with pytest.raises(ValueError, match="'w'"):
            align.detection_weights(sl)

    return None


def _still_and_moving_lists(n_epochs=6, seed=9):
    """
    Lists with noisy anchors, a star that never moves and one that does.

    Parameters
    ----------
    n_epochs : int, optional
        Number of yearly lists, by default 6.
    seed : int, optional
        Random seed for the anchors, by default 9.

    Returns
    -------
    lists : list of StarList
        'still' sits at (100, 100) exactly; 'mover' moves 0.01 per year in
        x; 30 anchors scatter by 0.002.
    """
    rng = np.random.default_rng(seed)
    n = 30
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 18, n)
    names = [f'irs{i:02d}' for i in range(n)] + ['still', 'mover']

    lists = []
    for ee in range(n_epochs):
        x = np.concatenate([x0 + rng.normal(0, 0.002, n),
                            [100.0, 60.0 + 0.01 * ee]])
        y = np.concatenate([y0 + rng.normal(0, 0.002, n), [100.0, 60.0]])
        m = np.concatenate([m0, [15.0, 15.0]])
        n_here = len(x)
        sl = starlists.StarList(name=names, x=x, y=y, m=m, xe=np.full(n_here, 0.002),
                                ye=np.full(n_here, 0.002), me=np.full(n_here, 0.01))
        sl.meta['list_time'] = 2010.0 + ee
        lists.append(sl)

    return lists


def _fit_selection(monkeypatch, **kwargs):
    """
    Fit _still_and_moving_lists with MosaicSelfRef, recording the
    comparisons and 'still' after every aggregate update.

    Parameters
    ----------
    monkeypatch : pytest fixture
        Used to wrap the methods.
    **kwargs
        Extra MosaicSelfRef arguments.

    Returns
    -------
    msc : MosaicSelfRef
        The fitted mosaic.
    record : dict
        'n_compare': BIC comparisons run; 'still': the model of 'still'
        after each update_ref_table_aggregates call.
    """
    from flystar.startables import StarTable
    record = {'n_compare': 0, 'still': []}

    # Count the comparisons.
    orig_select = StarTable._select_models_by_bic
    def counting_select(self, *args, **kw):
        record['n_compare'] += 1
        return orig_select(self, *args, **kw)
    monkeypatch.setattr(StarTable, '_select_models_by_bic', counting_select)

    # Record 'still' after every aggregate update.
    orig_update = align.MosaicSelfRef.update_ref_table_aggregates
    def recording_update(self, *args, **kw):
        out = orig_update(self, *args, **kw)
        names = np.asarray(self.ref_table['name']).astype(str)
        still_model = self.ref_table['motion_model_used'][names == 'still'][0]
        record['still'].append(str(still_model))
        return out
    monkeypatch.setattr(align.MosaicSelfRef, 'update_ref_table_aggregates',
                        recording_update)

    msc = align.MosaicSelfRef(_still_and_moving_lists(), dr_tol=[0.05, 0.05],
                              dm_tol=None, outlier_tol=[None, None],
                              motion_models=['Fixed', 'Linear'], init_guess_mode='name',
                              verbose=0, **kwargs)
    msc.fit()

    return msc, record


@pytest.mark.parametrize('at, n_expected', [('iteration', 3), ('final', 1)])
def test_bic_runs_only_at_selection_points(monkeypatch, at, n_expected):
    """Comparisons: iters + 1 with 'iteration', 1 with 'final'."""
    msc, record = _fit_selection(monkeypatch, model_selection='bic',
                                 model_selection_at=at)
    assert record['n_compare'] == n_expected

    # Either way the output models are the BIC choices.
    tab = msc.ref_table
    assert tab['motion_model_used'][_row(tab, 'still')] == 'Fixed'
    assert tab['motion_model_used'][_row(tab, 'mover')] == 'Linear'
    assert tab['motion_model_selected'][_row(tab, 'mover')] == 'Linear'

    return None


def test_bic_choice_is_a_ceiling_between_selection_points(monkeypatch):
    """
    With 'iteration', 'still' stays Fixed through the second iteration's
    per-list fits; with 'final', the count rule makes it Linear there.
    """
    n_lists = 6

    # Updates n_lists .. 2 n_lists - 2 are the second iteration's per-list
    # fits, after the first selection point (update n_lists - 1).
    _, record = _fit_selection(monkeypatch, model_selection='bic',
                               model_selection_at='iteration')
    assert record['still'][n_lists - 1] == 'Fixed'
    assert set(record['still'][n_lists:2 * n_lists - 1]) == {'Fixed'}

    _, record = _fit_selection(monkeypatch, model_selection='bic',
                               model_selection_at='final')
    assert 'Linear' in record['still'][n_lists:2 * n_lists - 1]

    # The count rule alone gives Linear in the output.
    msc, _ = _fit_selection(monkeypatch)
    assert msc.ref_table['motion_model_used'][_row(msc.ref_table, 'still')] == 'Linear'
    assert 'motion_model_selected' not in msc.ref_table.colnames

    return None


def test_bootstrap_reuses_the_selection(monkeypatch):
    """The bootstrap compares no models; each draw keeps the selected model."""
    from flystar.startables import StarTable
    msc, record = _fit_selection(monkeypatch, model_selection='bic')
    n_before = record['n_compare']

    # Check every bootstrap fit keeps its requested (selected) model.
    orig_fit = StarTable.fit_motion_models
    kept = []
    def checking_fit(self, *args, **kw):
        out = orig_fit(self, *args, **kw)
        if 'motion_model_input' in self.colnames:
            used = np.asarray(self['motion_model_used']).astype(str)
            requested = np.asarray(self['motion_model_input']).astype(str)
            kept.append(np.array_equal(used, requested))
        return out
    monkeypatch.setattr(StarTable, 'fit_motion_models', checking_fit)

    msc.calc_bootstrap_errors(n_boot=5, calc_vel_in_bootstrap=True, verbose=False)
    assert record['n_compare'] == n_before
    assert len(kept) >= 5 and all(kept)

    return None


def test_selection_options_reject_bad_values():
    """model_selection, model_selection_at, min_epochs and min_baseline are checked."""
    lists = _still_and_moving_lists()
    bad = [{'model_selection': 'aic'}, {'model_selection_at': 'list'},
           {'min_epochs': {'Fixed': 2}}, {'min_baseline': {'Linera': 1.0}},
           {'min_baseline': 1.0}]
    for kwargs in bad:
        with pytest.raises(ValueError):
            align.MosaicSelfRef(lists, dr_tol=[0.05], **kwargs)

    return None


def _lists_with_extra_columns(n_lists=4, seed=3):
    """
    Lists with extra columns of several types, some in only some lists.

    Parameters
    ----------
    n_lists : int, optional
        Number of yearly lists, by default 4.
    seed : int, optional
        Random seed, by default 3.

    Returns
    -------
    lists : list of StarList
        Each list has 40 shuffled stars, a few dropped, two of them new to
        that list. Every list has 'flux' (float), 'flux_err' (float),
        'nimg' (int), 'flag' (bool) and 'filt' (string); even-numbered
        lists also have 'sharp' (masked float); list 1 alone has 'snr'.
    """
    rng = np.random.default_rng(seed)
    n = 40
    x0 = rng.uniform(20, 180, n)
    y0 = rng.uniform(20, 180, n)
    m0 = rng.uniform(13, 18, n)

    lists = []
    for ee in range(n_lists):
        # A shuffled subset of the stars, plus two seen only here.
        keep = rng.permutation(n)[:n - 3]
        names = np.array([f'irs_{i:02d}' for i in keep] + [f'new{ee}_a', f'new{ee}_b'])
        x = np.concatenate([x0[keep], rng.uniform(20, 180, 2)])
        y = np.concatenate([y0[keep], rng.uniform(20, 180, 2)])
        m = np.concatenate([m0[keep], [16.0, 17.0]])
        n_here = len(x)

        sl = starlists.StarList(name=names, x=x + rng.normal(0, 0.002, n_here),
                                y=y + rng.normal(0, 0.002, n_here), m=m,
                                xe=np.full(n_here, 0.002), ye=np.full(n_here, 0.002),
                                me=np.full(n_here, 0.01))

        # Extra columns of several types.
        sl['flux'] = 10**(-0.4 * (m - 25.0))
        sl['flux_err'] = 0.01 * sl['flux']
        sl['nimg'] = rng.integers(1, 9, n_here)
        sl['flag'] = rng.random(n_here) > 0.5
        sl['filt'] = np.array([f'F{ee}{i % 3}' for i in range(n_here)])
        if ee % 2 == 0:
            sharp = np.ma.masked_array(rng.normal(0, 0.1, n_here),
                                       mask=rng.random(n_here) > 0.7)
            sl['sharp'] = sharp
        if ee == 1:
            sl['snr'] = rng.uniform(5, 50, n_here)
        sl.meta['list_time'] = 2010.0 + ee
        lists.append(sl)

    return lists


def _assert_same_table(tab_a, tab_b):
    """
    Assert two ref_tables hold the same columns and values, in any order.

    Parameters
    ----------
    tab_a, tab_b : StarTable
        The tables to compare.

    Returns
    -------
    None
    """
    assert sorted(tab_a.colnames) == sorted(tab_b.colnames)
    assert len(tab_a) == len(tab_b)

    for col_name in tab_a.colnames:
        a, b = tab_a[col_name], tab_b[col_name]
        assert a.dtype == b.dtype, col_name

        # Same mask, then the same unmasked values.
        mask_a = np.ma.getmaskarray(a)
        mask_b = np.ma.getmaskarray(b)
        assert np.array_equal(mask_a, mask_b), col_name
        vals_a = np.asarray(np.ma.getdata(a))[~mask_a]
        vals_b = np.asarray(np.ma.getdata(b))[~mask_b]
        if vals_a.dtype.kind in 'fc':
            assert np.array_equal(vals_a, vals_b, equal_nan=True), col_name
        else:
            assert np.array_equal(vals_a, vals_b), col_name

    return None


@pytest.mark.parametrize('ref_index', [0, 1, 2])
@pytest.mark.parametrize('final_new_rows', [False, True])
def test_trimmed_columns_give_the_same_output_selfref(ref_index, final_new_rows):
    """MosaicSelfRef: carrying only the alignment columns changes nothing."""
    final = 'new_row' if final_new_rows else 'drop'
    tabs = {}
    for keep in ['all', None]:
        msc = align.MosaicSelfRef(_lists_with_extra_columns(), dr_tol=[0.05, 0.05],
                                  ref_index=ref_index, dm_tol=None,
                                  outlier_tol=[None, None],
                                  motion_models=['Fixed', 'Linear'],
                                  init_guess_mode='name', final_unmatched=final,
                                  final_ambiguous=final, keep_columns=keep, verbose=0)
        msc.fit()
        tabs[keep] = msc.ref_table

        # The full lists are back on the object after the fit.
        assert 'flux' in msc.star_lists[0].colnames

    # The reference list's extras are there, with every list filled.
    ref_cols = _lists_with_extra_columns()[ref_index].colnames
    for col_name in ['flux', 'flux_err', 'nimg', 'flag', 'filt']:
        assert tabs[None][col_name].shape[1] == 4
    assert ('sharp' in tabs[None].colnames) == ('sharp' in ref_cols)
    assert ('snr' in tabs[None].colnames) == ('snr' in ref_cols)

    _assert_same_table(tabs['all'], tabs[None])

    return None


def test_trimmed_columns_give_the_same_output_toref():
    """MosaicToRef: same output, with a catalog that has its own extras."""
    lists = _lists_with_extra_columns()

    # A catalog from list 0, with a column the lists share and one they lack.
    ref = Table(lists[0], copy=True)
    ref.remove_columns(['sharp'])
    ref['source_id'] = np.arange(len(ref), dtype=np.int64)
    ref['t'] = np.full(len(ref), 2010.0)

    tabs = {}
    for keep in ['all', None]:
        msc = align.MosaicToRef(ref, _lists_with_extra_columns(), dr_tol=[0.05, 0.05],
                                dm_tol=None, outlier_tol=[None, None],
                                motion_models=['Fixed', 'Linear'],
                                init_guess_mode='name', update_ref_orig=True,
                                keep_columns=keep, verbose=0)
        msc.fit()
        tabs[keep] = msc.ref_table
        assert 'source_id' in msc.ref_list.colnames

    assert 'source_id' in tabs[None].colnames
    _assert_same_table(tabs['all'], tabs[None])

    return None


def test_keep_columns_reach_the_callback():
    """A callback sees extras only if keep_columns names them (or 'all')."""
    seen = {}
    def callback(tab, nn):
        seen.setdefault(nn, set()).update(tab.colnames)
        return None

    for keep, expect in [(None, False), (['flux'], True), ('all', True)]:
        seen.clear()
        msc = align.MosaicSelfRef(_lists_with_extra_columns(), dr_tol=[0.05],
                                  dm_tol=None, outlier_tol=[None], init_guess_mode='name',
                                  keep_columns=keep, iter_callback=callback, verbose=0)
        msc.fit()

        # During the iterations, as asked; after the final pass, always.
        assert ('flux' in seen[0]) == expect
        assert 'flux' in seen[1]
        assert ('nimg' in seen[0]) == (keep == 'all')

    return None


def test_keep_columns_restores_lists_when_fit_fails(monkeypatch):
    """A fit that raises leaves the full lists on the object."""
    msc = align.MosaicSelfRef(_lists_with_extra_columns(), dr_tol=[0.05], dm_tol=None,
                              outlier_tol=[None], init_guess_mode='name', verbose=0)

    def boom(*args, **kwargs):
        raise RuntimeError('boom')
    monkeypatch.setattr(msc, 'match_lists', boom)

    with pytest.raises(RuntimeError):
        msc.fit()
    assert 'flux' in msc.star_lists[0].colnames
    assert msc._full_columns is None

    return None


def test_keep_columns_rejects_bad_values():
    """keep_columns must be None, 'all' or column names."""
    with pytest.raises(ValueError):
        align.MosaicSelfRef(_lists_with_extra_columns(), dr_tol=[0.05],
                            keep_columns=[1, 2])

    return None


def _bootstrap_mosaic(model, new_star=False, linear_star=False, frozen=False):
    """
    Fitted MosaicToRef with 30 fixed anchor stars and 3 stars of one motion model.

    Parameters
    ----------
    model : str
        Motion model of the 3 stars.
    new_star : bool
        Add a star that is only in the last list and not in the reference list.
    linear_star : bool
        Make the first anchor star, a00, a Linear star that is only in the first two lists.
    frozen : bool
        Hold the 3 stars' motion (update_ref_motion False).

    Returns
    -------
    mosaic : MosaicToRef
        After ``fit``.
    rows : numpy array of int
        The rows of the 3 stars in ``mosaic.ref_table``.
    """
    rng = np.random.default_rng(1)
    n_anchor, n_target, sig = 30, 3, 5e-4
    # Enough epochs that no single one dominates an orbit fit
    epochs = 2010. + np.linspace(0., 15., 24)
    mm = motion_model.motion_model_map()[model]
    fixed = {'t0': np.full(n_target, 2015.)}
    if model == 'Orbit':
        params = np.array([[16., 2012., .3, 50., 20., 40.],
                           [14., 2014., .5, 120., 100., 200.],
                           [18., 2016., .2, 70., 250., 300.]])
        start = params + np.array([.05, .01, .002, .1, .1, .1])
    else:
        slopes = {'vx': .01, 'vy': -.01, 'vx0': .01, 'vy0': -.01, 'ax': .001, 'ay': -.001, 'pi': .01}
        params = np.array([[slopes.get(p, 3. * (i + 1)) for p in mm.fit_param_names]
                           for i in range(n_target)])
    if model == 'Parallax':
        fixed.update({'ra': 266.4, 'dec': -29.0})
    x_t, y_t = mm().predict_positions(np.tile(epochs, (n_target, 1)), params, fixed_params_dict=dict(fixed))

    n = n_anchor + n_target
    names = np.array([f'a{i:02d}' for i in range(n_anchor)] + [f'target{i}' for i in range(n_target)])
    x = np.vstack([np.tile(rng.uniform(-10, 10, (n_anchor, 1)), len(epochs)), x_t])
    y = np.vstack([np.tile(rng.uniform(-10, 10, (n_anchor, 1)), len(epochs)), y_t])
    m = np.linspace(12., 18., n)

    def starlist(names, x, y, m, **meta):
        k = len(names)
        return starlists.StarList(name=names, x=x, y=y, m=m, xe=np.full(k, sig), ye=np.full(k, sig),
                                  me=np.full(k, .01), **meta)

    lists = []
    for e, epoch in enumerate(epochs):
        cols = [names, x[:, e] + rng.normal(0, sig, n), y[:, e] + rng.normal(0, sig, n), m]
        if new_star and epoch == epochs[-1]:
            cols = [np.append(c, v) for c, v in zip(cols, ('new', 11., 11., 15.03))]
        if linear_star and e >= 2:
            cols = [c[1:] for c in cols]
        lists.append(starlist(*cols, list_time=epoch, list_name=str(e)))

    ref = starlist(names, x[:, 0], y[:, 0], m)
    ref['x0'], ref['y0'], ref['t0'] = x[:, 0], y[:, 0], np.full(n, epochs[0])
    ref['motion_model_input'] = np.array(['Fixed'] * n_anchor + [model] * n_target, dtype='U12')
    if linear_star:
        ref['motion_model_input'][0] = 'Linear'
    ref['use_in_trans'] = np.arange(n) < n_anchor
    if frozen:
        ref['update_ref_motion'] = np.arange(n) < n_anchor
    if model == 'Orbit':
        for j, name in enumerate(mm.fit_param_names):
            ref[name] = np.append(np.full(n_anchor, np.nan), start[:, j])

    fixed_params = {'ra': 266.4, 'dec': -29.0} if model == 'Parallax' else None
    mosaic = align.MosaicToRef(ref, lists, dr_tol=[.6], dm_tol=[.1], trans_class=transforms.PolyTransform,
                               trans_args={'order': 1}, mag_trans=False, motion_models=['Fixed', model],
                               fixed_params_dict=fixed_params, update_ref_orig=True, init_guess_mode='name',
                               verbose=False)
    mosaic.fit()
    tab = mosaic.ref_table
    return mosaic, np.array([_row(tab, f'target{i}') for i in range(n_target)])


@pytest.mark.parametrize('model', [name for name in motion_model.motion_model_map() if name != 'Empty'])
def test_bootstrap_errors_for_every_motion_model(model):
    """
    The velocity bootstrap gives an error close to the fit's own error for every
    fitted parameter of every motion model.

    Orbit errors were all NaN: its fit starts from the current elements, and
    the bootstrap did not pass them. The list of models comes from
    motion_model_map, so a new model is tested as soon as it is added.
    """
    mosaic, rows = _bootstrap_mosaic(model)
    assert list(mosaic.ref_table['motion_model_used'][rows]) == [model] * 3
    mosaic.calc_bootstrap_errors(n_boot=30, seed=42, verbose=False)
    tab = mosaic.ref_table
    for param in motion_model.motion_model_map()[model].fit_param_names:
        boot = np.asarray(tab[param + '_err_boot'], dtype=float)[rows]
        assert np.all(np.isfinite(boot)) and np.all(boot > 0), param
        ratio = np.median(boot / np.asarray(tab[param + '_err'], dtype=float)[rows])
        assert 0.5 < ratio < 2, (param, ratio)

    return


def test_bootstrap_failed_orbit_fit_gives_nan(monkeypatch):
    """
    A star whose orbit fit fails in one iteration gets NaN errors.

    A failed fit returns its initial elements. Counted as a result, they would
    make the error too small.
    """
    mosaic, rows = _bootstrap_mosaic('Orbit')
    fit_one_star = motion_model.Orbit.fit_one_star
    calls = []

    def fail_once(self, t, x, y, xe, ye, valid, init_params, *args):
        # The 3 orbits are fit in row order: fail the first one in the second iteration.
        calls.append(1)
        if len(calls) == 4:
            valid = np.zeros_like(valid)
        return fit_one_star(self, t, x, y, xe, ye, valid, init_params, *args)

    monkeypatch.setattr(motion_model.Orbit, 'fit_one_star', fail_once)
    mosaic.calc_bootstrap_errors(n_boot=5, seed=42, verbose=False)
    assert len(calls) == 15
    for param in motion_model.Orbit.fit_param_names:
        err = np.asarray(mosaic.ref_table[param + '_err_boot'], dtype=float)[rows]
        np.testing.assert_array_equal(np.isfinite(err), [False, True, True], err_msg=param)

    return


def test_new_star_after_orbit_fit():
    """
    A star first seen after an orbit fit is added to the reference table.

    add_rows_for_new_stars built 2D rows for every column that is not 1D, and
    failed on orb_cov, which has shape (n_stars, 6, 6).
    """
    mosaic, rows = _bootstrap_mosaic('Orbit', new_star=True)
    tab = mosaic.ref_table
    i_new = np.flatnonzero(tab['n_detect'] == 1)
    assert len(i_new) == 1 and len(tab) == 34
    assert tab['orb_cov'].shape == (len(tab), 6, 6)
    assert np.all(np.isnan(tab['orb_cov'][i_new]))
    assert np.all(np.isfinite(tab['orb_cov'][rows]))
    assert list(tab['motion_model_used'][rows]) == ['Orbit'] * 3

    return


def test_bootstrap_when_no_star_keeps_a_model():
    """
    The velocity bootstrap runs when no star keeps one of the models in a draw.

    The only Linear star has 2 epochs. Draws with one of them leave the table
    without a vx column, which failed with KeyError. That star gets NaN
    errors, and the other stars keep theirs.
    """
    mosaic, rows = _bootstrap_mosaic('Acceleration', linear_star=True)
    tab = mosaic.ref_table
    assert tab['motion_model_used'][_row(tab, 'a00')] == 'Linear'

    mosaic.calc_bootstrap_errors(n_boot=10, seed=42, verbose=False)
    assert np.all(np.isnan(np.asarray(tab['vx_err_boot'], dtype=float)))
    for param in motion_model.Acceleration.fit_param_names:
        assert np.all(np.isfinite(np.asarray(tab[param + '_err_boot'], dtype=float)[rows])), param

    return


@pytest.mark.parametrize('model', ['Orbit', 'Linear'])
def test_bootstrap_frozen_stars_get_no_motion_error(model):
    """
    A star whose motion the fit held is not refit in the velocity bootstrap:
    its motion errors are NaN, while its position errors and the other
    stars' motion errors are still computed.
    """
    msc, rows = _bootstrap_mosaic(model, frozen=True)
    tab = msc.ref_table
    assert not np.any(np.asarray(tab['update_ref_motion'][rows], dtype=bool))

    msc.calc_bootstrap_errors(n_boot=5, seed=1, calc_vel_in_bootstrap=True, verbose=False)

    # The frozen stars: NaN in every motion error column. (Frozen Linear
    # stars without catalog vx, vy end up Fixed; Orbit stars stay Orbit.)
    boot_cols = [c for c in tab.colnames if c.endswith('_err_boot')]
    assert 'x0_err_boot' in boot_cols
    if model == 'Orbit':
        assert 'orb_P_err_boot' in boot_cols
    for col in boot_cols:
        assert np.all(np.isnan(np.asarray(tab[col][rows]))), col

    # Their positions still get the transformation error.
    detected = np.isfinite(np.asarray(tab['x'][rows]))
    assert np.all(np.isfinite(np.asarray(tab['xe_boot'][rows])[detected]))

    # The anchors (Fixed, not frozen) keep finite motion errors.
    anchors = np.setdiff1d(np.arange(len(tab)), rows)
    assert np.all(np.isfinite(np.asarray(tab['x0_err_boot'][anchors])))

    return None


def test_bootstrap_repeat_call_replaces_columns():
    """
    A second calc_bootstrap_errors call replaces the first one's columns,
    drops motion errors it does not recompute, and with update_errors adds
    its error to the starlist errors, not to the last total.
    """
    import copy

    ref = Table.read(f'{test_data_path}/ref_vel.lis', format='ascii')
    lists = [starlists.StarList.from_table(Table.read(f'{test_data_path}/{name}.lis', format='ascii'))
             for name in ('E', 'F')]
    msc = align.MosaicToRef(ref, lists, dr_tol=0.08, dm_tol=99, trans_class=transforms.PolyTransform,
                            trans_args={'order': 2}, mag_trans=False, trans_weights='both,var',
                            motion_models=['Linear'], use_ref_new=False, update_ref_orig=False,
                            init_guess_mode='name', verbose=False)
    msc.fit()
    xe_orig = np.array(msc.ref_table['xe'])

    # One call on a copy: the reference for the repeat call below.
    fresh = copy.deepcopy(msc)
    fresh.calc_bootstrap_errors(n_boot=5, seed=3, calc_vel_in_bootstrap=False, verbose=False)

    # First call with velocities, then a second without, same seed as fresh.
    msc.calc_bootstrap_errors(n_boot=5, seed=9, calc_vel_in_bootstrap=True, update_errors=True,
                              verbose=False)
    assert 'vx_err_boot' in msc.ref_table.colnames
    msc.calc_bootstrap_errors(n_boot=5, seed=3, calc_vel_in_bootstrap=False, update_errors=True,
                              verbose=False)
    tab = msc.ref_table

    # Columns replaced by this call's values; no motion errors left over.
    for col in ('xe_boot', 'ye_boot', 'me_boot'):
        np.testing.assert_array_equal(np.asarray(tab[col]), np.asarray(fresh.ref_table[col]), err_msg=col)
    assert not any(c.endswith('_err_boot') for c in tab.colnames)

    # The starlist errors are kept once; xe is their sum with the new xe_boot.
    np.testing.assert_array_equal(np.asarray(tab['xe_list']), xe_orig)
    np.testing.assert_array_equal(np.asarray(tab['xe']),
                                  np.hypot(xe_orig, np.asarray(tab['xe_boot'])))

    return None
