from flystar import transforms
import numpy as np

def test_evaluate_starlist_with_motion_model_input():
    """
    evaluate_starlist on a list with a motion_model_input column.

    Notes
    -----
    With only Fixed and Linear models, velocities are transformed. With a
    more complex model (Parallax), the motion parameters cannot be
    transformed and are set to NaN. Positions are transformed in both cases.
    """
    from flystar import starlists

    # x' = 10 + 2x, y' = 20 + 2y, so velocities scale by 2.
    trans = transforms.PolyTransform(1, [10.0, 2.0, 0.0], [20.0, 0.0, 2.0])

    def make_list(models):
        # Two stars with positions, velocities and parallaxes.
        sl = starlists.StarList(name=np.array(['a', 'b']), x=np.array([1.0, 2.0]),
                                y=np.array([3.0, 4.0]), m=np.array([15.0, 16.0]))
        sl['vx'] = np.array([0.1, 0.2])
        sl['vy'] = np.array([0.3, 0.4])
        sl['pi'] = np.array([0.01, 0.02])
        sl['motion_model_input'] = np.array(models)
        return sl

    # Fixed and Linear only: velocities are transformed.
    out = trans.evaluate_starlist(make_list(['Linear', 'Fixed']))
    np.testing.assert_allclose(out['x'], [12.0, 14.0])
    np.testing.assert_allclose(out['y'], [26.0, 28.0])
    np.testing.assert_allclose(out['vx'], [0.2, 0.4])
    np.testing.assert_allclose(out['vy'], [0.6, 0.8])

    # A Parallax star: motion parameters are set to NaN.
    out = trans.evaluate_starlist(make_list(['Linear', 'Parallax']))
    np.testing.assert_allclose(out['x'], [12.0, 14.0])
    assert np.all(np.isnan(out['vx'])) and np.all(np.isnan(out['pi']))

    return None


def test_PolyTransform_init_no_guess():
    px_init = [ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    py_init = [ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    
    t = transforms.PolyTransform(2, px_init, py_init)

    return

def test_evaluate_errors():
    px_init = [ 100.0, 0.99, 1e-6]
    py_init = [ 100.0, 1e-6, 0.99]
    
    foo = transforms.PolyTransform(1, px_init, py_init)

    x = np.random.rand(10) * 1000
    y = np.random.rand(10) * 1000
    xe = np.abs(np.random.randn(10) * 0.1)
    ye = np.abs(np.random.randn(10) * 0.1)

    xe_new, ye_new = foo.evaluate_error(x, y, xe, ye)

    assert np.abs(xe[0] - xe_new[0]) < 0.01
    assert np.abs(ye[0] - ye_new[0]) < 0.01

    assert np.abs(xe[1] - xe_new[1]) < 0.01
    assert np.abs(ye[1] - ye_new[1]) < 0.01

    assert np.abs(xe[2] - xe_new[2]) < 0.01
    assert np.abs(ye[2] - ye_new[2]) < 0.01

    return

def test_evaluate_velocities():
    px_init = [ 0.0, 0.99, 1e-6]
    py_init = [ 0.0, 1e-6, 0.99]
    
    foo = transforms.PolyTransform(1, px_init, py_init)

    x = np.random.rand(10) * 1000
    y = np.random.rand(10) * 1000
    xe = np.abs(np.random.randn(10) * 0.2)
    ye = np.abs(np.random.randn(10) * 0.2)
    vx = np.random.randn(10)
    vy = np.random.randn(10)
    vxe = np.abs(np.random.randn(10) * 0.1)
    vye = np.abs(np.random.randn(10) * 0.1)

    vx_new, vy_new = foo.evaluate_vel(x, y, vx, vy)
    vxe_new, vye_new = foo.evaluate_vel_err(x, y, vx, vy, xe, ye, vxe, vye)
    

    assert np.abs(vx[0] - vx_new[0]) < 0.05
    assert np.abs(vy[0] - vy_new[0]) < 0.05

    assert np.abs(vx[1] - vx_new[1]) < 0.05
    assert np.abs(vy[1] - vy_new[1]) < 0.05

    assert np.abs(vx[2] - vx_new[2]) < 0.05
    assert np.abs(vy[2] - vy_new[2]) < 0.05

    assert np.abs(vxe[0] - vxe_new[0]) < 0.05
    assert np.abs(vye[0] - vye_new[0]) < 0.05

    assert np.abs(vxe[1] - vxe_new[1]) < 0.05
    assert np.abs(vye[1] - vye_new[1]) < 0.05

    assert np.abs(vxe[2] - vxe_new[2]) < 0.05
    assert np.abs(vye[2] - vye_new[2]) < 0.05

    return

def test_0th_order_poly():
    # Test out a 0th order polynomial implementation.
    # Note that this isn't a true 0th order; but rather a 1st order
    # with the c1_* coefficieints fixed. But this is the way we
    # ALWAYS need it.

    px_init = [0.1]
    py_init = [25.0]

    ##########
    # Check PolyTransform initialization
    ##########
    trans = transforms.PolyTransform(0, px_init, py_init)

    assert len(trans.px.parameters) == 3
    assert len(trans.py.parameters) == 3
    assert trans.order == 0

    x_in = np.array([5.0, 10.0, 100.0])
    y_in = np.array([50.0, 100.0, 1000.0])

    # Test evaluation
    x_out, y_out = trans.evaluate(x_in, y_in)
    
    np.testing.assert_almost_equal(x_in + px_init[0], x_out, 4)
    np.testing.assert_almost_equal(y_in + py_init[0], y_out, 4)

    xe_in = np.array([0.1, 0.2, 0.1])
    ye_in = np.array([0.05, 0.1, 0.3])

    # Test errors
    xe_out, ye_out = trans.evaluate_error(x_in, y_in, xe_in, ye_in)
    
    np.testing.assert_almost_equal(xe_in, xe_out, 4)
    np.testing.assert_almost_equal(ye_in, ye_out, 4)

    # Test velocities. (almost the same code as errors
    vx_in = xe_in
    vy_in = ye_in
    vx_out, vy_out = trans.evaluate_vel(x_in, y_in, vx_in, vy_in)
    
    np.testing.assert_almost_equal(vx_in, vx_out, 4)
    np.testing.assert_almost_equal(vy_in, vy_out, 4)

    # Test velocity errors. 
    vxe_in = xe_in
    vye_in = ye_in
    vxe_out, vye_out = trans.evaluate_vel_err(x_in, y_in, vx_in, vy_in,
                                              xe_in, ye_in, vxe_in, vye_in)
    
    np.testing.assert_almost_equal(vx_in, vx_out, 4)
    np.testing.assert_almost_equal(vy_in, vy_out, 4)
    

    ##########
    # Check derive transform
    ##########
    x1 = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y1 = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

    x2 = x1 + 0.1
    y2 = y1 - 0.3

    x2[3] += 0.005
    x2[4] -= 0.004
    y2[3] += 0.006
    y2[4] -= 0.007

    trans = transforms.PolyTransform.derive_transform(x2, y2, x1, y1, 0)

    assert trans.order == 0
    assert len(trans.px.parameters) == 3
    assert len(trans.py.parameters) == 3

    x2_new, y2_new = trans.evaluate(x2, y2)

    np.testing.assert_almost_equal(x1, x2_new, 2)
    np.testing.assert_almost_equal(y1, y2_new, 2)
    
    return
    
def test_PolyTransform():
    # test the transformation
    x = np.random.uniform(low=0,high=1000,size=1000)
    y = np.random.uniform(low=0,high=1000,size=1000)
    x_err = 0.1*np.random.normal(size=1000)
    y_err = 0.1*np.random.normal(size=1000)

    xref = (x + 100.0)*.5
    yref = (y + 100.0)*.5

    x+= x_err
    y+= y_err
    
    t = transforms.PolyTransform.derive_transform(x,y,xref,yref,2)
    x_trans_err,y_trans_err = t.evaluate_error(x,x_err,y,y_err)
    x_trans, y_trans = t.evaluate(x,y)

    np.testing.assert_allclose(xref,x_trans,atol=0.3,rtol=1e-2)
    np.testing.assert_allclose(yref,y_trans,atol=0.3,rtol=1e-2)
    
    return

def test_LegTransform():
    # test the transformation
    x = np.arange(1, 1000, 1)
    y = np.arange(1000, 1, -1)
    x_err = np.random.normal(loc=0.0, scale=0.1, size=len(x))
    y_err = np.random.normal(loc=0.0, scale=0.1, size=len(x))
    xin = x + x_err
    yin = y + y_err

    # Test #1, simple 0th order shift
    xref = 100.0 + x
    yref = 100.0 + y
    
    t = transforms.LegTransform.derive_transform(xin, yin, xref, yref, 1)
    x_trans, y_trans = t.evaluate(xin, yin)

    np.testing.assert_allclose(xref, x_trans, atol=0.1, rtol=1e-2)
    np.testing.assert_allclose(yref, y_trans, atol=0.1, rtol=1e-2)
    
    # Test #2, 1st order 
    xref = 100.0 + x*0.92 + y*0.001
    yref = 100.0 + y*0.87 + x*0.023
    
    t = transforms.LegTransform.derive_transform(xin, yin, xref, yref, 1)
    x_trans, y_trans = t.evaluate(xin, yin)

    np.testing.assert_allclose(xref, x_trans, atol=0.1, rtol=1e-2)
    np.testing.assert_allclose(yref, y_trans, atol=0.1, rtol=1e-2)

    # Test #3, 1st order but fit with 2nd order
    t = transforms.LegTransform.derive_transform(xin, yin, xref, yref, 2)
    x_trans, y_trans = t.evaluate(xin, yin)

    np.testing.assert_allclose(xref, x_trans, atol=0.1, rtol=1e-2)
    np.testing.assert_allclose(yref, y_trans, atol=0.1, rtol=1e-2)
    
    return
