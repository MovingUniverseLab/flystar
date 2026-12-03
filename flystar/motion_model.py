import warnings
import numpy as np
from abc import ABC
from flystar import parallax
from astropy.time import Time
from scipy.optimize import OptimizeWarning, least_squares
from flystar import orbits
from flystar.orbits import (
    _angdiff, _nearest_angle, _cov_for_star,
    _cov_state, _elements_from_internal,
    _choose_branch, _element_jacobian,
)


def weight_from_sigma(sigma, valid=None):
    """
    Convert an uncertainty (sigma) array into a safe inverse-variance
    weight (1/sigma**2), for use in a weighted sum/average.

    A point with no real uncertainty information should contribute
    nothing to a weighted sum -- but naively computing 1/sigma**2 can
    instead produce an infinite or NaN weight (sigma is NaN/inf/exactly
    zero, or so small that squaring it underflows to zero), which would
    corrupt rather than exclude that point. This handles all of those
    cases uniformly: any sigma that doesn't produce a finite weight, or
    any point explicitly marked invalid via `valid`, gets a weight of
    exactly 0.

    This does NOT handle the "every point has weight 0" case for you --
    a weighted average built from these weights still needs its own
    explicit fallback for that (see combine_lists/fit_motion_models),
    since there's no single value this function could return that fixes
    an otherwise-undefined 0/0 average.

    Parameters
    ----------
    sigma : array-like
        Uncertainty values (any invalid/zero/overflow-inducing value is
        safely handled).
    valid : array-like of bool, optional
        If given, points where this is False also get weight 0,
        regardless of sigma, by default None.

    Returns
    -------
    weight : ndarray
        Same shape as sigma.
    """
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        weight = 1. / sigma**2
        if valid is not None:
            weight = np.where(valid, weight, 0.0)
    weight[~np.isfinite(weight)] = 0.0
    return weight


def broadcast_times(t, n_stars, caller='predict_positions'):
    """
    Normalize a time argument into an explicit (n_stars, n_times) grid.

    The SHAPE of `t` alone decides whether the times are shared across stars
    or are per-star. There is deliberately no inference from
    len(t) == n_stars: that used to be read as "one time per star", so the
    very same 1D array changed meaning depending on how many stars the table
    happened to contain, and a table whose star count coincided with its
    epoch count silently took the wrong branch.

    ==========================  ====================================
    `t`                         meaning
    ==========================  ====================================
    scalar                      one time, every star
    ``(n_times,)``              one shared grid, every star -- always,
                                even when n_times == n_stars
    ``(1, n_times)``            the same, written explicitly
    ``(n_stars, n_times)``      each star has its own times
    ==========================  ====================================

    To evaluate every star at its own single time, pass a column vector --
    ``t[:, np.newaxis]``, of shape ``(n_stars, 1)`` -- not a bare 1D array.
    Note that propagating a whole table to one new epoch does NOT need this:
    pass the scalar epoch and a per-star ``t0`` fixed parameter, and each
    star's dt = t - t0[star] already differs.

    Parameters
    ----------
    t : scalar or array-like
        Times, in one of the shapes above.
    n_stars : int
        Number of stars the times are being broadcast against.
    caller : str, optional
        Name used in the error message, by default 'predict_positions'.

    Returns
    -------
    ndarray, shape (n_stars, n_times)
        May be a read-only broadcast view -- do not write into it.
    """
    t = np.asarray(t, dtype=float)

    if t.ndim == 0:
        return np.full((n_stars, 1), float(t))
    if t.ndim == 1:
        return np.broadcast_to(t[np.newaxis, :], (n_stars, t.shape[0]))
    if t.ndim == 2:
        if t.shape[0] == n_stars:
            return t
        if t.shape[0] == 1:
            return np.broadcast_to(t, (n_stars, t.shape[1]))
        raise ValueError(
            f"{caller}: 2D time array must have one row per star -- got shape "
            f"{t.shape} for {n_stars} star(s). Pass a shared time grid as 1D "
            f"(n_times,), or per-star times as (n_stars, n_times); for one "
            f"time per star use t[:, np.newaxis], of shape ({n_stars}, 1)."
        )
    raise ValueError(
        f"{caller}: time array must be scalar, 1D (n_times,), or 2D "
        f"(n_stars, n_times) -- got a {t.ndim}D array of shape {t.shape}."
    )

    return t


def sigma_from_error(xe, ye, weighting='var'):
    """
    Convert x/y position errors into the sigma values a weighted fit
    should use, based on the requested weighting scheme.

    weighting : str, optional
        'var': sigma = ``abs(xe)``, ``abs(ye)``, so a later 1/sigma**2 gives
        true inverse-variance weighting (w=1/xe**2, 1/ye**2).
        'std': sigma = ``sqrt(abs(xe))``, ``sqrt(abs(ye))``, so the same later
        1/sigma**2 instead gives standard-error weighting (w=1/xe, 1/ye).
        By default 'var'.
    """
    if weighting=='std':
        return np.sqrt(np.abs(xe)), np.sqrt(np.abs(ye))
    elif weighting=='var':
        return np.abs(xe), np.abs(ye)
    else:
        warnings.warn("Invalid weighting, using default weighting scheme var.", UserWarning)
        return np.abs(xe), np.abs(ye)


# Allowed values of MotionModel.demote.
DEMOTE_OPTIONS = ('always', 'never', 'on-missing-init')


class MotionModel(ABC):
    name = "MotionModel"

    # Fit paramters: Shared fit parameters
    fit_param_names = []
    n_fit_params = len(fit_param_names)
    # Number of fit parameters/required observations in each direction
    n_params = int((n_fit_params + 1) / 2)

    # Fixed parameters: These are parameters that are required for the model, but are not
    # fit quantities. For example, RA and Dec in a parallax model.
    fixed_param_names = []
    required_fixed_param_names = []
    optional_fixed_params = {}

    fixed_meta_data = []

    # Fewest distinct epochs a star needs before this model is chosen for it.
    # None means n_params, the fewest that can determine the fit. A model can
    # ask for more when the minimal fit is too poorly constrained to be useful
    # (see Parallax). Only model selection uses it; the fit itself still runs
    # whenever it has n_params epochs. This is the default; a run overrides it
    # with the min_epochs argument of fit_motion_models or the aligners, read
    # through the module-level required_epochs(model, min_epochs).
    min_epochs = None

    # What to do with a star that requests this model but has fewer than
    # required_epochs() epochs. One of DEMOTE_OPTIONS:
    #   'always'          -- demote to the most complex model the epochs support.
    #   'never'           -- keep this model; the fit is skipped.
    #   'on-missing-init' -- keep this model only if the star already has finite
    #                        initial values for every fit parameter; else demote.
    demote = 'always'

    # Non-fit paramters: Custom paramters that will not be fit.
    # These parameters should be derived from the fit parameters and
    # they must exist as a variable on the model object

    def __init__(self, *args, **kwargs):
        """
        Make a motion model object. This object defines the fit and fixed parameters,
        and contains functions to fit the model to data and infer positions at given times.
        Each instance corresponds to a given motion model, not an individual star,
        and thus the fit values are only input/returned in functions, not stored in the object.

        Returns
        -------
        None

        Notes
        -----
        ``fixed_params_dict`` starts as None. A single-star ``fit`` stores the
        fixed parameters it used there, so a later ``predict_positions(t, params)``
        call without its own ``fixed_params_dict`` can fall back to them.
        """
        self.fixed_params_dict = None

        return None

    @classmethod
    def required_epochs(cls):
        """
        Fewest distinct epochs a star needs before this model is chosen.

        Returns
        -------
        int
            ``min_epochs`` if it is set, otherwise ``n_params``. Never less
            than ``n_params``.
        """
        if cls.min_epochs is None:
            return cls.n_params
        return max(int(cls.min_epochs), cls.n_params)

    @classmethod
    def keep_model_mask(cls, tab, rows):
        """
        Decide which under-detected stars keep this model instead of being demoted.

        Parameters
        ----------
        tab : StarTable or astropy Table
            Table holding the stars and any initial fit-parameter columns.
        rows : array of bool, shape = [len(tab)]
            Stars that requested this model but have fewer than
            ``required_epochs()`` epochs.

        Returns
        -------
        keep : numpy array, dtype=bool, shape = [rows.sum()]
            True where the star (in ``rows`` order) keeps this model.

        Notes
        -----
        Behavior follows the class attribute ``demote``. For
        ``'on-missing-init'``, a star keeps the model only if every column
        in ``fit_param_names`` exists and is finite for it. A partial set of
        initial parameters counts as missing.
        """
        n_rows = int(np.sum(rows))

        if cls.demote == 'always':
            return np.zeros(n_rows, dtype=bool)

        if cls.demote == 'never':
            return np.ones(n_rows, dtype=bool)

        # 'on-missing-init': every fit parameter needs a finite initial value.
        if not all(name in tab.colnames for name in cls.fit_param_names):
            return np.zeros(n_rows, dtype=bool)

        # Shape of finite_init: [N_fit_params, rows.sum()]
        finite_init = [
            np.isfinite(np.ma.filled(np.ma.asarray(tab[name][rows], dtype=float), np.nan))
            for name in cls.fit_param_names]
        has_init_params = np.all(finite_init, axis=0)

        return has_init_params

    def _check_param_dimensions(self, fit_params, fit_params_errs, fixed_params_dict):
        """Check that parameters is either a scalar or length of N_stars

        Parameters
        ----------
        fit_params: array-like
            Fit parameters, shape (N_fit_params,) or (n_stars, N_fit_params)
        fit_params_errs: array-like
            Errors of fit parameters, shape (N_fit_params,) or (n_stars, N_fit_params)
        fixed_params_dict : dict
            Dictionary of fixed parameters
        """
        N_stars = fit_params.shape[0] if fit_params.ndim > 1 else 1
        if fit_params_errs is not None:
            assert fit_params_errs.shape == fit_params.shape, "fit_params and fit_params_errs must have the same shape!"

        if fixed_params_dict is not None:
            for key, value in fixed_params_dict.items():
                # assert key in fixed_params_dict, f"Missing fixed parameter {key} in fixed_params_dict!"
                value = fixed_params_dict[key]
                if np.isscalar(value):
                    continue
                else:
                    assert len(value) == N_stars, f"Length of fixed parameter {key} must be either 1 or N_stars={N_stars}!"

        return

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Evaluate the model at the given time(s).

        Every concrete subclass overrides this. The time argument follows one
        contract across all of them, resolved by :func:`broadcast_times`:

        Parameters
        ----------
        t : scalar or array-like
            Time(s) at which to evaluate the model. The SHAPE decides
            whether the times are shared across stars or are per-star --
            nothing is inferred from ``len(t)`` matching ``N_stars``:

            ======================  =========================================
            ``t``                   meaning
            ======================  =========================================
            scalar                  one time, every star
            ``(N_times,)``          one shared grid, every star -- always,
                                    even when ``N_times == N_stars``
            ``(1, N_times)``        the same, written explicitly
            ``(N_stars, N_times)``  each star has its own times
            ======================  =========================================

            For one time per star, pass a column vector
            ``t[:, np.newaxis]`` of shape ``(N_stars, 1)`` -- not a bare 1D
            array. Any other shape raises ``ValueError`` rather than being
            guessed at. See :func:`broadcast_times`.
        fit_params : array-like
            Fit parameters, shape (N_fit_params,) or (N_stars, N_fit_params).
        fit_param_errs : array-like, optional
            Uncertainties on fit_params, same shape, by default None.
        fixed_params_dict : dict, optional
            Fixed (non-fit) parameters; see each subclass's
            fixed_param_names, by default None.

        Returns
        -------
        x, y (, xe, ye)
            Predicted positions, and uncertainties if fit_param_errs is
            given, with shape (N_stars, N_times) -- flattened when
            N_stars == 1 or N_times == 1.
        """
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)

        if fit_param_errs is None:
            return np.full_like(t, np.nan), np.full_like(t, np.nan)
            
        return np.full_like(t, np.nan), np.full_like(t, np.nan), np.full_like(t, np.inf), np.full_like(t, np.inf)

    def get_predicted_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Deprecated alias of :meth:`predict_positions`."""
        warnings.warn(f"{type(self).__name__}.get_predicted_positions is deprecated; use predict_positions instead.",
                      DeprecationWarning, stacklevel=2)
        return self.predict_positions(t, fit_params, fit_param_errs=fit_param_errs,
                                      fixed_params_dict=fixed_params_dict)

    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None, params_init_guess_dict=None, weighting='var',
                       absolute_sigma=True, fill_value=np.nan, verbose=True):
        """
        Fit a batch of stars at once (used both for the main fit and for
        fit()'s bootstrap iterations). Every concrete MotionModel subclass
        must override this -- there is no per-star fallback anymore, so a
        subclass that doesn't override it would otherwise silently inherit
        this stub and produce all-fill_value/inf fits with no warning. A
        subclass whose fit genuinely can't be vectorized across stars can
        still satisfy this same batch-in/batch-out signature by looping
        over stars internally (e.g. calling scipy.optimize.curve_fit once
        per row) -- nothing requires the implementation to be closed-form,
        only the interface to accept/return a whole batch at once.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement run_fit(t, x, y, xe, ye, valid, ...)."
        )

        return

    def fit(
        self, t, x, y, xe, ye,
        fixed_params_dict=None,
        params_init_guess_dict=None,
        weighting='var',
        absolute_sigma=True,
        fill_value=np.nan,
        return_chi2=False,
        bootstrap=0,
        seed=None,
        verbose=True
    ):
        """Fit stellar motion parameters -- for one star, or for a whole
        batch of stars at once.

        t, x, y, xe, ye : 1D, shape (n_epochs,)
            A single star's data. The caller is expected to have already
            filtered this down to that star's own real epochs -- no
            padding, nothing to mask.
        t, x, y, xe, ye : 2D, shape (n_stars, n_epochs)
            A batch of many stars packed into one rectangular array (this
            is the path StarTable.fit_motion_models uses for real
            performance -- run_fit is never called directly from outside
            this module). Since stars don't all have the same number of
            real epochs, some cells are padding; padding is marked by nan
            in x and/or y (this codebase's existing "no data" convention),
            not by a separate mask the caller has to build. valid =
            isfinite(x) & isfinite(y) is derived here and handed to
            run_fit(), which does the actual (closed-form, vectorized)
            solve for the whole batch in one call.

        Every concrete model's run_fit is closed-form, except Orbit, which
        loops over stars inside run_fit and calls a nonlinear solver.
        The single-star case wraps the star's data into a batch of one
        row (and, for bootstrap, into a batch of `bootstrap` rows -- one
        resampled subset/order of this star's epochs per row). Orbit may
        append a diagnostics dict as a fifth return value. Callers that
        unpack four names should slice ``result[:4]``.

        Parameters
        ----------
        t : array-like
            Times of measurements
        x : array-like
            x-coordinates
        y : array-like
            y-coordinates
        xe : array-like
            Uncertainty of x
        ye : array-like
            Uncertainty of y
        fixed_params_dict : dict, optional
            Dictionary of fixed parameters, see each motion model's fixed_param_names for details, by default None
        weighting : str, optional
            Use standard error weighting ('std': w=1/xe, 1/ye) or variance weighting ('var': w=1/xe**2, 1/ye**2), by default 'var'
        absolute_sigma : bool, optional
            Absolute sigma. If False, parameter errors are rescaled by the reduced chi^2, by default True
        fill_value : float, optional
            Fill value for parameters when not enough data points to fit model, by default np.nan
        return_chi2 : bool, optional
            Return chi^2 values along with parameters and uncertainties in params, param_errs, chi2_x, chi2_y, by default False.
            Ignored for the 2D (batch) case, which always returns all four.
        bootstrap : int, optional
            Bootstrapping uncertainties (single-star case only), by default 0
        seed : int, optional
            Seed for the random number generator, by default None
        verbose : bool, optional
            Print warning messages, by default True

        Returns
        -------
        params, param_errs(, chi2_x, chi2_y)
            Parameters, uncertainties, and chi squares if return_chi2 is True (always for the batch case). The corresponding parameter names are in self.fit_param_names.
        """
        t = np.asarray(t)
        x = np.asarray(x)
        y = np.asarray(y)
        xe = np.asarray(xe)
        ye = np.asarray(ye)

        # Silence OptimizeWarning only inside this call. catch_warnings restores
        # the caller's filters on exit, on every return path.
        with warnings.catch_warnings():
            if not verbose:
                warnings.simplefilter('ignore', OptimizeWarning)

            if t.ndim == 2:
                # Batch path: many stars packed into one rectangular array.
                # No separate mask is built or passed by the caller -- padding
                # epochs are wherever x or y is nan, and that's exactly what
                # isfinite picks out.
                valid = np.isfinite(x) & np.isfinite(y)
                result = self.run_fit(
                    t, x, y, xe, ye, valid,
                    fixed_params_dict=fixed_params_dict, params_init_guess_dict=params_init_guess_dict,
                    weighting=weighting, absolute_sigma=absolute_sigma,
                    fill_value=fill_value, verbose=verbose
                )
                return result

            for variable, name in zip([t, x, y, xe, ye], ['t', 'x', 'y', 'xe', 'ye']):
                assert np.ndim(variable) == 1, f"Input {name} array must be 1D (single star) or 2D (batch)! Got shape {np.shape(variable)}"
                if name != 't':
                    assert len(t) == len(variable), f'Input {name} must have the same length as t! Got len(t)={len(t)}, len({name})={len(variable)}'

            # Copy (rather than mutate the caller's dict) before filling in a
            # default t0 -- same convenience the old per-star run_fit() gave
            # Linear/Acceleration/Parallax when t0 wasn't supplied.
            fixed_params_dict = dict(fixed_params_dict) if fixed_params_dict is not None else {}
            if ('t0' in self.required_fixed_param_names) and ('t0' not in fixed_params_dict):
                fixed_params_dict['t0'] = np.average(t, weights=1. / np.hypot(xe, ye))
            # Remembered so a later self.predict_positions(t, params) call
            # (without its own fixed_params_dict) can fall back to what this
            # fit used -- same convenience the old per-star run_fit() provided.
            self.fixed_params_dict = fixed_params_dict

            n_obs = len(t)
            valid = np.ones((1, n_obs), dtype=bool)
            result = self.run_fit(
                t[np.newaxis, :], x[np.newaxis, :], y[np.newaxis, :], xe[np.newaxis, :], ye[np.newaxis, :], valid,
                fixed_params_dict=fixed_params_dict, params_init_guess_dict=params_init_guess_dict,
                weighting=weighting, absolute_sigma=absolute_sigma,
                fill_value=fill_value, verbose=verbose
            )
            # All run_fit implementations return a 5-tuple; diagnostics is {} for non-Orbit models.
            params, param_errs, chi2_x, chi2_y, diagnostics = result
            params, param_errs, chi2_x, chi2_y = params[0], param_errs[0], chi2_x[0], chi2_y[0]

            # Bootstrap errors
            if (bootstrap > 0) and (n_obs > self.n_params):
                rng = np.random.default_rng(seed)
                edx = np.arange(n_obs, dtype=int)
                # Precompute All Bootstrap Draws at Once
                # Ensure there are enough unique points in each bootstrap sample
                bdx_unique = np.stack([
                    rng.choice(edx, size=self.n_params, replace=False)
                    for _ in range(bootstrap)
                ])
                # Draw with replacement for the rest
                bdx_extra = np.stack([
                    rng.choice(edx, size=n_obs - self.n_params, replace=True)
                    for _ in range(bootstrap)
                ])
                bdx_all = np.hstack((bdx_unique, bdx_extra))  # shape (bootstrap, n_obs)

                # All bootstrap draws of this one star are fit in a single
                # run_fit call -- each draw is just a "row" with its own
                # resampled subset/order of this star's epochs (valid is
                # all-True since every entry in a row is a real, if repeated,
                # epoch).
                valid_boot = np.ones_like(bdx_all, dtype=bool)
                bb_result = self.run_fit(
                    t[bdx_all], x[bdx_all], y[bdx_all], xe[bdx_all], ye[bdx_all], valid_boot,
                    fixed_params_dict=fixed_params_dict, params_init_guess_dict=params_init_guess_dict,
                    weighting=weighting, absolute_sigma=absolute_sigma,
                    fill_value=fill_value, verbose=verbose
                )
                bb_params, bb_param_errs = bb_result[0], bb_result[1]

                # Save the errors from the bootstrap
                param_errs = np.std(bb_params, axis=0)

                # Account for odd case
                inf_errs = np.all(bb_param_errs == np.inf, axis=0)
                param_errs[inf_errs] = 0.0

        if return_chi2:
            # Drop the length-1 star axis so a per-star caller sees
            # scalars and a (6, 6) covariance, not a batch of one.
            # diagnostics is {} for non-Orbit models.
            squeezed = {}
            for key, val in diagnostics.items():
                arr = np.asarray(val)
                if arr.shape[:1] == (1,):
                    squeezed[key] = arr[0]
                else:
                    squeezed[key] = arr
            return params, param_errs, chi2_x, chi2_y, squeezed

        return params, param_errs


    # def calc_chi2(self, dt, x, y, x_wt, y_wt, popt_x, popt_y, reduced=False, parallax=False):
    #     X_mat_t = np.vander(dt, 2)
    #     residual_x = x - X_mat_t @ popt_x
    #     residual_y = y - X_mat_t @ popt_y

    #     W_mat_x = np.diag(x_wt)
    #     W_mat_y = np.diag(y_wt)

    #     chi2_x = residual_x.T @ W_mat_x @ residual_x
    #     chi2_y = residual_y.T @ W_mat_y @ residual_y

    #     if reduced:
    #         if len(dt) == self.n_params:
    #             return np.inf, np.inf
    #         if not parallax:
    #             degree_of_freedom = len(x) - self.n_params
    #         else:
    #             degree_of_freedom = 2*len(x) - len(self.fit_param_names)
    #         chi2_x, chi2_y = chi2_x / degree_of_freedom, chi2_y / degree_of_freedom
    #     return chi2_x, chi2_y

    def calc_chi2(self, t, x, y, xe, ye, fit_params, fixed_params_dict=None, reduced=False, parallax=False):
        """
        Get the chi^2 value for the input motion model parameters and data.

        Parameters
        ----------
        t, x, y, xe, ye : array-like, shape (N_times,)
            One star's times, positions, and position uncertainties.
        fit_params : array-like, shape (N_fit_params,)
            Motion model parameters, ordered as in ``fit_param_names``.
        fixed_params_dict : dict, optional
            Fixed (non-fit) parameters, by default None.
        reduced : bool, optional
            Divide by the degrees of freedom, by default False.
        parallax : bool, optional
            Count degrees of freedom jointly over x and y, as for the
            Parallax model, by default False.

        Returns
        -------
        chi2x, chi2y : float
            Chi^2 (or reduced chi^2) in each direction.
        """

        # Model positions at the data times.
        x_pred, y_pred = self.predict_positions(t, fit_params, fixed_params_dict=fixed_params_dict)
        chi2x = np.sum((x - x_pred)**2 / xe**2)
        chi2y = np.sum((y - y_pred)**2 / ye**2)
        if reduced:
            if len(t) == self.n_params:
                return np.inf, np.inf
            if parallax:
                degree_of_freedom = 2*len(x) - len(self.fit_param_names)
            else:
                degree_of_freedom = len(x) - self.n_params
            chi2x, chi2y = chi2x / degree_of_freedom, chi2y / degree_of_freedom
        return chi2x, chi2y

class Empty(MotionModel):
    name = "Empty"
    fit_param_names = []
    fixed_param_names = []
    required_fixed_param_names = []
    optional_fixed_params = {}

    n_fit_params = len(fit_param_names)
    # Number of fit parameters/required observations in each direction
    n_params = int((n_fit_params + 1) / 2)

    def __init__(self, **kwargs):
        """Empty motion model, returns nan for values and inf for uncertainties.
        """
        super().__init__()
        return

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Predicted positions (and uncertainties, if fit_param_errs is provided) at time t of Empty model.

        Parameters
        ----------
        t : scalar or array-like
            Time(s) in decimal years. Shape rules are in
            :meth:`MotionModel.predict_positions` / :func:`broadcast_times`.
        fit_params : array-like
            Fit parameters, shape (N_fit_params,) or (N_stars, N_fit_params)
        fit_param_errs : array-like, optional
            Uncertainties for fit parameters, not applicable for Empty model, by default None
        fixed_params_dict : dict, optional
            Not applicable for Empty model, by default None

        Returns
        -------
        x, y (, xe, ye)
            Predicted position (and uncertainties) of Empty model, shape (N_times,)
        """
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)

        fit_params = np.atleast_2d(fit_params)  # (N_stars, N_fit_params)

        N_stars = fit_params.shape[0]
        # See broadcast_times: t's shape alone says shared-grid vs per-star.
        N_times = broadcast_times(t, N_stars, caller='Empty.predict_positions').shape[1]

        x = np.full((N_stars, N_times), np.nan)
        y = np.full((N_stars, N_times), np.nan)

        if N_stars == 1 or N_times == 1:
            # Same squeeze convention as every other model
            x = x.flatten()
            y = y.flatten()

        if fit_param_errs is None:
            return x, y
        return x, y, np.full_like(x, np.inf), np.full_like(y, np.inf)

    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None, params_init_guess_dict=None, weighting='var',
                       absolute_sigma=True, fill_value=np.nan, verbose=True):
        """
        Batch fit for many stars at once. Empty's "fit" never looks at any
        data -- it's always fill_value/inf regardless of what's passed in
        -- so there's no actual computation to batch. This exists purely
        so that a table containing some Empty stars (there is almost
        always at least a handful, e.g. stars with 0 valid epochs)
        doesn't force the caller to spin up a
        multiprocessing pool -- and pay its real, fixed per-worker spawn
        cost -- just to run this trivial, zero-cost case one star at a time.

        Parameters
        ----------
        t, x, y, xe, ye, valid : array-like, shape (n_stars, n_epochs)
            Unused -- accepted only for interface consistency with other
            motion models' run_fit.
        fixed_params_dict, weighting, absolute_sigma : unused.
        fill_value : float, optional
            Fill value for parameters when not enough data points to fit model, by default np.nan
        verbose : bool, optional
            Print warning messages, by default True

        Returns
        -------
        params : ndarray, shape (n_stars, 0)
        param_errs : ndarray, shape (n_stars, 0)
        chi2_x, chi2_y : ndarray, shape (n_stars,), all nan
        """
        n_stars = t.shape[0]
        params = np.full((n_stars, self.n_fit_params), fill_value)
        param_errs = np.full((n_stars, self.n_fit_params), np.inf)
        chi2x = np.full(n_stars, np.nan)
        chi2y = np.full(n_stars, np.nan)
        return params, param_errs, chi2x, chi2y, {}


class Fixed(MotionModel):
    """
    A non-moving motion model for a star on the sky.
    """
    name = "Fixed"
    fit_param_names = ['x0','y0']
    fixed_param_names = []
    required_fixed_param_names = []
    optional_fixed_params = {}

    n_fit_params = len(fit_param_names)
    # Number of fit parameters/required observations in each direction
    n_params = int((n_fit_params + 1) / 2)

    def __init__(self, **kwargs):
        # Must call after setting parameters.
        # This checks for proper parameter formatting.
        super().__init__()
        return

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Predicted positions (and uncertainties, if fit_param_errs is provided) at time t of Fixed model.

        Parameters
        ----------
        t : scalar or array-like
            Time(s) in decimal years. Shape rules are in
            :meth:`MotionModel.predict_positions` / :func:`broadcast_times`.
        fit_params : array-like
            x0, y0 in shape (N_fit_params,) or (N_stars, N_fit_params)
        fit_param_errs : array-like, optional
            Uncertainties for x0, y0 in shape (N_fit_params,) or (N_stars, N_fit_params), by default None
        fixed_params_dict : dict, optional
            Not applicable for Fixed, by default None

        Returns
        -------
        x, y (, xe, ye)
            Predicted position (and uncertainties) of Fixed model, shape (N_stars, N_times), or (N_times,) if N_stars=1, or (N_stars,) if N_times=1
        """
        fit_params = np.atleast_2d(fit_params)  # (N_stars, N_fit_params)
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)

        N_stars = fit_params.shape[0]
        # See broadcast_times: t's shape alone says shared-grid vs per-star.
        t_grid = broadcast_times(t, N_stars, caller='Fixed.predict_positions')  # (N_stars, N_times)
        N_times = t_grid.shape[1]
        x0, y0 = fit_params.T  # Each shape (N_stars,)

        # Fixed is time-independent: t_grid only sets the (N_stars, N_times)
        # output shape. Multiplying by 0 keeps a nan time as a nan position.
        x = x0[:, np.newaxis] + 0.0 * t_grid  # Shape (N_stars, N_times)
        y = y0[:, np.newaxis] + 0.0 * t_grid  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x = x.flatten()
            y = y.flatten()

        if fit_param_errs is None:
            return x, y

        fit_param_errs = np.atleast_2d(fit_param_errs)  # (N_stars, N_fit_params)
        x0_err, y0_err = fit_param_errs.T

        # Return results in (N_stars, N_times) shape
        x_err = np.broadcast_to(x0_err[:, np.newaxis], (N_stars, N_times))
        y_err = np.broadcast_to(y0_err[:, np.newaxis], (N_stars, N_times))

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x_err = x_err.flatten()
            y_err = y_err.flatten()

        return x, y, x_err, y_err

    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None, params_init_guess_dict=None, weighting='var',
                       absolute_sigma=True, fill_value=np.nan, verbose=True):
        """
        Batch fit for many stars at once. Fixed's fit is closed-form (a
        weighted average -- no iterative optimizer), so nothing about it
        actually requires fitting one star at a time; this fits the whole
        batch in one pass instead of looping (or spinning up
        multiprocessing for) each star individually.

        Parameters
        ----------
        t, x, y, xe, ye : array-like, shape (n_stars, n_epochs)
            Per-star, per-epoch data. Entries where `valid` is False are
            ignored -- their content does not matter (e.g. they can be NaN
            placeholders for undetected epochs).
        valid : array-like of bool, shape (n_stars, n_epochs)
            Which entries are usable for each star.
        fixed_params_dict : dict, optional
            Unused -- Fixed has no fixed params -- accepted only so callers
            can call run_fit() uniformly across motion models (e.g.
            Linear requires fixed_params_dict={'t0': ...}), by default None.
        weighting : str, optional
            'var' (w=1/xe**2, 1/ye**2) or 'std' (w=1/xe, 1/ye), by default 'var'
        absolute_sigma : bool, optional
            If False, parameter errors are rescaled by the reduced chi^2, by default True
        fill_value : float, optional
            Fill value for parameters when not enough data points to fit model, by default np.nan
        verbose : bool, optional
            Print warning messages, by default True

        Returns
        -------
        params : ndarray, shape (n_stars, 2)
        param_errs : ndarray, shape (n_stars, 2)
        chi2_x, chi2_y : ndarray, shape (n_stars,)
        """
        n_valid = valid.sum(axis=1)
        has_data = n_valid >= self.n_params  # degree_of_freedom >= 0

        if verbose and np.any(~has_data):
            warnings.warn(
                f'Not enough data points to fit model for {np.sum(~has_data)} star(s). '
                f'Setting parameters to {fill_value} and uncertainties to np.inf.',
                OptimizeWarning, stacklevel=2
            )

        sigma_x, sigma_y = sigma_from_error(xe, ye, weighting=weighting)
        x_wt = weight_from_sigma(sigma_x, valid)
        y_wt = weight_from_sigma(sigma_y, valid)

        x_wt_sum = x_wt.sum(axis=1)
        y_wt_sum = y_wt.sum(axis=1)
        x_masked = np.where(valid, x, 0.0)
        y_masked = np.where(valid, y, 0.0)

        with np.errstate(divide='ignore', invalid='ignore'):
            x0 = (x_masked * x_wt).sum(axis=1) / x_wt_sum
            y0 = (y_masked * y_wt).sum(axis=1) / y_wt_sum
            x0e = 1. / np.sqrt(x_wt_sum)
            y0e = 1. / np.sqrt(y_wt_sum)

        params = np.column_stack([x0, y0])
        param_errs = np.column_stack([x0e, y0e])

        # chi2: Fixed's prediction is time-independent (x_pred == x0 for every
        # epoch). Weighted with x_wt/y_wt -- the same (weighting-scheme)
        # weights the fit itself used, as in Linear/Acceleration/Parallax --
        # NOT a re-derived 1/xe**2. Those two only coincide for
        # weighting='var'; under weighting='std' the fit's weight is 1/xe, so
        # dividing by xe**2 here would report a chi2 inconsistent with the fit
        # (and, via the absolute_sigma=False rescaling below, wrong parameter
        # errors that disagree with scipy.optimize.curve_fit). Using the
        # weights also makes an epoch with unusable xe/ye (weight 0) drop out
        # of chi2 cleanly instead of poisoning the whole sum with nan.
        with np.errstate(divide='ignore', invalid='ignore'):
            chi2x = (x_wt * (x_masked - x0[:, np.newaxis])**2).sum(axis=1)
            chi2y = (y_wt * (y_masked - y0[:, np.newaxis])**2).sum(axis=1)

        if not absolute_sigma:
            dof = n_valid - self.n_params
            dof_pos = dof > 0
            with np.errstate(divide='ignore', invalid='ignore'):
                reduced_chi2x = np.where(dof_pos, chi2x / np.where(dof_pos, dof, 1), 1.0)
                reduced_chi2y = np.where(dof_pos, chi2y / np.where(dof_pos, dof, 1), 1.0)
            param_errs[:, 0] = np.where(dof_pos, param_errs[:, 0] * np.sqrt(reduced_chi2x), np.inf)
            param_errs[:, 1] = np.where(dof_pos, param_errs[:, 1] * np.sqrt(reduced_chi2y), np.inf)
            if verbose and np.any(has_data & ~dof_pos):
                warnings.warn(
                    'Degree of freedom <= 0 for some star(s). Covariance of the parameters could not be '
                    'estimated. Setting parameter uncertainties to np.inf.',
                    OptimizeWarning, stacklevel=2
                )

        # Not-enough-data stars: overwrite with fill_value/inf/nan regardless
        # of whatever the (meaningless, e.g. 0/0) computation above produced.
        params[~has_data] = fill_value
        param_errs[~has_data] = np.inf
        chi2x[~has_data] = np.nan
        chi2y[~has_data] = np.nan

        return params, param_errs, chi2x, chi2y, {}

class Linear(MotionModel):
    """
    A 2D linear motion model for a star on the sky.
    """
    name = "Linear"
    fit_param_names = ['x0', 'vx', 'y0', 'vy']
    required_fixed_param_names = ['t0']
    optional_fixed_params = {}
    fixed_param_names = required_fixed_param_names + list(optional_fixed_params.keys())

    n_fit_params = len(fit_param_names)
    # Number of fit parameters/required observations in each direction
    n_params = int((n_fit_params + 1) / 2)

    def __init__(self, **kwargs):
        # Must call after setting parameters.
        # This checks for proper parameter formatting.
        super().__init__()
        return

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Model positions (and uncertainties, if fit_param_errs is provided) at time t of Linear model.

        Parameters
        ----------
        t : scalar or array-like
            Time(s) in decimal years. Shape rules are in
            :meth:`MotionModel.predict_positions` / :func:`broadcast_times`.
        fit_params : array-like
            x0, vx, y0, vy in shape (N_fit_params,) or (N_stars, N_fit_params)
        fit_param_errs : array-like, optional
            Uncertainties of fit parameters in shape (N_fit_params,) or (N_stars, N_fit_params), by default None
        fixed_params_dict : dict, optional
            t0, shape (1,) or (N_stars,). Falls back to the fixed parameters
            stored by the last single-star ``fit``, by default None.

        Returns
        -------
        x, y (, xe, ye)
            Predicted positions (and uncertainties, if fit_param_errs is provided) with shape (N_stars, N_times), or (N_times,) if N_stars=1, or (N_stars,) if N_times=1
        """
        if fixed_params_dict is None:
            fixed_params_dict = self.fixed_params_dict or {}
        assert 't0' in fixed_params_dict, "Fixed parameter t0 is required for Linear model."
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)

        fit_params = np.atleast_2d(fit_params)  # (N_stars, N_fit_params)

        N_stars = fit_params.shape[0]
        # See broadcast_times: t's shape alone says shared-grid vs per-star.
        t_grid = broadcast_times(t, N_stars, caller='Linear.predict_positions')  # (N_stars, N_times)
        N_times = t_grid.shape[1]

        x0, vx, y0, vy = fit_params.T  # Each shape (N_stars,)
        t0 = np.broadcast_to(np.atleast_1d(fixed_params_dict['t0']), (N_stars,))

        dt = t_grid - np.asarray(t0)[:, np.newaxis]  # Shape (N_stars, N_times)

        # x = x0 + vx * dt, per star (rows) and time (columns).
        x = x0[:, np.newaxis] + vx[:, np.newaxis] * dt  # Shape (N_stars, N_times)
        y = y0[:, np.newaxis] + vy[:, np.newaxis] * dt  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x = x.flatten()
            y = y.flatten()

        if fit_param_errs is None:
            return x, y

        fit_param_errs = np.atleast_2d(fit_param_errs)  # (N_stars, N_fit_params)
        x0_err, vx_err, y0_err, vy_err = fit_param_errs.T   # Each shape (N_stars,)
        x_err = np.hypot(x0_err[:, np.newaxis], vx_err[:, np.newaxis] * dt)  # Shape (N_stars, N_times)
        y_err = np.hypot(y0_err[:, np.newaxis], vy_err[:, np.newaxis] * dt)  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x_err = x_err.flatten()
            y_err = y_err.flatten()
        return x, y, x_err, y_err


    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None, params_init_guess_dict=None, weighting='var',
                       absolute_sigma=True, fill_value=np.nan, verbose=True):
        """
        Batch fit for many stars at once. Linear's weighted least-squares
        fit is closed-form (the normal equations, no iterative optimizer)
        -- so, like Fixed, it doesn't actually need to run one star at a
        time. Rather than building a full (n_epochs, n_epochs) diagonal
        weight matrix and calling np.linalg.pinv/matrix_rank (SVD-based)
        per star -- wasteful work for what's always exactly a 2x2 system
        -- this computes the five weighted sums the 2x2 normal-equations
        matrix needs via vectorized .sum(axis=1) calls across the whole
        batch, and solves/inverts that 2x2 system with its closed-form
        (adjugate-over-determinant) formula.

        Parameters
        ----------
        t, x, y, xe, ye : array-like, shape (n_stars, n_epochs)
            Per-star, per-epoch data. Entries where `valid` is False are
            ignored -- their content does not matter (e.g. they can be NaN
            placeholders for undetected epochs).
        valid : array-like of bool, shape (n_stars, n_epochs)
            Which entries are usable for each star.
        fixed_params_dict : dict, optional
            Must contain 't0', either a scalar or shape (n_stars,), by default None.
        weighting : str, optional
            'var' (w=1/xe**2, 1/ye**2) or 'std' (w=1/xe, 1/ye), by default 'var'
        absolute_sigma : bool, optional
            If False, parameter errors are rescaled by the reduced chi^2, by default True
        fill_value : float, optional
            Fill value for parameters when not enough data points to fit model, by default np.nan
        verbose : bool, optional
            Print warning messages, by default True

        Returns
        -------
        params : ndarray, shape (n_stars, 4) -- [x0, vx, y0, vy]
        param_errs : ndarray, shape (n_stars, 4)
        chi2_x, chi2_y : ndarray, shape (n_stars,)
        """
        assert fixed_params_dict is not None and 't0' in fixed_params_dict, \
            "Linear.run_fit requires fixed_params_dict={'t0': ...}."

        n_stars, n_epochs = t.shape
        t0 = np.broadcast_to(np.atleast_1d(fixed_params_dict['t0']), (n_stars,)).astype(float)
        dt = t - t0[:, np.newaxis]

        n_valid = valid.sum(axis=1)
        has_data = n_valid >= self.n_params  # degree_of_freedom >= 0

        if verbose and np.any(~has_data):
            warnings.warn(
                f'Not enough data points to fit model for {np.sum(~has_data)} star(s). '
                f'Setting parameters to {fill_value} and uncertainties to np.inf.',
                OptimizeWarning, stacklevel=2
            )

        sigma_x, sigma_y = sigma_from_error(xe, ye, weighting=weighting)
        x_wt = weight_from_sigma(sigma_x, valid)
        y_wt = weight_from_sigma(sigma_y, valid)

        dt_m = np.where(valid, dt, 0.0)
        x_m = np.where(valid, x, 0.0)
        y_m = np.where(valid, y, 0.0)

        def solve(wt, val_m):
            # Weighted normal-equations matrix for [v, x0] (basis [dt, 1]):
            #   [[Swdt2, Swdt], [Swdt, Sw]] @ [v, x0] = [Swdtv, Swv]
            # Solved and inverted in closed form (2x2 adjugate/det) rather
            # than via np.linalg.pinv/matrix_rank.
            Sw = wt.sum(axis=1)
            Swdt = (wt * dt_m).sum(axis=1)
            Swdt2 = (wt * dt_m**2).sum(axis=1)
            Swv = (wt * val_m).sum(axis=1)
            Swdtv = (wt * dt_m * val_m).sum(axis=1)

            det = Swdt2 * Sw - Swdt**2
            # Singular (e.g. every valid epoch at the same time): a direct
            # determinant tolerance instead of an SVD-based matrix_rank check.
            scale = np.maximum(Sw * Swdt2, np.finfo(float).tiny)
            singular = has_data & (np.abs(det) <= 1e-12 * scale)

            with np.errstate(divide='ignore', invalid='ignore'):
                v = (Sw * Swdtv - Swdt * Swv) / det
                v0 = (Swdt2 * Swv - Swdt * Swdtv) / det
                v_err = np.sqrt(Sw / det)
                v0_err = np.sqrt(Swdt2 / det)

            if verbose and np.any(singular):
                warnings.warn(
                    'Singular matrix. Covariance of the parameters could not be estimated. '
                    'Setting parameter uncertainties to np.inf.',
                    OptimizeWarning, stacklevel=2
                )
            v_err[singular] = np.inf
            v0_err[singular] = np.inf
            # A singular system (e.g. every valid epoch at the same time) has
            # no well-defined [v, x0] split -- only their particular combination
            # is constrained -- so unlike np.linalg.pinv's arbitrary
            # minimum-norm choice, report fill_value here rather than a
            # specific-but-meaningless number. The error is inf either way,
            # so nothing downstream should be trusting this value regardless.
            v[singular] = fill_value
            v0[singular] = fill_value

            return v0, v, v0_err, v_err, singular

        x0, vx, x0e, vxe, singular_x = solve(x_wt, x_m)
        y0, vy, y0e, vye, singular_y = solve(y_wt, y_m)

        params = np.column_stack([x0, vx, y0, vy])
        param_errs = np.column_stack([x0e, vxe, y0e, vye])

        # chi2 = weighted sum of squared residuals (residual.T @ W @ residual),
        # using the same (weighting-scheme) weights the fit itself used.
        with np.errstate(divide='ignore', invalid='ignore'):
            chi2x = (x_wt * (x_m - (vx[:, np.newaxis] * dt_m + x0[:, np.newaxis]))**2).sum(axis=1)
            chi2y = (y_wt * (y_m - (vy[:, np.newaxis] * dt_m + y0[:, np.newaxis]))**2).sum(axis=1)
        # A singular fit has no real params to compute a residual from
        # (regardless of what fill_value happens to be) -- nan them
        # explicitly rather than relying on fill_value being nan.
        chi2x[singular_x] = np.nan
        chi2y[singular_y] = np.nan

        if not absolute_sigma:
            dof = n_valid - self.n_params
            dof_pos = dof > 0
            with np.errstate(divide='ignore', invalid='ignore'):
                reduced_chi2x = np.where(dof_pos, chi2x / np.where(dof_pos, dof, 1), 1.0)
                reduced_chi2y = np.where(dof_pos, chi2y / np.where(dof_pos, dof, 1), 1.0)
            param_errs[:, 0] = np.where(dof_pos, param_errs[:, 0] * np.sqrt(reduced_chi2x), np.inf)
            param_errs[:, 1] = np.where(dof_pos, param_errs[:, 1] * np.sqrt(reduced_chi2x), np.inf)
            param_errs[:, 2] = np.where(dof_pos, param_errs[:, 2] * np.sqrt(reduced_chi2y), np.inf)
            param_errs[:, 3] = np.where(dof_pos, param_errs[:, 3] * np.sqrt(reduced_chi2y), np.inf)
            if verbose and np.any(has_data & ~dof_pos):
                warnings.warn(
                    'Degree of freedom <= 0 for some star(s). Covariance of the parameters could not be '
                    'estimated. Setting parameter uncertainties to np.inf.',
                    OptimizeWarning, stacklevel=2
                )

        # Not-enough-data and singular stars: overwrite with fill_value/inf/nan
        # regardless of whatever the (meaningless, e.g. 0/0, or inf*nan from
        # the absolute_sigma=False rescaling above) computation produced.
        # This must come last -- e.g. the rescaling above would otherwise
        # silently turn a singular star's correct inf error into nan
        # (inf * sqrt(nan) == nan, not inf).
        params[~has_data] = fill_value
        param_errs[~has_data] = np.inf
        chi2x[~has_data] = np.nan
        chi2y[~has_data] = np.nan
        param_errs[singular_x, 0] = np.inf
        param_errs[singular_x, 1] = np.inf
        param_errs[singular_y, 2] = np.inf
        param_errs[singular_y, 3] = np.inf

        return params, param_errs, chi2x, chi2y, {}

class Acceleration(MotionModel):
    """
    A 2D accelerating motion model for a star on the sky.
    """
    name = "Acceleration"
    fit_param_names = ['x0', 'vx0', 'ax', 'y0', 'vy0', 'ay']
    required_fixed_param_names = ['t0']
    optional_fixed_params = {}
    fixed_param_names = required_fixed_param_names + list(optional_fixed_params.keys())

    n_fit_params = len(fit_param_names)
    # Number of required observations in each direction
    n_params = int((n_fit_params + 1) / 2)

    def __init__(self):
        # Must call after setting parameters.
        # This checks for proper parameter formatting.
        super().__init__()
        return

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Model positions (and uncertainties, if fit_param_errs is provided) at time t of Acceleration model.

        Parameters
        ----------
        t : scalar or array-like
            Time(s) in decimal years. Shape rules are in
            :meth:`MotionModel.predict_positions` / :func:`broadcast_times`.
        fit_params : array-like
            x0, vx, ax, y0, vy, ay in shape (N_fit_params,) or (N_stars, N_fit_params)
        fit_param_errs : array-like, optional
            Fit parameter uncertainties with shape (N_stars, N_fit_params) or (N_fit_params,), by default None
        fixed_params_dict : dict, optional
            t0, shape (1,) or (N_stars,). Falls back to the fixed parameters
            stored by the last single-star ``fit``, by default None.

        Returns
        -------
        x, y (, xe, ye)
            Predicted positions (and uncertainties, if fit_param_errs is provided) with shape (N_stars, N_times), or (N_times,) if N_stars=1, or (N_stars,) if N_times=1
        """
        if fixed_params_dict is None:
            fixed_params_dict = self.fixed_params_dict or {}
        assert 't0' in fixed_params_dict, "Fixed parameter t0 is required for Acceleration model."
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)

        fit_params = np.atleast_2d(fit_params)  # (N_stars, N_fit_params)

        N_stars = fit_params.shape[0]
        # See broadcast_times: t's shape alone says shared-grid vs per-star.
        t_grid = broadcast_times(t, N_stars, caller='Acceleration.predict_positions')  # (N_stars, N_times)
        N_times = t_grid.shape[1]

        x0, vx0, ax, y0, vy0, ay = fit_params.T  # Each shape (N_stars,)
        t0 = np.broadcast_to(np.atleast_1d(fixed_params_dict['t0']), (N_stars,))

        dt = t_grid - np.asarray(t0)[:, np.newaxis]  # Shape (N_stars, N_times)

        # x = x0 + vx0 * dt + 0.5 * ax * dt**2, per star (rows) and time (columns).
        x = x0[:, np.newaxis] + vx0[:, np.newaxis] * dt + 0.5 * ax[:, np.newaxis] * dt**2  # Shape (N_stars, N_times)
        y = y0[:, np.newaxis] + vy0[:, np.newaxis] * dt + 0.5 * ay[:, np.newaxis] * dt**2  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x = x.flatten()
            y = y.flatten()

        if fit_param_errs is None:
            return x, y

        fit_param_errs = np.atleast_2d(fit_param_errs)  # (N_stars, N_fit_params)
        x0_err, vx0_err, ax_err, y0_err, vy0_err, ay_err = fit_param_errs.T
        x_err = np.sqrt(x0_err[:, np.newaxis]**2 + (vx0_err[:, np.newaxis] * dt)**2 + (0.5 * ax_err[:, np.newaxis] * dt**2)**2)  # Shape (N_stars, N_times)
        y_err = np.sqrt(y0_err[:, np.newaxis]**2 + (vy0_err[:, np.newaxis] * dt)**2 + (0.5 * ay_err[:, np.newaxis] * dt**2)**2)  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x_err = x_err.flatten()
            y_err = y_err.flatten()

        return x, y, x_err, y_err



    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None, params_init_guess_dict=None, weighting='var',
                       absolute_sigma=True, fill_value=np.nan, verbose=True):
        """
        Batch fit for many stars at once. Acceleration's model
        (x0 + vx0*dt + 0.5*ax*dt**2) is linear
        in its fit parameters despite being quadratic in time, so its
        weighted least-squares fit is closed-form too -- same situation as
        Linear, just with a 3-parameter (instead of 2-parameter) basis
        [1, dt, 0.5*dt**2] per direction. Unlike Linear, this solves the
        3x3 normal-equations system with a batched np.linalg.inv rather
        than a hand-derived closed-form adjugate -- deriving that by hand
        for a 3x3 system is error-prone for little extra speed over
        LAPACK's own (also closed-form, non-iterative) solver.

        Parameters
        ----------
        t, x, y, xe, ye : array-like, shape (n_stars, n_epochs)
            Per-star, per-epoch data. Entries where `valid` is False are
            ignored -- their content does not matter (e.g. they can be NaN
            placeholders for undetected epochs).
        valid : array-like of bool, shape (n_stars, n_epochs)
            Which entries are usable for each star.
        fixed_params_dict : dict, optional
            Must contain 't0', either a scalar or shape (n_stars,), by default None.
        weighting : str, optional
            'var' (w=1/xe**2, 1/ye**2) or 'std' (w=1/xe, 1/ye), by default 'var'
        absolute_sigma : bool, optional
            If False, parameter errors are rescaled by the reduced chi^2, by default True
        fill_value : float, optional
            Fill value for parameters when not enough data points to fit model, by default np.nan
        verbose : bool, optional
            Print warning messages, by default True

        Returns
        -------
        params : ndarray, shape (n_stars, 6) -- [x0, vx0, ax, y0, vy0, ay]
        param_errs : ndarray, shape (n_stars, 6)
        chi2_x, chi2_y : ndarray, shape (n_stars,)
        """
        assert fixed_params_dict is not None and 't0' in fixed_params_dict, \
            "Acceleration.run_fit requires fixed_params_dict={'t0': ...}."

        n_stars, n_epochs = t.shape
        t0 = np.broadcast_to(np.atleast_1d(fixed_params_dict['t0']), (n_stars,)).astype(float)
        dt = t - t0[:, np.newaxis]

        n_valid = valid.sum(axis=1)
        has_data = n_valid >= self.n_params  # degree_of_freedom >= 0

        if verbose and np.any(~has_data):
            warnings.warn(
                f'Not enough data points to fit model for {np.sum(~has_data)} star(s). '
                f'Setting parameters to {fill_value} and uncertainties to np.inf.',
                OptimizeWarning, stacklevel=2
            )

        sigma_x, sigma_y = sigma_from_error(xe, ye, weighting=weighting)
        x_wt = weight_from_sigma(sigma_x, valid)
        y_wt = weight_from_sigma(sigma_y, valid)

        dt_m = np.where(valid, dt, 0.0)
        dt2_m = 0.5 * dt_m**2
        x_m = np.where(valid, x, 0.0)
        y_m = np.where(valid, y, 0.0)

        def solve(wt, val_m):
            # Weighted normal-equations matrix for [x0, v0, a] built from
            # basis [1, dt, 0.5*dt**2].
            S0 = wt.sum(axis=1)
            S1 = (wt * dt_m).sum(axis=1)
            S2 = (wt * dt2_m).sum(axis=1)
            S11 = (wt * dt_m**2).sum(axis=1)
            S12 = (wt * dt_m * dt2_m).sum(axis=1)
            S22 = (wt * dt2_m**2).sum(axis=1)

            r0 = (wt * val_m).sum(axis=1)
            r1 = (wt * val_m * dt_m).sum(axis=1)
            r2 = (wt * val_m * dt2_m).sum(axis=1)

            M = np.zeros((n_stars, 3, 3))
            M[:, 0, 0] = S0
            M[:, 0, 1] = M[:, 1, 0] = S1
            M[:, 0, 2] = M[:, 2, 0] = S2
            M[:, 1, 1] = S11
            M[:, 1, 2] = M[:, 2, 1] = S12
            M[:, 2, 2] = S22
            r = np.column_stack([r0, r1, r2])

            # Singular (e.g. fewer than 3 unique valid times): a direct
            # determinant tolerance instead of an SVD-based matrix_rank check.
            det = np.linalg.det(M)
            scale = np.maximum(np.abs(S0 * S11 * S22), np.finfo(float).tiny)
            singular = has_data & (np.abs(det) <= 1e-12 * scale)
            unsafe = singular | ~has_data

            if verbose and np.any(singular):
                warnings.warn(
                    'Singular matrix. Covariance of the parameters could not be estimated. '
                    'Setting parameter uncertainties to np.inf.',
                    OptimizeWarning, stacklevel=2
                )

            # Stars with too little/degenerate data would otherwise send a
            # singular matrix into np.linalg.inv for the whole batch (which
            # raises, unlike a per-star pinv) -- swap those in for a safe
            # placeholder first; their real params/errs get overwritten
            # with fill_value/inf below regardless of what this produces.
            M_safe = M.copy()
            M_safe[unsafe] = np.eye(3)

            cov = np.linalg.inv(M_safe)
            params = np.einsum('nij,nj->ni', cov, r)
            param_errs = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))

            params[unsafe] = fill_value
            param_errs[unsafe] = np.inf

            return params, param_errs, singular

        x_params, x_errs, singular_x = solve(x_wt, x_m)
        y_params, y_errs, singular_y = solve(y_wt, y_m)

        params = np.column_stack([x_params, y_params])
        param_errs = np.column_stack([x_errs, y_errs])

        # chi2 = weighted sum of squared residuals (residual.T @ W @ residual),
        # using the same (weighting-scheme) weights the fit itself used.
        with np.errstate(divide='ignore', invalid='ignore'):
            x_model = x_params[:, 0:1] + x_params[:, 1:2] * dt_m + x_params[:, 2:3] * dt2_m
            y_model = y_params[:, 0:1] + y_params[:, 1:2] * dt_m + y_params[:, 2:3] * dt2_m
            chi2x = (x_wt * (x_m - x_model)**2).sum(axis=1)
            chi2y = (y_wt * (y_m - y_model)**2).sum(axis=1)
        # A singular fit has no real params to compute a residual from
        # (regardless of what fill_value happens to be) -- nan them
        # explicitly rather than relying on fill_value being nan.
        chi2x[singular_x] = np.nan
        chi2y[singular_y] = np.nan

        if not absolute_sigma:
            dof = n_valid - self.n_params
            dof_pos = dof > 0
            with np.errstate(divide='ignore', invalid='ignore'):
                reduced_chi2x = np.where(dof_pos, chi2x / np.where(dof_pos, dof, 1), 1.0)
                reduced_chi2y = np.where(dof_pos, chi2y / np.where(dof_pos, dof, 1), 1.0)
            for jj in range(3):
                param_errs[:, jj] = np.where(dof_pos, param_errs[:, jj] * np.sqrt(reduced_chi2x), np.inf)
                param_errs[:, 3 + jj] = np.where(dof_pos, param_errs[:, 3 + jj] * np.sqrt(reduced_chi2y), np.inf)
            if verbose and np.any(has_data & ~dof_pos):
                warnings.warn(
                    'Degree of freedom <= 0 for some star(s). Covariance of the parameters could not be '
                    'estimated. Setting parameter uncertainties to np.inf.',
                    OptimizeWarning, stacklevel=2
                )

        # Not-enough-data and singular stars: overwrite with fill_value/inf/nan
        # regardless of whatever the (meaningless, e.g. 0/0, or inf*nan from
        # the absolute_sigma=False rescaling above) computation produced.
        # This must come last -- e.g. the rescaling above would otherwise
        # silently turn a singular star's correct inf error into nan
        # (inf * sqrt(nan) == nan, not inf).
        params[~has_data] = fill_value
        param_errs[~has_data] = np.inf
        chi2x[~has_data] = np.nan
        chi2y[~has_data] = np.nan
        for jj in range(3):
            param_errs[singular_x, jj] = np.inf
            param_errs[singular_y, 3 + jj] = np.inf

        return params, param_errs, chi2x, chi2y, {}

class Parallax(MotionModel):
    """
    Motion model for linear proper motion + parallax

    Requires RA and Dec J2000 (degrees) for parallax calculation.
    Optional PA is counterclockwise offset of the image y-axis from North.
    Optional obs parameter describes observer location, default is 'earth'.
    """
    name = "Parallax"
    fit_param_names = ['x0', 'vx', 'y0', 'vy', 'pi']
    required_fixed_param_names = ['t0', 'ra', 'dec']
    optional_fixed_params = {'pa': 0., 'obsLocation': 'earth'}
    fixed_param_names = required_fixed_param_names + list(optional_fixed_params.keys())


    n_fit_params = len(fit_param_names)
    # Number of required observations in each direction
    n_params = int((n_fit_params + 1) / 2)
    # Three epochs determine the five parameters, but epochs that close in
    # time (e.g. one observing season) cannot separate the parallax from the
    # proper motion, and the fit then extrapolates badly to other epochs.
    min_epochs = 4

    def __init__(self):
        """
        Make a Parallax motion model with an empty parallax-vector cache.

        Returns
        -------
        None

        Notes
        -----
        ``_pvec_cache`` holds the last parallax vectors computed by
        ``calc_parallax_vector``, as a dict with keys ``t_mjd`` (sorted,
        shape (N_times,)), ``dirs`` (ra, dec, pa rows, shape (N_dirs, 3)),
        ``obsLocation``, and ``pvec`` (shape (N_dirs, 2, N_times)).
        """
        super().__init__()
        self._pvec_cache = None

        return None

    def calc_parallax_vector(self, t_mjd, ra, dec, pa=0., obsLocation='earth'):
        """Calculate parallax vector of shape (N_stars, 2, N_times)

        Parameters
        ----------
        t_mjd : array-like
            Time array in MJD, **in the TDB scale**. parallax_in_direction
            declares its input TDB without converting, so a UTC MJD would be
            read as TDB and shift every epoch by ~69 s. Callers converting from
            decimal years should use
            ``Time(t, format='decimalyear', scale='utc').tdb.mjd``.
        ra : float or array-like
            Right ascension(s) in degrees
        dec : float or array-like
            Declination(s) in degrees
        pa : float or array-like, optional
            Position angle(s) of image y-axis from North in degrees, by default 0.
        obsLocation : str, optional
            Observer location, by default 'earth'

        Returns
        -------
        pvec : ndarray, shape (N_stars, 2, N_times)
            Parallax vector, where 2 corresponds to (x, y) components.
            N_stars is the broadcast length of ra, dec, and pa. Read-only:
            it may be a view of the cache.

        Notes
        -----
        Results are cached on the instance, keyed on the times, the
        (ra, dec, pa) of every star, and obsLocation. A call is served from
        the cache when its directions and obsLocation match exactly and its
        times are a subset of the cached times -- e.g. the bootstrap draws of
        a star, or the next star in a per-star loop over one field.

        When every star shares one direction (ra/dec/pa from table metadata),
        that direction is stored once, so fits with different star counts in
        the same field share the cache. On a miss in the same directions, the
        cache grows to the union of the old and new times, so stars observed
        in different subsets of the epochs stop missing after a few calls.
        """
        t_mjd = np.atleast_1d(np.asarray(t_mjd, dtype=float))

        # One (ra, dec, pa) row per star. Shape of dirs: (N_stars, 3)
        ra, dec, pa = np.broadcast_arrays(np.atleast_1d(np.asarray(ra, dtype=float)),
                                          np.atleast_1d(np.asarray(dec, dtype=float)),
                                          np.atleast_1d(np.asarray(pa, dtype=float)))
        dirs = np.column_stack([ra, dec, pa])
        n_stars = dirs.shape[0]

        # A single shared direction is stored as one row.
        if np.all(dirs == dirs[0]):
            dirs = dirs[:1]

        cache = self._pvec_cache
        same_dirs = (cache is not None
                     and cache['obsLocation'] == obsLocation
                     and np.array_equal(cache['dirs'], dirs))

        if same_dirs:
            # Find each requested time in the sorted cached times.
            t_cached = cache['t_mjd']
            t_idx = np.minimum(np.searchsorted(t_cached, t_mjd), len(t_cached) - 1)

            if np.array_equal(t_cached[t_idx], t_mjd):
                # Cache hit. Shape of pvec: (N_dirs, 2, N_times)
                pvec = cache['pvec'][:, :, t_idx]
                return np.broadcast_to(pvec, (n_stars,) + pvec.shape[1:])

            # Same directions, new times: compute on the union of times.
            t_compute = np.union1d(t_cached, t_mjd)
        else:
            t_compute = np.unique(t_mjd)

        # Shape of pvec_new: (N_dirs, 2, N_compute)
        pvec_new = parallax.parallax_in_direction(dirs[:, 0], dirs[:, 1], t_compute,
                                                  obsLocation=obsLocation, pa=dirs[:, 2])
        pvec_new.flags.writeable = False
        self._pvec_cache = {'t_mjd': t_compute, 'dirs': dirs,
                            'obsLocation': obsLocation, 'pvec': pvec_new}

        # Gather the requested times, in the caller's order.
        t_idx = np.searchsorted(t_compute, t_mjd)
        pvec = pvec_new[:, :, t_idx]

        return np.broadcast_to(pvec, (n_stars,) + pvec.shape[1:])

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Model positions (and uncertainties, if fit_param_errs is provided) at time t of Parallax model.

        Parameters
        ----------
        t : scalar or array-like
            Time(s) in decimal years. Shape rules are in
            :meth:`MotionModel.predict_positions` / :func:`broadcast_times`.
        fit_params : array-like
            x0, vx, y0, vy, pi in shape (N_fit_params,) or (N_stars, N_fit_params)
        fit_param_errs : array-like, optional
            Uncertainties in fit parameters, by default None
        fixed_params_dict : dict, optional
            Falls back to the fixed parameters stored by the last single-star
            ``fit``, by default None. Keys:

            - t0, shape (N_stars,) or (1,).
            - ra, shape (N_stars,) or (1,).
            - dec, shape (N_stars,) or (1,).
            - pa, optional, shape (N_stars,) or (1,), by default 0.
            - obsLocation, optional, string, by default 'earth'

        Returns
        -------
        x, y (, xe, ye)
            Predicted positions (and uncertainties, if fit_param_errs is provided) with shape (N_stars, N_times), or (N_times,) if N_stars=1, or (N_stars,) if N_times=1
        """
        if fixed_params_dict is None:
            fixed_params_dict = self.fixed_params_dict or {}
        assert all([_ in fixed_params_dict for _ in ['t0', 'ra', 'dec']]), "Fixed parameters t0, ra, and dec are required for Parallax model."
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)

        fit_params = np.atleast_2d(fit_params)  # (N_stars, N_fit_params)

        N_stars = fit_params.shape[0]
        # See broadcast_times: t's shape alone says shared-grid vs per-star.
        t_grid = broadcast_times(t, N_stars, caller='Parallax.predict_positions')  # (N_stars, N_times)
        N_times = t_grid.shape[1]

        x0, vx, y0, vy, pi = fit_params.T  # Each shape (N_stars,)
        # Broadcast every per-star fixed param to (N_stars,), as run_fit does.
        # A scalar ra/dec would otherwise leave the parallax vector with a
        # single row, which only happens to broadcast for a shared time grid
        # and indexes out of bounds for a per-star one.
        t0 = np.broadcast_to(np.atleast_1d(fixed_params_dict['t0']), (N_stars,))
        ra = np.broadcast_to(np.atleast_1d(fixed_params_dict['ra']), (N_stars,))
        dec = np.broadcast_to(np.atleast_1d(fixed_params_dict['dec']), (N_stars,))
        pa = np.broadcast_to(np.atleast_1d(fixed_params_dict.get('pa', 0.0)), (N_stars,))
        obsLocation = fixed_params_dict.get('obsLocation', 'earth')

        # TODO: vectorize parallax.parallax_in_direction to handle multiple obsLocation?
        assert isinstance(obsLocation, str) or (np.unique(obsLocation).size == 1), "obsLocation must be a single string for all stars at this time."
        if not isinstance(obsLocation, str):
            obsLocation = np.unique(obsLocation)[0]


        dt = t_grid - np.asarray(t0)[:, np.newaxis]  # Shape (N_stars, N_times)

        # parallax_in_direction takes a single shared mjd axis, but t_grid may
        # give each star its own times -- so evaluate it once for the unique
        # times across the whole grid and gather back per (star, epoch). When
        # every star shares one grid (the common case) unique_t is just that
        # grid and this reduces to a reshape, same as run_fit does.
        unique_t, inverse_idx = np.unique(t_grid, return_inverse=True)
        inverse_idx = inverse_idx.reshape(t_grid.shape)
        # Observation epochs come from UTC timestamps, so convert UTC -> TDB
        # properly rather than relabelling the number. parallax_in_direction
        # declares its input TDB without converting, so handing it a bare UTC
        # MJD shifts every epoch by TDB-UTC (69.184 s as of 2026).
        #
        # UTC conversion consults the leap-second table, and ERFA warns
        # ("dubious year") for dates more than ~5 years past the table in the
        # installed pyerfa -- around 2028 for 2.0.1.5. That only affects
        # epochs in the future; any real observation is inside the table.
        t_mjd = Time(unique_t, format='decimalyear', scale='utc').tdb.mjd
        pvec_unique = self.calc_parallax_vector(t_mjd, ra, dec, pa=pa, obsLocation=obsLocation)  # (N_stars, 2, n_unique)

        # Gather the parallax factors back onto each star's own times.
        star_idx = np.arange(N_stars)[:, np.newaxis]
        Px = pvec_unique[:, 0, :][star_idx, inverse_idx]  # Shape (N_stars, N_times)
        Py = pvec_unique[:, 1, :][star_idx, inverse_idx]  # Shape (N_stars, N_times)

        # x = x0 + vx * dt + pi * Px, per star (rows) and time (columns).
        x = x0[:, np.newaxis] + vx[:, np.newaxis] * dt + pi[:, np.newaxis] * Px  # Shape (N_stars, N_times)
        y = y0[:, np.newaxis] + vy[:, np.newaxis] * dt + pi[:, np.newaxis] * Py  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x = x.flatten()
            y = y.flatten()

        if fit_param_errs is None:
            return x, y

        fit_param_errs = np.atleast_2d(fit_param_errs)  # (N_stars, N_fit_params)
        x0_err, vx_err, y0_err, vy_err, pi_err = fit_param_errs.T
        x_err = np.sqrt(x0_err[:, np.newaxis]**2 + (vx_err[:, np.newaxis] * dt)**2 + (pi_err[:, np.newaxis] * Px)**2)  # Shape (N_stars, N_times)
        y_err = np.sqrt(y0_err[:, np.newaxis]**2 + (vy_err[:, np.newaxis] * dt)**2 + (pi_err[:, np.newaxis] * Py)**2)  # Shape (N_stars, N_times)

        if N_stars == 1 or N_times == 1:
            # If only one star, return flattened arrays
            x_err = x_err.flatten()
            y_err = y_err.flatten()
        return x, y, x_err, y_err



    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None, params_init_guess_dict=None, weighting='var',
                       absolute_sigma=True, fill_value=np.nan, verbose=True):
        """
        Batch fit for many stars at once. Parallax's model
        (x0 + vx*dt + pi*Px(t), y0 + vy*dt + pi*Py(t)) is linear in its
        fit parameters once the parallax factors Px, Py are precomputed
        from each star's fixed ra/dec -- so, like Linear/Acceleration, it
        has a closed-form weighted least-squares solution. Unlike those
        two, x and y are NOT independent here: pi is shared between both
        directions (all 5 params are fit jointly from the stacked [x, y]
        data), so this is one coupled 5x5 normal-equations system per
        star -- the x0/vx block and y0/vy block only interact with each
        other through the shared pi row/column -- solved via a batched
        np.linalg.inv.

        Parameters
        ----------
        t, x, y, xe, ye : array-like, shape (n_stars, n_epochs)
            Per-star, per-epoch data. Entries where `valid` is False are
            ignored -- their content does not matter (e.g. they can be NaN
            placeholders for undetected epochs). All stars must share the
            same observation times (parallax_in_direction only supports
            one shared time axis for the whole batch, and ref_table's 2D
            't' column is populated the same way for every star at a
            given epoch) -- t[0] is taken as that shared grid.
        valid : array-like of bool, shape (n_stars, n_epochs)
            Which entries are usable for each star.
        fixed_params_dict : dict, optional
            Must contain 't0', 'ra', 'dec' (each scalar or shape
            (n_stars,)), and optionally 'pa', 'obsLocation', by default None.
        weighting : str, optional
            'var' (w=1/xe**2, 1/ye**2) or 'std' (w=1/xe, 1/ye), by default 'var'
        absolute_sigma : bool, optional
            If False, parameter errors are rescaled by the reduced chi^2, by default True
        fill_value : float, optional
            Fill value for parameters when not enough data points to fit model, by default np.nan
        verbose : bool, optional
            Print warning messages, by default True

        Returns
        -------
        params : ndarray, shape (n_stars, 5) -- [x0, vx, y0, vy, pi]
        param_errs : ndarray, shape (n_stars, 5)
        chi2_x, chi2_y : ndarray, shape (n_stars,)
        """
        assert fixed_params_dict is not None and all(k in fixed_params_dict for k in ['t0', 'ra', 'dec']), \
            "Parallax.run_fit requires fixed_params_dict={'t0':..., 'ra':..., 'dec':...}."

        n_stars, n_epochs = t.shape
        t0 = np.broadcast_to(np.atleast_1d(fixed_params_dict['t0']), (n_stars,)).astype(float)
        ra = np.broadcast_to(np.atleast_1d(fixed_params_dict['ra']), (n_stars,)).astype(float)
        dec = np.broadcast_to(np.atleast_1d(fixed_params_dict['dec']), (n_stars,)).astype(float)
        pa = np.broadcast_to(np.atleast_1d(fixed_params_dict.get('pa', 0.0)), (n_stars,)).astype(float)
        obsLocation = fixed_params_dict.get('obsLocation', 'earth')
        assert isinstance(obsLocation, str) or (np.unique(obsLocation).size == 1), \
            "obsLocation must be a single string for all stars at this time."
        if not isinstance(obsLocation, str):
            obsLocation = np.unique(obsLocation)[0]

        # A star that wasn't observed in an epoch carries nan there in x/y and
        # in t alike, and Time(..., format='decimalyear') rejects non-finite
        # input outright -- so the shared unique-time axis below has to be built
        # from the finite times alone, or one undetected epoch anywhere in the
        # table kills the whole batch fit. Those epochs contribute nothing
        # regardless: `valid` zeroes them out of every weighted sum, so whatever
        # pvec ends up holding for them is never read. Substitute a real time
        # purely so the UTC->TDB conversion runs, and drop them from `valid`
        # too, in case a nan time ever arrives alongside finite x/y -- that
        # would otherwise contribute a nan dt to the sums.
        t_finite = np.isfinite(t)
        if not t_finite.all():
            valid = valid & t_finite
            # J2000 is an arbitrary stand-in; any finite epoch would do, and a
            # real one from this batch keeps the unique-time axis short.
            fill_t = t[t_finite][0] if t_finite.any() else 2000.0
            t = np.where(t_finite, t, fill_t)

        dt = t - t0[:, np.newaxis]

        n_valid = valid.sum(axis=1)
        has_data = n_valid >= self.n_params  # degree_of_freedom >= 0

        if verbose and np.any(~has_data):
            warnings.warn(
                f'Not enough data points to fit model for {np.sum(~has_data)} star(s). '
                f'Setting parameters to {fill_value} and uncertainties to np.inf.',
                OptimizeWarning, stacklevel=2
            )

        # Rows don't have to share the same times (e.g. fit()'s bootstrap
        # resampling gives each row its own resampled subset/order of one
        # star's epochs) -- parallax_in_direction only takes one shared mjd
        # axis, so compute it once for the *unique* times across the whole
        # batch, then gather back per (row, epoch). When every row does
        # share the same grid (the normal multi-star case), unique_t is
        # just that grid and this is a no-op reshape.
        unique_t, inverse_idx = np.unique(t, return_inverse=True)
        inverse_idx = inverse_idx.reshape(t.shape)
        t_mjd = Time(unique_t, format='decimalyear', scale='utc').tdb.mjd
        pvec_unique = self.calc_parallax_vector(t_mjd, ra, dec, pa=pa, obsLocation=obsLocation)  # (n_stars, 2, n_unique_times)
        star_idx = np.arange(n_stars)[:, np.newaxis]
        Px = pvec_unique[:, 0, :][star_idx, inverse_idx]  # (n_stars, n_epochs)
        Py = pvec_unique[:, 1, :][star_idx, inverse_idx]

        sigma_x, sigma_y = sigma_from_error(xe, ye, weighting=weighting)
        x_wt = weight_from_sigma(sigma_x, valid)
        y_wt = weight_from_sigma(sigma_y, valid)

        dt_m = np.where(valid, dt, 0.0)
        x_m = np.where(valid, x, 0.0)
        y_m = np.where(valid, y, 0.0)
        Px_m = np.where(valid, Px, 0.0)
        Py_m = np.where(valid, Py, 0.0)

        # Per-direction weighted sums -- the x0/vx block and y0/vy block
        # never mix with each other, only (separately) with the shared pi
        # row/column below.
        Sx0 = x_wt.sum(axis=1)
        Sx1 = (x_wt * dt_m).sum(axis=1)
        Sx11 = (x_wt * dt_m**2).sum(axis=1)
        SxP = (x_wt * Px_m).sum(axis=1)
        Sx1P = (x_wt * dt_m * Px_m).sum(axis=1)
        SxPP = (x_wt * Px_m**2).sum(axis=1)

        Sy0 = y_wt.sum(axis=1)
        Sy1 = (y_wt * dt_m).sum(axis=1)
        Sy11 = (y_wt * dt_m**2).sum(axis=1)
        SyP = (y_wt * Py_m).sum(axis=1)
        Sy1P = (y_wt * dt_m * Py_m).sum(axis=1)
        SyPP = (y_wt * Py_m**2).sum(axis=1)

        rx0 = (x_wt * x_m).sum(axis=1)
        rx1 = (x_wt * x_m * dt_m).sum(axis=1)
        ry0 = (y_wt * y_m).sum(axis=1)
        ry1 = (y_wt * y_m * dt_m).sum(axis=1)
        # Both x and y data feed into the pi row/column -- this is exactly
        # where x and y stop being independent.
        rP = (x_wt * x_m * Px_m).sum(axis=1) + (y_wt * y_m * Py_m).sum(axis=1)

        M = np.zeros((n_stars, 5, 5))
        M[:, 0, 0] = Sx0
        M[:, 0, 1] = M[:, 1, 0] = Sx1
        M[:, 1, 1] = Sx11
        M[:, 0, 4] = M[:, 4, 0] = SxP
        M[:, 1, 4] = M[:, 4, 1] = Sx1P

        M[:, 2, 2] = Sy0
        M[:, 2, 3] = M[:, 3, 2] = Sy1
        M[:, 3, 3] = Sy11
        M[:, 2, 4] = M[:, 4, 2] = SyP
        M[:, 3, 4] = M[:, 4, 3] = Sy1P

        M[:, 4, 4] = SxPP + SyPP

        r = np.column_stack([rx0, rx1, ry0, ry1, rP])

        # Singular (e.g. fewer than 3 unique valid times, or a star whose
        # parallax factor is degenerate over its valid epochs): a direct
        # determinant tolerance instead of an SVD-based matrix_rank check.
        det = np.linalg.det(M)
        scale = np.maximum(np.abs(Sx0 * Sx11 * Sy0 * Sy11 * M[:, 4, 4]), np.finfo(float).tiny)
        singular = has_data & (np.abs(det) <= 1e-12 * scale)
        unsafe = singular | ~has_data

        if verbose and np.any(singular):
            warnings.warn(
                'Singular matrix. Covariance of the parameters could not be estimated. '
                'Setting parameter uncertainties to np.inf.',
                OptimizeWarning, stacklevel=2
            )

        # Stars with too little/degenerate data would otherwise send a
        # singular matrix into np.linalg.inv for the whole batch (which
        # raises, unlike a per-star pinv) -- swap those in for a safe
        # placeholder first; their real params/errs get overwritten with
        # fill_value/inf below regardless of what this produces.
        M_safe = M.copy()
        M_safe[unsafe] = np.eye(5)

        cov = np.linalg.inv(M_safe)
        params = np.einsum('nij,nj->ni', cov, r)
        param_errs = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))

        params[unsafe] = fill_value
        param_errs[unsafe] = np.inf

        x0, vx, y0, vy, pi = params.T
        with np.errstate(divide='ignore', invalid='ignore'):
            x_model = x0[:, np.newaxis] + vx[:, np.newaxis] * dt_m + pi[:, np.newaxis] * Px_m
            y_model = y0[:, np.newaxis] + vy[:, np.newaxis] * dt_m + pi[:, np.newaxis] * Py_m
            chi2x = (x_wt * (x_m - x_model)**2).sum(axis=1)
            chi2y = (y_wt * (y_m - y_model)**2).sum(axis=1)
        # A singular fit has no real params to compute a residual from
        # (regardless of what fill_value happens to be) -- nan them
        # explicitly rather than relying on fill_value being nan.
        chi2x[singular] = np.nan
        chi2y[singular] = np.nan

        if not absolute_sigma:
            # Unlike Linear/Acceleration (two independent per-direction
            # fits, each rescaled by its own reduced chi2), this is one
            # joint 5-parameter fit over the combined [x, y] data -- so
            # scipy's own curve_fit(absolute_sigma=False) rescales the
            # whole covariance by a single reduced chi2 built from the
            # combined residuals and the true combined degrees of freedom
            # (2*n_valid data points minus all 5 params), not
            # self.n_params (which is only a "min epochs needed" heuristic
            # shared with the has_data check above, not the real dof here).
            dof = 2 * n_valid - self.n_fit_params
            dof_pos = dof > 0
            chi2 = chi2x + chi2y
            with np.errstate(divide='ignore', invalid='ignore'):
                reduced_chi2 = np.where(dof_pos, chi2 / np.where(dof_pos, dof, 1), 1.0)
            for jj in range(5):
                param_errs[:, jj] = np.where(dof_pos, param_errs[:, jj] * np.sqrt(reduced_chi2), np.inf)
            if verbose and np.any(has_data & ~dof_pos):
                warnings.warn(
                    'Degree of freedom <= 0 for some star(s). Covariance of the parameters could not be '
                    'estimated. Setting parameter uncertainties to np.inf.',
                    OptimizeWarning, stacklevel=2
                )

        # Not-enough-data and singular stars: overwrite with fill_value/inf/nan
        # regardless of whatever the (meaningless, e.g. 0/0, or inf*nan from
        # the absolute_sigma=False rescaling above) computation produced.
        # This must come last -- e.g. the rescaling above would otherwise
        # silently turn a singular star's correct inf error into nan
        # (inf * sqrt(nan) == nan, not inf).
        params[~has_data] = fill_value
        param_errs[~has_data] = np.inf
        chi2x[~has_data] = np.nan
        chi2y[~has_data] = np.nan
        param_errs[singular] = np.inf

        return params, param_errs, chi2x, chi2y, {}


def determine_motion_models(startable, motion_models=None, fixed_params_dict=None):
    """Determine, per star, which motion model to use.

    Precedence:

    1. A ``motion_model_input`` column -- the caller's explicit per-star
       request -- wherever that model can actually be evaluated for that star
       (every parameter it needs present and finite). This is the same
       priority fit_motion_models gives the column.
    2. Otherwise the most complex model in `motion_models` whose parameters
       are all present and finite for that star.
    3. `motion_models=None` means "any model", so step 2 becomes "the most
       complex model this star's parameters support".

    The distinction between a restricted list and None is what separates the
    two questions this answers. Which model a star was FIT with is confined to
    the models that were requested, so callers pass their list. How far a star
    must move to reach some other epoch is a property of the star, not of what
    you chose to fit -- a reference imported from an external catalog can carry
    vx/vy/t0 that were never fit here and still has to move with Linear -- so
    propagation passes None.

    Parameters
    ----------
    startable : startable
        Startable with motion model parameter columns
    motion_models : list of MotionModel or str, optional
        List of motion model classes or their names to select from.
        If None, all available motion models will be considered, by default None
    fixed_params_dict : dict, optional
        Dictionary of fixed parameters, by default None

    Returns
    -------
    motion_model_used : list
        List of motion model used for each star
    n_params : list
        List of n parameters per direction for each star
    """

    # Needed unconditionally: both for resolving a list of model names and for
    # resolving 'motion_model_input' requests further down, which are looked up
    # against every known model rather than just the ones passed in.
    all_mm_map = motion_model_map()

    if motion_models is None:
        motion_models = MotionModel.__subclasses__()
    elif all(isinstance(mm, str) for mm in motion_models):
        motion_models = [all_mm_map[mm] for mm in motion_models]

    if fixed_params_dict is None:
        fixed_params_dict = {}

    # A fixed parameter counts as available from any of the three places the
    # rest of the code will actually look it up in: fixed_params_dict, a table
    # column, or table metadata. Metadata has to be included here or this
    # function contradicts the lookup it is gating: fit_motion_models stores a
    # fixed parameter that is uniform across stars in meta (only a per-star one
    # becomes a column), so after fitting Parallax with a single ra/dec/pa for
    # the whole table, 'pa' and 'obsLocation' live in meta -- and omitting meta
    # made Parallax un-selectable, silently demoting those stars to Linear and
    # dropping the parallax term from predict_positions.
    meta_keys = set(getattr(startable, 'meta', None) or {})

    motion_models_possible = []
    for mm in motion_models:
        # Optional fixed parameters are not required to be present. A missing
        # one falls through to the class default after this gate. A present
        # one that is non-finite still rejects the model, same as a required
        # parameter. Orbit's mass and dist, and Parallax's pa, use this.
        required_columns = list(mm.fit_param_names) + list(mm.required_fixed_param_names)
        optional_names = list(mm.optional_fixed_params)

        def _present(col):
            return ((col in startable.colnames)
                    or (col in fixed_params_dict)
                    or (col in meta_keys))

        if not all(_present(col) for col in required_columns):
            continue

        check_columns = list(required_columns)
        for col in optional_names:
            if _present(col):
                check_columns.append(col)

        req_col_in_table = [col for col in check_columns if (col in startable.colnames)]
        req_col_in_dict = [col for col in check_columns
                           if (col not in startable.colnames)
                           and (col in fixed_params_dict.keys())]
        req_col_in_meta = [col for col in check_columns
                           if (col not in startable.colnames)
                           and (col not in fixed_params_dict.keys())
                           and (col in meta_keys)]
        req_cols = startable[req_col_in_table]
        motion_models_possible.append(
            (mm, req_col_in_table, req_cols, req_col_in_dict, req_col_in_meta))

    # Vectorized replacement for the old per-star Python loop (which called
    # np.isfinite/np.issubdtype once per star per required column -- millions
    # of times for large mosaics). For each candidate motion model, checked in
    # the same priority order as before (last-declared model first), compute a
    # whole-table boolean mask of which stars have all of that model's required
    # *numeric* columns finite, then assign that model to every not-yet-assigned
    # star the mask covers. Whether the fixed_params_dict/meta entries are
    # finite doesn't depend on which star is being assigned, so each is checked
    # once per model instead of once per star. This makes the `processes`/`chunksize` arguments unnecessary for
    # this function; they are kept in the signature for backward compatibility.
    n_stars = len(startable)
    motion_model_used = np.empty(n_stars, dtype=object)
    n_params = np.empty(n_stars, dtype=int)
    assigned = np.zeros(n_stars, dtype=bool)

    for mm, req_col_in_table, req_cols, req_col_in_dict, req_col_in_meta in motion_models_possible[::-1]:
        # np.all(), not the bare truth value: a fixed parameter may legitimately
        # be an array of length n_stars (fit_motion_models documents scalars as
        # applying to every star and arrays as per-star), and np.isfinite() of
        # an array cannot be used in a boolean context -- which raised
        # "truth value of an array ... is ambiguous" for exactly the per-star
        # form the API invites.
        def _finite(value):
            arr = np.asarray(value)
            if not np.issubdtype(arr.dtype, np.number):
                return True          # strings such as obsLocation: nothing to check
            return bool(np.all(np.isfinite(arr)))

        fixed_ok = (all(_finite(fixed_params_dict[col]) for col in req_col_in_dict)
                    and all(_finite(startable.meta[col]) for col in req_col_in_meta))
        if not fixed_ok:
            continue

        satisfies = np.ones(n_stars, dtype=bool)
        for col in req_col_in_table:
            col_data = req_cols[col]
            if np.issubdtype(col_data.dtype, np.number):
                satisfies &= np.isfinite(col_data)

        newly_assigned = satisfies & ~assigned
        motion_model_used[newly_assigned] = mm.name
        n_params[newly_assigned] = mm.n_params
        assigned |= newly_assigned

    # Highest priority: an explicit per-star request in 'motion_model_input',
    # wherever that model can actually be evaluated for that star. Applied
    # last so it overrides the choice made from `motion_models` above.
    #
    # This is the same priority fit_motion_models already gives the column --
    # it resolves requests through the full model map rather than the
    # restricted list -- so honoring it here keeps the two in agreement
    # instead of having this function silently re-derive something else.
    #
    # "Can be evaluated" means every parameter that model needs is present (a
    # table column or a fixed_params_dict entry) and finite for that star. So
    # a request downgrades by itself when its parameters are missing: a star
    # asking for Acceleration with no ax/ay, or with ax nan because it had too
    # few epochs to fit, falls through to the choice above rather than
    # silently producing nan positions.
    if 'motion_model_input' in startable.colnames:
        requested = np.asarray(startable['motion_model_input'])
        for name in np.unique(requested):
            if name not in all_mm_map:
                # Unrecognized request -- leave those rows as assigned above.
                continue
            mm = all_mm_map[name]
            rows = np.flatnonzero(requested == name)
            if rows.size == 0:
                continue

            usable = np.ones(rows.size, dtype=bool)
            # Required names, including fit parameters. Optional names are
            # a second loop: missing is fine, present and non-finite is not.
            # Meta is consulted here, as the candidate loop already does.
            for col in list(mm.fit_param_names) + list(mm.required_fixed_param_names):
                if col in startable.colnames:
                    col_data = np.asarray(startable[col][rows])
                    if np.issubdtype(col_data.dtype, np.number):
                        usable &= np.isfinite(col_data)
                elif col in fixed_params_dict:
                    value = np.asarray(fixed_params_dict[col])
                    if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
                        usable[:] = False
                elif col in meta_keys:
                    value = np.asarray(startable.meta[col])
                    if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
                        usable[:] = False
                else:
                    # The requested model needs something this table lacks.
                    usable[:] = False
                    break
            for col in mm.optional_fixed_params:
                if col in startable.colnames:
                    col_data = np.asarray(startable[col][rows])
                    if np.issubdtype(col_data.dtype, np.number):
                        usable &= np.isfinite(col_data)
                elif col in fixed_params_dict:
                    value = np.asarray(fixed_params_dict[col])
                    if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
                        usable[:] = False
                elif col in meta_keys:
                    value = np.asarray(startable.meta[col])
                    if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
                        usable[:] = False
                # Absent optional parameter: leave usable alone.

            honored = rows[usable]
            motion_model_used[honored] = mm.name
            n_params[honored] = mm.n_params
            assigned[honored] = True

    # Stars that matched no motion model are dropped, matching the old
    # behavior of simply never appending an entry for them.
    motion_model_used = motion_model_used[assigned].tolist()
    n_params = n_params[assigned].tolist()

    return motion_model_used, n_params


def motion_model_param_names(motion_models, with_errors=True, with_fixed=True):
    """Get the motion model parameter names from a list of MotionModels.

    Parameters
    ----------
    motion_models : MotionModel, str, or list of MotionModels/strings.
        Motion model to query parameter names from. If str, should be the name of a MotionModel class.
    with_errors : bool, optional
        Add uncertainty names with '_err' suffix or not, by default True
    with_fixed : bool, optional
        Add fixed param names with '_fixed' suffix or not, by default True

    Returns
    -------
    list
        List of all unique parameter names across all motion models
    """
    list_of_parameters = []

    def list_add(name):
        if name not in list_of_parameters:
            list_of_parameters.append(name)

    motion_models = np.atleast_1d(motion_models)

    # Callers (e.g. align.update_ref_table_aggregates) may pass one entry per
    # star -- mostly repeats of the same handful of motion model names/classes.
    # Re-expanding fit_param_names/fixed_param_names for every repeat is pure
    # waste, since list_add() is a no-op for names already seen. Dedup up front
    # (preserving first-occurrence order, which is what determines the order of
    # list_of_parameters below) so each distinct motion model is expanded once.
    seen = set()
    unique_motion_models = []
    for mm in motion_models:
        key = mm if isinstance(mm, str) else id(mm)
        if key not in seen:
            seen.add(key)
            unique_motion_models.append(mm)
    motion_models = unique_motion_models

    mm_map = motion_model_map()
    for mm in motion_models:
        if isinstance(mm, str):
            mm = mm_map[mm]
        for param in mm.fit_param_names:
            # Fitter params
            list_add(param)
            # Error params
            if with_errors:
                list_add(param + '_err')
        # Fixed params
        if with_fixed:
            for param in mm.fixed_param_names:
                list_add(param)
    return list_of_parameters


def all_motion_model_param_names(with_errors=True, with_fixed=True):
    """Get all motion model parameter names from all available MotionModels.

    Parameters
    ----------
    with_errors : bool, optional
        Add uncertainty names with '_err' suffix or not, by default True
    with_fixed : bool, optional
        Add fixed param names with '_fixed' suffix or not, by default True

    Returns
    -------
    list
        List of all unique parameter names across all motion models
    """
    return motion_model_param_names(MotionModel.__subclasses__(), with_errors=with_errors, with_fixed=with_fixed)

def motion_model_map():
    """Get a dictionary mapping motion model names to MotionModel classes.

    Returns
    -------
    mm_map : dict
        Dictionary mapping motion model names to MotionModel classes.

    Raises
    ------
    ValueError
        If a model's ``demote`` is not one of ``DEMOTE_OPTIONS``.
    """
    mm_map = dict(
        [(mm.__name__, mm) for mm in MotionModel.__subclasses__()]
    )

    # Catch a mistyped demote setting instead of letting it act like 'always'.
    for name, mm in mm_map.items():
        if mm.demote not in DEMOTE_OPTIONS:
            raise ValueError(f"{name}.demote = {mm.demote!r}; "
                             f"must be one of {DEMOTE_OPTIONS}.")

    # Sort by required epochs
    mm_map = dict(sorted(mm_map.items(), key=lambda item: item[1].n_params))
    return mm_map

def organize_motion_models(motion_models):
    """
    Organize a list of motion models of type str or MotionModel into a list of MotionModel classes,
    sorted by increasing number of required parameters. Empty and Fixed are always added if not already present.
    To be used in align and StarTable.fit_motion_models.

    Parameters
    ----------
    motion_models : MotionModel, str, or list of MotionModels/strings.
        Motion model(s) to organize. Names are matched case-insensitively --
        'linear' and 'Linear' are the same model -- and only the canonical
        spelling propagates, so the caller's casing never reaches the output.

    Returns
    -------
    list
        List of MotionModel classes sorted by increasing number of required parameters.
    """

    all_mm_map = motion_model_map()

    def class_from_name(name):
        """
        Resolve one model name to its class, case-insensitively.

        Every model name is a single word ('Empty', 'Fixed', 'Linear',
        'Acceleration', 'Parallax'), so str.capitalize() is an exact
        normalization: it upper-cases the first character and lower-cases the
        rest, mapping 'linear', 'LINEAR' and 'lInEaR' all onto 'Linear'. Only
        the canonical name goes any further -- what is returned is the class
        itself, and the name that reaches the ref_table comes from that class's
        .name attribute, so nothing downstream ever sees the caller's casing.
        """
        canonical = name.capitalize()
        assert canonical in all_mm_map.keys(), \
            f"motion_model must be in {list(all_mm_map.keys())}, but got '{name}'"
        return all_mm_map[canonical]

    # Change to list if not
    motion_model_classes = []
    if motion_models is None:
        motion_models = [Empty, Fixed]
    elif isinstance(motion_models, str):
        motion_model_classes = [class_from_name(motion_models)]
    elif isinstance(motion_models, type) and issubclass(motion_models, MotionModel):
        motion_model_classes = [motion_models]
    elif isinstance(motion_models, (list, tuple, np.ndarray)):
        for mm in motion_models:
            if isinstance(mm, str):
                motion_model_classes.append(class_from_name(mm))
            else:
                assert issubclass(mm, MotionModel), f"motion_model must be a string or a MotionModel object, but got {type(mm)}"
                motion_model_classes.append(mm)

    mm_names = [mm.name for mm in motion_model_classes]
    if 'Empty' not in mm_names:
        motion_model_classes.append(all_mm_map['Empty'])
    if 'Fixed' not in mm_names:
        motion_model_classes.append(all_mm_map['Fixed'])

    # Sort by increasing n_params
    motion_model_classes = sorted(motion_model_classes, key=lambda mm: mm.n_params)
    return motion_model_classes

def check_min_epochs(min_epochs):
    """
    Validate a per-run ``min_epochs`` override and normalize its keys.

    Parameters
    ----------
    min_epochs : dict or None
        Fewest distinct epochs before a model is chosen for a star, keyed by
        model name (any capitalization) or class, e.g. ``{'Parallax': 4}``. A
        value of None means the model's ``n_params``. Models not listed keep
        their class default (``MotionModel.required_epochs()``).

    Returns
    -------
    dict or None
        ``{canonical model name: int}``, or None if ``min_epochs`` is None.

    Raises
    ------
    TypeError
        If ``min_epochs`` is not a dict.
    ValueError
        If a name is not a motion model, or a value is not a whole number or
        is below the model's ``n_params``, the fewest epochs that can
        determine its fit.
    """
    if min_epochs is None:
        return None
    if not isinstance(min_epochs, dict):
        raise TypeError(f"min_epochs must be a dict keyed by motion model name, e.g. "
                        f"{{'Parallax': 4}}, or None; got {type(min_epochs).__name__}.")
    mm_map = motion_model_map()
    out = {}
    for key, value in min_epochs.items():
        if isinstance(key, type) and issubclass(key, MotionModel):
            name = key.name
        else:
            name = str(key).capitalize()
        if name not in mm_map:
            raise ValueError(f"min_epochs: unknown motion model {key!r}. "
                             f"Available motion models are: {', '.join(mm_map)}.")
        mm = mm_map[name]
        if value is None:
            out[name] = mm.n_params
            continue
        if (not np.isscalar(value)) or (int(value) != value):
            raise ValueError(f"min_epochs[{name!r}] must be a whole number or None, got {value!r}.")
        if value < mm.n_params:
            raise ValueError(f"min_epochs[{name!r}] = {value} is below {name}.n_params = "
                             f"{mm.n_params}, the fewest epochs that can determine its fit.")
        out[name] = int(value)
    return out


def required_epochs(mm, min_epochs=None):
    """
    Fewest distinct epochs a star needs before ``mm`` is chosen, for this run.

    Parameters
    ----------
    mm : MotionModel subclass
        The motion model.
    min_epochs : dict or None, optional
        A per-run override, already passed through ``check_min_epochs``.

    Returns
    -------
    int
        The override for ``mm`` if there is one, otherwise
        ``mm.required_epochs()``.
    """
    if min_epochs and (mm.name in min_epochs):
        return min_epochs[mm.name]
    return mm.required_epochs()


# Orbit and the freeze mask. Newtonian sky positions come from
# flystar.orbits. Fixed versus fit is not a second class.


def frozen_motion_mask(table):
    """Stars that must not be refit.

    Parameters
    ----------
    table : astropy.table.Table
        Catalog. Reads ``update_ref_motion`` when present.

    Returns
    -------
    frozen : ndarray of bool, shape (n_stars,)
        True where the star is held fixed (``update_ref_motion`` is False).
        Stars without an ``update_ref_motion`` column are never frozen.
    """
    if 'update_ref_motion' not in table.colnames:
        return np.zeros(len(table), dtype=bool)
    return ~np.asarray(table['update_ref_motion'], dtype=bool)



class Orbit(MotionModel):
    """Newtonian orbit. Fixed or fit is chosen per star, not here.

    The ``update_ref_motion`` column on the reference table decides.
    Both modes read ``orb_*``. A fit updates those columns in place.
    A failed fit returns its initial parameters.

    The sky frame is hardcoded: ``x = -east``, ``y = +north``.
    ``mass`` and ``dist`` default to the pair that reproduces the
    ``a`` column of ``orbits.dat`` v2.0.2.
    """

    name = "Orbit"
    fit_param_names = [
        'orb_P', 'orb_t0', 'orb_e', 'orb_i', 'orb_Omega', 'orb_omega',
    ]
    required_fixed_param_names = []
    optional_fixed_params = {
        'mass': 4.0e6,
        'dist': 8.0e3,
        'x_bh': 0.0,
        'y_bh': 0.0,
        'vx_bh': 0.0,
        'vy_bh': 0.0,
        't_bh': 2000.0,
    }
    fixed_param_names = (
        required_fixed_param_names + list(optional_fixed_params.keys())
    )
    n_fit_params = len(fit_param_names)
    n_params = n_fit_params  # 6 free orbital elements
    # Keep a star with initial orbital elements as Orbit (the fit starts from them);
    # demote a star without them, e.g. one newly added to the reference.
    demote = 'on-missing-init'
    prediction_columns = ['orb_cov', 'orb_fit_status']

    def __init__(self):
        """Build one Orbit model. No constructor arguments.

        Returns
        -------
        None
        """
        super().__init__()
        return None

    def _broadcast_fixed(self, mapping, n_stars):
        """Broadcast all optional fixed params to ``(n_stars,)`` float arrays.

        Falls back to ``self.optional_fixed_params`` for absent keys.
        """
        out = {}
        for name, default in self.optional_fixed_params.items():
            raw = (mapping or {}).get(name, default)
            v = np.asarray(raw, dtype=float).ravel()
            if v.size == 1:
                out[name] = np.full(n_stars, v[0])
            elif v.size == n_stars:
                out[name] = v.copy()
            else:
                raise ValueError(
                    f"Fixed parameter {name!r} has {v.size} values, "
                    f"expected 1 or {n_stars}."
                )
        return out

    def _broadcast_init_params(self, mapping, n_stars):
        """Broadcast initial orbital elements to ``(n_stars, 6)`` float array.

        Missing initial parameters are ``np.nan``, which a failed fit returns
        unchanged.
        """
        init_params = np.full((n_stars, len(self.fit_param_names)), np.nan)
        if not mapping:
            return init_params
        for j, name in enumerate(self.fit_param_names):
            if name not in mapping:
                continue
            v = np.asarray(mapping[name], dtype=float).ravel()
            if v.size == 1:
                init_params[:, j] = v[0]
            elif v.size == n_stars:
                init_params[:, j] = v
            else:
                raise ValueError(
                    f"Initial parameter {name!r} has {v.size} values, "
                    f"expected 1 or {n_stars}."
                )
        return init_params

    def _sky_xy(self, epochs, elements, mass, dist, x_bh, y_bh, vx_bh, vy_bh, t_bh):
        """FlyStar-frame sky position of one star.

        Parameters
        ----------
        epochs : ndarray, shape (n_epochs,)
            Decimal years.
        elements : array-like, shape (6,)
            ``orb_P, orb_t0, orb_e, orb_i, orb_Omega, orb_omega``.
        mass : float
            Black-hole mass in solar masses.
        dist : float
            Distance in parsecs.
        x_bh, y_bh : float
            Black-hole offset in arcseconds at ``t_bh``. ``+x`` is west.
        vx_bh, vy_bh : float
            Black-hole proper motion in arcseconds per year.
        t_bh : float
            Epoch of the black-hole offset.

        Returns
        -------
        x, y : ndarray, shape (n_epochs,)
            ``x = -east``, ``y = +north``, in arcseconds.
        """
        r_au, _, _ = orbits.kep2xyz(
            epochs,
            elements[0], elements[1], elements[2],
            elements[3], elements[4], elements[5],
            mass=mass, dist=dist,
        )
        dt = np.asarray(epochs, dtype=float) - float(t_bh)
        x = float(x_bh) + float(vx_bh) * dt - r_au[:, 0]
        y = float(y_bh) + float(vy_bh) * dt + r_au[:, 1]
        return x, y

    def _position_sigma(self, epochs, elements, cov, mass, dist, bh):
        """Numerical Jacobian of (x, y) w.r.t. orbital elements, folded through cov.

        Parameters
        ----------
        epochs : ndarray, shape (n_epochs,)
            Decimal years.
        elements : ndarray, shape (6,)
            Reported elements.
        cov : ndarray, shape (6, 6)
            Element covariance. Must be finite.
        mass, dist : float
            Black-hole mass and distance.
        bh : tuple of float
            ``(x_bh, y_bh, vx_bh, vy_bh, t_bh)``.

        Returns
        -------
        xe, ye : ndarray, shape (n_epochs,)
            One-sigma position errors in arcseconds.

        Notes
        -----
        Central differences of the same ``kep2xyz`` path the prediction
        uses. Diagonal element errors are not the input: the elements are
        correlated, and ``Omega`` with ``omega`` is degenerate on the sky.
        """
        x_bh, y_bh, vx_bh, vy_bh, t_bh = bh
        n_epochs = len(epochs)
        jac_x = np.zeros((n_epochs, 6))
        jac_y = np.zeros((n_epochs, 6))
        # Relative step on the period, absolute steps on the other elements.
        steps = np.array([
            max(abs(float(elements[0])) * 1e-6, 1e-8),
            1e-4,
            1e-6,
            1e-4,
            1e-4,
            1e-4,
        ])
        for j in range(6):
            step = steps[j]
            up = np.array(elements, dtype=float, copy=True)
            dn = np.array(elements, dtype=float, copy=True)
            up[j] += step
            dn[j] -= step
            # Keep the perturbed copy inside the domain kep2xyz accepts.
            for trial in (up, dn):
                trial[0] = max(trial[0], 1e-8)
                trial[2] = min(max(trial[2], 0.0), 0.999999)
            xu, yu = self._sky_xy(epochs, up, mass, dist, x_bh, y_bh, vx_bh, vy_bh, t_bh)
            xd, yd = self._sky_xy(epochs, dn, mass, dist, x_bh, y_bh, vx_bh, vy_bh, t_bh)
            jac_x[:, j] = (xu - xd) / (2.0 * step)
            jac_y[:, j] = (yu - yd) / (2.0 * step)

        xe2 = np.einsum('ta,ab,tb->t', jac_x, cov, jac_x)
        ye2 = np.einsum('ta,ab,tb->t', jac_y, cov, jac_y)
        xe = np.sqrt(np.maximum(xe2, 0.0))
        ye = np.sqrt(np.maximum(ye2, 0.0))
        return xe, ye

    def predict_positions(self, t, fit_params, fit_param_errs=None, fixed_params_dict=None):
        """Predict from the current ``orb_*`` elements.

        Parameters
        ----------
        t : scalar or array-like
            Time(s) in decimal years. Shape rules are in
            :meth:`MotionModel.predict_positions` / :func:`broadcast_times`.
        fit_params : array-like, shape (6,) or (n_stars, 6)
            ``orb_P``, ``orb_t0``, ``orb_e``, ``orb_i``,
            ``orb_Omega``, ``orb_omega``.
        fit_param_errs : array-like, optional
            Diagonal ``orb_*_err``. Position errors use ``orb_cov``
            when that covariance is finite, not these diagonals.
            By default None.
        fixed_params_dict : dict, optional
            ``mass``, ``dist``, and the black-hole offsets.
            ``orb_cov`` is passed here when the column exists.
            ``mass`` and ``dist`` fall back to the defaults.
            By default None.

        Returns
        -------
        x, y : ndarray
            FlyStar frame. ``x = -east``, ``y = +north``.
        xe, ye : ndarray
            Returned only when ``fit_param_errs`` is given. ``0`` when
            no fit was run. Jacobian times ``orb_cov`` when that matrix
            is finite. ``inf`` when a fit has no finite covariance.

        Notes
        -----
        An all-NaN covariance is "never written", same as a missing
        column, and returns zero errors. A failed fit stores inf, not
        NaN, and returns inf errors.
        """
        if fixed_params_dict is None:
            fixed_params_dict = self.fixed_params_dict
        fit_params = np.atleast_2d(np.asarray(fit_params, dtype=float))
        if fit_param_errs is not None:
            fit_param_errs = np.atleast_2d(np.asarray(fit_param_errs, dtype=float))
        n_stars = fit_params.shape[0]
        # orb_cov is (n_stars, 6, 6) or (6, 6). The dimension check treats
        # every dict value as a per-star vector, which a bare (6, 6) is not.
        cov_held = None
        if fixed_params_dict is not None and 'orb_cov' in fixed_params_dict:
            fixed_params_dict = dict(fixed_params_dict)
            cov_held = fixed_params_dict.pop('orb_cov')
        self._check_param_dimensions(fit_params, fit_param_errs, fixed_params_dict)
        if cov_held is not None:
            fixed_params_dict['orb_cov'] = cov_held
        t_grid = broadcast_times(t, n_stars, caller='Orbit.predict_positions')
        n_times = t_grid.shape[1]

        x = np.empty((n_stars, n_times), dtype=float)
        y = np.empty((n_stars, n_times), dtype=float)
        want_err = fit_param_errs is not None
        if want_err:
            xe = np.empty((n_stars, n_times), dtype=float)
            ye = np.empty((n_stars, n_times), dtype=float)

        # Pre-broadcast the orbit_fit_status column when it is available so
        # error propagation can use it instead of the NaN/inf encoding in
        # orb_cov (which no longer distinguishes "never fit" from "failed").
        fit_status_arr = None
        if want_err and fixed_params_dict is not None and 'orb_fit_status' in fixed_params_dict:
            sa = np.asarray(fixed_params_dict['orb_fit_status']).ravel()
            fit_status_arr = (
                sa if sa.size == n_stars
                else np.full(n_stars, sa[0], dtype=int)
            )

        fp = self._broadcast_fixed(fixed_params_dict, n_stars)
        for i in range(n_stars):
            elements = fit_params[i]
            mass = fp['mass'][i]
            dist = fp['dist'][i]
            x_bh = fp['x_bh'][i]
            y_bh = fp['y_bh'][i]
            vx_bh = fp['vx_bh'][i]
            vy_bh = fp['vy_bh'][i]
            t_bh = fp['t_bh'][i]
            xs, ys = self._sky_xy(
                t_grid[i], elements, mass, dist,
                x_bh, y_bh, vx_bh, vy_bh, t_bh,
            )
            x[i] = xs
            y[i] = ys
            if not want_err:
                continue
            if fit_status_arr is not None:
                fs = int(fit_status_arr[i])
                if fs == 0:
                    # Successful fit: propagate the element covariance.
                    cov = _cov_for_star(fixed_params_dict, i, n_stars)
                    xe[i], ye[i] = self._position_sigma(
                        t_grid[i], elements, cov, mass, dist,
                        (x_bh, y_bh, vx_bh, vy_bh, t_bh),
                    )
                elif fs < 0:
                    # Sentinel (-1): this star was never part of a fit run.
                    # Treat like a fixed-position star: no error to propagate.
                    xe[i] = 0.0
                    ye[i] = 0.0
                else:
                    # 1 = singular covariance, 2 = optimizer failed,
                    # 3 = skipped (too few epochs, bad initial parameters, or
                    #     no valid data).
                    xe[i] = np.inf
                    ye[i] = np.inf
            else:
                # Fallback for tables that predate orb_fit_status: use the
                # NaN/inf encoding in orb_cov.
                cov = _cov_for_star(fixed_params_dict, i, n_stars)
                state = _cov_state(cov)
                if state == 'missing':
                    xe[i] = 0.0
                    ye[i] = 0.0
                elif state == 'bad':
                    xe[i] = np.inf
                    ye[i] = np.inf
                else:
                    xe[i], ye[i] = self._position_sigma(
                        t_grid[i], elements, cov, mass, dist,
                        (x_bh, y_bh, vx_bh, vy_bh, t_bh),
                    )

        if n_stars == 1 or n_times == 1:
            x = x.flatten()
            y = y.flatten()
            if want_err:
                xe = xe.flatten()
                ye = ye.flatten()
        if not want_err:
            return x, y
        return x, y, xe, ye


    def fit_one_star(self, t, x, y, xe, ye, valid, init_params, mass, dist, bh,
                     weighting, absolute_sigma, verbose):
        """Fit one star. On failure, return ``init_params`` unchanged.

        Parameters
        ----------
        t, x, y, xe, ye : ndarray, shape (n_epochs,)
            One star's astrometry.
        valid : ndarray of bool, shape (n_epochs,)
            Epochs that enter the fit.
        init_params : ndarray, shape (6,)
            Initial parameters (current elements). Copied before the solve.
        mass, dist : float
            Black-hole mass and distance.
        bh : tuple of float
            ``(x_bh, y_bh, vx_bh, vy_bh, t_bh)``.
        weighting : {'var', 'std'}
            Same meaning as ``Linear.run_fit``.
        absolute_sigma : bool
            When False, scale the covariance by the reduced chi-squared.
        verbose : bool
            Warn when the star is skipped or does not converge.

        Returns
        -------
        elements : ndarray, shape (6,)
            Solution, or the initial parameters if the star was not solved.
        errs : ndarray, shape (6,)
            Square root of the covariance diagonal, or inf.
        chi2x, chi2y : float
            Weighted squared residuals in each coordinate.
        converged : bool
            True only when ``least_squares`` succeeded and the covariance
            is the one belonging to that solution (it may still be
            non-finite when there is no residual degree of freedom).
        n_iter : int
            Residual evaluations, or 0 if the solver was not called.
        cov : ndarray, shape (6, 6)
            Element covariance, or inf.

        Notes
        -----
        Fewer than three distinct epochs, non-finite initial parameters, or
        initial parameters with ``P <= 0`` or ``e`` outside ``[0, 1)`` do not
        call the solver. Initial parameters that cannot be integrated would
        otherwise be replaced by a fill value on the way back into the table.
        """
        init_params = np.array(init_params, dtype=float, copy=True)
        x_bh, y_bh, vx_bh, vy_bh, t_bh = bh
        idx = np.flatnonzero(np.asarray(valid, dtype=bool))
        inf6 = np.full(6, np.inf)
        cov_nan = np.full((6, 6), np.nan)

        def _chi2(elements):
            if idx.size == 0:
                return np.nan, np.nan
            sigma_x, sigma_y = sigma_from_error(xe[idx], ye[idx], weighting=weighting)
            wx = weight_from_sigma(sigma_x)
            wy = weight_from_sigma(sigma_y)
            try:
                xs, ys = self._sky_xy(
                    t[idx], elements, mass, dist, x_bh, y_bh, vx_bh, vy_bh, t_bh,
                )
            except ValueError:
                return np.nan, np.nan
            chi2x = float(np.sum(wx * (xs - x[idx])**2))
            chi2y = float(np.sum(wy * (ys - y[idx])**2))
            return chi2x, chi2y

        def _fail(n_iter, warn_text, status):
            if verbose and warn_text:
                warnings.warn(warn_text, OptimizeWarning, stacklevel=3)
            chi2x, chi2y = _chi2(init_params)
            # converged False even when the initial parameters are the catalog orbit.
            return init_params, inf6, chi2x, chi2y, False, int(n_iter), cov_nan, status

        if idx.size == 0:
            return _fail(0, None, 3)
        n_fit = np.unique(np.asarray(t[idx], dtype=float)).size
        usable_init = (
            np.all(np.isfinite(init_params))
            and init_params[0] > 0.0
            and 0.0 <= init_params[2] < 1.0
        )
        if (not usable_init) or n_fit < 3:
            why = None
            if verbose:
                if not usable_init:
                    why = ("Orbit fit skipped: the initial parameters cannot "
                           "be integrated.")
                else:
                    why = (
                        f"Orbit fit skipped: {n_fit} distinct epochs, need at least 3."
                    )
            return _fail(0, why, 3)

        # Internal start. Inclination is clipped into the open interval the
        # bounded solver accepts; the initial parameters reported on failure
        # are unclipped.
        omega_rad = np.radians(init_params[5])
        sqrt_e = np.sqrt(init_params[2])
        internal0 = np.array([
            np.log(init_params[0]),
            0.0,
            sqrt_e * np.cos(omega_rad),
            sqrt_e * np.sin(omega_rad),
            np.clip(init_params[3], 1e-6, 180.0 - 1e-6),
            init_params[4],
        ], dtype=float)

        sigma_x, sigma_y = sigma_from_error(xe[idx], ye[idx], weighting=weighting)
        wx = weight_from_sigma(sigma_x)
        wy = weight_from_sigma(sigma_y)

        def residual(internal):
            h = internal[2]
            k = internal[3]
            ecc = h * h + k * k
            # Penalty keeps e < 1 without a hard bound on h and k.
            if (not np.isfinite(ecc)) or ecc >= 1.0:
                return np.full(2 * idx.size, 1.0e3 * (1.0 + max(ecc, 1.0)))
            elements, _n_wrap = _elements_from_internal(internal, init_params)
            try:
                xs, ys = self._sky_xy(
                    t[idx], elements, mass, dist, x_bh, y_bh, vx_bh, vy_bh, t_bh,
                )
            except ValueError:
                return np.full(2 * idx.size, 1.0e3)
            rx = np.sqrt(wx) * (xs - x[idx])
            ry = np.sqrt(wy) * (ys - y[idx])
            return np.concatenate([rx, ry])

        bounds_lo = np.array([-np.inf, -np.inf, -np.inf, -np.inf, 0.0, -np.inf])
        bounds_hi = np.array([np.inf, np.inf, np.inf, np.inf, 180.0, np.inf])
        result = least_squares(
            residual,
            internal0,
            method='trf',
            bounds=(bounds_lo, bounds_hi),
            x_scale=np.array([1.0, 1.0, 0.1, 0.1, 10.0, 10.0]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=200,
        )
        n_iter = int(result.nfev)
        if (not result.success) or (not np.all(np.isfinite(result.x))):
            return _fail(n_iter, "Orbit fit did not converge; keeping the initial "
                         "parameters.", 2)

        elements, n_wrap = _elements_from_internal(result.x, init_params)
        elements = _choose_branch(elements, init_params)
        chi2x, chi2y = _chi2(elements)

        # No residual degree of freedom: the elements may still move, but
        # the covariance is defined to be non-finite. Four epochs is the
        # threshold (2*4 - 6 = 2).
        dof = 2 * int(n_fit) - 6
        cov = cov_nan
        errs = inf6
        # status 0 = success, 1 = singular covariance.  Only promoted to 0
        # when the full covariance is finite and all diagonal entries are > 0.
        fit_status = 1
        if dof > 0 and result.jac is not None:
            jac = np.asarray(result.jac, dtype=float)
            gram = jac.T @ jac
            try:
                cov_internal = np.linalg.inv(gram)
            except np.linalg.LinAlgError:
                cov_internal = None
            if cov_internal is not None and np.all(np.isfinite(cov_internal)):
                deriv = _element_jacobian(result.x, n_wrap)
                cov = deriv @ cov_internal @ deriv.T
                cov = 0.5 * (cov + cov.T)
                if not absolute_sigma:
                    chi2 = chi2x + chi2y
                    if np.isfinite(chi2) and chi2 >= 0.0:
                        cov = cov * (chi2 / dof)
                diag = np.diag(cov)
                if np.all(np.isfinite(cov)) and np.all(diag > 0.0):
                    errs = np.sqrt(diag)
                    fit_status = 0
                else:
                    cov = cov_nan
                    errs = inf6

        return elements, errs, chi2x, chi2y, True, n_iter, cov, fit_status



    def run_fit(self, t, x, y, xe, ye, valid, fixed_params_dict=None,
                params_init_guess_dict=None, weighting='var',
                absolute_sigma=True, fill_value=np.nan, verbose=True):
        """Per-star ``least_squares``, started from the current ``orb_*``.

        On failure, return those initial parameters and flag non-convergence.
        Do not return ``fill_value``. Frozen stars never reach this method.

        Parameters
        ----------
        t, x, y, xe, ye : array-like, shape (n_stars, n_epochs)
            Astrometry. Invalid epochs are marked by ``valid``.
        valid : ndarray of bool, shape (n_stars, n_epochs)
            Epochs that enter the fit.
        fixed_params_dict : dict, optional
            ``mass`` and ``dist`` fall back to the class defaults.
            By default None.
        params_init_guess_dict : dict, optional
            Initial parameters: the six elements, keyed ``orb_P`` ...
            ``orb_omega``, each a scalar or one value per star. The table
            fitter copies the current columns in. By default None.
        weighting : {'var', 'std'}, optional
            Same meaning as ``Linear.run_fit``, by default 'var'.
        absolute_sigma : bool, optional
            When False, scale the covariance by the reduced chi-squared.
            By default True.
        fill_value : float, optional
            Unused for the elements. A failed fit keeps its initial parameters.
            By default ``np.nan``.
        verbose : bool, optional
            Warn when a star is skipped or does not converge.
            By default True.

        Returns
        -------
        params, param_errs : ndarray, shape (n_stars, 6)
            Updated elements, or the initial parameters if not solved. Uncertainties
            are the square root of the covariance diagonal, or inf
            when not solved.
        chi2x, chi2y : ndarray, shape (n_stars,)
            Weighted squared residuals in each coordinate.
        diagnostics : dict
            ``orb_fit_converged`` (bool, shape (n_stars,)),
            ``orb_fit_n_iter`` (int, shape (n_stars,)), and ``orb_cov``
            with shape ``(n_stars, 6, 6)``. ``orb_fit_n_iter`` counts
            residual evaluations from ``least_squares``.

        Notes
        -----
        The initial parameters have to travel in ``params_init_guess_dict``
        because ``run_fit`` otherwise only sees the measurements. The table
        fitter copies the current ``orb_*`` columns into that dict before
        the call. Missing initial parameters are non-finite, so the elements
        already in the table are what a failed fit returns only when those
        columns were copied in.
        """
        t = np.asarray(t, dtype=float)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        xe = np.asarray(xe, dtype=float)
        ye = np.asarray(ye, dtype=float)
        valid = np.asarray(valid, dtype=bool)
        n_stars = t.shape[0]
        if fixed_params_dict is None:
            fixed_params_dict = {}

        params = np.empty((n_stars, 6), dtype=float)
        param_errs = np.empty((n_stars, 6), dtype=float)
        chi2x = np.empty(n_stars, dtype=float)
        chi2y = np.empty(n_stars, dtype=float)
        converged = np.zeros(n_stars, dtype=bool)
        n_iter = np.zeros(n_stars, dtype=int)
        cov = np.full((n_stars, 6, 6), np.nan, dtype=float)
        # 3 = skipped / no data; updated by fit_one_star for every star.
        status = np.full(n_stars, 3, dtype=int)

        fp = self._broadcast_fixed(fixed_params_dict, n_stars)
        init_params_all = self._broadcast_init_params(params_init_guess_dict, n_stars)
        for i in range(n_stars):
            init_params = init_params_all[i]
            mass = fp['mass'][i]
            dist = fp['dist'][i]
            bh = (
                fp['x_bh'][i],
                fp['y_bh'][i],
                fp['vx_bh'][i],
                fp['vy_bh'][i],
                fp['t_bh'][i],
            )
            (
                params[i], param_errs[i], chi2x[i], chi2y[i],
                converged[i], n_iter[i], cov[i], status[i],
            ) = self.fit_one_star(
                t[i], x[i], y[i], xe[i], ye[i], valid[i], init_params,
                mass, dist, bh, weighting, absolute_sigma, verbose,
            )

        diagnostics = {
            'orb_fit_converged': converged,
            'orb_fit_n_iter': n_iter,
            'orb_cov': cov,
            'orb_fit_status': status,
        }
        return params, param_errs, chi2x, chi2y, diagnostics
