"""The eight estimators of the lift, importable without running the notebook:
    from methods import fit_counterfactuals
Used by evals.py / Evals.ipynb (Walmart stores) and by other panels (e.g. github.com/dr-armani/quasi-experimentation).
y is a wide table: one row per unit, one column per period (numbers in time order)."""
import warnings                          # SC range warning
import numpy as np                       # arrays and linear algebra
from scipy.optimize import minimize      # constrained least squares for the SC / SDiD weights
from sklearn.linear_model import Lasso   # L1-penalised regression (Ridge is a closed form in numpy)

METHODS = ['ITS', 'DiD', 'SC', 'SDiD', 'OLS', 'Ridge', 'Lasso', 'Ridge-λ']  # key order of fit_counterfactuals()' output

# Default penalties, tuned on the Walmart placebo runs (log sales). Other panels should tune their own and pass them in.
RIDGE_ALPHA = 6       # any value from 4 to 8 is within 0.02 points of the best
LASSO_ALPHA = 0.001   # any value from 0.00075 to 0.0015 is within 0.02 points of the best
RIDGE_HALF_LIFE = 3   # Ridge-λ's period weights halve every 3 periods back; any value from 2 to 4 is within 0.02 points of the best


def fit_weights(X, target, intercept=True, l2=0.0, ftol=None):
    """Weights w in [0, 1] summing to 1 (plus a free intercept b if `intercept`) that minimise
    ||X w + b - target||^2 + l2 * ||w||^2. Used for SC and for both SDiD weight sets.
    ftol: SLSQP's tolerance (None = scipy's default, fine for log sales); with ftol the problem is rescaled first,
    so a tight ftol (e.g. 1e-12) also works in levels."""
    X, target = np.asarray(X, float), np.asarray(target, float)   # plain arrays: much faster than pandas here
    if ftol:                                                      # rescale: same minimiser w (b is rescaled, and dropped)
        sc = np.abs(target).mean() or 1.0
        X, target, l2 = X / sc, target / sc, l2 / sc ** 2
    n = X.shape[1]                                                # number of weights
    if intercept:  # only SDiD fits an intercept; SC does not
        X = np.column_stack([X, np.ones(len(X))])                 # extra column of ones; its coefficient is b
    k = X.shape[1] - n                                            # 1 with an intercept, 0 without
    pen = np.r_[np.full(n, l2), np.zeros(k)]                      # ridge penalty on the weights, never on b
    res = minimize(                                               # solve the constrained least-squares problem
        lambda z: np.sum((X @ z - target) ** 2) + pen @ z ** 2,   # objective: squared error + penalty
        x0=np.r_[np.ones(n) / n, np.zeros(k)],                    # start from equal weights and b = 0
        jac=lambda z: 2 * X.T @ (X @ z - target) + 2 * pen * z,   # exact gradient (~20x faster than finite differences)
        bounds=[(0, 1)] * n + [(None, None)] * k,                 # each weight in [0, 1]; b unbounded
        constraints={"type": "eq", "fun": lambda z: z[:n].sum() - 1,   # weights sum to 1 ...
                     "jac": lambda z: np.r_[np.ones(n), np.zeros(k)]},  # ... and that constraint's gradient
        method="SLSQP", options={"maxiter": 1000, **({"ftol": ftol} if ftol else {})},  # SLSQP handles bounds + equality constraints
    )
    if not res.success and res.status != 8:  # 8 = no descent direction left: at the optimum within tolerance
        raise RuntimeError(res.message)      # the message says why SLSQP stopped
    return res.x[:n]                         # the weights only, without b (it is cancelled out)


def penalized_coefs(X, y, ridge_alpha=RIDGE_ALPHA, lasso_alpha=LASSO_ALPHA):
    """Ridge and Lasso fits of one pilot's pre periods y (n_pre,) on the controls X (n_pre, n_ctrl).
    Each control is standardised over the pre periods, so the penalty treats every control alike;
    X and y are also centred, so the intercept is left out of the fit and never penalised.
    Returns (intercepts (2,), coefs (2, n_ctrl)) on the scale of y; index 0 = Ridge, 1 = Lasso."""
    mu, sd = X.mean(0), X.std(0)                                  # (n_ctrl,), (n_ctrl,): per control, over the pre periods
    Z, yc = (X - mu) / sd, y - y.mean()                           # standardised controls, centred pilot
    ridge = np.linalg.solve(Z.T @ Z + ridge_alpha * np.eye(Z.shape[1]), Z.T @ yc)  # closed form: (Z'Z + aI)^-1 Z'yc
    lasso = Lasso(alpha=lasso_alpha, fit_intercept=False, max_iter=100000).fit(Z, yc).coef_  # no closed form
    # Back to the scale of y: y.mean() + Z @ b = (y.mean() - (b / sd) @ mu) + X @ (b / sd)
    B = np.vstack([ridge, lasso]) / sd                            # (2, n_ctrl) coefficients, row 0 Ridge, row 1 Lasso
    return y.mean() - B @ mu, B                                   # intercepts (2,), coefficients (2, n_ctrl)


def fit_counterfactuals(y, pre, pilot, post=None, exclude=(), log=True,
                        ridge_alpha=RIDGE_ALPHA, lasso_alpha=LASSO_ALPHA, half_life=RIDGE_HALF_LIFE, ftol=None):
    """Fit the eight methods for one pilot unit, on log y (log=True) or y itself (log=False).
    pre  = last untreated period; post = number of periods after pre to use (None = all remaining).
    Periods after pre + post are dropped for every method. exclude = other units to leave out of
    the controls (estimate() uses it for the other pilots).
    ridge_alpha, lasso_alpha, half_life = Ridge / Lasso penalties and Ridge-λ's half-life (in periods).
    ftol = SLSQP tolerance for the SC and SDiD weights (see fit_weights).
    Returns ({method: counterfactual (log) y in every period up to pre + post, in time order},
    {method: weight or coefficient on every control's (log) y})."""

    assert pilot in set(y.index), f"unknown pilot: {pilot}"           # every pilot must be a real unit
    assert not y.isna().any().any(), "y has missing values"
    if log:
        assert (y > 0).all().all(), "Log needs strictly positive y"

    Y = y.sort_index(axis=1)                                          # (N, T), periods in order
    Y = np.log(Y) if log else Y
    t = Y.columns.to_numpy(float)                                     # (T,) period numbers, aligned with Y
    if post is not None:                                              # keep only the first `post` post periods
        Y, t = Y.loc[:, t <= pre + post], t[t <= pre + post]          # drop the later periods from both Y and t
    is_pre = t <= pre                                                 # pre-period mask
    n_pre, n_post = is_pre.sum(), (~is_pre).sum()                     # number of pre and post periods
    assert n_pre >= 2 and n_post >= 1, "need ≥2 pre and ≥1 post period"  # DiD/SC/SDiD need a pre trend and a post mean
    Yc, yp = Y.drop(index=list({pilot, *exclude})).to_numpy(), Y.loc[pilot].to_numpy()  # controls (n_ctrl, T), pilot (T,)
    Yc_pre, Yc_post = Yc[:, is_pre], Yc[:, ~is_pre].mean(1)         # (n_ctrl, n_pre), (n_ctrl,) = post periods averaged
    yp_pre = yp[is_pre]   # (n_pre,)
    n_ctrl = len(Yc)                                                  # number of controls
    cfs, weights = {}, {}                                             # {method: (T,) counterfactual}, {method: (n_ctrl,) weights}
    # The effect is the gap "actual - counterfactual" after pre; estimate() averages it over the post periods.

    ## ITS: regress the pilot on [1, period, after-pre dummy]; the dummy's coefficient is the jump.
    X = np.column_stack([np.ones_like(t), t, t > pre])                # (T, 3); the bool column becomes 0/1
    b = np.linalg.lstsq(X, yp, rcond=None)[0]                         # intercept, trend, jump
    cfs["ITS"] = b[0] + b[1] * t                                      # the trend line without the jump; post gap = jump

    ## DiD: counterfactual = pilot's pre mean + the controls' average change from their pre mean.
    cfs["DiD"] = Yc.mean(0) + yp_pre.mean() - Yc_pre.mean()
    weights["DiD"] = np.full(n_ctrl, 1 / n_ctrl)                      # every control counts equally

    ## SC (no intercept): pilot's pre periods ≈ weighted average of the controls' pre periods.
    # Weights in [0, 1] summing to 1 cannot reproduce a pilot whose level lies outside the controls' range (e.g. the largest store), so warn when that happens.
    if not Yc_pre.mean(1).min() <= yp_pre.mean() <= Yc_pre.mean(1).max():  # pilot's pre mean outside the controls' range
        warnings.warn(f"SC: pilot {pilot} lies outside the controls' range; "  # SC caveat; the placebo loop counts these
                      "the SC estimate is likely biased (SDiD's intercept handles this).")
    w = fit_weights(Yc_pre.T, yp_pre, intercept=False, ftol=ftol)                # (n_ctrl,) unit weights
    cfs["SC"], weights["SC"] = w @ Yc, w                              # counterfactual = weighted controls

    ## SDiD (Arkhangelsky et al. 2021): unit weights with intercept + ridge, time weights with intercept.
    l2 = np.sqrt(n_post) * np.diff(Yc_pre, axis=1).var(ddof=1) * n_pre  # zeta^2 * T_pre, zeta^2 = sqrt(T_post) * var(period-to-period changes)
    w = fit_weights(Yc_pre.T, yp_pre, l2=l2, ftol=ftol)                          # (n_ctrl,) unit weights
    lam = fit_weights(Yc_pre, Yc_post, ftol=ftol)                                # (n_pre,) pre periods that best predict the post mean
    cfs["SDiD"], weights["SDiD"] = w @ Yc + (yp_pre - w @ Yc_pre) @ lam, w     # weighted controls + weighted pre gap

    ## OLS regresses the pilot's pre periods on an intercept + all the controls.
    # With n_pre <= n_ctrl + 1 the fit is not unique; lstsq then returns the minimum-norm one, which interpolates the pre periods.
    beta = np.linalg.lstsq(np.column_stack([np.ones(n_pre), Yc_pre.T]), yp_pre, rcond=None)[0]  # (1 + n_ctrl,) intercept, coefficients
    cfs["OLS"], weights["OLS"] = beta[0] + beta[1:] @ Yc, beta[1:]

    ## Ridge and Lasso: the OLS regression with a penalty.
    # The controls are highly collinear (see "Why OLS needs a penalty" in Evals.ipynb), which makes plain OLS coefficients unstable.
    # Ridge shrinks all the coefficients, Lasso sets many to 0.
    a, w = penalized_coefs(Yc_pre.T, yp_pre, ridge_alpha, lasso_alpha)
    cfs["Ridge"], weights["Ridge"] = a[0] + w[0] @ Yc, w[0]
    cfs["Lasso"], weights["Lasso"] = a[1] + w[1] @ Yc, w[1]

    ## Ridge-λ: Ridge's coefficients plus weights on the pre periods, as in SDiD. Ridge's intercept a[0] is the plain
    # average of the pre-period gap (pilot - w @ controls); Ridge-λ averages that gap with weights that halve every
    # half_life periods back, so the level follows the pilot's recent periods. Equal weights give Ridge back.
    lam_r = 0.5 ** ((pre - t[is_pre]) / half_life)                   # (n_pre,) 1 for the last pre period, halving every half_life periods back
    lam_r /= lam_r.sum()                                              # weights sum to 1, like SDiD's time weights
    cfs["Ridge-λ"], weights["Ridge-λ"] = w[0] @ Yc + lam_r @ (yp_pre - w[0] @ Yc_pre), w[0]   # same coefficients as Ridge

    return cfs, weights
