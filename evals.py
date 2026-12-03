# Cells of Evals.ipynb are separated by "# %%" lines; a top-level """# ...""" or """## ...""" string (one or more lines) is a markdown cell.

"""## Study design
![One run of the evaluation: the pilot's pre weeks, the 10-week post window, and the start week sliding from 50 to 133](figures/study_design.svg)

![From data to results: pick a run, add the effect, estimate with eight methods, measure the error, repeat 3,780 times and summarise](figures/pipeline.svg)"""

"""# Setup"""

# %%
import glob, os, time, warnings      # stdlib: find files, build paths, time loops, raise/catch warnings
from itertools import cycle          # cycle() repeats a colour palette endlessly
import kagglehub                     # downloads Kaggle datasets (cached locally after the first run)
import numpy as np                   # arrays and linear algebra
import pandas as pd                  # tables: stores as rows, weeks as columns
import matplotlib.pyplot as plt      # plotting
from scipy.optimize import minimize  # constrained least squares for the SC / SDiD weights
from sklearn.linear_model import Lasso  # L1-penalised regression (Ridge is a closed form in numpy)

# %%
# Settings used throughout the notebook.
methods_names = ['ITS', 'DiD', 'SC', 'SDiD', 'OLS', 'Ridge', 'Lasso', 'Ridge-λ']  # row order of estimate()'s output
PALETTE = ['#e34948', '#6250d6', '#008300', '#1baf7a', '#eda100', '#2a78d6', '#eb6834', '#123c75']
#           red        violet     green      aqua       yellow     blue       orange     navy

colors = dict(zip(methods_names, PALETTE))   # one fixed colour per method, used by every plot below

# Post period = the first POST weeks after pre. Fixed at 10 weeks: long enough to average out weekly noise, short enough to limit drift.
POST = 10  # weeks after pre used by every estimate below
post_label = f"{POST}-week post period" if POST else "all post weeks"  # used in plot titles

"""# Data: weekly sales of 45 Walmart stores"""

# %%
path = kagglehub.dataset_download("varsharam/walmart-sales-dataset-of-45stores")  # local folder of the dataset
csv_path = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)[0]      # its single CSV, at any depth
df = pd.read_csv(csv_path)                                                      # one row per (store, week)
print(f"Loaded | shape={df.shape}")                                             # expect 6435 = 45 stores x 143 weeks
df

# %%
def fix_date(v): 
    """Parse one Date cell: an Excel serial ("40300", "40300.0") or a "dd-mm-yyyy" string."""
    num = pd.to_numeric(v, errors="coerce")                               # a number if it is an Excel serial, else NaN
    if pd.notna(num):                                                     # Excel serial = days since 1899-12-30
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(num))   # int() drops any time-of-day fraction
    return pd.to_datetime(v, format="%d-%m-%Y", errors="coerce")          # text date; NaT if it cannot be parsed

# %%
df["Datetime"] = df["Date"].map(fix_date)          # parse every row's date
bad = df["Datetime"].isna()                        # rows whose date could not be parsed
if bad.any():                                      # pivot_table would drop them silently, so warn instead
    warnings.warn(f"Dropping {bad.sum()} rows with unparsed dates, e.g. "
                  f"{df.loc[bad, 'Date'].unique()[:5].tolist()}")      # show up to 5 offending values
    df = df[~bad]                                  # keep only rows with a valid date

# %%
untreated = df.pivot_table(                        # wide table: one row per store, one column per date
    index="Store", columns="Datetime", values="Weekly_Sales",   # X, Y, f(X,Y)
    aggfunc="sum", dropna=False,                   # sum tolerates duplicate rows; dropna=False keeps empty weeks
) 
untreated.columns = np.arange(1, untreated.shape[1] + 1)  # dates (already sorted) -> week numbers 1..T
stores = untreated.index.tolist()                         # all 45 store numbers

print("NaNs after pivot:", int(untreated.isna().sum().sum()))  # 0 means every store has every week
print("Shape:", untreated.shape)                               # (stores, weeks)
print(untreated.head())                                        # first five stores

# %%
# Walmart flags four holiday weeks a year (Super Bowl, Labor Day, Thanksgiving, Christmas).
# The Thanksgiving and Christmas weeks bring the biggest sales spikes of the year.
week_of = {d: w for w, d in enumerate(sorted(df["Datetime"].unique()), 1)}   # date -> week number 1..T
flagged = df.loc[df["Holiday_Flag"] == 1, "Datetime"].unique()               # dates of the flagged weeks
ends = sorted(week_of[d] for d in flagged if pd.Timestamp(d).month in (11, 12))  # Thanksgiving and Christmas flags
season_weeks = [w for a, b in zip(ends[::2], ends[1::2]) for w in range(a, b + 1)]  # each year: Thanksgiving to Christmas
print("Holiday season (Thanksgiving to Christmas), weeks:", season_weeks)

"""# Methods: eight estimators of the lift
![The eight methods grouped by how they build the counterfactual: the pilot's own history, a weighted average of the controls, or a regression on the controls](figures/methods_map.svg)"""

# %%
def fit_weights(X, target, intercept=True, l2=0.0):
    """Weights w in [0, 1] summing to 1 (plus a free intercept b if `intercept`) that minimise
    ||X w + b - target||^2 + l2 * ||w||^2. Used for SC and for both SDiD weight sets."""
    X, target = np.asarray(X, float), np.asarray(target, float)   # plain arrays: much faster than pandas here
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
        method="SLSQP", options={"maxiter": 500},                 # SLSQP handles bounds + equality constraints
    )
    if not res.success: 
        raise RuntimeError(res.message)  # the message says why SLSQP stopped
    return res.x[:n]                     # the weights only, without b (it is cancelled out) 

# Fixed penalties: 
RIDGE_ALPHA = 6       # any value from 4 to 8 is within 0.02 points of the best
LASSO_ALPHA = 0.001   # any value from 0.00075 to 0.0015 is within 0.02 points of the best
RIDGE_HALF_LIFE = 3   # Ridge-λ's week weights halve every 3 weeks back; any value from 2 to 4 is within 0.02 points of the best

def penalized_coefs(X, y):
    """Ridge and Lasso fits of one pilot's pre weeks y (n_pre,) on the controls X (n_pre, n_ctrl), both in log sales.
    Each control is standardised over the pre weeks, so the penalty treats every control store alike;
    X and y are also centred, so the intercept is left out of the fit and never penalised.
    Returns (intercepts (2,), coefs (2, n_ctrl)) on the scale of log sales; index 0 = Ridge, 1 = Lasso."""
    mu, sd = X.mean(0), X.std(0)                                  # (n_ctrl,), (n_ctrl,): per control, over the pre weeks
    Z, yc = (X - mu) / sd, y - y.mean()                           # standardised controls, centred pilot
    ridge = np.linalg.solve(Z.T @ Z + RIDGE_ALPHA * np.eye(Z.shape[1]), Z.T @ yc)  # closed form: (Z'Z + aI)^-1 Z'yc
    lasso = Lasso(alpha=LASSO_ALPHA, fit_intercept=False, max_iter=10000).fit(Z, yc).coef_  # no closed form
    # Back to log sales: y.mean() + Z @ b = (y.mean() - (b / sd) @ mu) + X @ (b / sd)
    B = np.vstack([ridge, lasso]) / sd                            # (2, n_ctrl) coefficients on log sales, row 0 Ridge, row 1 Lasso
    return y.mean() - B @ mu, B                                   # intercepts (2,), coefficients (2, n_ctrl)

# %%
def fit_counterfactuals(y, pre, pilot, post=POST, exclude=()):
    """Fit the eight methods for one pilot store, on log sales.
    pre  = last untreated week; post = number of weeks after pre to use (None = all remaining).
    Weeks after pre + post are dropped for every method. exclude = other stores to leave out of
    the controls (estimate() uses it for the other pilots).
    Returns (weeks, pilot's log sales, {method: counterfactual for every week},
    {method: weight or coefficient on every control store's log sales})."""
    
    assert pilot in set(y.index), f"unknown pilot: {pilot}"           # every pilot must be a real store
    assert (y > 0).all().all(), "Log needs strictly positive y"       # also fails on NaN (missing weeks)

    Y = np.log(y.sort_index(axis=1))                                  # (N, T) log sales, weeks in order
    t = Y.columns.to_numpy(float)                                     # (T,) week numbers, aligned with Y
    if post is not None:                                              # keep only the first `post` post weeks
        Y, t = Y.loc[:, t <= pre + post], t[t <= pre + post]          # drop the later weeks from both Y and t
    is_pre = t <= pre                                                 # pre-week mask
    n_pre, n_post = is_pre.sum(), (~is_pre).sum()                     # number of pre and post weeks
    assert n_pre >= 2 and n_post >= 1, "need ≥2 pre and ≥1 post week"  # DiD/SC/SDiD need a pre trend and a post mean
    Yc, yp = Y.drop(index=list({pilot, *exclude})).to_numpy(), Y.loc[pilot].to_numpy()  # controls (n_ctrl, T), pilot (T,)
    Yc_pre, Yc_post = Yc[:, is_pre], Yc[:, ~is_pre].mean(1)         # (n_ctrl, n_pre), (n_ctrl,) = post weeks averaged
    yp_pre = yp[is_pre]   # (n_pre,)
    n_ctrl = len(Yc)                                                  # number of control stores
    cfs, weights = {}, {}                                             # {method: (T,) counterfactual}, {method: (n_ctrl,) weights}
    # The effect is the gap "actual - counterfactual" after pre; estimate() averages it over the post weeks.

    ## ITS: regress the pilot's log sales on [1, week, after-pre dummy]; the dummy's coefficient is the jump.
    X = np.column_stack([np.ones_like(t), t, t > pre])                # (T, 3); the bool column becomes 0/1
    b = np.linalg.lstsq(X, yp, rcond=None)[0]                         # intercept, trend, jump
    cfs["ITS"] = b[0] + b[1] * t                                      # the trend line without the jump; post gap = jump

    ## DiD: counterfactual = pilot's pre mean + the controls' average change from their pre mean.
    cfs["DiD"] = Yc.mean(0) + yp_pre.mean() - Yc_pre.mean()
    weights["DiD"] = np.full(n_ctrl, 1 / n_ctrl)                      # every control counts equally

    ## SC (no intercept): pilot's pre weeks ≈ weighted average of the controls' pre weeks.
    # Weights in [0, 1] summing to 1 cannot reproduce a pilot whose level lies outside the controls' range (e.g. the largest store), so warn when that happens.
    if not Yc_pre.mean(1).min() <= yp_pre.mean() <= Yc_pre.mean(1).max():  # pilot's pre mean outside the controls' range
        warnings.warn(f"SC: pilot {pilot} lies outside the control stores' range; "  # SC caveat; the placebo loop counts these
                      "the SC estimate is likely biased (SDiD's intercept handles this).")
    w = fit_weights(Yc_pre.T, yp_pre, intercept=False)                # (n_ctrl,) unit weights
    cfs["SC"], weights["SC"] = w @ Yc, w                              # counterfactual = weighted controls

    ## SDiD (Arkhangelsky et al. 2021): unit weights with intercept + ridge, time weights with intercept.
    l2 = np.sqrt(n_post) * np.diff(Yc_pre, axis=1).var(ddof=1) * n_pre  # zeta^2 * T_pre, zeta^2 = sqrt(T_post) * var(week-to-week changes)
    w = fit_weights(Yc_pre.T, yp_pre, l2=l2)                          # (n_ctrl,) unit weights
    lam = fit_weights(Yc_pre, Yc_post)                                # (n_pre,) pre weeks that best predict the post mean
    cfs["SDiD"], weights["SDiD"] = w @ Yc + (yp_pre - w @ Yc_pre) @ lam, w     # weighted controls + weighted pre gap

    ## OLS regresses the pilot's pre weeks on an intercept + all the controls.
    # It needs more pre weeks than coefficients (n_ctrl + 1).
    assert n_pre > n_ctrl + 1, f"{n_pre} pre weeks for {n_ctrl + 1} coefficients (need > {n_ctrl + 1})."   
    beta = np.linalg.lstsq(np.column_stack([np.ones(n_pre), Yc_pre.T]), yp_pre, rcond=None)[0]  # (1 + n_ctrl,) intercept, coefficients
    cfs["OLS"], weights["OLS"] = beta[0] + beta[1:] @ Yc, beta[1:]

    ## Ridge and Lasso: the OLS regression with a penalty. 
    # The controls are highly collinear (see "Why OLS needs a penalty"), which makes plain OLS coefficients unstable. 
    # Ridge shrinks all the coefficients, Lasso sets many to 0. 
    a, w = penalized_coefs(Yc_pre.T, yp_pre)
    cfs["Ridge"], weights["Ridge"] = a[0] + w[0] @ Yc, w[0]                   
    cfs["Lasso"], weights["Lasso"] = a[1] + w[1] @ Yc, w[1]

    ## Ridge-λ: Ridge's coefficients plus weights on the pre weeks, as in SDiD. Ridge's intercept a[0] is the plain
    # average of the pre-week gap (pilot - w @ controls); Ridge-λ averages that gap with weights that halve every
    # RIDGE_HALF_LIFE weeks back, so the level follows the pilot's recent weeks. Equal weights give Ridge back.
    lam_r = 0.5 ** ((pre - t[is_pre]) / RIDGE_HALF_LIFE)             # (n_pre,) 1 for the last pre week, halving every RIDGE_HALF_LIFE weeks back
    lam_r /= lam_r.sum()                                              # weights sum to 1, like SDiD's week weights
    cfs["Ridge-λ"], weights["Ridge-λ"] = w[0] @ Yc + lam_r @ (yp_pre - w[0] @ Yc_pre), w[0]   # same coefficients as Ridge

    return t, yp, cfs, weights


def estimate(y, pre, pilots, post=POST):
    """Lift of each pilot store (0.05 = +5%) by the eight methods: the pilot's actual log sales
    minus each counterfactual from fit_counterfactuals(), averaged over the post weeks. With several pilots,
    each is fitted in turn with all the other pilots left out of the controls.
    Returns an array of shape (8, n_pilots), rows in the order of `methods_names`."""
    pilots = list(np.atleast_1d(pilots))                               # accept one store or several
    lifts = []
    for p in pilots:                                                   # one pilot at a time
        t, yp, cfs, _ = fit_counterfactuals(y, pre, p, post, exclude=pilots)
        gap = yp[t > pre].mean() - np.array([cfs[m][t > pre].mean() for m in methods_names])    # (8,) log gaps
        lifts.append(np.expm1(gap))                                   # log gap -> lift
    
    return np.array(lifts).T                                          # (8, n_pilots)


"""# Worked example: four pilot stores with known effects"""

# %%
def inject_effect(untreated, pre=50, pilot=1, effect=0.1):
    """Copy of `untreated` where each pilot store's sales after week `pre` are multiplied by
    (1 + its effect). `pilot` and `effect` may be single values (one store, e.g. effect=0.1)
    or sequences of the same length, one effect per pilot."""
    wk = untreated.columns                                                     # week numbers 1..T
    effect = np.atleast_1d(effect).astype(float)                               # one number -> array of one
    pilot = np.atleast_1d(pilot)                                               # treated store(s); no rounding, so 2.7 fails below

    assert len(pilot) == len(effect), f"pilot ({len(pilot)}) vs effect ({len(effect)})"  # one effect per pilot
    assert set(pilot) <= set(untreated.index), f"unknown pilot: {pilot}"       # every pilot must be a real store
    assert len(set(pilot)) == len(pilot), f"duplicate pilot: {pilot}"         # each store gets one effect

    treated = untreated.copy()                                                 # never modify the caller's table
    treated.loc[pilot, wk > pre] *= 1 + effect[:, None]                        # row p, weeks after pre: x (1 + effect_p)
    return treated

# %%
def plot_outcomes(y, pre, pilot, post=POST, effect=None):
    """Sales of every store: controls in grey, pilots in colour, a dashed line at the treatment
    start, and (when `post` is given) the post weeks used for estimation shaded in gold.
    effect: each pilot's injected effect (one number per pilot), shown in its legend entry.
    pre=None, pilot=None: just the raw sales of all stores, with no start line or post period."""
    pilot = [] if pilot is None else list(pilot)           # a tuple would be read by .drop() as ONE label
    effect = [None] * len(pilot) if effect is None else list(np.atleast_1d(effect))  # one effect (or None) per pilot
    assert len(effect) == len(pilot), f"pilot ({len(pilot)}) vs effect ({len(effect)})"  # one effect per pilot
    assert set(pilot) <= set(y.index), f"unknown pilot: {pilot}"   # every pilot must be a real store
    plt.figure(figsize=(12, 6))                            # new, wide figure
    for i, (_, row) in enumerate(y.drop(index=pilot).iterrows()):  # control stores first, so pilots draw on top
        plt.plot(y.columns, row, color='#d3d3d3' if pilot else '#6b6a66',  # pale behind pilots, darker on their own
                 linewidth=1.0, alpha=0.35 if pilot else 0.5,
                 label=('Control Stores' if pilot else 'Stores') if i == 0 else None)  # legend entry for the first one only
    palette = cycle(PALETTE)                               # the methods' colour-blind-safe palette; repeats, so no pilot is dropped
    for p, e, color in zip(pilot, effect, palette):        # one coloured line per pilot store
        fx = "" if e is None else f" (effect {e:+.0%})" if e else " (effect 0%)"  # e.g. " (effect -50%)"; no sign on 0
        plt.plot(y.columns, y.loc[p], color=color, linewidth=2.5, alpha=0.95, label=f"Store {p}{fx}")  # thick coloured line, labelled with the store and its effect
    if pre is not None:                                    # no start line or post period for the raw data
        plt.axvline(x=pre + 0.5, color='black', linestyle='--', linewidth=1, label='Treatment Start')  # between pre and pre+1
        if post is not None:                               # shade the weeks the estimators actually use
            plt.axvspan(pre + 0.5, pre + post + 0.5, color='gold', alpha=0.2,  # gold band over the post weeks used
                        label=f'Post period used ({post} weeks)')
    plt.legend(loc='upper right')  # legend in the top-right corner
    plt.title('Outcome Trajectories (Highlighting Pilot Units & Intervention Point)' if pilot  # plot title
              else f'Weekly Sales of All {len(y)} Stores')
    plt.xlabel('Week')  # x-axis label
    plt.ylabel('Outcome Value')  # y-axis label
    plt.grid(True, linestyle='--', alpha=0.5)  # light dashed grid
    plt.show()  # draw the figure

# %%
plot_outcomes(untreated, pre=None, pilot=None)  

# %%
pre, pilot, effect = 80, (36, 37, 38, 39), (-.5, 0, .3, .5)  # pre-treatment length, pilot stores, true lifts
y = inject_effect(untreated, pre=pre, pilot=pilot, effect=effect)     # sales with the effects added
plot_outcomes(y, pre=pre, pilot=pilot, effect=effect)                  # look at the data first

# %%
all_lifts = estimate(y, pre=pre, pilots=pilot)                         # (8 methods, 4 pilots)
for store, true, lifts in zip(pilot, effect, all_lifts.T):             # one printed line per pilot store
    cols = " | ".join(f"{m}: {v * 100:+.2f}%" for m, v in zip(methods_names, lifts))  # every method, in %
    print(f"Store {store:02d} | True: {true * 100:+.1f}% | {cols}")  # e.g. Store 39 | True: +50.0% | ITS: ...

"""## Illustration: one store, one start week
Store 38 gets a known +10% effect from week 81 (19 Aug 2011). Its post weeks (81–90, 19 Aug to 21 Oct 2011) end before the holiday season. The first figure shows the store's actual sales (solid black), its sales without the added +10% (dashed black: the right answer that every counterfactual should match) and each method's counterfactual (colour). After the start, the gap between the two black lines is the true jump and the shaded gap is each method's estimate. Store 38 is small (about $0.39M a week, 42nd of 45 stores) and lacks the 2010 holiday spike (weeks 43–48) that most control stores have. DiD, which follows the average control store, carries that spike and then falls well below the store's rising sales after the start, so it overshoots most (+26.0%). SC (+17.3%) and SDiD (+15.3%) also overshoot, and ITS, which has no control stores, reads part of the store's own rise as effect (+14.3%). Ridge-λ comes closest (+10.2%), then Lasso (+11.6%) and Ridge (+12.1%), and OLS falls short (+7.8%). Store 38's sales lie inside the range of the other stores, so SC's range warning does not fire. The second figure shows what each method puts on the 44 control stores: OLS spreads positive and negative coefficients over all of them (−0.35 to +0.39), Ridge shrinks them (−0.15 to +0.27; Ridge-λ uses the same coefficients), Lasso keeps 21 stores, SC puts most of its weight on 2 (store 44 at 0.57, store 42 at 0.26; 5 used), and SDiD spreads it over 29 (none above 0.10)."""

# %%
# One store and one start week, with a known +10% effect. Post weeks 81-90 (19 Aug to
# 21 Oct 2011, including Labor Day) end before the holiday season.
ex_store, ex_pre = 38, 80                          # pilot store and last pre week
EFFECT = 0.10         # true lift in the effect test: +10%
y_ex = inject_effect(untreated, pre=ex_pre, pilot=ex_store, effect=EFFECT)  # sales + 10% after pre
t_ex, yp_ex, cfs_ex, weights_ex = fit_counterfactuals(y_ex, ex_pre, ex_store)

# %%
def tidy(ax, **grid):
    """House style of the plots below: light grid behind the data, no top or right frame line."""
    ax.grid(True, color="#e4e3df", linewidth=0.8, **grid); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

def plot_counterfactuals(t, yp, cfs, pre, store, effect, weeks_before=40):
    """One panel per method: the pilot's actual sales (black) and the method's counterfactual
    (colour) over the last `weeks_before` pre weeks and the post weeks. The shaded gap after the
    start is the estimated effect; a method is right when it matches the true effect. The dashed
    black line is the pilot's sales without the added effect, i.e. the right answer that every
    counterfactual should match: the gap between the two black lines after the start is the true jump."""
    show = t > pre - weeks_before                                     # zoom in on the weeks around the start
    fig, axes = plt.subplots(3, 3, figsize=(17, 11), sharex=True, sharey=True)
    actual = np.exp(yp[show]) / 1e6                                   # sales in $ millions
    no_fx = t[show] >= pre                                            # last pre week + post weeks, so the dashed line starts at the start
    truth = np.exp(yp[show][no_fx] - np.log1p(effect) * (t[show][no_fx] > pre)) / 1e6  # sales with the effect taken out
    for ax, m in zip(axes.flat, methods_names):                       # one panel per method
        cf = np.exp(cfs[m][show]) / 1e6
        ax.plot(t[show], actual, color="#1f1f1d", linewidth=1.8, label="Actual sales")
        ax.plot(t[show][no_fx], truth, color="#1f1f1d", linewidth=1.4, linestyle="--",
                label=f"Sales without the added {effect:+.0%} (the right answer)")
        ax.plot(t[show], cf, color=colors[m], linewidth=2, label="Counterfactual (method's colour)")
        post_w = t[show] > pre                                        # post weeks
        ax.fill_between(t[show][post_w], cf[post_w], actual[post_w], color=colors[m], alpha=0.2, linewidth=0)
        ax.axvline(pre + 0.5, color="#52514e", linestyle="--", linewidth=1)   # start of the change
        lift = np.expm1(yp[t > pre].mean() - cfs[m][t > pre].mean())          # this method's estimate
        ax.set_title(f"{m}: estimate {lift:+.1%} (true {effect:+.0%})", fontsize=12, loc="left")
        tidy(ax)
    axes.flat[-1].axis("off")                                         # 8 methods, 9 panels: last one holds the legend
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Weekly sales ($ millions)")
    for ax in axes[-1]:
        ax.set_xlabel("Week")
    axes[-2, -1].xaxis.set_tick_params(labelbottom=True); axes[-2, -1].set_xlabel("Week")  # panel above the legend
    fig.suptitle(f"Store {store}: actual sales and each method's counterfactual "
                 f"(true effect {effect:+.0%} from week {pre + 1}, {post_label})",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    plt.show()

plot_counterfactuals(t_ex, yp_ex, cfs_ex, ex_pre, ex_store, EFFECT)

# %%
def plot_control_weights(weights, store, pre):
    """What each method puts on the 44 control stores, for one pilot and one start week.
    DiD, SC and SDiD use weights that sum to 1; OLS, Ridge and Lasso use regression
    coefficients (on log sales), which can be negative and need not sum to 1.
    Ridge-λ uses Ridge's coefficients (only its intercept differs), so it has no panel of its own.
    All panels share one y-axis, so the sizes can be compared directly."""
    ctrl = [s for s in stores if s != store]                          # control store numbers
    order = ["DiD", "SC", "SDiD", "OLS", "Ridge", "Lasso"]            # simplest first; ITS uses no controls
    fig, axes = plt.subplots(len(order), 1, figsize=(14, 15), sharex=True, sharey=True)
    x = np.arange(len(ctrl))
    for ax, m in zip(axes, order):
        w = weights[m]
        ax.bar(x, w, color=colors[m], width=0.8)
        ax.axhline(0, color="#52514e", linewidth=0.8)
        used = int((np.abs(w) > 1e-6).sum())                          # controls with a non-zero weight
        ax.set_title(f"{m}: {used} of {len(ctrl)} controls used, sum = {w.sum():.2f}, "
                     f"range {w.min():+.2f} to {w.max():+.2f}", fontsize=12, loc="left")
        tidy(ax, axis="y")
    axes[-1].set_xticks(x, ctrl, fontsize=8)
    axes[-1].set_xlabel("Control store")
    fig.supylabel("Weight or coefficient on the store's log sales")
    fig.suptitle(f"What each method puts on the control stores (pilot store {store}, pre = {pre})",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    plt.show()

plot_control_weights(weights_ex, ex_store, ex_pre)

"""# Evaluation: run every store as the pilot and summarise the errors"""

# %%
# Each store takes a turn as the "pilot" with no effect injected (true effect = 0), with the other 44 stores as controls, 
# for every pre from PRE_MIN up to the last week that still leaves a full POST-week post period (T-POST). 
# Averaging over all stores shows how each method behaves in general, instead of how it happens to do on one store.
PRE_MIN = 50          # OLS needs more than 45 pre weeks (44 controls + intercept)
PRE_STEP = 1          # 1 = every week (~5 min per test); 5 = every 5th week (~1 min)
pre_range = np.arange(PRE_MIN, untreated.columns[-1] - (POST or 10) + 1, PRE_STEP)  # leaves >= POST (or 10) post weeks. 
pre_range

# %%
# Start weeks whose post window contains part of the holiday season: the plots by start week
# shade them, since holiday spikes are the main source of ITS's large swings.
holiday_pre = [p for p in pre_range if any(p < w <= p + POST for w in season_weeks)]

def shade_holidays(ax):
    """Shade the start weeks whose post window contains part of the holiday season."""
    for i, p in enumerate(holiday_pre):                               # one band per start week; neighbours join up
        ax.axvspan(p - PRE_STEP / 2, p + PRE_STEP / 2, color="#ecebe6", zorder=0,
                   label="Holiday season in post window" if i == 0 else None)

holiday_pre

# %%
def placebo_runs(label, effect=0.0):
    """Estimate each store as the pilot for every pre in `pre_range`, with `effect` injected after pre
    (0 = placebo test). Returns (rows [store, pre, *lifts], stores that triggered the SC range warning)."""
    rows, sc_out, t0 = [], set(), time.time()
    for i, store in enumerate(stores, 1): 
        for pre in pre_range: 
            y = untreated if effect == 0 else inject_effect(untreated, pre=pre, pilot=store, effect=effect) 
            with warnings.catch_warnings(record=True, action="always") as caught:
                rows.append([store, pre, *estimate(y, pre=pre, pilots=store)[:, 0]])
            if any(str(w.message).startswith("SC:") for w in caught):
                sc_out.add(store)                                     # SC is unreliable for this store
        print(f"\r{label}: {i}/{len(stores)} stores done ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    return rows, sc_out

# %%
def to_errors(rows, effect=0.0):
    """Table of runs (Store, pre, one lift per method) and the errors in % points:
    estimate - true effect, so 0 is a perfect estimate."""
    runs = pd.DataFrame(rows, columns=["Store", "pre", *methods_names])  # one row per (store, pre)
    return runs, (runs[methods_names] - effect) * 100             # error = estimate - truth (% points)

# %%
def summarize(err, runs, name, sc_out=()):
    """Print how far single-store estimates land from the truth, per method.
    Returns (summary table sorted by RMSE, RMSE per store and method)."""
    # Positive and negative errors of different stores cancel in the average over stores,
    # so the first table measures bias; the second also measures how far off single stores are.
    print(f"{name}: average error across stores, summarised over pre (% points):")  # heading
    print(err.groupby(runs["pre"]).mean().describe().T[['count', 'mean', 'std', 'min', 'max']])  # per method, across pre weeks
    summary = pd.DataFrame({                                          # one row per method, one column per error measure
        "bias": err.mean(),                                           # average error (should be 0)
        "std": err.std(),                                             # spread of the errors
        "RMSE": err.pow(2).mean().pow(0.5),                           # typical size of an error
        "MAE": err.abs().mean(),                                      # average absolute error
        "P90 |err|": err.abs().quantile(0.9),                         # 90% of runs are at least this close
        "% within ±5": (err.abs() <= 5).mean() * 100,                 # share of runs within 5 points of the truth
    }).sort_values("RMSE")                                            # best method first
    per_store_rmse = err.pow(2).groupby(runs["Store"]).mean().pow(0.5)   # (stores, methods), for the heatmap
    n_pre = runs["pre"].nunique()                                     # number of pre weeks tested
    print(f"\n{name}: errors of single stores, all {len(stores)} stores × {n_pre} pre values "  # heading: what the table covers
          f"(pre = {runs['pre'].min()}..{runs['pre'].max()}), {post_label}, "
          "in % points, best RMSE first:")
    print(summary.round(2).to_string())                               # the table, rounded to 2 decimals
    if sc_out:                                                        # only if the SC range warning fired
        print(f"SC range warning fired for stores {sorted(sc_out)}: SC is unreliable for them.")  # list those stores
    return summary, per_store_rmse                                    # for the plots

# %%
def plot_error_spread(err, summary, per_store_rmse, name):
    """Left: spread of all errors per method. Right: RMSE of each method for each store."""
    order = summary.index.tolist()                                    # methods, best RMSE first
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [3, 2]})  # two panels, the left one wider
    box = ax1.boxplot([err[m].dropna() for m in order], patch_artist=True, widths=0.6,  # one box per method, filled so it can be coloured
                      medianprops=dict(color="black"),                # black median line
                      flierprops=dict(marker=".", markersize=3, alpha=0.3))  # small, faint outlier dots
    for patch, m in zip(box["boxes"], order):                         # colour each box like its method
        patch.set_facecolor(colors[m]); patch.set_alpha(0.7)          # method colour, semi-transparent
    ax1.set_xticks(range(1, len(order) + 1), order)                   # boxplot positions start at 1
    ax1.axhline(0, color="black", linestyle="--", linewidth=1)        # zero error = perfect estimate
    ax1.set_ylabel("Error (% points; estimate - true effect)")        # y-axis label
    ax1.set_title(f"{name} errors, all {len(stores)} stores ({post_label})", fontweight="bold")  # panel title
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)               # horizontal grid lines only
    im = ax2.imshow(per_store_rmse[order], aspect="auto", cmap="viridis")   # heatmap: stores x methods
    ax2.set_xticks(range(len(order)), order)                          # method names under the columns
    ax2.set_yticks(range(len(per_store_rmse)), [f"Store {s}" for s in per_store_rmse.index], fontsize=7)  # store names, small font
    ax2.set_title("RMSE per store (% points)", fontweight="bold")     # panel title
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)                # colour scale for the heatmap
    plt.tight_layout()                                                # keep the panels from overlapping
    plt.show()                                                        # draw the figure

# %%
def plot_avg(err, runs, effect, methods, name):
    """Average estimate across stores at each pre week, one line per method, truth dashed."""
    avg = err.groupby(runs["pre"]).mean() + effect * 100              # (pre, methods): average estimate in %
    plt.figure(figsize=(14, 7))                                       # new, wide figure
    for m in methods:                                                 # one line per method
        plt.plot(avg.index, avg[m], label=m, color=colors[m], linewidth=2, alpha=0.85)  # average estimate per pre week
    plt.axhline(effect * 100, color='black', linestyle='--', linewidth=1.5,
                label=f'True Effect ({effect:.0%})')                  # the truth
    plt.title(f'{name}: Average Estimates Across All {len(stores)} Stores ({post_label})',  # title names the test and window
              fontsize=14, fontweight='bold')
    plt.xlabel('Pre-treatment Week', fontsize=12)                     # x-axis label
    plt.ylabel('Average Estimated Effect (%)', fontsize=12)           # y-axis label
    plt.grid(True, linestyle='--', alpha=0.5)                         # light dashed grid
    shade_holidays(plt.gca())                                         # holiday season in the post window
    plt.legend(loc='best', fontsize=11)                               # legend where it hides the least
    plt.tight_layout()                                                # trim the margins
    plt.show()                                                        # draw the figure

# %%
def plot_metrics_by_pre(err, runs, methods, name):
    """Three stacked panels sharing the pre-week axis, one line per method:
      RMSE = sqrt(mean of error^2)   typical size of a miss; large misses weigh more
      MAE  = mean of |error|          average size of a miss
      Bias = mean of error            average signed error; > 0 means the method overestimates
    Each point summarises the runs at that pre week (one per store). Separate panels, because
    the three measures have different scales and meanings."""
    mean_by_pre = lambda e: e.groupby(runs["pre"]).mean()            # (pre weeks, methods)
    panels = [("RMSE (% points)", "RMSE: typical size of a miss, big misses weigh more", mean_by_pre(err**2) ** 0.5),
              ("MAE (% points)", "MAE: average size of a miss", mean_by_pre(err.abs())),
              ("Bias (% points)", "Bias: average error, positive = overestimates", mean_by_pre(err))]
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)    # three rows, one shared x-axis
    for ax, (ylab, title, tab) in zip(axes, panels):                  # one panel per measure
        for m in methods:                                             # one line per method, fixed order
            ax.plot(tab.index, tab[m], color=colors[m], linewidth=1.6, label=m)
        shade_holidays(ax)                                            # holiday season in the post window
        if ylab.startswith("Bias"):
            ax.axhline(0, color="#52514e", linewidth=1, linestyle="--")   # zero bias reference
        else:
            ax.set_ylim(bottom=0)                                     # RMSE and MAE are never negative
        ax.set_ylabel(ylab, fontsize=11)                              # y-axis label
        ax.set_title(title, fontsize=12, loc="left")                  # what the panel measures
        tidy(ax)
    axes[-1].set_xlabel("Pre-treatment week (last week before the start)", fontsize=11)
    axes[0].legend(ncol=len(methods) + 1, loc="lower left", bbox_to_anchor=(0, 1.12),  # one row above the panels
                   frameon=False, fontsize=10)
    fig.suptitle(f"{name} by pre week: {len(stores)} stores, {post_label}",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))                           # leave room for title and legend
    plt.show()                                                        # draw the figure

# %%
def prefit_vs_error(runs, err, step=5):
    """For every store and every `step`-th pre week of the placebo runs: each method's
    pre-period fit (RMSE of pilot - counterfactual over the pre weeks, in % points) next to
    its placebo error. Refits every method, so it takes about a minute with step = 5."""
    out = []
    t0 = time.time()
    for store in stores:
        for pre in pre_range[::step]:
            with warnings.catch_warnings():                       # SC range warnings were already counted in the placebo test
                warnings.simplefilter("ignore")
                t, yp, cfs, _ = fit_counterfactuals(untreated, pre, store)
            fit = {m: np.sqrt(np.mean((yp[t <= pre] - p[t <= pre]) ** 2)) * 100 for m, p in cfs.items()}
            out.append({"Store": store, "pre": pre, **{f"fit {m}": v for m, v in fit.items()}})
    fits = pd.DataFrame(out)
    print(f"Refitted {len(fits)} runs in {time.time() - t0:.0f}s")
    errs = pd.concat([runs[["Store", "pre"]], err], axis=1)
    return fits.merge(errs, on=["Store", "pre"])

def plot_prefit_vs_error(fe):
    """One panel per method: pre-period fit (x) against the size of the placebo error (y)."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharey=True)
    for ax, m in zip(axes.flat, methods_names):
        x, e = fe[f"fit {m}"], fe[m].abs()
        ax.scatter(x, e, s=8, color=colors[m], alpha=0.5, linewidth=0)
        rho = pd.Series(x).corr(pd.Series(e), method="spearman")      # rank correlation
        ax.set_title(f"{m}: rank corr. {rho:.2f}", fontsize=12, loc="left")
        tidy(ax); ax.set_xlim(left=0)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.02, 0.5, "x: how far the counterfactual\nis from the pilot over the pre\nweeks (RMSE, % points)\n\n"
                       "y: size of the placebo error\n(|estimate - 0|, % points)\n\nOne dot per store and\nevery 5th start week",
                       fontsize=11, va="center", transform=axes.flat[-1].transAxes)
    for ax in axes[:, 0]:
        ax.set_ylabel("|Placebo error| (% points)")
    for ax in axes[-1, :2]:
        ax.set_xlabel("Pre-period fit, RMSE (% points)")
    axes[1, 2].set_xlabel("Pre-period fit, RMSE (% points)")
    fig.suptitle("Does a close pre-period fit mean an accurate estimate?",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); plt.show()

# %%
def power_curves(err, effects=np.arange(0, 15.25, 0.25), level=0.05):
    """Chance of detecting a true effect, per method, from the placebo errors alone.
    Test: call an estimate significant when |estimate| is above the method's (1 - level)
    quantile of |placebo error|, so a zero effect is flagged in `level` of runs. A true effect
    tau (in %) turns a placebo error e into the estimate tau + (1 + tau/100) * e exactly
    (see the 10% test), so every placebo run gives one estimate for every tau."""
    crit = err.abs().quantile(1 - level)                              # per method, % points
    power = pd.DataFrame({tau: ((tau + (1 + tau / 100) * err).abs() > crit).mean() * 100
                          for tau in effects}).T                      # (effects, methods), % of runs
    power.index.name = "true effect (%)"
    return crit, power

def plot_power(power, crit):
    fig, ax = plt.subplots(figsize=(12, 7))
    for m in methods_names:
        ax.plot(power.index, power[m], color=colors[m], linewidth=2, label=m)
    ax.axhline(80, color="#52514e", linestyle="--", linewidth=1)
    ax.text(0.2, 81, "detected in 80% of runs", ha="left", va="bottom", fontsize=10, color="#52514e")
    ax.axhline(5, color="#52514e", linestyle=":", linewidth=1)
    ax.text(power.index[-1], 1.5, "5% = false alarms when there is no effect", ha="right", va="bottom",
            fontsize=10, color="#52514e")
    ax.set_xlabel("True effect (%)"); ax.set_ylabel("Runs where the effect is detected (%)")
    ax.set_ylim(0, 100); ax.set_xlim(0, power.index[-1])
    ax.set_title(f"Chance of detecting an effect with one pilot store (5% test, {post_label})",
                 fontsize=13, fontweight="bold", loc="left")
    tidy(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.75), frameon=False, fontsize=11)
    plt.tight_layout(); plt.show()

"""# Placebo test: every store as the pilot, true effect = 0"""

# %%
rows, sc_outside = placebo_runs("Placebo")                            # the placebo test: true effect = 0
placebo, err = to_errors(rows)                                        # runs table and errors (% points)

# %%
summary, per_store_rmse = summarize(err, placebo, "Placebo", sc_outside)  # error tables

# %%
plot_error_spread(err, summary, per_store_rmse, "Placebo")            # boxplots and per-store heatmap

"""## Placebo test by start week: average, RMSE / MAE / bias"""

# %%
plot_avg(err, placebo, 0.0, methods_names, "Placebo")                    # all eight methods

# %%
plot_metrics_by_pre(err, placebo, methods_names, "Placebo")              # RMSE, MAE and bias by pre week

"""## Does a close pre-period fit mean an accurate estimate?
In a real evaluation the true effect is unknown, but the pre-period fit can be seen. This checks whether it warns of a bad estimate: each method's fit over the pre weeks against the size of its placebo error."""

# %%
prefit = prefit_vs_error(placebo, err)                                # refit every 5th start week (~1 min)
plot_prefit_vs_error(prefit)                                          # one panel per method

"""## Findings: placebo test
Numbers from the run of 2 Dec 2026 (45 stores × pre weeks 50–133, 10 post weeks). The true effect is 0, so the estimate is the error, in % points.

| Method | Bias | SD | RMSE | MAE | 90% of runs within ± | % within ±5 |
|---|---|---|---|---|---|---|
| Ridge-λ | 0.11 | 2.90 | 2.90 | 2.08 | 4.53 | 92.6 |
| Ridge | 0.13 | 3.09 | 3.09 | 2.21 | 4.85 | 90.8 |
| Lasso | 0.10 | 3.16 | 3.17 | 2.29 | 4.89 | 90.7 |
| SDiD | 0.01 | 3.63 | 3.63 | 2.64 | 5.69 | 86.5 |
| OLS | 0.17 | 4.33 | 4.33 | 3.17 | 7.03 | 79.8 |
| SC | −0.30 | 5.22 | 5.23 | 3.48 | 7.27 | 80.5 |
| DiD | 0.24 | 6.80 | 6.81 | 4.99 | 10.55 | 61.8 |
| ITS | 0.45 | 7.31 | 7.32 | 5.32 | 11.97 | 60.6 |

- **Ridge-λ is the most accurate method.** It keeps Ridge's coefficients but takes the pilot's level from its recent pre weeks (weights that halve every 3 weeks back) instead of from all pre weeks equally. That cuts the RMSE from 3.09 to 2.90 (−6%) and raises the share of runs within ±5 points from 90.8% to 92.6%. It beats Ridge at 71 of the 84 start weeks and for 29 of the 45 stores. The half-life was chosen on these placebo runs, but the gain holds out of sample: tuned on half the stores, it beat Ridge on the other half in 33 of 40 random splits (RMSE 2.95 against 3.08).
- **Ridge is next, with Lasso a close second.** Both are the OLS regression with a penalty, and the penalty tames the near-collinear controls (see "Why OLS needs a penalty"): RMSE falls from 4.33 for OLS to 3.09 (Ridge) and 3.17 (Lasso), below SDiD's 3.63. SDiD remains the least biased (0.01).
- **On average across stores, every method except ITS lands close to 0.** At every start week the store average stays within about −0.7 to +0.9 points (SC lowest, OLS highest). ITS swings from about −8 to +16 points around holidays.
- **For a single store the miss is much larger.** With Ridge-λ a typical store is off by about 2.9 points, and about 1 run in 13 misses by more than 5 points (1 in 11 with Ridge, 1 in 7 with SDiD). DiD and ITS miss by more than 5 points in nearly 40% of runs.
- **The hardest stores are 7, 35, 36, 14 and 18** (the brightest rows of the RMSE heatmap). SC misses most for stores 33 and 36, and DiD for stores 36, 7, 35 and 38. SC's range warning fires for stores 14, 20 and 33, whose sales lie outside the range of the other stores.
- **The holiday season drives ITS's swings.** In the shaded start weeks, whose post window includes Thanksgiving to Christmas 2011, ITS overestimates by up to 16 points. The methods with control stores barely move there, because the controls have the same holiday spike.
- **A close pre-period fit is only a weak warning sign.** The rank correlation between pre-period fit and the size of the error is 0.16–0.41. It is weakest for OLS (0.16), whose many coefficients fit the pre weeks closely even when the estimate is poor, and strongest for SC (0.41) and DiD (0.35), whose worst pre-period fits do flag their largest errors."""

"""# 10% effect test: every store as the pilot, true effect = +10%
The same runs as the placebo test, with a real +10% effect injected after the start week. Every method fits its weights, regressions and penalties on the pre weeks only, and the effect changes only the pilot's post weeks. So every log estimate moves by exactly log(1.1), and the error of each run is 1.1 × its placebo error. The cells below run the test and check this rule. The tables and plots would repeat the placebo ones scaled by 1.1, so they are not shown again."""

# %%
# Same runs as the placebo test, but a real effect is injected first: for each store as the
# pilot and each pre week, the pilot's sales after pre are raised by EFFECT, i.e.
#   y = inject_effect(untreated, pre=pre, pilot=store, effect=EFFECT)
# and every method estimates the lift from y. The error is estimate - EFFECT.
EFFECT = 0.10         # true lift in the effect test: +10%
rows_fx, _ = placebo_runs(f"{EFFECT:.0%} effect", effect=EFFECT)    # SC warnings as above
treated_runs, err_fx = to_errors(rows_fx, EFFECT)                     # runs table and errors (% points)

# %%
# The weights and regressions use only pre weeks, and the effect only scales the pilot's
# post weeks, so on the log scale every estimate moves by exactly log(1 + EFFECT).
# Hence error(EFFECT) = (1 + EFFECT) x error(placebo): this test ranks the methods the same way.
same = placebo[["Store", "pre"]].equals(treated_runs[["Store", "pre"]])   # same (store, pre) runs in both tests?
gap = (err_fx - (1 + EFFECT) * err).abs().max().max() if same else np.nan  # largest departure from that rule
print(f"Largest |error({EFFECT:.0%}) - {1 + EFFECT:g} x error(placebo)|: {gap:.2g} % points")

"""## Findings: 10% effect
- **This test adds nothing beyond the placebo test.** Every error is exactly 1.1 × the placebo error (largest gap: 2e-12 points), so the methods rank the same and bias, SD, RMSE and MAE are all 1.1 × the placebo values (Ridge-λ RMSE 3.19 points, Ridge 3.40). Only the shares beyond a fixed threshold change: Ridge-λ misses by more than 5 points in 9.9% of runs, against 7.4% in the placebo test (Ridge 11.4% and 9.2%).
- **To learn something new, the effect must change what the methods see before the start week**, e.g. an effect that ramps up, spills over to the control stores, or hits several pilots at once."""

"""# How large an effect can one pilot store detect?
The placebo errors show how far an estimate strays when nothing happened. Call an estimate significant when it is further from 0 than 95% of the method's placebo errors (a 5% test). A true effect τ turns a placebo error e into the estimate τ + (1 + τ)·e exactly (see the 10% test), so the placebo runs alone give the share of runs that detect an effect of any size."""

# %%
crit, power = power_curves(err)                                       # thresholds and detection rates
mde = power.ge(80).idxmax().where(power.ge(80).any())                 # smallest effect detected in 80% of runs
print(pd.DataFrame({"significant beyond ± (%)": crit, "detected in 80% of runs from (%)": mde})
        .loc[methods_names].round(2).to_string())
plot_power(power, crit)

"""## Findings: detecting an effect
- **With Ridge-λ an estimate must be beyond about ±5.7% to be significant, and a true effect of about 7.75% is detected in 80% of runs.** The 80% point is 8.5% for Ridge and Lasso (significant beyond about ±6.3%), 10.3% for SDiD, 12.3% for OLS and 14.5% for SC. DiD and ITS stay below 80% up to a 15% effect.
- **Small effects are hard to see in one store.** A 5% effect is detected in 40% of runs with Ridge-λ and in about a third with Ridge (31%) or Lasso (32%). A 10% effect is detected in 94% of runs with Ridge-λ, 91% with Ridge, 90% with Lasso and 80% with SDiD."""

"""# Why OLS needs a penalty: strong multi-collinearity"""

# %%
# OLS regresses the pilot's pre weeks on [1, all 44 controls]. That design matrix A
# is never rank-deficient, but it is badly conditioned: the stores' log sales move together.
#   rank           = number of independent columns of A (45 = full rank)
#   cond(A)        = largest / smallest singular value of A; above ~1,000 small changes in the
#                    data can swing the coefficients a lot (part of this is just scale: the
#                    intercept column is 1 while log sales are about 13-15)
#   cond(std)      = the same for the standardised controls, i.e. without the scale effect
#   median corr    = median correlation between two control stores over the pre weeks
#   eff. dims      = eigenvalues of the controls' correlation matrix above 1% of the largest:
#                    roughly how many independent directions the 44 controls really carry
def collinearity(pilot, pre):
    """Collinearity measures of the OLS design for one pilot store and one pre week."""
    Yc = np.log(untreated.drop(index=pilot).loc[:, :pre]).to_numpy()  # (n_ctrl, pre) controls' log sales
    A = np.column_stack([np.ones(pre), Yc.T])                         # (pre, 1 + n_ctrl) OLS design
    corr = np.corrcoef(Yc)                                            # (n_ctrl, n_ctrl) store-by-store correlations
    eig = np.linalg.eigvalsh(corr)                                    # its eigenvalues
    return {"pilot": pilot, "pre": pre, "columns": A.shape[1],
            "rank": np.linalg.matrix_rank(A),
            "cond(A)": np.linalg.cond(A),
            "cond(std)": np.linalg.cond((Yc.T - Yc.mean(1)) / Yc.std(1)),
            "median corr": np.median(corr[np.triu_indices(len(corr), 1)]),
            "eff. dims": int((eig > 0.01 * eig.max()).sum())}

print(pd.DataFrame([collinearity(p, pre) for pre in (50, 60, 80, 100, 133) for p in (30, 20)])
        .round(2).to_string(index=False))
