import numpy as np, pandas as pd

def ar1(rng, shape, rho, sd, burn=100):
    n = shape[-1]
    e = rng.normal(0, sd, shape[:-1] + (n + burn,))
    for t in range(1, n + burn):
        e[..., t] += rho * e[..., t - 1]          # in-place AR(1) recursion
    return e[..., burn:]

def simulate_untreated(seed, N=23, T=54):
    """Wide region x week untreated KPI (log-linear factor model + AR(1) noise)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    common, factor = ar1(rng, (T,), .65, .018), ar1(rng, (T,), .75, .025)
    a   = rng.normal(0, .18, (N, 1));      b  = rng.normal(.0012, .0007, (N, 1))
    lam = rng.normal(.8, .35, (N, 1));     amp = rng.normal(.025, .008, (N, 1))
    ph  = rng.uniform(0, 2 * np.pi, (N, 1))
    logy = (np.log(10) + a + b * t + common + lam * factor
            + amp * np.sin(2 * np.pi * t / 52 + ph) + ar1(rng, (N, T), .4, .025))
    return pd.DataFrame(np.exp(logy), index=[f"R{i+1:02d}" for i in range(N)],
                        columns=np.arange(1, T + 1))

def inject_effects(untreated, effects, start, ramp=0):
    """untreated: wide region x week KPI untreated everywhere (simulated OR real).
    effects: {region: pct effect}; start: first treated week; ramp: extra weeks to full effect.
    Returns observed data (no leakage) and truth (kept separate)."""
    wk = untreated.columns.values
    w = np.clip((wk - start + 1) / (ramp + 1), 0, 1)           # 0 before start, ramps to 1
    tau = pd.DataFrame(0.0, index=untreated.index, columns=wk)
    for r, e in effects.items():
        tau.loc[r] = e * w
    y = untreated * (1 + tau)                                   # multiplicative effect
    D = pd.DataFrame(False, index=untreated.index, columns=wk)
    D.loc[list(effects), wk >= start] = True
    long = lambda df, name: (df.rename_axis(index="region", columns="week")
                               .stack().rename(name).reset_index())
    obs = long(y, "y").merge(long(D, "d"))
    post = wk >= start
    truth = pd.DataFrame({"pct": tau.loc[list(effects), post].mean(axis=1),
                          "log": np.log1p(tau.loc[list(effects), post]).mean(axis=1)})
    return obs, truth

def placebo_draw(real_wide, rng, effect, n_treat=1, T_post=6, min_pre=24, rule=None, ramp=0):
    """One real-data repetition: random pseudo-start and pseudo-treated region(s)."""
    T = real_wide.shape[1]
    start = int(rng.integers(min_pre + 1, T - T_post + 2))      # keeps >= min_pre pre-weeks
    w = real_wide.iloc[:, : start + T_post - 1]                 # crop to the post window
    pre = w.iloc[:, : start - 1]
    if rule == "fast_growth":                                   # pilot goes to fastest-trending region
        slope = pre.apply(lambda r: np.polyfit(np.arange(len(r)), np.log(r.values), 1)[0], axis=1)
        treated = list(slope.sort_values().index[-n_treat:])
    else:                                                       # random pilot
        treated = list(rng.choice(w.index, n_treat, replace=False))
    return inject_effects(w, {r: effect for r in treated}, start, ramp)