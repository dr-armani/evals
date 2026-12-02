import pandas as pd
import numpy as np
from scipy.optimize import minimize

# 1. LOAD AND PREPARE THE BALANCED PANEL MATRIX (Y)
# URL for the raw Lahman baseball batting dataset
url = "https://raw.githubusercontent.com/guru99-edu/R-Programming/master/lahman-batting.csv"

# Load only the necessary columns: player ID, year, at-bats (AB), and home runs (HR)
df = pd.read_csv(url, usecols=["playerID", "yearID", "AB", "HR"])

# Filter to our window (1995-2001) and sum stats across mid-season trades per player-year
df = df[df["yearID"].between(1995, 2001)].groupby(["playerID", "yearID"], as_index=False).sum()

# Keep full-time players (AB >= 300), pivot into a (Players x Years) matrix of HRs, and drop any player missing a year
Y = df[df["AB"] >= 300].pivot(index="playerID", columns="yearID", values="HR").dropna()

# 2. PARTITION OUTCOME MATRIX INTO CONTROL (PEERS) AND TREATED (TARGET EMPLOYEE)
# Define the target employee to evaluate (Barry Bonds)
target = "bondsba01"

# Extract peer outcomes in pre-evaluation years (1995-2000) -> shape: (N_peers, 6)
Y_co_pre = Y.drop(index=target).iloc[:, :-1].values

# Extract peer outcomes in the evaluation year (2001) -> shape: (N_peers,)
Y_co_post = Y.drop(index=target).iloc[:, -1].values

# Extract target employee outcomes in pre-evaluation years (1995-2000) -> shape: (6,)
Y_tr_pre = Y.loc[target].iloc[:-1].values

# Extract target employee outcome in the evaluation year (2001) -> scalar
Y_tr_post = Y.loc[target].iloc[-1]

# Store the number of control peers (N0) and pre-treatment periods (T0)
N0, T0 = Y_co_pre.shape

# 3. STEP 1 OF SDiD: ESTIMATE UNIT WEIGHTS (omega)
# De-mean pre-period rows across time; mathematically absorbs the free SDiD intercept (omega_0)
Y_co_pre_dm = Y_co_pre - Y_co_pre.mean(axis=1, keepdims=True)
Y_tr_pre_dm = Y_tr_pre - Y_tr_pre.mean()

# Compute noise variance of peer first-differences across time for L2 regularization (zeta^2)
zeta_sq = np.var(np.diff(Y_co_pre, axis=1))

# Define objective: sum of squared pre-trend errors + L2 penalty to prevent concentrating weight on 1 peer
def unit_obj(w):
    return np.sum((w @ Y_co_pre_dm - Y_tr_pre_dm)**2) + (zeta_sq * T0 * np.sum(w**2))

# Solve for unit weights (omega) subject to weights summing to 1 and each weight between 0 and 1
omega = minimize(
    unit_obj,
    x0=np.ones(N0) / N0,                        # Initialize with equal weights across all peers
    bounds=[(0, 1)] * N0,                       # Restrict weights to be non-negative: w_i >= 0
    constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1}  # Weights must sum to 1
).x

# 4. STEP 2 OF SDiD: ESTIMATE TIME WEIGHTS (lambda)
# De-mean columns across peers; mathematically absorbs the free time intercept (lambda_0)
Y_co_pre_col_dm = Y_co_pre - Y_co_pre.mean(axis=0, keepdims=True)
Y_co_post_col_dm = Y_co_post - Y_co_post.mean()

# Define objective: sum of squared errors predicting post-period peer outcomes from pre-periods
def time_obj(lam):
    return np.sum((Y_co_pre_col_dm @ lam - Y_co_post_col_dm)**2) + (1e-6 * N0 * np.sum(lam**2))

# Solve for time weights (lam) subject to weights summing to 1 and each weight between 0 and 1
lam = minimize(
    time_obj,
    x0=np.ones(T0) / T0,                        # Initialize with equal weights across all pre-years
    bounds=[(0, 1)] * T0,                       # Restrict weights to be non-negative: lam_t >= 0
    constraints={"type": "eq", "fun": lambda l: np.sum(l) - 1}  # Weights must sum to 1
).x

# 5. STEP 3 OF SDiD: COMPUTE COUNTERFACTUAL AND NET CAUSAL EFFECT (tau)
# Compute target employee's time-weighted pre-period baseline
tr_pre_weighted = Y_tr_pre @ lam

# Compute synthetic peer group's time-weighted pre-period baseline
co_pre_weighted = omega @ (Y_co_pre @ lam)

# Compute synthetic peer group's evaluation-year (2001) outcome
co_post_weighted = omega @ Y_co_post

# Counterfactual = Employee's weighted baseline + Synthetic peers' pre-to-post jump
counterfactual = tr_pre_weighted + (co_post_weighted - co_pre_weighted)

# SDiD Estimate (tau) = Actual evaluation performance minus Counterfactual performance
tau = Y_tr_post - counterfactual

# 6. OUTPUT RESULTS AND BONUS CALCULATION
print(f"Actual 2001 HRs:         {Y_tr_post:.1f}")
print(f"Counterfactual 2001 HRs: {counterfactual:.1f}")
print(f"Net Causal Lift (tau):   {tau:+.2f} HRs")
print(f"Bonus ($10k / net HR):   ${max(0, tau) * 10000:,.2f}")