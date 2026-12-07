# Measuring the impact of a new manager or an AI agent: a comparison of quasi-experimental methods

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![View on nbviewer](https://img.shields.io/badge/view-nbviewer-F37626?logo=jupyter&logoColor=white)](https://nbviewer.org/github/dr-armani/evals/blob/main/Evals.ipynb)
[![Data: Kaggle](https://img.shields.io/badge/data-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/varsharam/walmart-sales-dataset-of-45stores)
[![Last commit](https://img.shields.io/github/last-commit/dr-armani/evals)](https://github.com/dr-armani/evals/commits/main)

When a new store manager takes over, or an AI agent starts running part of a store's operations, the question that matters is not "did sales go up?" but **"how much did sales change *because of* this manager or agent?"** Sales move for many other reasons: seasons and holidays, local economic conditions, competitors, and plain week-to-week noise. A simple before/after comparison credits the manager with all of that. A comparison with other stores credits the manager with every way the store already differed from them. Neither measures performance.

Measuring performance properly means comparing what actually happened with a **counterfactual**: what the same store would have sold, over the same weeks, under the old manager or without the AI agent. The counterfactual is never observed, so it has to be estimated. This is the problem causal inference is designed to solve.

The most reliable way to estimate it is a **randomized experiment** (an A/B test), in which a random half of the stores get the change and the other half serve as the comparison. Performance evaluations rarely allow this:

- **There is often only one treated unit:** one new manager, one store, one region where an AI agent is piloted.
- **Assignment is not random.** Managers are placed where they are needed, and pilots go to stores that are convenient or promising.
- **Randomizing would be costly or unfair,** for example rotating managers between stores just to evaluate them.

**Quasi-experimental methods** fill this gap. They use the stores that did *not* get the new manager or agent as a comparison group, and their history before the change, to build the counterfactual from observational data. Common examples are interrupted time series, difference-in-differences, synthetic control ([Abadie, Diamond and Hainmueller 2010](https://doi.org/10.1198/jasa.2009.ap08746)) and synthetic difference-in-differences ([Arkhangelsky et al. 2021](https://doi.org/10.1257/aer.20190159)). Each rests on different assumptions about how the treated store would have behaved without the change, and those assumptions hold better in some settings than others. With a single treated store, the choice of method can change the answer by several percentage points.

The same reasoning applies whoever or whatever is being evaluated: a new human manager against the previous one (**human vs. human**), an AI agent against human management (**AI vs. human**), or a new version of an agent against the current one (**AI vs. AI**). It also applies to individual pay for performance. [`SDiD.py`](https://github.com/dr-armani/SDiD/blob/main/SDiD.py) in the companion repo [SDiD](https://github.com/dr-armani/SDiD), for example, sets a player's bonus from the home runs he hit *beyond* a counterfactual built from peer players, not from his raw total.


## Objective

This study compares quasi-experimental methods for evaluating the performance of a **new manager or new AI agent placed in a single store**, with weekly sales as the outcome. It asks which method estimates the true effect with the least bias and the smallest error.

Answering this question requires knowing the true effect, which real evaluations never reveal. The study therefore uses **real sales data with a known effect added**. Each store in turn plays the store that receives the new manager or agent (the "pilot" store), and each week in turn plays the week it starts. Either no effect (a placebo test) or a known +10% effect is added to the pilot store's sales from that week on, and each method has to recover it. Using real rather than simulated sales keeps the seasonality, shocks and store differences that make real evaluations hard. Since the true answer is known, every method's error can be measured across every store and many start dates.

**Short answer:** A **ridge regression** of the pilot store on the control stores is the most accurate of the eight methods, especially in the **Ridge-λ** version, which takes the pilot's level from its most recent weeks. Plain ridge and **lasso** come next. All three beat Synthetic Difference-in-Differences (SDiD), the best of the classic methods, which remains the least biased. With Ridge-λ, the estimate for a single store is typically within about ±3 percentage points of the truth, and an effect smaller than about 6–8% is hard to detect with one pilot store.


## Data

[Walmart Sales Dataset of 45 Stores](https://www.kaggle.com/datasets/varsharam/walmart-sales-dataset-of-45stores) on Kaggle: weekly sales for 45 stores over 143 weeks (6,435 rows). The notebook downloads it with `kagglehub` on the first run and caches it locally, so the data is not stored in this repo.


## Methods compared

All eight methods work on **log** weekly sales, so an effect is a percentage lift whatever the store's size. Each one builds a counterfactual: what the pilot store would have sold without the new manager or agent. The other 44 stores are the comparison group (the controls). 

![The eight methods grouped by how they build the counterfactual](figures/methods_map.svg)

| Method | Counterfactual for the pilot store |
|---|---|
| **ITS** (interrupted time series) | The pilot's own trend line; uses no control stores |
| **DiD** (difference-in-differences) | The pilot's pre-period mean plus the average change of all controls |
| **SC** (synthetic control) | A weighted average of the controls (weights ≥ 0 that sum to 1, no intercept) that matches the pilot's pre-period sales |
| **SDiD** (synthetic DiD) | Store weights (with an intercept and ridge penalty) plus week weights, combined in a weighted DiD |
| **OLS** | A regression of the pilot's pre-period sales on an intercept and all controls |
| **Ridge** | The OLS regression with an L2 penalty that shrinks all coefficients; fixed penalty α = 6, computed in closed form |
| **Ridge-λ** | Ridge's coefficients plus week weights, as in SDiD: the intercept is the pre-period gap (pilot minus fitted controls) weighted toward recent weeks, with weights that halve every 3 weeks back, instead of its plain average |
| **Lasso** | The OLS regression with an L1 penalty that sets many coefficients to zero (it typically keeps 16–26 of the 44 controls, median 21); fixed penalty α = 0.001 |

Ridge and lasso were added because the controls are **highly collinear**: the stores' log sales move together (median correlation about 0.7), so the 44 controls carry only about 10 independent directions. The OLS design is never rank-deficient, but its condition number is 59–420 even after standardising the controls (worst with short pre periods), which makes the OLS coefficients unstable. For ridge and lasso the controls are standardised on the pre weeks and the intercept is not penalised.


## How the evaluation works

![One run of the evaluation: the pilot's pre weeks, the 10-week post window, and the start week sliding from 50 to 133](figures/study_design.svg)

![From data to results: pick a run, add the effect, estimate with eight methods, measure the error, repeat 3,780 times and summarise](figures/pipeline.svg)

1. **Placebo test (true effect = 0).** Each store takes a turn as the pilot, with no effect added. This is repeated with the last pre-treatment week running from week 50 to week 133 (so the change starts in week 51 to 134), using a 10-week post period (45 stores × 84 start weeks = 3,780 runs per method). The 50-week minimum leaves enough pre weeks for a regression on all 44 controls. Whatever a method estimates is pure error.
2. **10% effect test.** The same runs, but the pilot's sales from the start week on are first raised by 10%.
3. **Detection power.** Because a true effect τ turns every placebo error *e* into exactly τ + (1 + τ)·*e*, the placebo runs also give, for any effect size, the share of runs in which each method's estimate is significant at the 5% level.

Errors are reported in percentage points. For one run (pilot store *s*, last pre-treatment week *p*, method *m*), the error is

```math
e^{m}_{s,p} = 100\,\big(\hat L^{m}_{s,p} - \tau\big), \qquad \hat L^{m}_{s,p} = \exp\!\big(\bar Y^{\text{post}}_{s,p} - \hat Y^{m}_{s,p}\big) - 1,
```

where $`\bar Y^{\text{post}}_{s,p}`$ is the pilot's mean log sales over the post weeks, $`\hat Y^{m}_{s,p}`$ is the method's counterfactual for it, and $`\tau`$ is the true lift (0 or 0.10). Over a set of runs $`R`$:

```math
\text{Bias} = \frac{1}{|R|}\sum_{R} e, \qquad \text{MAE} = \frac{1}{|R|}\sum_{R} |e|, \qquad \text{RMSE} = \sqrt{\frac{1}{|R|}\sum_{R} e^{2}}, \qquad \text{RMSE}^2 = \text{Bias}^2 + \text{Var}(e).
```

$`R`$ is all 3,780 runs for the summary tables, one store's 84 runs for per-store results, and one start week's 45 runs for results by start week. The tables also report the SD of the errors, the 90th percentile of $`|e|`$, and the share of runs within ±5 points.


## Results

**Placebo test (true effect 0%), 10-week post period, best RMSE first:**

| Method | Bias | RMSE | % of runs within ±5 points |
|---|---|---|---|
| Ridge-λ | 0.11 | 2.90 | 92.6 |
| Ridge | 0.13 | 3.09 | 90.8 |
| Lasso | 0.10 | 3.17 | 90.7 |
| SDiD | 0.01 | 3.63 | 86.5 |
| OLS | 0.17 | 4.33 | 79.8 |
| SC | −0.30 | 5.23 | 80.5 |
| DiD | 0.24 | 6.81 | 61.8 |
| ITS | 0.45 | 7.32 | 60.6 |

**Main findings**

- **Ridge-λ is the most accurate method.** It uses ridge's coefficients but anchors the pilot's level on its recent pre weeks rather than on all of them equally, which cuts the RMSE from 3.09 to 2.90 (−6%). The gain holds out of sample: with the half-life tuned on half the stores, it beat ridge on the other half in 33 of 40 random splits. Re-weighting the weeks in the regression fit itself did not help; only the level adjustment did.
- **Plain ridge comes next, with lasso a close second.** Penalising the OLS regression cuts its RMSE by 27–29% (4.33 → 3.09 for ridge, 3.17 for lasso) and puts both ahead of SDiD (3.63), the best of the classic methods. OLS comes next, then SC, DiD and ITS. SDiD remains the least biased method (0.01 points).
- **Averaged across stores, every method except ITS is close to the truth.** A single store, however, is much noisier: even with Ridge-λ, about 1 run in 13 misses by more than 5 points (1 in 10 with a 10% effect; with SDiD 1 in 7 and 1 in 6). With one pilot store, an effect smaller than about 6–8% is hard to tell apart from noise: with Ridge-λ an estimate must be beyond about ±5.7% to be significant at the 5% level, and a true effect of about 7.75% is detected in 80% of runs (6.3% and 8.5% with ridge, 7.5% and 10.3% with SDiD). A 5% effect is detected in only 40% of runs with Ridge-λ and about a third with ridge or lasso.
- **ITS is the least reliable.** With no control stores, holiday weeks and other shocks shared by all stores look like effects, and its average error swings from about −8 to +16 points depending on the start week. The worst start weeks are those whose post window includes Thanksgiving to Christmas 2011; the methods with control stores barely move there, because the controls have the same holiday spike.
- **A close pre-period fit is only a weak warning sign.** Across runs, the rank correlation between a method's fit over the pre weeks and the size of its error is 0.16–0.41. It is weakest for OLS, which fits the pre weeks closely even when its estimate is poor.
- **Some stores are hard for every method** (7, 35, 36, 14 and 18). SC is unreliable for stores 14, 20 and 33, whose sales lie outside the range of the other stores; SDiD's intercept avoids this.
- **The 10% effect test gives exactly 1.1 × the placebo errors** (e.g. Ridge-λ RMSE 3.19, ridge 3.40, SDiD 3.99), so it ranks the methods the same way. This is by construction: the injected effect only raises the pilot's post-week sales, and no method's weights, regression coefficients or penalties depend on those values. They are fitted on the pilot's pre weeks and on the control stores, which the injection leaves unchanged. ITS, which fits its trend on the pilot's own series, absorbs the shift exactly in its post-period indicator.

The notebook has the full tables and figures, including the raw weekly sales of all 45 stores; the collinearity diagnostics; one store's actual sales against each method's counterfactual and against its sales without the added effect (the right answer), and the weights or coefficients each method puts on the controls; RMSE, MAE and bias by start week, with the holiday season marked; a per-store error heatmap; pre-period fit against error; and detection-power curves. Every figure uses the same colour-blind-safe colour for each method.

**What this means for evaluating a manager or AI agent:** use a method with a comparison group rather than the store's own before/after trend: Ridge-λ (or plain ridge or lasso) on the control stores, or SDiD when the least possible bias matters. Judge one store over a short window (10 weeks here). Treat any single-store estimate below about 6–8% as inconclusive, and where possible evaluate the manager or agent across several stores.


## Limitations

- **The added effect is a constant step.** It starts in full in the first week and only changes the pilot's post weeks. A real manager or AI agent may improve sales gradually, change the store before the official start, or affect nearby control stores (for example by drawing their customers). None of these is tested here; [`Simulation.py`](https://github.com/dr-armani/SDiD/blob/main/Simulation.py) in the companion repo SDiD has helpers for effects that ramp up gradually.
- **One pilot store at a time.** Evaluating the same manager or agent across several stores would reduce the noise, but is not tested here.
- **No confidence intervals.** The study measures each method's error over many runs, but does not compute a confidence interval for a single estimate. With one treated store, placebo runs like these are the usual way to build one.
- **One outcome and one retailer.** Results may differ for other KPIs (margins, customer satisfaction, staff turnover) and other businesses.


## Files

| File | What it is |
|---|---|
| `Evals.ipynb` | The main notebook, saved with all outputs from the latest run. GitHub displays it with its figures; if it fails to load, open it on [nbviewer](https://nbviewer.org/github/dr-armani/evals/blob/main/Evals.ipynb) |
| `evals.py` | The same code as a plain Python script; its `# %%` markers are the notebook's cells |
| `methods.py` | The eight estimators (`fit_counterfactuals()`, with `fit_weights()` and `penalized_coefs()`), imported by the notebook. Importable on its own, without running the notebook, for other panels: `log=False` for levels, penalties as arguments, and a minimum-norm OLS when there are fewer pre periods than controls (used by [SDiD](https://github.com/dr-armani/SDiD)) |
| `requirements.txt` | The Python packages, pinned to the tested versions |
| `figures/` | The diagrams (`study_design.svg`, `pipeline.svg`, `methods_map.svg`) and other figures and images |


## Requirements

- **Python 3.11 or later**, for `warnings.catch_warnings(action=...)`. Tested with Python 3.14.
- **Python packages**, pinned to the tested versions in `requirements.txt`:

  | Package | Tested version | Used for |
  |---|---|---|
  | numpy | 2.5.4 | Arrays and linear algebra, including the closed-form ridge fit |
  | pandas | 3.1.0 | The store-by-week sales tables |
  | scipy | 1.18.1 | Constrained least squares for the SC and SDiD weights |
  | scikit-learn | 1.9.1 | Lasso |
  | matplotlib | 3.11.2 | Figures |
  | kagglehub | 1.0.3 | Downloading the data |
  | jupyter | any | Opening the notebook (not needed for `python evals.py`) |

- **Internet access on the first run**, to download the dataset from Kaggle; `kagglehub` caches it locally afterwards.
- **About 8 minutes on a laptop CPU** for the full notebook (see below for a faster setting). No GPU is needed.


## Running it

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook Evals.ipynb
```

Or run the script directly; it shows the figures one at a time:

```bash
python evals.py
```

The full notebook takes about 8 minutes. The placebo and 10% effect loops need about 3.5 minutes each, and the pre-period fit check under a minute, with the solver fitting weights and the penalised regressions for every store and start week. Set `PRE_STEP = 5` in the first cell of the evaluation section, next to the first start week (`PRE_MIN`), to use every 5th start week instead (under a minute per loop). The settings cell near the top holds the other settings: the methods and their colours and the 10-week post period (`POST`). The size of the injected effect (`EFFECT`) is set where it is used: in the one-store illustration (with its pilot store and start week, `ex_store` and `ex_pre`) and at the start of the 10% effect test.

`evals.py` and `Evals.ipynb` contain the same code. If you change one, change the other to match. The estimators are in `methods.py`, which both import. 
