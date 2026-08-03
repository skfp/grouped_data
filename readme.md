# 1. Introduction

Replication material for the manuscript "Estimation of quantile inequality curves and measures based on grouped data"
arXiv link:

This repository contains the complete source code, input data, raw simulation output and
figure-generating scripts needed to reproduce **every number, table and figure** reported
in the paper. It is organised so that a user can either (i) re-generate results from
scratch, or (ii) verify the reported summaries directly against the archived Monte Carlo
output in `results/`, without re-running the simulations.

The problem considered here is the estimation of quantile inequality curves and measures based on grouped data. The estimation is performed using following divergences:
| Code in the repo | Divergence |
|---|---|
| `HD` | Hellinger-type distance | 
| `KLD` | Kullback–Leibler | 
| `JSD` | Jensen–Shannon | 
| `CHIP` | Pearson $\chi^2$ | 
| `PD_667` or `PD` | Cressie–Read power divergence, $\lambda=2/3$ | 

The Weibull distribution and Dagum distribution are used in the simulation study and real data analysis.

---

## 2. Repository layout

```
.
├── grouped_data/                    # the estimation library (importable package)
│   ├── md_estimation.py             # binning, grouped log-likelihood, main driver find_minimum()
│   ├── md_loss_functions.py         # the five φ-divergences
│   ├── custom_distributions_functions.py   # Dagum pdf/cdf, numerically stable Weibull cdf
│   ├── initial_parameters.py        # moment/median starting values and bounds from grouped data
│   └── compute_indices.py           # qZI, qDI (quadrature) and Gini (closed form)
│
├── scripts/
│   ├── simulations.ipynb            # Monte Carlo study  -> results/*.csv
│   ├── cps_data_analysis.ipynb      # application 1: CPS wages (Weibull) + Fisher info + CIs
│   └── income_esl_real_data_analysis.ipynb   # application 2: IncomeESL (Dagum)
│
├── mise_computation.py              # per-replication MISE of the fitted qZ / qD curves
├── mise_summary.ipynb               # MISE tables (LaTeX) and MISE boxplots
├── mse_computation.ipynb            # MSE tables (LaTeX) for the shape parameter, qZI, qDI
├── boxplots.ipynb                   # divergence-comparison and λ-comparison boxplots
├── true_probs.ipynb                 # true cell probabilities and bin-edge tables (LaTeX)
├── qz_qd_example.ipynb              # illustrative qZ / qD curves for the two families
│
├── IncomeESLgrouping.R              # builds data/IncomeESLgrouped.csv from R's arules::IncomeESL
├── data/                            # input data (see §4)
├── results/                         # archived Monte Carlo output (see §5)
├── figures/                         # PDF figures produced by boxplots.ipynb
└── requirements.txt
```

---

## 3. Installation and environment

Developed and run under **Python 3.12–3.13**. Exact pinned versions:

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyterlab                                # to execute the notebooks
```

```
jinja2==3.1.6
joblib==1.5.1        # only needed to re-run the simulations
matplotlib==3.10.5
numpy==2.2.6
pandas==2.3.1
scipy==1.16.1
```

The R script `IncomeESLgrouping.R` is needed **only** to regenerate
`data/IncomeESLgrouped.csv`; that file is already committed, so R is not required for
replication. It uses `arules` (for the `IncomeESL` data set), `dplyr` and `tidyr`.

**Working directory matters.** Notebooks in `scripts/` use paths relative to `scripts/`
(`../data`, `../results`, `../figures`) and prepend `..` to `sys.path`. The notebooks in
the repository root use paths relative to the root. Launch Jupyter from the repository
root and the defaults are correct.

## 4. Data

### `data/CurrentPopulationSurvey.csv`
An extract from the IPUMS-CPS March Annual Social and Economic Supplement (wage and
salary income, `incwage`, with demographic and occupational covariates). The analysis
uses only: `year`, `age`, `sex`, `production`, `incwage`. Selection follows production 
workers, `year = 1990`, age bands 25–29 and 30–34,
split by sex — and wages are rescaled to thousands of dollars (`incwage/1000`). Bin edges
(in $1000): men `[5,10,15,20,25,30,35,40,50]`, women `[5,10,12,14,16,18,20,25,30]`,
giving $k=10$ cells.

### `data/IncomeESLgrouped.csv`
The `IncomeESL` data set shipped with the R package **arules**, cross-tabulated by
`sex × age × education` over the nine income brackets (in $1000)
`[0,10) [10,15) [15,20) [20,25) [25,30) [30,40) [40,50) [50,75) 75+`,
i.e. $k=9$ cells with interior edges `[10,15,20,25,30,40,50,75]`. Rows with missing
income are dropped; empty cells are recorded as `0` rather than `NA`. Produced by
`IncomeESLgrouping.R`.



## 5. Monte Carlo design and the contents of `results/`

`scripts/simulations.ipynb` runs, for each (true distribution, parameter, divergence)
combination, `MC` independent replications of: draw $X_1,\dots,X_n$, bin them, minimise
the divergence, and record the fit. **Seeding is per replication**
(`np.random.seed(iter)`, `iter = 0,…,MC-1`), so the archived output is bit-reproducible
and does not depend on the parallel backend. Replications are dispatched with
`joblib.Parallel(n_jobs=-1)`.

Settings used for the reported results: $n=100$, $k=10$ cells, `MC = 1000`.

**Weibull scenarios**: $\sigma=5$, $\beta\in\{0.5,0.8,1.0,1.2,1.6,2.0\}$. Each $\beta$
uses its own bin scheme (code `a{10β}`) so that no cell is nearly empty:

| code | interior edges $t_1,\dots,t_9$ |
|---|---|
| `a5`  (β=0.5) | 0.1, 0.5, 1.25, 2.5, 5.0, 7.5, 10, 20, 50 |
| `a8`  (β=0.8) | 0.2, 0.5, 1.25, 2.5, 3.5, 5.0, 7.5, 12.5, 20 |
| `a10` (β=1.0) | 1.0, 1.5, 2.5, 3.5, 5.0, 7.5, 10, 15, 20 |
| `a12` (β=1.2) | 1.0, 1.5, 2.5, 3.5, 5.0, 6.5, 9, 11, 15 |
| `a16` (β=1.6) | 1.0, 1.5, 2.5, 3.5, 4.0, 5.0, 6.0, 8.0, 10 |
| `a20` (β=2.0) | 1.5, 2.5, 3.5, 4.0, 5.0, 5.5, 6.0, 7.0, 8.5 |

**Dagum scenarios** $(a,p,b)$: `(2.2,0.4,9.0)`, `(2.8,0.5,8.0)`, `(3.7,0.3,13.0)`,
`(4.6,0.3,11.0)`, `(6.0,0.15,15.0)` use bin scheme `a`
(1.0, 1.5, 2.5, 3.5, 5.0, 7.5, 10, 15, 20); `(3.2,0.7,4.0)` and `(4.0,0.7,4.0)` use
scheme `e` (1.5, 2.0, 2.5, 3.0, 3.5, 5.0, 6, 7, 8).

### File naming

```
results/{true_dist}_{fitted_dist}_{true_params}_{bin_code}_{n}_{divergence}.csv
results/{true_dist}_{fitted_dist}_{true_params}_{bin_code}_{n}_PD_{1000·λ}.csv
```

e.g. `weibull_weibull_(1.2, 5)_a12_100_HD.csv`,
`dagum_dagum_(2.8, 0.5, 8.0)_a_100_PD_667.csv`. Each file has `MC` rows (one per
replication).

### Column schema

| column | Weibull fit | Dagum fit |
|---|---|---|
| 0 | $\hat\beta$ (shape) | $\hat a$ |
| 1 | $\hat\sigma$ (scale) | $\hat p$ |
| 2 | number of empty cells | $\hat b$ |
| 3 | $\widehat{qZI}$ | number of empty cells |
| 4 | $\widehat{qDI}$ | $\widehat{qZI}$ |
| 5 | $\hat G$ (Gini) | $\widehat{qDI}$ |
| 6 | attained divergence minimum | $\hat G$ (Gini) |
| 7 | — | attained divergence minimum |

(The first, unnamed column is the pandas index, i.e. the replication number / seed.)

### Reference values

`results/true_qzi_qdi_weibull.csv` and `results/true_qzi_qdi_dagum.csv` hold the exact
population $qZI$, $qDI$ and Gini for every scenario. All MSE/MISE summaries are computed
against these, so a reviewer can re-derive the reported tables from the raw output alone.

---





