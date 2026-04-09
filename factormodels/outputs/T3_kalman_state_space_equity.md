# T3: Kalman Filter & State-Space Models in Equity Trading
**Research Brief — Task T3**
*Generated: 2026-04-09*

---

## Executive Summary

State-space models with Kalman filtering provide a principled Bayesian framework for estimating time-varying factor loadings (betas) in equity models. The linear Kalman filter dominates rolling-window OLS in both pricing accuracy and portfolio performance, with seminal work (Adrian & Franzoni 2004/2008 [S1]) demonstrating a 45% reduction in composite pricing error on 25 Fama-French portfolios. Non-linear extensions (EKF, UKF) handle non-Gaussian dynamics but offer modest incremental gains over the linear filter in typical equity applications. Particle filters are theoretically superior for highly non-Gaussian problems but are computationally demanding at CRSP scale. The Kim filter combining Kalman + Markov switching is the leading framework for regime-aware equity factor models. Mature Python and R implementations exist for all variants.

---

## 1. Mathematical Formulation: Basic State-Space Model for Time-Varying Betas

The standard linear state-space representation for a single-factor model with a time-varying beta is:

**Measurement (Observation) Equation:**
$$r_{i,t} = \alpha_i + \beta_{i,t} \cdot f_t + \varepsilon_{i,t}, \qquad \varepsilon_{i,t} \sim \mathcal{N}(0, \sigma^2_\varepsilon)$$

**State (Transition) Equation (Random Walk):**
$$\beta_{i,t} = \beta_{i,t-1} + \eta_{i,t}, \qquad \eta_{i,t} \sim \mathcal{N}(0, \sigma^2_\eta)$$

where $r_{i,t}$ is excess return on asset $i$ at time $t$, $f_t$ is the factor return, $\beta_{i,t}$ is the latent (unobserved) time-varying loading, and $\varepsilon_{i,t} \perp \eta_{i,t}$.

For a **mean-reverting (AR(1)) state equation** [S1, S4]:
$$\beta_{i,t+1} = (1 - F_i) B_i + F_i \beta_{i,t} + \phi_i' y_t + u_{i,t+1}$$

where $B_i$ is the long-run mean (possibly unobserved), $F_i \in [0,1)$ is the persistence parameter, $y_t$ are observable conditioning variables, and $u_{i,t}$ is idiosyncratic innovation. When $B_i$ is itself treated as a latent variable, the state vector is augmented to $(\beta_{i,t}, B_i)$, and a two-dimensional Kalman filter is applied — this is the key insight of Adrian & Franzoni [S1].

In matrix form (for $n$ assets and $m$ state variables), the canonical state-space model is:
$$\text{Measurement: } \mathbf{y}_t = \mathbf{Z}_t \boldsymbol{\alpha}_t + \mathbf{d}_t + \boldsymbol{\varepsilon}_t, \quad \boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{H}_t)$$
$$\text{Transition: } \boldsymbol{\alpha}_t = \mathbf{T}_t \boldsymbol{\alpha}_{t-1} + \mathbf{c}_t + \mathbf{R}_t \boldsymbol{\eta}_t, \quad \boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_t)$$

The **Kalman filter recursion** proceeds as:
1. **Predict:** $\hat{\boldsymbol{\alpha}}_{t|t-1} = \mathbf{T}_t \hat{\boldsymbol{\alpha}}_{t-1|t-1}$; $\mathbf{P}_{t|t-1} = \mathbf{T}_t \mathbf{P}_{t-1|t-1} \mathbf{T}_t' + \mathbf{R}_t \mathbf{Q}_t \mathbf{R}_t'$
2. **Innovation:** $\boldsymbol{\nu}_t = \mathbf{y}_t - \mathbf{Z}_t \hat{\boldsymbol{\alpha}}_{t|t-1}$; $\mathbf{F}_t = \mathbf{Z}_t \mathbf{P}_{t|t-1} \mathbf{Z}_t' + \mathbf{H}_t$
3. **Update (Kalman Gain):** $\mathbf{K}_t = \mathbf{P}_{t|t-1} \mathbf{Z}_t' \mathbf{F}_t^{-1}$; $\hat{\boldsymbol{\alpha}}_{t|t} = \hat{\boldsymbol{\alpha}}_{t|t-1} + \mathbf{K}_t \boldsymbol{\nu}_t$; $\mathbf{P}_{t|t} = (\mathbf{I} - \mathbf{K}_t \mathbf{Z}_t) \mathbf{P}_{t|t-1}$

Parameters $(\mathbf{H}, \mathbf{Q}, \mathbf{T}, \mathbf{Z})$ are estimated via maximum likelihood using the prediction error decomposition of the log-likelihood:
$$\log L = -\frac{1}{2}\sum_{t=1}^T \left[\log|\mathbf{F}_t| + \boldsymbol{\nu}_t' \mathbf{F}_t^{-1} \boldsymbol{\nu}_t \right]$$

**Why it outperforms rolling-window OLS:** Rolling-window OLS uses a flat kernel over a fixed window (e.g., 60 months), ignoring the temporal ordering of data within the window and discarding all pre-window history. The Kalman filter is an *optimal recursive estimator* that downweights distant past observations smoothly via the time-varying Kalman gain $\mathbf{K}_t$, imposes structure on the dynamics (mean-reversion prevents overfitting to short-run noise), and produces filtered estimates with proper uncertainty quantification. The mean-reversion assumption is especially important: Adrian & Franzoni [S1] show that the anchoring of beta to its long-run mean prevents the filter from tracking transient noise that contaminates rolling-window estimates.

---

## 2. Linear Kalman Filter for Time-Varying Betas: Seminal Literature

### 2.1 Wells (1996) — Foundational Treatment [S2]
C. Wells, *The Kalman Filter in Finance* (Springer, 1996) was the first book-length treatment applying the Kalman filter to time-varying beta estimation. Wells demonstrated that beta can be modeled as a latent state following a random walk, with the CAPM regression as the measurement equation. Applied to European equity data, Wells showed that Kalman-filtered betas vary considerably over time in ways that OLS misses. This text established the canonical state-space formulation for the equity beta problem and remains the primary reference for practitioners first implementing the framework.

### 2.2 Groenewold & Fraser (1999) [S3]
Groenewold and Fraser (*Mathematics and Computers in Simulation*, 1999) provided one of the first systematic comparisons of time-varying beta estimation methods on equity data, using the Kalman filter approach. They document substantial time variation in betas for industry portfolios.

### 2.3 Adrian & Franzoni (2004/2008) — "Learning about Beta" [S1]
**Key paper.** Tobias Adrian (FRBNY) and Francesco Franzoni (*FRBNY Staff Report* No. 193) introduce the Learning-CAPM: investors rationally learn the *long-run mean* of beta using the Kalman filter. The state-space system is:
- Measurement: $R^i_{t+1} = \beta^i_{t+1} R^M_{t+1} + \eta^i_{t+1}$
- State: $\beta^i_{t+1} = (1 - F^i)B^i + F^i \beta^i_t + \phi^{i\prime} y_t + u^i_{t+1}$, with $B^i$ *unobserved*

**Key results on 25 Fama-French size/B-M portfolios (CRSP, 1926–2004):**
- Learning-CAPM (no conditioning vars) reduces RMSE by ~25% and Composite Pricing Error (CPE) by ~45% vs. unconditional CAPM
- With CAY conditioning variable, CPE falls by ~75% vs. unconditional CAPM
- The model is not rejected at conventional significance levels — a striking result given the failure of the unconditional and standard conditional CAPM
- The wedge between Kalman-filtered betas and OLS betas accounts for ~25% of the quarterly alpha of the small-value portfolio
- Key insight: Kalman-filtered betas for value stocks exceed OLS betas because the filter remembers the high betas of value stocks pre-1963, while OLS estimates on the post-1963 subsample are too low

This paper is the cleanest demonstration of the economic value of Kalman filtering for equity asset pricing.

### 2.4 Ang & Chen (2007) [S4]
Ang and Chen (*Review of Financial Studies*, 2007) model beta as an AR(1) process and study the cross-section of expected returns. They show that the autoregressive specification captures persistent low-frequency variation in betas not captured by rolling-window approaches. This paper is cited frequently as establishing the empirical case for the mean-reverting beta specification used in state-space models. Notably, they assume the long-run mean $B^i$ is *observable* — a key difference from Adrian & Franzoni who treat it as latent.

### 2.5 Jostova & Philipov (2005) — Bayesian Stochastic Beta [S5]
Jostova and Philipov (*AFA 2005*; *Review of Financial Studies*, 2005) model beta as a stochastic mean-reverting process via Bayesian MCMC rather than pure Kalman filtering, but the state-space structure is identical. On US industry portfolios they show that **stochastic beta (SBETA) estimates outperform rolling-window OLS and GARCH-based betas** in OOS beta forecasting. SBETA produces significantly smaller mean-squared forecast errors. This is one of the most cited confirmations of the OOS benefit of time-varying approaches with structural state equations.

### 2.6 Comparative Studies

A Spanish study (*SORT: Statistics and Operations Research Transactions*) comparing nine time-varying beta methods (Kalman filter variants, DCC, BEKK, rolling OLS) finds that **Kalman filter estimators with random coefficients outperform all others** in capturing time variation and in OOS prediction of the global minimum variance (GMV) portfolio [S6].

NERA Economic Consulting [S7] provides a practitioner review concluding that Kalman filter beta estimates are more economically sensible for regulatory cost-of-capital work than rolling-window OLS, primarily because the filter avoids the "jump" discontinuity caused by window changes and provides smoother, more stable estimates.

---

## 3. Extended Kalman Filter (EKF) in Equity Models

The EKF handles nonlinear state or observation equations by linearizing via Taylor expansion (Jacobian matrices) [S8]:

$$\hat{x}_k^- = f(\hat{x}_{k-1}, 0), \quad P_k^- = A_k P_{k-1} A_k' + W_k Q_{k-1} W_k'$$
$$K_k = P_k^- H_k'(H_k P_k^- H_k' + U_k R_k U_k')^{-1}$$

where $A_k = \partial f / \partial x$ and $H_k = \partial h / \partial x$ are Jacobians evaluated at the current estimate.

**Equity applications:**

- **Stochastic volatility models (Heston, GARCH, 3/2):** Applying EKF to $v_t$ (variance as latent state) with $\log S_{t+1}$ as observation yields nonlinear measurement equations; the EKF linearizes these. Javaheri et al. [S8] apply EKF and UKF to five years of S&P 500 data under the Heston, GARCH-diffusion, and 3/2 models. EKF gives MPE ~$3.6 \times 10^{-5}$ on the S&P 500 series.
- **Affine term structure models:** Christoffersen, Dorion, Jacobs & Karoui (*Management Science*, 2014) [S9] compare EKF and UKF for pricing bonds within affine term-structure models and find UKF consistently dominates EKF.
- **Non-linear commodity price models (Schwartz 1997):** Javaheri et al. [S8] apply both simple KF and EKF to crude oil futures (WTI, 1998-2001); EKF shows slightly higher RMSE than the linear filter (the linearization introduces bias when nonlinearity is mild). Average RMSE: simple filter $1.90 vs. EKF $2.00 ($/bbl).

**Limitation for equity betas:** For typical equity factor models, the measurement equation $r_t = \beta_t f_t + \varepsilon_t$ is *bilinear* in $(\beta_t, f_t)$. If $f_t$ is treated as observed (the standard approach), the system is linear and no EKF is needed. EKF is relevant when (a) the beta evolution equation is non-linear (e.g., logistic boundary constraints), (b) factor returns are jointly estimated as latent states, or (c) volatility is an additional latent state.

---

## 4. Unscented Kalman Filter (UKF) in Equity Models

The UKF (Julier & Uhlmann 1997) [S8] avoids Jacobian computation by propagating a carefully chosen set of $2n_a + 1$ **sigma points** through the true nonlinear functions:

$$\chi^{a}_{k-1}(i) = \hat{x}^a_{k-1} \pm (\sqrt{(n_a + \lambda)P^a_{k-1}})_i$$

The sigma points are transformed, and the predictive mean and covariance are recovered as weighted sums. The UKF approximates the *distribution* of the state rather than the function, achieving **third-order accuracy in the mean and second-order in the covariance** vs. EKF's first-order accuracy [S8].

**Key UKF properties for finance:**
- No Jacobian calculation — easier implementation for complex models
- Better handles heavy tails and asymmetric distributions common in equity returns
- For strongly nonlinear systems (e.g., leverage constraint, option-implied states), UKF substantially outperforms EKF
- For mildly nonlinear systems (typical equity beta dynamics), gains over EKF are modest

**Evidence:**
- Javaheri et al. [S8]: Back-testing with synthetic Heston data shows UKF parameter estimates much closer to truth: $\hat{\theta}_{UKF} = (0.033, 0.849, 0.033, -0.984)$ vs. $\hat{\theta}_{EKF} = (0.036, 0.929, 0.036, -1.000)$ vs. true $(0.02, 0.5, 0.05, -0.5)$ — both biased, but particle filter is most accurate.
- Spears, Zohren & Roberts (2023) [S10] implement both KF and UKF for a conditional factor model of statistical arbitrage in US equities (CRSP top-2000 by market cap, 1992-2021). They find **KF and UKF both dominate OLS** in terms of annual Sharpe ratio distributions, but the UKF shows no significant outperformance over the linear KF for this application — suggesting that for a roughly linear factor model, the extra complexity of UKF is not justified.
- Christoffersen et al. [S9] explicitly document UKF outperforming EKF for bond pricing in affine term-structure models.

---

## 5. Particle Filters / Sequential Monte Carlo (SMC)

### 5.1 Algorithm Overview
Particle filters (Sequential Monte Carlo, SMC) approximate the filtering distribution $p(x_t | z_{1:t})$ using $N_{sims}$ weighted particles $\{x_t^{(i)}, w_t^{(i)}\}_{i=1}^{N_{sims}}$ [S8]:

$$w_t^{(i)} \propto w_{t-1}^{(i)} \cdot \frac{p(z_t|x_t^{(i)}) p(x_t^{(i)}|x_{t-1}^{(i)})}{q(x_t^{(i)}|x_{t-1}^{(i)}, z_{1:t})}$$

Using KF/EKF/UKF as proposal distribution $q(\cdot)$ gives the Extended/Unscented Particle Filter (EPF/UPF), which incorporates recent observations into the proposal. Resampling prevents particle degeneracy.

### 5.2 Financial Applications
- **Polson, Stroud & Müller (2008)** [S11] develop particle filtering and learning for sequential Bayesian inference in empirical asset pricing models, covering parameter estimation, state filtering, and model comparison in real time. They show that standard MCMC has critical shortcomings for online inference (cannot handle time $t$ filtering; requires the full batch) and that particle methods provide genuine OOS inference.
- **Mu & Frey (2025)** [S12] implement a particle filter for a regime-switching factor model applied to statistical arbitrage strategies. The particle filter handles both the continuous latent factor state and the discrete regime state simultaneously.

### 5.3 Practical Feasibility with Large CRSP Cross-Sections
**Computationally demanding.** Particle filters scale poorly with (a) state dimension $n_x$ and (b) number of assets $N$. For $N = 2000$ stocks and $M = 5$ factors:
- Stock-by-stock filtering: $N \times$ particle filter runs, each O($N_{sims} \cdot T$) — feasible with parallelization
- Joint panel filtering: state dimension $\propto N \cdot M$, making the particle filter impractical without particle MCMC (PMCMC) or sequential quasi-Monte Carlo methods
- **Practical recommendation:** For CRSP-scale cross-sections, the linear Kalman filter applied stock-by-stock (or portfolio-by-portfolio) is the scalable approach; particle filters are reserved for single-asset or small-portfolio applications where non-Gaussianity is material (e.g., illiquid stocks, emerging markets)

---

## 6. Regime-Switching Models: Hamilton Filter and Kim Filter

### 6.1 Hamilton (1989) — Markov Switching [S13]
Hamilton's seminal *Econometrica* paper introduces the first-order Markov switching model:
$$r_t | S_t = j \sim \mathcal{N}(\mu_j, \sigma_j^2), \quad j \in \{1, 2\}$$
$$P(S_t = j | S_{t-1} = i) = p_{ij}$$

The Hamilton filter computes $P(S_t = j | \mathcal{F}_t)$ recursively using Bayes' rule. Applied to GNP and stock returns, Hamilton documented strong evidence of regime switching consistent with business cycle asymmetry (recessions/expansions). **Equity application:** Schaller & van Norden (*Applied Financial Economics*, 1997) [S14] apply Hamilton's framework to stock market returns using the price-dividend ratio as a conditioning variable, finding very strong regime-switching evidence and that the PD ratio has predictive power for regime transitions.

### 6.2 Kim (1994) — Kim Filter: Kalman + Markov Switching [S15]
Kim, C.-J. (*Journal of Econometrics*, 60, 1994) solves the **intractable exact filtering problem** for dynamic linear models with Markov switching by introducing a practical approximation. The exact filter requires tracking $M^t$ combinations of past regimes, growing exponentially. Kim's approximation collapses this by maintaining $M$ mixture components at each step:

**System:**
$$y_t = Z_{S_t} \alpha_t + \varepsilon_t^{S_t}, \quad \alpha_t = T_{S_t} \alpha_{t-1} + \eta_t^{S_t}$$

The Kim filter runs $M$ parallel Kalman filters (one per regime), weighted by the Hamilton filter regime probabilities. The approximation ("collapsing") combines the $M^2$ conditional state estimates back to $M$ by mixing. This is the standard implementation in Kim & Nelson (1999) [S16].

**Equity applications:**
- **Bull/Bear regime identification:** Time-varying means and volatilities of equity returns across regimes; conditional factor risk premia that switch between high-risk/low-risk states
- **Time-varying risk premia:** Factor risk premia that are regime-dependent (e.g., market premium is large in bear states)
- **Dynamic Factor Allocation:** Shu & Mulvey (*Journal of Portfolio Management*, 2025) [S17] use regime-switching signals to dynamically allocate across equity factors, showing meaningful OOS Sharpe improvement. Their approach is consistent with the Kim filter framework.

### 6.3 Software for Kim Filter
- **R package `kimfilter`** (CRAN): Rcpp implementation of the multivariate Kim filter; handles missing values and is designed for state-space models with regime switching. Supports EM estimation.
- **R package `dynfactoR` / `dynfacto_R`**: Includes a `KimFilter()` function.
- **Python (statsmodels):** No native Kim filter; custom implementation required by combining Hamilton and Kalman filter recursions.

---

## 7. Dynamic Factor Models and Kalman Smoother

### 7.1 Stock-Watson Dynamic Factor Framework
Stock and Watson's approximate dynamic factor model [S18]:
$$y_{it} = \lambda_i' F_t + \xi_{it}, \quad i = 1, \ldots, N; \; t = 1, \ldots, T$$

where $F_t$ is an $r$-vector of latent common factors, $\lambda_i$ are static loadings, and $\xi_{it}$ is idiosyncratic error. The DFM can be cast in state-space form and factors extracted via the **Kalman smoother** (which uses both past and future observations, unlike the filter which is one-directional):

$$\hat{F}_{t|T} = E[F_t | y_{1:T}]$$

For equity returns, this is used to extract common factors from a large panel of stocks (e.g., CRSP cross-section) without pre-specifying factors.

### 7.2 Doz, Giannone & Reichlin (2012) — QML for Large DFMs [S19]
*Review of Economics and Statistics*, 2012. Propose a two-step quasi-maximum likelihood (QML) estimator using the Kalman filter for large approximate DFMs (large $N$). Step 1: estimate factor loadings from OLS principal components. Step 2: run Kalman filter/smoother on the DFM using estimated loadings. Show that the QML estimator is consistent as both $N, T \to \infty$, providing the theoretical justification for applying the Kalman filter in large cross-sections without exact likelihood computation. This is the dominant framework for central-bank nowcasting applications.

### 7.3 Connection to Equity Models
For equity returns, the DFM with Kalman smoother provides:
- **Latent factor extraction** from a large cross-section (alternative to PCA that respects temporal dynamics)
- **Time-varying loading estimation** when $\lambda_{it}$ is allowed to evolve (state-varying DFM)
- **Pelger & Xiong (2020)** [S20] extend to "State-Varying Factor Models of Large Dimensions" where loadings are general functions of an observable or latent state process. They develop an inferential theory for this setting and prove consistency under large $N$ and $T$.

### 7.4 Conditional Factor Model for Statistical Arbitrage [S10]
Spears, Zohren & Roberts (2023) implement a DFM in state-space form for US equity stat-arb:
- Measurement: $r_{k+1} = X_k f_k + \varepsilon_k^r$ ($n=2000$ stocks, $m=5$ factors)
- State: $f_{k+1} = g(f_k; \theta) + \varepsilon_k^f$ (linear: identity; non-linear: MLP)
- The Kalman filter tracks latent factor risk premia $f_k$ in real time; deviations from filtered returns signal mean-reversion trades

**Key results (CRSP, 1992–2021, 29 years):** Average annual Sharpe ratio of ~1.29 for the conditional factor model vs. ~0.87 for the long-only S&P 500. KF and UKF both dominate OLS for fair-value estimation; the UKF shows no material advantage over KF for this quasi-linear application.

---

## 8. OOS Evidence: Do Time-Varying Beta Models Improve OOS Performance?

| Study | Method | Data | OOS Metric | Improvement vs. OLS/static? |
|---|---|---|---|---|
| Adrian & Franzoni (2004/2008) [S1] | KF, mean-reverting beta with latent long-run mean | 25 FF portfolios, CRSP 1926–2004, quarterly | Composite Pricing Error (CPE); model rejection test | CPE −45% vs. unconditional CAPM; model not rejected; OLS CAPM rejected |
| Jostova & Philipov (2005) [S5] | Bayesian stochastic beta (SBETA), AR(1) state | US industry portfolios | Beta forecast MSE | SBETA outperforms rolling-OLS, GARCH-beta, and Fama-MacBeth |
| Groenewold & Fraser (1999) [S3] | KF | Australian/UK equities | In-sample fit | Better conditional-CAPM fit; full OOS not emphasized |
| SORT comparative study [S6] | 9 methods: KF, DCC, BEKK, rolling OLS | European stocks | GMV portfolio variance OOS; beta forecast | KF with random coefficients outperforms all methods including DCC |
| Spears et al. (2023) [S10] | KF & UKF conditional factor model | CRSP top-2000, 1992–2021, daily | Annual Sharpe ratio | KF/UKF: ~1.29 vs. OLS: ~0.99 Sharpe; KF/UKF dominate across all parameter settings |
| NERA (2016) [S7] | KF vs. rolling OLS for regulatory cost-of-capital | Major US equity indices | Stability, smoothness | KF avoids window-end jumps; more stable estimates preferred in regulatory practice |
| Feder-Sempach et al. (2023) [S21] | KF on single stocks over long horizon | Top US companies, multi-decade | Stability, structural change | KF detects and accommodates structural changes in beta; rolling OLS misses gradual drift |

**Bottom line on OOS evidence:**
1. **Pricing tests:** The clearest OOS evidence comes from Adrian & Franzoni [S1] — Kalman-filtered betas yield a non-rejected conditional CAPM where OLS-based CAPM is strongly rejected. However, this is a *pricing test*, not a *return prediction* test.
2. **Beta forecasting:** Multiple studies (Jostova & Philipov, SORT comparative) find that Kalman-filtered betas forecast next-period betas more accurately than rolling-window OLS — relevant for covariance estimation, portfolio optimization, and hedging.
3. **Portfolio performance:** Spears et al. [S10] provide the cleanest direct evidence: a stat-arb strategy using KF-estimated factor risk premia outperforms OLS by ~30 bps in annual Sharpe ratio over a 29-year out-of-sample period. The improvement is modest but consistent.
4. **Caveats:** Most academic evidence uses *portfolios* rather than individual stocks. For individual stocks with short histories, parameter uncertainty in the noise variances ($\sigma^2_\eta$, $\sigma^2_\varepsilon$) can be large, potentially degrading Kalman filter performance relative to a misspecified but simple OLS estimator. Lewellen & Nagel (2006) argued that time-varying-beta conditional CAPMs fail OOS in time-series tests when tested on the FF 25 portfolios — a challenge that Adrian & Franzoni specifically address and overcome.

---

## 9. CRSP Implementation: Computational Challenges and Recommendations

### 9.1 Setup Options

**Option A: Stock-by-Stock Filtering (most practical)**
- Run a separate Kalman filter for each stock (or portfolio)
- Each filter has state dimension 1 (or 2 if long-run mean is latent)
- Embarrassingly parallel — trivially scales to $N = 5000+$ stocks
- Parameters $(\sigma^2_\varepsilon, \sigma^2_\eta, F)$ estimated per-stock via MLE
- **Adrian & Franzoni approach [S1]:** Apply to 25 FF portfolios, not individual stocks; argue that institutional investors impute the same beta to all stocks in a portfolio (justified by e.g., Barra's fundamental beta)
- **Spears et al. approach [S10]:** Apply KF to latent factor risk premia (5-dimensional state), not per-stock betas; use CRSP top-2000 stocks with shared factor structure

**Option B: Panel/Hierarchical Filtering**
- Jointly estimate a panel with shared hyperparameters
- Empirical Bayes: estimate $\sigma^2_\eta / \sigma^2_\varepsilon$ from cross-sectional distribution, apply to all stocks
- Reduces parameter uncertainty for stocks with short histories
- More complex to implement; no off-the-shelf package

**Option C: Dynamic Factor Model (DFM) approach**
- Extract latent common factors from the full CRSP panel using DFM + Kalman smoother
- Suitable when factors are *unobserved*; use pre-specified factors (e.g., Fama-French) as observed regressors in measurement equation
- For large $N$: use Doz-Giannone-Reichlin [S19] two-step QML approach

### 9.2 Key Computational Challenges
1. **Parameter estimation at scale:** MLE for each stock requires $T$-iteration filter runs per optimization step. For $N=5000$ stocks, running EM or gradient-based optimization stock-by-stock takes minutes on modern hardware with parallelization.
2. **Initialization sensitivity:** The initial state $\hat{\alpha}_0$ and its uncertainty $P_0$ must be set. Diffuse priors (large $P_0$, e.g., $P_0 = 10 \times I$) are standard; Adrian & Franzoni use prior of 1 for beta and long-run mean.
3. **Missing returns:** CRSP has many stocks with gaps (delistings, new listings). Most Kalman implementations can handle missing values by skipping the measurement update step.
4. **Non-stationarity of factors:** If factor returns are non-stationary, the filter may diverge. Standard fix: demean and standardize factor returns within rolling windows before estimation.
5. **Identifiability of $\sigma^2_\eta$ vs. $\sigma^2_\varepsilon$:** The signal-to-noise ratio is weakly identified from data alone; it controls how much beta can move. Cross-validation or hierarchical Bayes is useful.
6. **State dimension growth:** For an $m$-factor model, the state vector has dimension $m$ (one beta per factor). For $m=5$ (FF5), the state is 5-dimensional; the $5 \times 5$ covariance matrix requires $5 \times 5 / 2 = 12.5$ scalar updates per step — negligible cost.

### 9.3 Recommended Libraries

| Library | Language | Features | Notes |
|---|---|---|---|
| `statsmodels.tsa.statespace` | Python | Full state-space toolkit; MLE/EM; Kalman filter + smoother; DFM; SARIMAX; VARMAX | Best-in-class for Python; Chad Fulton's implementation; handles diffuse initialization; `DynamicFactor` class for DFM [S22] |
| `pykalman` v0.11.2 | Python | KF, Kalman smoother, EM algorithm; easy API | Simple interface; good for standard linear models; lacks EKF/UKF; last updated Jan 2026 [S23] |
| `filterpy` v0.0.15 | Python | KF, EKF, UKF, particle filter, IMM, smoother; ~3.8k GitHub stars | Companion to Labbe's "Kalman and Bayesian Filters in Python" ebook; most complete Python suite including non-linear variants [S24] |
| `pystan` / `cmdstanpy` | Python | Full Bayesian inference via HMC; flexible non-linear state-space | Best for non-standard models (non-Gaussian noise, non-linear dynamics); slow for large $N$ |
| `kimfilter` | R (CRAN) | Multivariate Kim filter (Kalman + Hamilton); handles missing values; Rcpp | Best R implementation for regime-switching state-space [S25] |
| `MSwM` | R (CRAN) | Markov-switching models | Hamilton filter; accessible interface |
| Custom implementations | Python/C++ | Maximum flexibility | For production: hand-implement the filter recursions using NumPy; each step is O($m^3$) — trivial for $m \leq 10$ |

---

## 10. Open-Source Code: Kalman-Filter Equity Factor Model Repositories

| Repository | Language | Description | Stars |
|---|---|---|---|
| `rlabbe/filterpy` | Python | Complete filtering library: KF, EKF, UKF, particle filters, smoothers. Companion to free ebook. | ~3.8k [S24] |
| `pykalman/pykalman` | Python | Standard linear KF, Kalman smoother, EM for parameter learning. pip-installable. | ~1.5k [S23] |
| `statsmodels/statsmodels` | Python | `tsa.statespace` sub-module; `DynamicFactor` for DFM; full KF/smoother. | ~10k (repo) [S22] |
| `anthonyng2/Machine-Learning-For-Finance` | Python | Jupyter notebook: pairs trading with KF + `pykalman`. Shows online beta estimation and pairs trading with Kalman-filtered spread. | Moderate [S26] |
| `Milanpeter-77/Project-Time-Varying-Beta` | Jupyter/Python | Time-varying beta estimation from CRSP/factor data using DCC-GARCH and KF. | ~2 [S27] |
| `xylambda.github.io` (blog + code) | Python | Tutorial: online KF beta estimation between two stock return series. Clean implementation. | N/A [S28] |
| `guilbran/dynfactoR` / `SebKrantz/dynfacto_R` | R | DFM with Kim filter (`KimFilter()` function); regime-switching dynamic factor model. | Moderate [S29] |
| `signalpop.com` (blog + code) | Python | UKF applied to stock price data using `filterpy`. | N/A [S30] |

**Recommended implementation path for CRSP:**
```python
# statsmodels state-space: time-varying beta (random walk)
import statsmodels.api as sm
from statsmodels.tsa.statespace.mlemodel import MLEModel
import numpy as np

class TimeVaryingBeta(MLEModel):
    def __init__(self, endog, factor_returns):
        # endog: stock excess returns (T,)
        # factor_returns: market/factor returns (T,)
        k_states = 1  # beta as single latent state
        super().__init__(endog, k_states=k_states, k_posdef=1)
        self.factor_returns = factor_returns

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        # Measurement: r_t = alpha + beta_t * f_t + eps_t
        self['design', 0, 0] = self.factor_returns  # Z_t = f_t
        self['obs_intercept', 0, 0] = params[0]      # alpha
        self['obs_cov', 0, 0] = np.exp(params[1])    # sigma^2_eps
        # Transition: beta_t = beta_{t-1} + eta_t
        self['transition', 0, 0] = 1.0               # T = 1 (random walk)
        self['state_cov', 0, 0] = np.exp(params[2])  # sigma^2_eta

    @property
    def start_params(self):
        return [0.0, np.log(0.01), np.log(0.001)]
```

---

## Evidence Table

| Method | Paper | Key Result | OOS Improvement? | Data | Code? |
|---|---|---|---|---|---|
| Linear KF, latent long-run beta mean | Adrian & Franzoni (2004/2008) [S1] | 45% CPE reduction vs. unconditional CAPM; model not rejected | Yes — CPE ↓45–75%; RMSE ↓25–31% | 25 FF portfolios, CRSP 1926–2004 | No public repo; statsmodels replicates setup |
| Linear KF, mean-reverting beta | Ang & Chen (2007) [S4] | AR(1) beta captures low-frequency variation; explains value premium | Yes (pricing accuracy) | US portfolio returns, long sample | No |
| Bayesian stochastic beta | Jostova & Philipov (2005) [S5] | SBETA outperforms rolling-OLS, GARCH-beta in beta forecasting | Yes — beta MSE improvement | US industry portfolios | SSRN working paper |
| Linear KF | Wells (1996) [S2] | Foundational book-length treatment; beta varies substantially over time | In-sample | European equities | Textbook |
| KF (random coefficients) comparative | SORT study (Barcelona) [S6] | KF with random coefficients dominates 8 competitors incl. DCC/BEKK | Yes — GMV portfolio variance | European stocks | Table in paper |
| EKF for stochastic volatility | Javaheri et al. (Wilmott) [S8] | EKF gives RMSE 2.0 $/bbl (vs. 1.9 for simple KF) on crude oil | Mixed — EKF slightly inferior to linear | WTI futures 1998–2001 | Tutorial paper with algorithms |
| UKF vs. EKF | Christoffersen et al. (2014) [S9] | UKF consistently outperforms EKF in affine term-structure models | Yes — UKF better than EKF | US Treasury yields | No |
| KF & UKF conditional factor model | Spears, Zohren & Roberts (2023) [S10] | Annual Sharpe ~1.29 over 29 years; KF/UKF dominate OLS | Yes — Sharpe ↑ ~0.30 vs. OLS | CRSP top-2000, 1992–2021 | Code described; partial replication possible |
| Particle filter + regime switching | Mu & Frey (JRFM, 2025) [S12] | PF handles regime-switching factor model for stat arb | Preliminary positive | Simulated + empirical | MDPI open access |
| Particle filter for asset pricing | Polson, Stroud & Müller (2008) [S11] | PF enables genuine real-time Bayesian inference; MCMC cannot | Theoretical framework | Illustrative | Conference paper |
| Kim filter (Kalman + Markov switching) | Kim (1994) [S15]; Kim & Nelson (1999) [S16] | Practical approximation for dynamic linear models with regime switching | Framework; no single OOS study | Macroeconomic data (GNP) | R: `kimfilter` package |
| Markov switching equity returns | Schaller & van Norden (1997) [S14] | Very strong regime-switching evidence in stock returns; PD ratio predicts regimes | Framework | US stock returns | No |
| Dynamic factor + Markov switching for factor allocation | Shu & Mulvey (JPM, 2025) [S17] | Regime-switching signals improve dynamic factor allocation OOS Sharpe | Yes | US equity factors | No |
| DFM + QML Kalman | Doz, Giannone & Reichlin (2012) [S19] | Two-step QML consistent for large approximate DFMs | Framework (macro nowcasting) | Macro panel | R: `dynfactoR` |
| State-varying factor model | Pelger & Xiong (2020) [S20] | Theoretical framework: loadings as functions of observable state | Framework | US equity returns | arXiv:1807.02248 |

---

## 11. Gaps and Open Questions

1. **Individual-stock vs. portfolio filtering:** Most rigorous evidence (Adrian & Franzoni) uses portfolios. For individual stocks, filter parameter uncertainty is much larger — the signal-to-noise ratio $\sigma^2_\eta / \sigma^2_\varepsilon$ is harder to estimate reliably with 5–10 years of data. Empirical Bayes pooling of noise variances across stocks is underexplored.

2. **Multi-factor state-space models at CRSP scale:** The canonical Kalman filter paper (Adrian & Franzoni) uses a single factor (market). Extending to $m = 5$ (FF5) while treating all five betas as jointly evolving latent states with a structured covariance introduces a $5 \times 5$ state covariance matrix with 15 parameters per stock — computationally tractable but empirically underexplored.

3. **Combination of regime-switching and time-varying continuous betas:** A full model would combine the Kim filter (discrete regime) with a continuous AR(1) beta state, creating a mixed discrete-continuous latent variable problem. This is the frontier of applied state-space modeling in finance.

4. **Explicit OOS portfolio performance evidence at stock level:** Most papers test the Kalman filter as a beta estimation tool for pricing tests (cross-sectional alphas), not as a component of a real-money trading strategy with transaction costs. Spears et al. [S10] is the exception but operates at the factor-risk-premia level, not the per-stock-beta level.

5. **Parameter instability in noise variances:** $\sigma^2_\eta$ (the process noise controlling how fast beta can move) is fixed over time in most implementations. A hierarchical model where this parameter also evolves (or is estimated via a second Kalman pass) is an open research question.

---

## Sources

### Kept
- **[S1]** Adrian, T. & Franzoni, F. (2004/2008). *Learning about Beta: Time-Varying Factor Loadings, Expected Returns, and the Conditional CAPM.* FRBNY Staff Report No. 193. https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr193.pdf — **Core equity Kalman filter paper; full methodology and results**
- **[S2]** Wells, C. (1996). *The Kalman Filter in Finance.* Springer (Advanced Studies in Theoretical and Applied Econometrics, Vol. 32). https://link.springer.com/book/10.1007/978-94-015-8611-5 — **Foundational textbook on KF for time-varying beta**
- **[S3]** Groenewold, N. & Fraser, P. (1999). Time-varying estimates of CAPM betas. *Mathematics and Computers in Simulation.* Elsevier. — **Early empirical KF beta study**
- **[S4]** Ang, A. & Chen, J. (2007). CAPM over the Long Run. *Journal of Empirical Finance*, 14(1), 1–40. — **AR(1) beta state equation; cross-sectional implications**
- **[S5]** Jostova, G. & Philipov, A. (2005). Bayesian Analysis of Stochastic Betas. *Review of Financial Studies.* SSRN:535282. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=535282 — **Stochastic beta beats rolling-OLS OOS**
- **[S6]** Regúlez, M. & Zarraga, A. (SORT, Barcelona). Comparison of nine time-varying beta methods. *SORT: Statistics and Operations Research Transactions.* https://www.raco.cat/index.php/SORT/article/download/277216/365148 — **KF outperforms DCC/BEKK/rolling-OLS in GMV portfolio OOS**
- **[S7]** NERA Economic Consulting (2016). *Estimating Equity Betas Using the Kalman Filter.* https://www.nera.com/content/dam/nera/publications/2016/PUB_Estimating_Equity_Betas_0916.pdf — **Practitioner review of KF for regulatory cost-of-capital**
- **[S8]** Javaheri, A., Lautier, D. & Galli, A. (Wilmott Magazine). *Filtering in Finance.* https://www.cis.upenn.edu/~mkearns/finread/filtering_in_finance.pdf — **Comprehensive KF/EKF/UKF/PF tutorial with financial applications; S&P 500 stochastic vol application**
- **[S9]** Christoffersen, P., Dorion, C., Jacobs, K. & Karoui, L. (2014). Nonlinear Kalman Filtering in Affine Term Structure Models. *Management Science*, 60(9), 2248–2268. https://econpapers.repec.org/article — **UKF vs. EKF in term-structure models; UKF dominates**
- **[S10]** Spears, T., Zohren, S. & Roberts, S. (2023). On Statistical Arbitrage under a Conditional Factor Model of Equity Returns. *arXiv:2309.02205.* https://arxiv.org/abs/2309.02205 — **State-space conditional factor model for CRSP stat-arb; 29-year backtest**
- **[S11]** Polson, N., Stroud, J. & Müller, P. (2008). *Practical Filtering with Sequential Parameter Learning.* Riksbank Conference on State-Space Models. https://archive.riksbank.se/Upload/Research/Conferences/StateSpace2008/Polson.pdf — **Particle filtering for asset pricing; online Bayesian inference**
- **[S12]** Mu, Y. & Frey, R.J. (2025). Particle Filtering Estimation of Regime Switching Factor Model and Its Application in Statistical Arbitrage. *Journal of Risk and Financial Management*, 18(10), 549. https://www.mdpi.com/1911-8074/18/10/549 — **PF + regime switching for stat-arb**
- **[S13]** Hamilton, J.D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle. *Econometrica*, 57(2), 357–384. — **Foundational Markov switching paper**
- **[S14]** Schaller, H. & van Norden, S. (1997). Regime switching in stock market returns. *Applied Financial Economics*, 7(2), 177–191. https://ideas.repec.org/p/wpa/wuwpem/9502002.html — **Hamilton framework applied to stock returns; strong regime-switching evidence**
- **[S15]** Kim, C.-J. (1994). Dynamic linear models with Markov-switching. *Journal of Econometrics*, 60(1–2), 1–22. https://www.sciencedirect.com/science/article/abs/pii/0304407694900361 — **Kim filter: Kalman + Markov switching; fundamental reference**
- **[S16]** Kim, C.-J. & Nelson, C.R. (1999). *State-Space Models with Regime Switching.* MIT Press. https://mitpress.mit.edu/9780262112383/state-space-models-with-regime-switching/ — **Definitive textbook; Gibbs sampling + classical approaches**
- **[S17]** Shu, Y. & Mulvey, J.M. (2025). Dynamic Factor Allocation Leveraging Regime-Switching Signals. *Journal of Portfolio Management*, 51(3). SSRN:4960484. — **Regime switching → improved factor allocation OOS Sharpe**
- **[S18]** Stock, J.H. & Watson, M.W. (2016). Dynamic Factor Models, Factor-Augmented VARs, and Structural VARs. *Handbook of Macroeconomics*, Vol. 2. http://www.princeton.edu/~mwatson/papers/Stock_Watson_HOM_Vol2 — **Definitive DFM survey; Kalman smoother for latent factors**
- **[S19]** Doz, C., Giannone, D. & Reichlin, L. (2012). A Quasi–Maximum Likelihood Approach for Large, Approximate Dynamic Factor Models. *Review of Economics and Statistics*, 94(4), 1014–1024. https://direct.mit.edu/rest/article-abstract/94/4/1014/ — **QML+Kalman for large-N DFMs; foundational for CRSP-scale applications**
- **[S20]** Pelger, M. & Xiong, R. (2020). State-Varying Factor Models of Large Dimensions. arXiv:1807.02248. https://arxiv.org/abs/1807.02248 — **Inferential theory for state-varying loadings in large panels**
- **[S21]** Feder-Sempach, E. & Dębski, W. (2023). What if beta is not stable? Applying the Kalman filter to risk estimates of top US companies. *Bank i Kredyt*, 54(1), 25–44. https://ideas.repec.org/a/nbp/nbpbik/v54y2023i1p25-44.html — **Long-horizon KF beta for major US companies**
- **[S22]** Fulton, C. `statsmodels.tsa.statespace` (Chad Fulton's implementation). http://www.chadfulton.com/topics/implementing_state_space.html; https://github.com/statsmodels/statsmodels — **Best Python state-space library for production use**
- **[S23]** `pykalman/pykalman` v0.11.2 (Jan 2026). https://github.com/pykalman/pykalman — **Simplest Python KF implementation**
- **[S24]** `rlabbe/filterpy`. https://github.com/rlabbe/filterpy — **Most complete Python filtering library; KF/EKF/UKF/PF; 3.8k stars**
- **[S25]** `kimfilter` R package (CRAN). https://cran.r-project.org/web/packages/kimfilter/ — **Multivariate Kim filter in R**
- **[S26]** anthonyng2 KF pairs trading notebook. https://nbviewer.org/github/anthonyng2/Machine-Learning-For-Finance/blob/master/Regression%20Based%20Machine%20Learning%20for%20Algorithmic%20Trading/Pairs_Trading_with_Linear_Regression_and_Kalman_Filter.ipynb — **Practical KF pairs trading example**
- **[S27]** Milanpeter-77/Project-Time-Varying-Beta. https://github.com/Milanpeter-77/Project-Time-Varying-Beta — **Time-varying beta estimation repo**
- **[S28]** Alejandro PS blog — Online beta KF estimation. https://xylambda.github.io/blog/python/finance/bayesian-stats/filtering/2021/08/15/online-beta-with-kalman-filter.html — **Clean Python tutorial**
- **[S29]** guilbran/dynfactoR with KimFilter. https://rdrr.io/github/guilbran/dynfactoR/man/KimFilter.html — **R dynamic factor model with Kim filter**
- **[S30]** SignalPop blog — UKF on stock prices. https://www.signalpop.com/2024/06/30/using-the-unscented-kalman-filter-on-stock-prices/ — **Practical UKF tutorial using filterpy**

### Dropped
- Gastaldi & Nardecchia (2003), *Systems Analysis Modelling Simulation* — Italian industry betas, limited scope for US equity focus
- Google Scholar generic search pages — not primary sources
- AbeBooks/Akademibokhandeln book catalog pages — meta only, content not used
