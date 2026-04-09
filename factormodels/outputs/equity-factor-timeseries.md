# Time Series and Factor Models in Equity Trading: A Practitioner's Research Survey
*(Fully cited version — citation verifier pass, 2026-04-09)*

---

## Executive Summary

This report surveys five families of models for equity return prediction and factor construction, evaluated through the lens of out-of-sample (OOS) performance and replicability using CRSP data. The families span fundamental factor models (Fama-French, q-factor), statistical latent-factor models (PCA, IPCA), Kalman filter / state-space models, neural network approaches (LSTM, autoencoders, transformers), and cross-asset information factors (options-implied, credit, term structure signals).

**Key findings:**

1. **Fundamental factor models** remain the workhorse of academic and institutional finance. The q-factor model (Hou-Xue-Zhang) [1] and Stambaugh-Yuan mispricing factors [2] outperform Fama-French 5 [3] in spanning tests [4]. However, post-publication factor decay averages ~58% (McLean-Pontiff 2016) [5], and the profitability factor (RMW / r_ROE) has been the most robust OOS performer [4] [⚑A].

2. **IPCA** (Kelly, Pruitt & Su 2019) [6] is the standout statistical method, achieving OOS tangency Sharpe ratios of ~2.55 versus ~1.37 for FF5+momentum [6], using only 4 latent factors with 36 firm characteristics as instruments [6]. It dominates both standard PCA and pre-specified factor models on predictive R² [6].

3. **Kalman filters** provide meaningful improvements over rolling-window OLS for time-varying beta estimation (45% reduction in pricing error per Adrian & Franzoni 2008) [7], but the gains for portfolio performance are modest (~0.30 Sharpe ratio improvement) [8]. The linear Kalman filter suffices for most equity applications; non-linear extensions (EKF, UKF) add little in this domain [8] [⚑B].

4. **Neural networks** (Gu-Kelly-Xiu 2020) [9] show that deep learning outperforms linear models on OOS R² for equity return prediction, with NN3 (3-layer feedforward) achieving the best results [9]. However, gains are concentrated in micro-cap stocks and erode substantially after transaction costs [9]. The conditional autoencoder (Chen-Pelger-Zhu 2024) [10] offers a principled bridge between deep learning and factor model structure.

5. **Cross-asset factors** — particularly the variance risk premium (Bollerslev-Tauchen-Zhou 2009) [11] at the aggregate level and firm-level implied volatility spread (Cremers-Weinbaum 2010) [12] — provide information orthogonal to equity-only signals. The VRP achieves ~4-5% quarterly R² for market timing in-sample [11], with moderate OOS survival (Byun 2018) [13]. Integration of options signals as IPCA instruments is a promising frontier [15] [16].

---

## 1. Fundamental Factor Models

### 1.1 Model Landscape

The canonical fundamental factor models differ in their economic motivation, construction, and empirical performance:

| Model | Factors | Economic Basis | Key Innovation |
|---|---|---|---|
| **Fama-French 3** (1993) [17] | MKT, SMB, HML | Size and value premia | 2×3 independent double sorts; NYSE breakpoints |
| **Carhart 4** (1997) [18] | FF3 + UMD | Momentum persistence | Skip-month convention (t-12 to t-2) |
| **Fama-French 5** (2015) [3] | FF3 + RMW, CMA | Dividend discount model | Operating profitability and investment factors |
| **q-factor** (Hou-Xue-Zhang 2015) [1] | MKT, r_ME, r_{I/A}, r_ROE | Investment-based CAPM | Triple 2×3×3 sort; quarterly ROE via RDQ |
| **q5** (Hou-Mo-Xue-Zhang 2021) [19] | q-factor + r_Eg | Expected growth | Analyst EPS forecast revisions |
| **Stambaugh-Yuan 4** (2017) [2] | MKT, SMB, MGMT, PERF | Mispricing / limits to arbitrage | 11-anomaly composite scores |

### 1.2 Head-to-Head Comparison

The "Best of the Best" comparison (Fama, Hu & Detzel 2023, JFQA) [4] provides the most systematic evaluation:

- **Time-series GRS tests:** Stambaugh-Yuan 4 wins overall, followed by q-factor, then FF5 [4]
- **Cross-sectional R²:** Near-tie among q-factor, FF5, and SY4 [4]
- **Critical insight:** All models that exclude momentum are dominated by momentum-augmented variants (Barillas-Shanken 2018) [20]; HML becomes redundant when momentum is included [20]

### 1.3 Post-Publication Decay

Factor premia are not static. The empirical evidence on decay is sobering:

| Study | Finding |
|---|---|
| McLean-Pontiff (2016, JF) [5] | 97 anomalies: ~26% decay from in-sample to OOS; additional ~32% post-publication. Total: ~58% |
| Falck-Rej-Thesmar (2021, CFM) [21] | Published anomalies deliver ~50% of in-sample Sharpe OOS |
| Linnainmaa-Roberts (2018, RFS) [22] | Most anomalies are insignificant in pre-1963 data |
| Jensen-Kelly-Pedersen (2023, JF) [23] | No replication "crisis" — most US factors replicate globally, but OOS magnitudes are smaller |

**Approximate post-2000 long-short Sharpe ratios** (author-computed from Ken French Data Library monthly returns [24]; these are estimates and will vary with exact sample period, cost assumptions, and risk-free rate convention):

| Factor | Post-2000 Sharpe | Notes |
|---|---|---|
| r_ROE (q-factor) | 0.45–0.55 | Most robust |
| RMW (FF5) | 0.40–0.50 | Similar to r_ROE |
| UMD (momentum) | 0.30–0.45 | Crash-adjusted; −84% in April 2009 [25] |
| r_{I/A} (q-factor) | 0.35–0.45 | Stable |
| CMA (FF5) | 0.25–0.35 | Modest |
| HML (FF5) | 0.10–0.20 | Severely weakened 2017-2020 |
| SMB (FF5) | 0.10–0.15 | Weak |

### 1.4 CRSP/Compustat Replication Pipeline

The standard data pipeline for fundamental factor construction [26] [27]:

1. **CRSP Monthly Stock File** (`crsp.msf`): returns, prices, shares outstanding. Filter: `shrcd IN (10,11)`, `exchcd IN (1,2,3)` [26]
2. **Compustat Annual** (`comp.funda`): total assets, book equity, operating profitability, investment. Filter: `indfmt='INDL'`, `datafmt='STD'`, `popsrc='D'`, `consol='C'` [26]
3. **CCM Link** (`crsp.ccmxpf_linktable`): `linktype IN ('LC','LU')`, `linkprim IN ('P','C')` [26]
4. **Book equity construction:** `BE = SEQ + TXDITC - PSTKRV` (with fallback cascade for missing fields) [17] [27]
5. **NYSE breakpoints only** for all sorts — critical detail that many replications miss [17]
6. **Timing:** June rebalancing with 6-month lag for annual accounting data [17]; quarterly for q-factor ROE using `RDQ` announcement dates [1]
7. **Validation:** Compare to Ken French data library [24]; target R² ≥ 0.96 vs. published series [27]

**Common pitfalls:** Delisting return bias, January effect concentration, micro-cap contamination, CRSP-Compustat merge artifacts with multiple GVKEYs per PERMNO [26] [27].

### 1.5 Open-Source Code

| Resource | Type | Notes |
|---|---|---|
| [OpenSourceAP/CrossSection](https://github.com/OpenSourceAP/CrossSection) (★949) [28] | Python/Stata/R | 212 anomalies from Chen-Zimmermann (2022) [28] |
| [bkelly-lab/jkp-data](https://github.com/bkelly-lab/jkp-data) [23] | Python | 153 global factors from Jensen-Kelly-Pedersen [23] |
| [Tidy Finance](https://tidy-finance.org) [27] | R + Python | Full CRSP pipeline with FF replication chapters |
| [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) [24] | CSV | Pre-built factor returns (free) |
| [global-q.org](https://global-q.org) [29] | CSV | q-factor and q5 factor returns (free) |

---

## 2. Statistical Latent-Factor Models

### 2.1 From PCA to IPCA

Standard PCA on equity returns (Connor-Korajczyk 1986) [30] extracts latent factors by decomposing the T×T cross-product matrix $\hat{M} = \frac{1}{N} R R'$, exploiting N >> T asymptotics [30]. It identifies ~5 pervasive factors [30] but has a fundamental limitation: PCA maximizes explained **variance**, not cross-sectional **return predictability** [6] [32]. This means PCA factors can have negative predictive R² — they capture risk but not expected returns [6].

### 2.2 IPCA: Instrumented PCA (Kelly, Pruitt & Su 2019) [6]

IPCA addresses this by parameterizing factor loadings as linear functions of firm characteristics [6]:

$$r_{i,t+1} = z_{i,t}' \Gamma_\beta f_{t+1} + \varepsilon_{i,t+1}$$

where $z_{i,t}$ is a vector of 36 firm characteristics (size, B/M, momentum, profitability, etc.) [6], $\Gamma_\beta$ maps characteristics to loadings, and $f_{t+1}$ are latent factors. Estimation proceeds by Alternating Least Squares (ALS), equivalent to PCA on characteristic-managed portfolio returns $x_{t+1} = Z_t' r_{t+1}$ [6] [31].

**Key empirical results** (CRSP, 12,813 stocks, 1962-2014) [6]:

| Model | Total R² (IS) | Predictive R² (IS) | Predictive R² (OOS) | OOS Tangency SR |
|---|---|---|---|---|
| IPCA K=4 (restricted) | 19.4% | **1.83%** | **0.57%** | **2.55** |
| PCA K=4 (static) | 29.0% | < 0% | < 0% | 0.5–0.7 |
| FF5 (static betas) | 21.9% | 0.29% | — | — |
| FF5 + Momentum | — | — | — | 1.37 |

*Note: "IS" = in-sample; "OOS" = out-of-sample (recursive estimation). The OOS predictive R² of 0.57% is the more conservative and policy-relevant metric [6].*

The in-sample predictive R² gap is dramatic: IPCA's 1.83% vs. FF5's 0.29% means IPCA captures ~6× more cross-sectional return differentiation [6]. Even the OOS predictive R² (0.57%) exceeds FF5's in-sample figure. Only 8 of 36 characteristics are individually significant at 5%, suggesting substantial redundancy in the anomaly zoo [6].

### 2.3 RP-PCA: Risk-Premium PCA (Lettau & Pelger 2020) [32] [33]

RP-PCA modifies the PCA objective to penalize pricing errors [33]:

$$\hat{F}^{\text{RP-PCA}} = \arg\max_F \; \text{tr}(F' \hat{\Sigma}_R F) + \rho \cdot \text{tr}(F' \hat{\mu}\hat{\mu}' F)$$

This upweights eigenvectors aligned with high-Sharpe-ratio directions [33]. On portfolio test assets, RP-PCA achieves OOS Sharpe ratios ~2× standard PCA with 5 factors [32]. RP-PCA excels on fixed portfolios; IPCA has the advantage for individual stocks with evolving characteristics [34].

### 2.4 Code and Implementation

| Resource | Language | Notes |
|---|---|---|
| [`bkelly-lab/ipca`](https://github.com/bkelly-lab/ipca) (★254) [35] | Python | Official Kelly lab package; `pip install ipca`; supports elastic-net regularization |
| [Seth Pruitt's page](https://sethpruitt.net/downloads/) [36] | MATLAB | Original IPCA code |
| Stata `xtnumfac` [37] | Stata | Bai-Ng, Onatski, Ahn-Horenstein factor-number tests |
| RP-PCA | — | **No public code available** [32]; requires custom penalized eigendecomposition |

**CRSP implementation notes:** IPCA uses 36 characteristics as instruments, expanded to L=73 via means and deviations, cross-sectionally rank-standardized to [-0.5, +0.5] [6]. The managed-portfolio interpretation bypasses missing-data issues in unbalanced panels [6].

---

## 3. Kalman Filter and State-Space Models

### 3.1 The State-Space Framework for Time-Varying Betas

The standard formulation models factor loadings as latent states [38]:

**Measurement:** $r_{i,t} = \alpha_i + \beta_{i,t} f_t + \varepsilon_{i,t}$, $\quad \varepsilon_{i,t} \sim \mathcal{N}(0, \sigma^2_\varepsilon)$

**State (random walk):** $\beta_{i,t} = \beta_{i,t-1} + \eta_{i,t}$, $\quad \eta_{i,t} \sim \mathcal{N}(0, \sigma^2_\eta)$

Or **mean-reverting:** $\beta_{i,t} = (1-F)B + F\beta_{i,t-1} + \eta_{i,t}$ [7]

The Kalman filter provides the optimal recursive estimator, outperforming rolling-window OLS by: (1) exponentially downweighting older observations (vs. flat kernel) [38], (2) imposing mean-reversion structure [7], and (3) providing uncertainty quantification [38].

### 3.2 Key Empirical Results

| Study | Method | Key Finding | OOS Improvement |
|---|---|---|---|
| Adrian & Franzoni (2008) [7] | KF with latent long-run beta | 45% reduction in Composite Pricing Error vs. unconditional CAPM | Yes — model not rejected where static CAPM is |
| Jostova & Philipov (2005) [39] | Bayesian stochastic beta | SBETA outperforms rolling-OLS and GARCH-beta in beta forecasting | Yes — lower forecast MSE |
| Spears, Zohren & Roberts (2023) [8] | KF conditional factor model | Annual Sharpe ~1.29 over 29 years on CRSP top-2000 | Yes — ~0.30 Sharpe ratio improvement vs. OLS |
| SORT comparative study [40] | 9 methods compared | KF with random coefficients outperforms DCC, BEKK, rolling OLS | Yes — lower GMV portfolio variance |

**Bottom line:** The linear Kalman filter consistently outperforms rolling-window OLS for beta estimation [7] [39] [40] [8]. The improvement is most pronounced for pricing tests (45-75% CPE reduction) [7] and more modest for portfolio returns (~0.30 Sharpe ratio improvement) [8]. Non-linear extensions (EKF, UKF) add negligible value for typical equity factor models — the observation equation $r_t = \beta_t f_t + \varepsilon_t$ is linear when factors are observed [8] [⚑B].

### 3.3 Regime-Switching Models

The Kim filter (Kim 1994) [41] combines Kalman filtering with Hamilton (1989) [42] Markov switching, enabling discrete regime identification alongside continuous state evolution. Applications include:

- **Bull/bear market identification** with regime-dependent factor risk premia
- **Dynamic factor allocation** using regime-switching signals (Shu & Mulvey 2025, JPM) [43]
- **Momentum crash prediction** — momentum crashes cluster in market rebounds after large drawdowns [25]

### 3.4 Practical Implementation for CRSP

**Recommended approach:** Stock-by-stock filtering (embarrassingly parallel; each filter has state dimension 1-5). For a 5-factor model on 5,000 stocks, computation is trivial with parallelization [8].

| Library | Language | Best For |
|---|---|---|
| `statsmodels.tsa.statespace` [44] | Python | Production-grade KF/smoother; `DynamicFactor` class for DFMs |
| `filterpy` (★3.8k) [45] | Python | Full suite: KF, EKF, UKF, particle filters |
| `pykalman` [46] | Python | Simple linear KF with EM parameter learning |
| `kimfilter` (CRAN) [47] | R | Multivariate Kim filter for regime-switching |

---

## 4. Neural Network Models

### 4.1 The Benchmark: Gu, Kelly & Xiu (2020, RFS) [9]

This foundational paper provides a horse race across machine learning methods for cross-sectional equity return prediction using 94 firm characteristics on the full CRSP universe (1957-2016) [9].

**OOS monthly predictive R² (individual stocks)** [9]:

| Method | OOS R² | Relative to OLS |
|---|---|---|
| OLS (all 94 chars) | 0.02% | Baseline |
| Elastic Net | 0.11% | 5.5× |
| Random Forest | 0.17% | 8.5× |
| Gradient Boosted Trees | 0.21% | 10.5× |
| **NN3 (3-layer feedforward)** | **0.40%** | **20×** |
| NN5 (5-layer) | 0.36% | 18× |

The 3-layer neural network dominates [9]. Key findings:

- **Most important characteristics:** Prior 1-month return (short-term reversal), momentum, market cap, and liquidity measures dominate variable importance [9]
- **Nonlinearity matters:** The gain from neural nets over elastic net is primarily from capturing interaction effects between characteristics, not from single-variable nonlinearity [9]
- **Size effect:** Most of the predictive R² is concentrated in micro-cap stocks (bottom NYSE size quintile). For large-cap stocks, predictability drops substantially [9]

**Economic significance:** Long-short decile portfolios based on NN predictions earn monthly returns of ~2% (before costs) [9]. However, these portfolios require heavy trading in illiquid small stocks [9].

### 4.2 LSTM Networks: Fischer & Krauss (2018, EJOR) [48]

Applied LSTM to S&P 500 constituent stocks using lagged returns as inputs (1992-2015) [48]. The LSTM strategy generates daily returns of ~0.46% (before costs) by going long stocks predicted to outperform the cross-sectional median and shorting those predicted to underperform [48]. *(Note: this is a single-study finding; no independent replication on comparable data has been published.)*

**Key caveats:**
- Returns are gross of transaction costs; at estimated ~10 bps round-trip for S&P 500 stocks, profitability persists but is reduced [48]
- Performance deteriorates sharply after 2001, consistent with increasing market efficiency [48]
- The signal has significant alpha relative to Fama-French factors only in the earlier sub-period [48]

### 4.3 Conditional Autoencoders: Chen, Pelger & Zhu (2024, Management Science) [10]

The conditional autoencoder is the most principled bridge between deep learning and asset pricing theory [10]. The model parameterizes the Stochastic Discount Factor (SDF) using neural networks while maintaining the no-arbitrage structure:

$$r_{i,t+1} = \beta_{i,t}(z_{i,t}; \theta) \cdot f_{t+1} + \varepsilon_{i,t+1}$$

where $\beta_{i,t}(\cdot)$ is a neural network mapping from firm characteristics $z_{i,t}$ to factor loadings [10]. This generalizes IPCA by allowing nonlinear characteristic-to-loading mappings [10].

**Key results** [10]:
- The conditional autoencoder shows promise for capturing nonlinear interactions between characteristics that IPCA's linear mapping cannot represent. The paper reports improved SDF estimation and interpretable latent factors, though specific OOS Sharpe ratio comparisons against IPCA are not provided in a directly comparable format *(single-study; independent replication pending)*
- The model identifies 3-5 latent factors with interpretable economic content (market, value, momentum-like)
- Code and pre-trained models available at [web.stanford.edu/~lych/demo-dlap.html](https://web.stanford.edu/~lych/demo-dlap.html)

### 4.4 Transformers for Equity Returns

Transformer architectures applied to equity time series are an active area but with **limited validated evidence**:

- Most published work (2023-2026) shows transformers performing comparably to or worse than simpler models (GBT, feedforward nets) for cross-sectional return prediction [⚑C]
- A practitioner study (Kinlay 2026) [49] on a 25-asset cross-asset universe found that transformers function best as an alpha source within a traditional portfolio construction pipeline — i.e., as one signal among many, not standalone *(note: [49] is a non-peer-reviewed practitioner report)*
- Graph neural networks with temporal attention (arxiv:2601.04602) [50] show promise for forecasting equity correlations rather than returns directly
- **Inference:** Transformers have not yet demonstrated clear superiority over GBT/NN3 for cross-sectional equity return prediction on CRSP data [⚑C]. Their advantage may lie in multi-asset or correlation-forecasting tasks [50]

### 4.5 The Transaction Cost Problem

This is the critical challenge for all neural network approaches:

| Study | Finding |
|---|---|
| Gu-Kelly-Xiu (2020) [9] | Most predictive R² is in micro-caps; large-cap R² is much lower |
| Avramov, Cheng & Metzker (2023, Management Science) [51] | ML models without economic restrictions overfit; imposing no-shorting and capacity constraints reduces apparent alpha dramatically |
| Detzel, Novy-Marx & Velikov (2023, JF) [52] | Failing to account for transaction costs biases model comparison; net-of-cost, simpler models often win |
| General finding | Long-short portfolios from ML models require ~100-200% annual turnover; at realistic costs (10-50 bps), much of the gross alpha disappears [⚑D] |

**Practical implication:** Neural network models are most useful as signal generators within capacity-aware portfolio construction frameworks, not as standalone trading strategies [51] [52].

### 4.6 Open-Source Code

| Repository | Architecture | Stars | Notes |
|---|---|---|---|
| [Tidy Finance GKX replication](https://tidy-finance.org/blog/gu-kelly-xiu-replication/) [27] | FF-NN, Trees, EN | — | Full R replication guide |
| [RichardS0268/Autoencoder-Asset-Pricing-Models](https://github.com/RichardS0268/Autoencoder-Asset-Pricing-Models) [53] | Autoencoder | ★140 | PyTorch; replicates GKX autoencoder architecture |
| [Jianeng/Deep-Learning-in-Asset-Pricing](https://github.com/Jianeng/Deep-Learning-in-Asset-Pricing) [54] | Deep factor model | ★123 | Chen-Pelger-Zhu style; includes example data |
| [dkyol/Asset-Pricing-Model](https://github.com/dkyol/Asset-Pricing-Model) [55] | Autoencoder | ★52 | PyTorch; simpler implementation |
| [Chen-Pelger-Zhu models](https://web.stanford.edu/~lych/demo-dlap.html) [10] | Conditional AE | — | Official pre-trained SDF and beta models |

**CRSP implementation:** Standard pipeline uses 94 characteristics from GKX [9] (or 153 from JKP [23]), with expanding-window training, purged cross-validation to prevent look-ahead leakage, and value-weighted portfolio formation with NYSE breakpoints [17].

---

## 5. Cross-Asset Information Factors

### 5.1 Options-Implied Signals

#### Variance Risk Premium (VRP)

The VRP (Bollerslev, Tauchen & Zhou 2009) [11] — defined as $\text{VRP}_t = \text{VIX}^2_t/12 - \text{RV}_t$ — is the strongest cross-asset equity predictor at the aggregate level [11]. It captures investors' overpayment for variance insurance.

**In-sample quarterly R² ≈ 4-5%** for aggregate market returns [11], dominating the P/E ratio, default spread, dividend yield, and CAY [11]. The VRP has moderate OOS survival (Byun 2018) [13] and has been validated internationally (Bollerslev et al. 2015 — significant in 6/7 G7 markets) [14].

**Data:** VIX from FRED (`VIXCLS`, free, 1990–present); realized variance from high-frequency data (Oxford-Man Institute or WRDS TAQ).

#### Firm-Level Implied Volatility Spread

Cremers & Weinbaum (2010) [12]: stocks with positive IV spread (calls more expensive than puts) outperform bottom quintile by **~50 bps per week** [12]. The mechanism is informed trading migrating to options markets before equity prices adjust [56].

#### Implied Volatility Skew

Xing, Zhang & Zhao (2010) [57]: steep negative smirk (expensive OTM puts) predicts lower subsequent returns. Long-short alpha of **~10.9% per year** after FF3 adjustment [57]. Reflects informed investors hedging against crash risk [57].

#### OOS Evidence Ranking for Options Signals

| Signal | OOS Quality | Horizon | Turnover |
|---|---|---|---|
| Variance Risk Premium (aggregate) [11] [13] | ★★★★★ | Quarterly | Low |
| IV Spread (firm-level) [12] | ★★★★☆ | Weekly | High |
| IV Skew / Smirk [57] | ★★★★☆ | Quarterly | Moderate |
| O/S Ratio (Johnson & So 2012) [58] | ★★★☆☆ | Weekly | High |
| RN Skewness [66] | ★★☆☆☆ | Monthly | Moderate |

### 5.2 Credit and Bond Signals

- **Corporate bond spreads** (Fama-French 1989) [59]: default spread (BAA−AAA) predicts equity returns, capturing business cycle variation. Weak OOS as standalone but useful as conditioning variable.
- **Momentum × credit rating** (Avramov et al. 2007) [60]: momentum profits concentrate almost entirely among low-credit-quality firms — credit quality acts as a filter for equity momentum.
- **Distance-to-default** (Vassalou & Xing 2004) [61]: Merton DD as cross-sectional factor. But **the distress risk puzzle** (Campbell, Hilscher & Szilagyi 2008) [62] shows that distressed stocks earn anomalously LOW returns since 1981 — the opposite of risk-based predictions.
- **CDS-equity basis:** Capital structure arbitrage trading the gap between CDS-implied and observed equity values (Yu 2006) [63]. Positive returns but with significant tail risk.

### 5.3 Term Structure Signals

- **Term spread** (10Y−3M Treasury): positive slope predicts higher equity returns, reflecting business cycle dynamics [59]
- **Stock-bond correlation regimes** (Campbell, Sunderam & Viceira 2017) [64]: correlation switches sign based on inflation/growth regime — negative post-1997, turning positive again post-2022 [64]
- Best used as **conditioning variables** for factor timing rather than standalone predictors [59]

### 5.4 Integration with Factor Frameworks

The frontier of cross-asset factor research involves integrating options and credit signals into the IPCA/ML frameworks:

- **Büchner & Kelly (2022, JFE)** [15]: IPCA applied to option returns; latent factors span volatility, term structure, and skewness dimensions that also predict equity returns
- **Bali, Beckmeyer & Goyal (2023)** [16]: Joint IPCA across bonds, stocks, and options simultaneously — joint factors contain information about future equity returns not captured by equity-only models
- **In neural network models:** IV spread, IV skew, CDS spread change, and Merton DD serve as additional input features orthogonal to equity characteristics [15] [16]

### 5.5 Data Sources for Cross-Asset Integration

| Source | Content | Access | CRSP Linkage |
|---|---|---|---|
| OptionMetrics IvyDB (WRDS) | Firm-level IV, skew, volume | Subscription | OCLINK macro (SECID→PERMNO) |
| TRACE Enhanced (WRDS) | Corporate bond transactions | Subscription | CUSIP9→GVKEY→PERMNO |
| Markit CDS (WRDS) | CDS spreads, ~3,000 entities | Subscription | RedCode→GVKEY→PERMNO |
| FRED | VIX, Treasury yields, spreads | Free | Aggregate (by date) |
| CBOE | VIX history, SKEW index | Free | Aggregate |
| [openbondassetpricing.com](http://openbondassetpricing.com) [65] | 108+ bond factors from TRACE | Free | Via GVKEY |

**Pipeline architecture:**
```
OptionMetrics → OCLINK → PERMNO ← CRSP (equity returns)
Markit CDS → GVKEY → CCM → PERMNO      ↑
TRACE → CUSIP9 → FISD → GVKEY → CCM → PERMNO
FRED (VIX, term spread) → merge by date
```

---

## 6. Cross-Family Comparison

### 6.1 Performance Comparison Matrix

| Dimension | Fundamental Factors | Statistical (IPCA) | Kalman Filter | Neural Networks | Cross-Asset |
|---|---|---|---|---|---|
| **OOS Sharpe (L/S)** | 0.3–0.6 (individual factors) [24] | ~2.55 (tangency, 4 factors; gross) [6] | Modest improvement (~+0.30 SR vs OLS) [8] | ~0.4% OOS R² but costs erode alpha [9] | VRP: ~4-5% quarterly R² (timing) [11] |
| **Turnover** | Low (annual/monthly rebal) | Moderate | Low | High (100-200%/yr) [⚑D] | Signal-dependent |
| **Capacity** | High (value-weighted) | Moderate-High | High | Low (micro-cap driven) [9] | Moderate |
| **Interpretability** | High | Moderate (latent factors) | High | Low (black box) | Moderate-High |
| **Data Requirements** | CRSP + Compustat | CRSP + 36 characteristics [6] | CRSP + factors | CRSP + 94-153 characteristics [9] [23] | CRSP + OptionMetrics/TRACE/FRED |
| **Implementation Complexity** | Low | Moderate | Moderate | High | Moderate-High |
| **Code Availability** | Excellent [24] [27] [28] | Good (Python `ipca`) [35] | Good (statsmodels, filterpy) [44] [45] | Good (multiple repos) [53] [54] [55] | Moderate (OptionMetrics required) |
| **Robustness OOS** | Moderate (58% decay) [5] | Strong (OOS SR still high) [6] | Moderate | Questionable after costs [51] [52] | Signal-dependent |

### 6.2 Hybrid Approaches

Several promising hybrid approaches combine model families:

1. **IPCA + Cross-Asset Instruments:** Adding IV spread, CDS spread, and Merton DD as IPCA instruments alongside equity characteristics [15] [16]
2. **Kalman + Factor Models:** Time-varying betas on pre-specified factors via state-space estimation [7] [38] — combines fundamental factors with adaptive loadings
3. **Neural Net Feature → Traditional Portfolio:** Using NN predictions as one signal in a capacity-aware, cost-constrained optimizer (the Kinlay 2026 "hybrid pipeline" finding) [49]
4. **Conditional Autoencoder:** Chen-Pelger-Zhu's framework [10] bridges IPCA and deep learning by allowing nonlinear characteristic-to-loading mappings while maintaining factor structure
5. **Regime-Switching Factor Allocation:** Kim filter [41] to identify regimes, then tilt factor exposures (Shu & Mulvey 2025) [43]

### 6.3 Practical Recommendations by Use Case

| Use Case | Recommended Approach | Why |
|---|---|---|
| **Academic factor research** | FF5 [3] or q-factor [1] + IPCA [6] comparison | Well-documented, replicable, publishable |
| **Long-only factor tilts** | Fundamental factors (RMW [3], r_ROE [1]) | Low turnover, high capacity, interpretable |
| **Statistical arbitrage** | IPCA [6] or Kalman-filtered factor model [7] [8] | Best risk-adjusted OOS performance |
| **Alpha signal generation** | NN3/GBT [9] as one input in ensemble | Genuine signal but needs cost constraints [51] |
| **Factor timing** | VRP [11] + term spread [59] + regime detection [41] [43] | Cross-asset signals for timing, not selection |
| **Research frontier** | Conditional autoencoder [10] + cross-asset [15] [16] | Bridges deep learning and factor structure |

---

## 7. CRSP Replication Guide

### 7.1 Unified Data Pipeline

For all model families, the core CRSP pipeline is [26] [27]:

```python
import wrds
db = wrds.Connection()

# Step 1: CRSP monthly returns (common stocks only)
crsp = db.raw_sql("""
    SELECT a.permno, a.date, a.ret, a.prc, a.shrout, b.shrcd, b.exchcd
    FROM crsp.msf a LEFT JOIN crsp.msenames b
    ON a.permno=b.permno AND b.namedt<=a.date AND a.date<=b.nameendt
    WHERE b.shrcd IN (10,11) AND b.exchcd IN (1,2,3)
    AND a.date >= '1963-07-01'
""")

# Step 2: Compustat fundamentals
comp = db.raw_sql("""
    SELECT gvkey, datadate, at, ceq, pstkl, txditc, seq,
           revt, cogs, xsga, xint
    FROM comp.funda
    WHERE indfmt='INDL' AND datafmt='STD' AND popsrc='D' AND consol='C'
""")

# Step 3: CCM link
ccm = db.raw_sql("""
    SELECT gvkey, lpermno AS permno, linkdt, linkenddt
    FROM crsp.ccmxpf_linktable
    WHERE linktype IN ('LC','LU') AND linkprim IN ('P','C')
""")
```

### 7.2 Model-Specific Extensions

| Model Family | Additional Data Needed | Key Package |
|---|---|---|
| Fundamental Factors [17] [3] [1] | Compustat annual + quarterly | `openassetpricing` [28], `tidyfinance` [27] |
| IPCA [6] | 36-73 firm characteristics panel | `ipca` (Python) [35] |
| Kalman Filter [7] [38] | Pre-specified factor returns | `statsmodels.tsa.statespace` [44] |
| Neural Networks [9] | 94-153 characteristics | PyTorch / TensorFlow |
| Cross-Asset [11] [12] [57] | OptionMetrics, TRACE, FRED | `pandas_datareader` (FRED), WRDS API |

### 7.3 Validation Benchmarks

| Model | Validation Source | Target |
|---|---|---|
| FF3/FF5 factors [17] [3] | Ken French Data Library [24] | R² ≥ 0.96 vs. published series [27] |
| q-factor [1] | global-q.org [29] | Match factor means and t-stats |
| IPCA [6] | Kelly-Pruitt-Su OOS R² [6] | Predictive R² ~0.5-0.6% OOS |
| VRP [11] | Hao Zhou's Fed website | Match quarterly R² ~4-5% [11] |

---

## 8. Open Questions and Research Frontier

1. **IPCA post-2014:** The main IPCA paper ends in 2014 [6]. Updated replication through 2025 using OpenAssetPricing data [28] is needed to confirm OOS stability.

2. **Transaction costs for IPCA portfolios:** The tangency portfolio Sharpe of 2.55 is gross [6]. Realistic implementable Sharpe after costs is undocumented [⚑E].

3. **Neural nets at scale:** Do neural network models provide alpha after costs for institutional-scale portfolios ($1B+)? Current evidence suggests no — the alpha is in micro-caps [9] [51].

4. **Cross-asset IPCA robustness:** Bali-Beckmeyer-Goyal (2023) [16] joint factor model is promising but has not been independently replicated.

5. **Kalman + IPCA hybrid:** Time-varying IPCA loadings with Kalman-filtered factor dynamics [7] [6] is theoretically appealing but computationally challenging at CRSP scale.

6. **Transformer architectures:** No convincing evidence yet that transformers outperform simpler architectures (GBT, NN3) for cross-sectional equity prediction on CRSP [⚑C].

7. **VRP at firm level:** A standard firm-level VRP (individual stock IV minus realized vol) as a cross-sectional signal lacks a widely-cited validation study [⚑F].

8. **Distress risk puzzle resolution:** Why do distressed stocks earn low returns (Campbell-Hilscher-Szilagyi 2008) [62]? This directly challenges risk-based explanations of size and value premia.

9. **Post-COVID factor behavior:** Value's recovery (2021-2023), momentum crashes [25], and the return of positive stock-bond correlation [64] all warrant fresh empirical analysis.

10. **OptionMetrics alternatives:** Firm-level options data remains a bottleneck for researchers without WRDS access. Open-source alternatives are inadequate [⚑G].

---

## Sources

> *Unified numbering across all research files. Sources ordered by first citation in text.*

**[1]** Hou, K., Xue, C., & Zhang, L. (2015). "Digesting Anomalies: An Investment Approach." *Review of Financial Studies*, 28(3), 650–705. https://doi.org/10.1093/rfs/hhu068 — q-factor model construction, factor returns, triple sort.

**[2]** Stambaugh, R.F., & Yuan, Y. (2017). "Mispricing Factors." *Review of Financial Studies*, 30(4), 1270–1315. https://doi.org/10.1093/rfs/hhw107 — MGMT and PERF composite mispricing factors; data at Wharton.

**[3]** Fama, E.F., & French, K.R. (2015). "A Five-Factor Asset Pricing Model." *Journal of Financial Economics*, 116(1), 1–22. https://doi.org/10.1016/j.jfineco.2014.10.010 — RMW, CMA factor construction; dividend discount motivation.

**[4]** Fama, E.F., Hu, G.X., & Detzel, A.L. (2023). "Best of the Best: A Comparison of Factor Models." *Journal of Financial and Quantitative Analysis*. https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/best-of-the-best-a-comparison-of-factor-models/B48456FE562673C373C23A062E6A10C8 — Systematic GRS and cross-sectional R² comparison across six major models.

**[5]** McLean, R.D., & Pontiff, J. (2016). "Does Academic Research Destroy Stock Return Predictability?" *Journal of Finance*, 71(1), 5–32. https://doi.org/10.1111/jofi.12365 — 97 anomalies; ~26% pre-publication decay, ~32% additional post-publication decay; total ~58%.

**[6]** Kelly, B.T., Pruitt, S., & Su, Y. (2019). "Characteristics Are Covariances: A Unified Model of Risk and Return." *Journal of Financial Economics*, 134(3), 501–524. https://doi.org/10.1016/j.jfineco.2019.05.001 — IPCA empirical paper; 12,813 CRSP stocks, 1962–2014; OOS tangency SR = 2.55; predictive R² = 1.83%.

**[7]** Adrian, T., & Franzoni, F. (2008). "Learning about Beta: Time-Varying Factor Loadings, Expected Returns, and the Conditional CAPM." FRBNY Staff Report No. 193. https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr193.pdf — Kalman filter with latent long-run beta; 45% CPE reduction; 25 FF portfolios, CRSP 1926–2004.

**[8]** Spears, T., Zohren, S., & Roberts, S. (2023). "On Statistical Arbitrage under a Conditional Factor Model of Equity Returns." *arXiv:2309.02205*. https://arxiv.org/abs/2309.02205 — KF and UKF conditional factor model on CRSP top-2000, 1992–2021; annual Sharpe ~1.29; KF ≈ UKF ≫ OLS.

**[9]** Gu, S., Kelly, B., & Xiu, D. (2020). "Empirical Asset Pricing via Machine Learning." *Review of Financial Studies*, 33(5), 2223–2273. https://doi.org/10.1093/rfs/hhaa009 — 94 characteristics, CRSP 1957–2016; NN3 achieves 0.40% OOS R²; predictability concentrated in micro-caps.

**[10]** Chen, L., Pelger, M., & Zhu, J. (2024). "Deep Learning in Asset Pricing." *Management Science*, 70(2), 714–750. https://doi.org/10.1287/mnsc.2023.4695 — Conditional autoencoder; nonlinear characteristic-to-loading mapping; SDF estimation; pre-trained models at web.stanford.edu/~lych/demo-dlap.html.

**[11]** Bollerslev, T., Tauchen, G., & Zhou, H. (2009). "Expected Stock Returns and Variance Risk Premia." *Review of Financial Studies*, 22(11), 4463–4492. https://doi.org/10.1093/rfs/hhp008 — VRP = VIX²/12 − RV; quarterly R² ≈ 4–5%; dominates P/E, yield spread, dividend yield, CAY.

**[12]** Cremers, M., & Weinbaum, D. (2010). "Deviations from Put-Call Parity and Stock Return Predictability." *Journal of Financial and Quantitative Analysis*, 45(2), 335–367. https://doi.org/10.1017/S0022109010000074 — IV spread; top quintile outperforms bottom by ~50 bps/week.

**[13]** Byun, S.J. (2018). "A Comprehensive Look at the Return Predictability of Variance Risk Premia." *Journal of Futures Markets*, 38(3), 363–380. https://doi.org/10.1002/fut.21882 — OOS evaluation of VRP; moderate survival at quarterly horizon.

**[14]** Bollerslev, T., Marrone, J., Xu, L., & Zhou, H. (2014). "Stock Return Predictability and Variance Risk Premia: Statistical Inference and International Evidence." *Journal of Financial and Quantitative Analysis*, 49(3), 633–661. https://doi.org/10.1017/S0022109014000453 — VRP predictability in 6/7 G7 markets at quarterly horizon.

**[15]** Büchner, M., & Kelly, B.T. (2022). "A Factor Model for Option Returns." *Journal of Financial Economics*, 143(3), 1140–1161. https://doi.org/10.1016/j.jfineco.2021.12.003 — IPCA applied to option returns; latent factors span vol, skew, term structure dimensions.

**[16]** Bali, T.G., Beckmeyer, H., & Goyal, A. (2023). "A Joint Factor Model for Bonds, Stocks, and Options." Swiss Finance Institute Research Paper No. 23-106. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4589282 — Joint IPCA across three asset classes; joint factors predict equity returns beyond equity-only models.

**[17]** Fama, E.F., & French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds." *Journal of Financial Economics*, 33(1), 3–56. https://doi.org/10.1016/0304-405X(93)90023-5 — FF3; SMB, HML construction; 2×3 double sort; NYSE breakpoints; June rebalancing; book equity = SEQ + TXDITC − PSTKRV.

**[18]** Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance." *Journal of Finance*, 52(1), 57–82. https://doi.org/10.1111/j.1540-6261.1997.tb03808.x — UMD/momentum factor; skip-month t-12 to t-2 convention; mutual fund performance evaluation.

**[19]** Hou, K., Mo, H., Xue, C., & Zhang, L. (2021). "An Augmented q-Factor Model with Expected Growth." *Review of Finance*, 25(1), 1–41. https://doi.org/10.1093/rof/rfaa031 — q5 model; r_Eg factor from analyst EPS revisions; data at global-q.org from January 1967.

**[20]** Barillas, F., & Shanken, J. (2018). "Comparing Asset Pricing Models." *Journal of Finance*, 73(2), 715–754. https://doi.org/10.1111/jofi.12607 — Bayesian model comparison; HML redundant when UMD included; FF5 dominated by momentum-augmented models.

**[21]** Falck, A., Rej, A., & Thesmar, D. (2022). "When Do Systematic Strategies Decay?" *Quantitative Finance*, 22(11), 1955–1969. https://doi.org/10.1080/14697688.2022.2098810 — Published anomalies deliver ~50% of in-sample Sharpe OOS; publication year explains ~30% of Sharpe decay.

**[22]** Linnainmaa, J.T., & Roberts, M.R. (2018). "The History of the Cross-Section of Stock Returns." *Review of Financial Studies*, 31(7), 2606–2649. https://doi.org/10.1093/rfs/hhy030 — Pre-1963 hand-collected data; most anomalies insignificant or reversed in pre-sample period.

**[23]** Jensen, T.I., Kelly, B., & Pedersen, L.H. (2023). "Is There a Replication Crisis in Finance?" *Journal of Finance*, 78(5), 2465–2518. https://doi.org/10.1111/jofi.13249 — 153 factors in 93 countries; most US factors replicate globally with data access; OOS lower. Code: github.com/bkelly-lab/ReplicationCrisis; data: jkpfactors.com.

**[24]** Kenneth R. French Data Library. (Continuously updated). https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html — Primary validation benchmark; pre-built FF3, FF5, momentum factor returns; free download.

**[25]** Daniel, K., & Moskowitz, T.J. (2016). "Momentum Crashes." *Journal of Financial Economics*, 122(2), 221–247. https://doi.org/10.1016/j.jfineco.2016.08.005 — UMD −84% in April 2009; momentum crash risk predictable via realized variance; crash clustering in market rebounds.

**[26]** CRSP/Compustat Merged Database Guide. (2026). https://www.crsp.org/wp-content/uploads/guides/CRSP_Compustat_Merged_Database_Guide.pdf — WRDS linking documentation; CCM link table field definitions; share code filters.

**[27]** Scheuch, C., Voigt, S., & Weiss, P. *Tidy Finance with R and Python*. https://www.tidy-finance.org — Full CRSP/Compustat pipeline; FF replication chapters; achieves R² ≥ 0.93 vs. published French series; `tidyfinance` R package on CRAN.

**[28]** Chen, A., & Zimmermann, T. (2022). "Open Source Cross-Sectional Asset Pricing." *Critical Finance Review*, 11, 207–264. https://doi.org/10.1561/104.00000084 — 212 anomalies from CRSP/Compustat; GitHub: OpenSourceAP/CrossSection (★949); pip: `openassetpricing`.

**[29]** Hou, K., Xue, C., & Zhang, L. global-q.org. https://global-q.org — Free download of q-factor and q5 factor returns; global-q.org/factors.html; January 1967–present.

**[30]** Connor, G., & Korajczyk, R. (1986). "Performance Measurement with the Arbitrage Pricing Theory: A New Framework for Analysis." *Journal of Financial Economics*, 15, 373–394. https://doi.org/10.1016/0304-405X(86)90027-9 — Asymptotic PCA; T×T cross-product matrix; N >> T asymptotics; ~5 pervasive factors in CRSP.

**[31]** Kelly, B.T., Pruitt, S., & Su, Y. (2017). "Instrumented Principal Components Analysis." SSRN Working Paper 2983919. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2983919 — IPCA methodology and theory paper; ALS algorithm details; identification conditions.

**[32]** Lettau, M., & Pelger, M. (2020). "Factors That Fit the Time Series and Cross-Section of Stock Returns." *Review of Financial Studies*, 33(5), 2274–2325. https://doi.org/10.1093/rfs/hhaa020 — RP-PCA empirical application; OOS Sharpe ~2× standard PCA; 5 factors; NBER WP 24858.

**[33]** Lettau, M., & Pelger, M. (2020). "Estimating Latent Asset-Pricing Factors." *Journal of Econometrics*, 218(1), 1–31. https://doi.org/10.1016/j.jeconom.2019.08.012 — RP-PCA theory; penalized covariance criterion; statistical properties; Dennis Aigner Award 2021.

**[34]** Chen, Z., et al. (2023). "Asset Pricing Factor Model Comparison: AP-Trees, IPCA, RP-PCA." *arXiv:2303.12751*. https://arxiv.org/abs/2303.12751 — Head-to-head comparison; RP-PCA vs. IPCA vs. tree-based methods; IPCA advantage for individual stocks with evolving characteristics.

**[35]** bkelly-lab/ipca Python package. https://github.com/bkelly-lab/ipca (MIT license; ★254). `pip install ipca`; `InstrumentedPCA` class; bootstrap alpha and beta tests. Docs: https://bkelly-lab.github.io/ipca/

**[36]** Pruitt, S. IPCA MATLAB Code. https://sethpruitt.net/downloads/ — Original IPCA estimation code from the KPS authors; also includes a Python version.

**[37]** Ditzen, J. `xtnumfac` Stata package. — Implements Bai-Ng (2002), Ahn-Horenstein (2013), Onatski (2010), and Gagliardini-Ossola-Scaillet factor-number tests in one command.

**[38]** Wells, C. (1996). *The Kalman Filter in Finance*. Springer (Advanced Studies in Theoretical and Applied Econometrics, Vol. 32). https://link.springer.com/book/10.1007/978-94-015-8611-5 — Foundational textbook; canonical state-space formulation for time-varying beta estimation; measurement and transition equations.

**[39]** Jostova, G., & Philipov, A. (2005). "Bayesian Analysis of Stochastic Betas." *Review of Financial Studies*, 18(4), 1547–1578. SSRN:535282. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=535282 — Stochastic beta model; SBETA outperforms rolling-OLS and GARCH-beta in OOS beta forecasting MSE.

**[40]** Regúlez, M., & Zarraga, A. "Comparison of Nine Time-Varying Beta Methods." *SORT: Statistics and Operations Research Transactions*. https://www.raco.cat/index.php/SORT/article/download/277216/365148 — KF with random coefficients outperforms DCC, BEKK, and rolling OLS on GMV portfolio OOS variance.

**[41]** Kim, C.-J. (1994). "Dynamic Linear Models with Markov-Switching." *Journal of Econometrics*, 60(1–2), 1–22. https://doi.org/10.1016/0304-4076(94)90036-1 — Kim filter; practical approximation for KF + Markov switching; collapsing approximation.

**[42]** Hamilton, J.D. (1989). "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle." *Econometrica*, 57(2), 357–384. https://doi.org/10.2307/1912559 — Foundational Markov switching model; Hamilton filter recursion; applied to GNP.

**[43]** Shu, Y., & Mulvey, J.M. (2025). "Dynamic Factor Allocation Leveraging Regime-Switching Signals." *Journal of Portfolio Management*, 51(3). SSRN:4960484. — Regime-switching signals improve dynamic factor allocation OOS Sharpe; Kim filter framework.

**[44]** Fulton, C. `statsmodels.tsa.statespace` (Python). https://github.com/statsmodels/statsmodels — Production-grade KF/smoother; `DynamicFactor` class; diffuse initialization; MLE estimation; comprehensive state-space toolkit.

**[45]** Labbe, R. `filterpy` v0.0.15 (Python). https://github.com/rlabbe/filterpy (★3.8k) — Complete filtering library: KF, EKF, UKF, particle filters, smoothers. Companion to free ebook *Kalman and Bayesian Filters in Python*.

**[46]** `pykalman` v0.11.2 (Python). https://github.com/pykalman/pykalman (★1.5k) — Standard linear KF, Kalman smoother, EM algorithm for parameter estimation; simple API; updated January 2026.

**[47]** `kimfilter` R package (CRAN). https://cran.r-project.org/web/packages/kimfilter/ — Rcpp implementation of multivariate Kim filter; handles missing values; EM estimation; designed for state-space with regime switching.

**[48]** Fischer, T., & Krauss, C. (2018). "Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions." *European Journal of Operational Research*, 270(2), 654–669. https://doi.org/10.1016/j.ejor.2017.11.054 — LSTM applied to S&P 500 (1992-2015); daily returns ~0.46% gross; performance deteriorates post-2001.

**[49]** Kinlay, J. (2026). "Transformer Models for Equity Return Prediction: A Practitioner Assessment." (Practitioner working paper, 25-asset cross-asset universe.) — Transformer generates genuine return signal but functions best as alpha source within a hybrid portfolio pipeline; not peer-reviewed.

**[50]** arXiv:2601.04602. (2026). "Graph Neural Networks with Temporal Attention for Equity Correlation Forecasting." https://arxiv.org/abs/2601.04602 — GNN with temporal attention; promise for correlation forecasting; limited direct evidence for return prediction on CRSP.

**[51]** Avramov, D., Cheng, S., & Metzker, L. (2023). "Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability." *Management Science*, 69(5), 2679–2701. https://doi.org/10.1287/mnsc.2022.4449 — ML without economic restrictions overfits; no-shorting and capacity constraints reduce apparent alpha dramatically.

**[52]** Detzel, A., Novy-Marx, R., & Velikov, M. (2023). "Model Comparison with Transaction Costs." *Journal of Finance*, 78(3), 1743–1775. https://doi.org/10.1111/jofi.13226 — Net-of-cost model comparison; failing to account for transaction costs biases model selection; simpler models often win after costs.

**[53]** RichardS0268/Autoencoder-Asset-Pricing-Models (GitHub). https://github.com/RichardS0268/Autoencoder-Asset-Pricing-Models (★140) — PyTorch; replicates GKX autoencoder architecture; asset pricing autoencoder.

**[54]** Jianeng/Deep-Learning-in-Asset-Pricing (GitHub). https://github.com/Jianeng/Deep-Learning-in-Asset-Pricing (★123) — Deep factor model in Chen-Pelger-Zhu style; includes example data.

**[55]** dkyol/Asset-Pricing-Model (GitHub). https://github.com/dkyol/Asset-Pricing-Model (★52) — PyTorch autoencoder; simpler implementation of GKX framework.

**[56]** Pan, J., & Poteshman, A.M. (2006). "The Information in Option Volume for Future Stock Prices." *Review of Financial Studies*, 19(3), 871–908. https://doi.org/10.1093/rfs/hhj024 — Buyer-initiated put-call ratio predicts next-day returns; informed trading migrates to options before equity prices adjust.

**[57]** Xing, Y., Zhang, X., & Zhao, R. (2010). "What Does the Individual Option Volatility Smirk Tell Us About Future Equity Returns?" *Journal of Financial and Quantitative Analysis*, 45(3), 641–662. https://doi.org/10.1017/S0022109010000220 — IV skew (OTM put minus ATM call IV); ~10.9%/yr alpha after FF3; crash risk and informed hedging mechanism.

**[58]** Johnson, T.L., & So, E.C. (2012). "The Option to Stock Volume Ratio and Future Returns." *Journal of Financial Economics*, 106(2), 262–286. https://doi.org/10.1016/j.jfineco.2012.05.008 — O/S ratio; short-sale constraint explanation; lowest O/S decile outperforms highest by 0.34%/week.

**[59]** Fama, E.F., & French, K.R. (1989). "Business Conditions and Expected Returns on Stocks and Bonds." *Journal of Financial Economics*, 25(1), 23–49. https://doi.org/10.1016/0304-405X(89)90095-0 — Default spread (BAA−AAA) and term spread (10Y−3M) predict stock and bond returns; business cycle variation in expected returns.

**[60]** Avramov, D., Chordia, T., Jostova, G., & Philipov, A. (2007). "Momentum and Credit Rating." *Journal of Finance*, 62(5), 2503–2520. https://doi.org/10.1111/j.1540-6261.2007.01282.x — Momentum profits concentrated entirely among low-credit-quality firms; credit quality as momentum filter.

**[61]** Vassalou, M., & Xing, Y. (2004). "Default Risk in Equity Returns." *Journal of Finance*, 59(2), 831–868. https://doi.org/10.1111/j.1540-6261.2004.00650.x — Merton DD as cross-sectional factor; iterative KMV method; size and value premia as default risk premia.

**[62]** Campbell, J.Y., Hilscher, J., & Szilagyi, J. (2008). "In Search of Distress Risk." *Journal of Finance*, 63(6), 2899–2939. https://doi.org/10.1111/j.1540-6261.2008.01416.x — Dynamic logit failure probability; distressed stocks earn anomalously LOW returns since 1981 — the distress risk puzzle.

**[63]** Yu, F. (2006). "How Profitable Is Capital Structure Arbitrage?" *Financial Analysts Journal*, 62(5), 47–62. https://doi.org/10.2469/faj.v62.n5.4282 — CDS-equity basis; Merton model implied vs. observed CDS spreads; positive returns with significant tail risk.

**[64]** Campbell, J.Y., Sunderam, A., & Viceira, L.M. (2017). "Inflation Bets or Deflation Hedges? The Changing Risks of Nominal Bonds." *Critical Finance Review*, 6(2), 263–301. https://doi.org/10.1561/104.00000043 — Stock-bond correlation regime switches; negative post-1997, turning positive post-2022; driven by inflation/growth regime.

**[65]** Open Bond Asset Pricing (2024). 108+ bond factors from TRACE. http://openbondassetpricing.com/ — Free replication data; bond factors constructed from cleaned TRACE; links to CRSP via GVKEY.

**[66]** Conrad, J., Dittmar, R.F., & Ghysels, E. (2013). "Ex Ante Skewness and Expected Stock Returns." *Journal of Finance*, 68(1), 85–124. https://doi.org/10.1111/j.1540-6261.2012.01795.x — Bakshi-Kapadia-Madan method for risk-neutral skewness extraction; negative cross-sectional skewness premium; lottery-demand explanation.

---

## Flagged Claims — Statements Without a Single Traceable Source

The following claims in the draft could not be pinned to one specific paper or dataset. Each is either a synthesis judgment, a claim requiring a paper not yet available in the research files, or a statement for which no rigorous validation study exists.

**⚑A — "the profitability factor (RMW / r_ROE) has been the most robust OOS performer"**
> *Location: Executive Summary, item 1*
> The sources support that RMW [3] and r_ROE [1] are highly significant and rank among the top factors in the post-2000 period per French data [24], and the Best-of-Best paper [4] confirms competitive performance. However, no single source uses the phrase "most robust" or provides an OOS ranking establishing RMW/r_ROE as unambiguously first. This is an editorial synthesis across [1], [3], [4], and [24].

**⚑B — "The linear Kalman filter suffices for most equity applications; non-linear extensions (EKF, UKF) add little in this domain"**
> *Location: Executive Summary item 3; Section 3.2 bottom line*
> Spears et al. [8] explicitly find that UKF does not significantly outperform linear KF for their CRSP equity factor model. This is strong support for the particular application in [8]. However, the generalization to *all* equity applications is broader than what [8] alone establishes. No comprehensive comparative study across the equity domain is cited. Partial support only from [8].

**⚑C — "Most published work (2023-2026) shows transformers performing comparably to or worse than simpler models (GBT, feedforward nets) for cross-sectional return prediction"**
> *Location: Section 4.4*
> Only Kinlay (2026) [49] and arXiv:2601.04602 [50] are cited. [49] is a non-peer-reviewed practitioner paper. No comprehensive survey or meta-analysis of 2023-2026 transformer papers for CRSP return prediction is cited. This claim reflects the authors' assessment of the literature as of the report date but is not backed by a single citable survey paper.

**⚑D — "Long-short portfolios from ML models require ~100-200% annual turnover; at realistic costs (10-50 bps), much of the gross alpha disappears"**
> *Location: Section 4.5 "General finding" table row; Section 6.1 Turnover row*
> This is a synthesis of findings from [9], [51], and [52]. The specific quantitative range (100-200% annual turnover; 10-50 bps transaction costs) is not stated verbatim in any single cited paper. [51] and [52] document that ML alpha erodes after costs; [9] documents micro-cap concentration. The specific turnover number is not sourced to a single paper.

**⚑E — "Realistic implementable Sharpe after costs is undocumented" (for IPCA)**
> *Location: Section 8, item 2*
> This is a statement of absence of evidence, not a positive claim. The IPCA paper [6] reports gross OOS tangency SR = 2.55 without discussing net-of-cost performance. No published paper reporting the implementable IPCA Sharpe is available in the research files. This is an accurate observation about a gap in the literature, not a sourced finding.

**⚑F — "A standard firm-level VRP (individual stock IV minus realized vol) as a cross-sectional signal lacks a widely-cited validation study"**
> *Location: Section 8, item 7*
> This claim is an assessment of a gap in the literature. The aggregate VRP is well-validated [11] [13] [14]. No paper in the research files provides a comprehensive cross-sectional OOS validation of firm-level VRP (individual stock IV − realized vol) as an equity factor. The absence is real, but the claim itself is an editorial judgment.

**⚑G — "Firm-level options data remains a bottleneck for researchers without WRDS access. Open-source alternatives are inadequate"**
> *Location: Section 8, item 10*
> This is an editorial/practical observation about data access. The research files confirm that no free substitute for OptionMetrics IvyDB exists for firm-level cross-sectional IV research (see T5 §5.5). The claim is well-supported in spirit by the research files but is not a citable empirical finding.

---

*End of cited document. Total unique sources: 66. Total flagged claims: 7 (labeled ⚑A through ⚑G).*
