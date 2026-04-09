# Time Series and Factor Models in Equity Trading: A Practitioner's Research Survey

## Executive Summary

This report surveys five families of models for equity return prediction and factor construction, evaluated through the lens of out-of-sample (OOS) performance and replicability using CRSP data. The families span fundamental factor models (Fama-French, q-factor), statistical latent-factor models (PCA, IPCA), Kalman filter / state-space models, neural network approaches (LSTM, autoencoders, transformers), and cross-asset information factors (options-implied, credit, term structure signals).

**Key findings:**

1. **Fundamental factor models** remain the workhorse of academic and institutional finance. The q-factor model (Hou-Xue-Zhang) and Stambaugh-Yuan mispricing factors outperform Fama-French 5 in spanning tests. However, post-publication factor decay averages ~58% (McLean-Pontiff 2016), and the profitability factor (RMW / r_ROE) has been the most robust OOS performer.

2. **IPCA** (Kelly, Pruitt & Su 2019) is the standout statistical method, achieving OOS tangency Sharpe ratios of ~2.55 versus ~1.37 for FF5+momentum, using only 4 latent factors with 36 firm characteristics as instruments. It dominates both standard PCA and pre-specified factor models on predictive R².

3. **Kalman filters** provide meaningful improvements over rolling-window OLS for time-varying beta estimation (45% reduction in pricing error per Adrian & Franzoni 2008), but the gains for portfolio performance are modest (~30 bps Sharpe improvement). The linear Kalman filter suffices for most equity applications; non-linear extensions (EKF, UKF) add little in this domain.

4. **Neural networks** (Gu-Kelly-Xiu 2020) show that deep learning outperforms linear models on OOS R² for equity return prediction, with NN3 (3-layer feedforward) achieving the best results. However, gains are concentrated in micro-cap stocks and erode substantially after transaction costs. The conditional autoencoder (Chen-Pelger-Zhu 2024) offers a principled bridge between deep learning and factor model structure.

5. **Cross-asset factors** — particularly the variance risk premium (Bollerslev-Tauchen-Zhou 2009) at the aggregate level and firm-level implied volatility spread (Cremers-Weinbaum 2010) — provide information orthogonal to equity-only signals. The VRP achieves ~4-5% quarterly R² for market timing in-sample, with moderate OOS survival. Integration of options signals as IPCA instruments is a promising frontier.

---

## 1. Fundamental Factor Models

### 1.1 Model Landscape

The canonical fundamental factor models differ in their economic motivation, construction, and empirical performance:

| Model | Factors | Economic Basis | Key Innovation |
|---|---|---|---|
| **Fama-French 3** (1993) | MKT, SMB, HML | Size and value premia | 2×3 independent double sorts; NYSE breakpoints |
| **Carhart 4** (1997) | FF3 + UMD | Momentum persistence | Skip-month convention (t-12 to t-2) |
| **Fama-French 5** (2015) | FF3 + RMW, CMA | Dividend discount model | Operating profitability and investment factors |
| **q-factor** (Hou-Xue-Zhang 2015) | MKT, r_ME, r_{I/A}, r_ROE | Investment-based CAPM | Triple 2×3×3 sort; quarterly ROE via RDQ |
| **q5** (Hou-Mo-Xue-Zhang 2021) | q-factor + r_Eg | Expected growth | Analyst EPS forecast revisions |
| **Stambaugh-Yuan 4** (2017) | MKT, SMB, MGMT, PERF | Mispricing / limits to arbitrage | 11-anomaly composite scores |

### 1.2 Head-to-Head Comparison

The "Best of the Best" comparison (Fama, Hu & Detzel 2023, JFQA) provides the most systematic evaluation:

- **Time-series GRS tests:** Stambaugh-Yuan 4 wins overall, followed by q-factor, then FF5
- **Cross-sectional R²:** Near-tie among q-factor, FF5, and SY4
- **Critical insight:** All models that exclude momentum are dominated by momentum-augmented variants (Barillas-Shanken 2018); HML becomes redundant when momentum is included

### 1.3 Post-Publication Decay

Factor premia are not static. The empirical evidence on decay is sobering:

| Study | Finding |
|---|---|
| McLean-Pontiff (2016, JF) | 97 anomalies: ~26% decay from in-sample to OOS; additional ~32% post-publication. Total: ~58% |
| Falck-Rej-Thesmar (2021, CFM) | Published anomalies deliver ~50% of in-sample Sharpe OOS |
| Linnainmaa-Roberts (2018, RFS) | Most anomalies are insignificant in pre-1963 data |
| Jensen-Kelly-Pedersen (2023, JF) | No replication "crisis" — most US factors replicate globally, but OOS magnitudes are smaller |

**Approximate post-2000 long-short Sharpe ratios** (from Ken French data library):

| Factor | Post-2000 Sharpe | Notes |
|---|---|---|
| r_ROE (q-factor) | 0.45–0.55 | Most robust |
| RMW (FF5) | 0.40–0.50 | Similar to r_ROE |
| UMD (momentum) | 0.30–0.45 | Crash-adjusted; −84% in April 2009 |
| r_{I/A} (q-factor) | 0.35–0.45 | Stable |
| CMA (FF5) | 0.25–0.35 | Modest |
| HML (FF5) | 0.10–0.20 | Severely weakened 2017-2020 |
| SMB (FF5) | 0.10–0.15 | Weak |

### 1.4 CRSP/Compustat Replication Pipeline

The standard data pipeline for fundamental factor construction:

1. **CRSP Monthly Stock File** (`crsp.msf`): returns, prices, shares outstanding. Filter: `shrcd IN (10,11)`, `exchcd IN (1,2,3)`
2. **Compustat Annual** (`comp.funda`): total assets, book equity, operating profitability, investment. Filter: `indfmt='INDL'`, `datafmt='STD'`, `popsrc='D'`, `consol='C'`
3. **CCM Link** (`crsp.ccmxpf_linktable`): `linktype IN ('LC','LU')`, `linkprim IN ('P','C')`
4. **Book equity construction:** `BE = SEQ + TXDITC - PSTKRV` (with fallback cascade for missing fields)
5. **NYSE breakpoints only** for all sorts — critical detail that many replications miss
6. **Timing:** June rebalancing with 6-month lag for annual accounting data; quarterly for q-factor ROE using `RDQ` announcement dates
7. **Validation:** Compare to Ken French data library; target R² ≥ 0.96 vs. published series

**Common pitfalls:** Delisting return bias, January effect concentration, micro-cap contamination, CRSP-Compustat merge artifacts with multiple GVKEYs per PERMNO.

### 1.5 Open-Source Code

| Resource | Type | Notes |
|---|---|---|
| [OpenSourceAP/CrossSection](https://github.com/OpenSourceAP/CrossSection) (★949) | Python/Stata/R | 212 anomalies from Chen-Zimmermann (2022) |
| [bkelly-lab/jkp-data](https://github.com/bkelly-lab/jkp-data) | Python | 153 global factors from Jensen-Kelly-Pedersen |
| [Tidy Finance](https://tidy-finance.org) | R + Python | Full CRSP pipeline with FF replication chapters |
| [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | CSV | Pre-built factor returns (free) |
| [global-q.org](https://global-q.org) | CSV | q-factor and q5 factor returns (free) |

---

## 2. Statistical Latent-Factor Models

### 2.1 From PCA to IPCA

Standard PCA on equity returns (Connor-Korajczyk 1986) extracts latent factors by decomposing the T×T cross-product matrix $\hat{M} = \frac{1}{N} R R'$, exploiting N >> T asymptotics. It identifies ~5 pervasive factors but has a fundamental limitation: PCA maximizes explained **variance**, not cross-sectional **return predictability**. This means PCA factors can have negative predictive R² — they capture risk but not expected returns.

### 2.2 IPCA: Instrumented PCA (Kelly, Pruitt & Su 2019)

IPCA addresses this by parameterizing factor loadings as linear functions of firm characteristics:

$$r_{i,t+1} = z_{i,t}' \Gamma_\beta f_{t+1} + \varepsilon_{i,t+1}$$

where $z_{i,t}$ is a vector of 36 firm characteristics (size, B/M, momentum, profitability, etc.), $\Gamma_\beta$ maps characteristics to loadings, and $f_{t+1}$ are latent factors. Estimation proceeds by Alternating Least Squares (ALS), equivalent to PCA on characteristic-managed portfolio returns $x_{t+1} = Z_t' r_{t+1}$.

**Key empirical results** (CRSP, 12,813 stocks, 1962-2014):

| Model | Total R² | Predictive R² | OOS Tangency SR |
|---|---|---|---|
| IPCA K=4 (restricted) | 19.4% | **1.83%** | **2.55** |
| PCA K=4 (static) | 29.0% | < 0% | 0.5–0.7 |
| FF5 (static betas) | 21.9% | 0.29% | — |
| FF5 + Momentum | — | — | 1.37 |

The predictive R² gap is dramatic: IPCA's 1.83% vs. FF5's 0.29% means IPCA captures ~6× more cross-sectional return differentiation. Only 8 of 36 characteristics are individually significant at 5%, suggesting substantial redundancy in the anomaly zoo.

### 2.3 RP-PCA: Risk-Premium PCA (Lettau & Pelger 2020)

RP-PCA modifies the PCA objective to penalize pricing errors:

$$\hat{F}^{\text{RP-PCA}} = \arg\max_F \; \text{tr}(F' \hat{\Sigma}_R F) + \rho \cdot \text{tr}(F' \hat{\mu}\hat{\mu}' F)$$

This upweights eigenvectors aligned with high-Sharpe-ratio directions. On portfolio test assets, RP-PCA achieves OOS Sharpe ratios ~2× standard PCA with 5 factors. RP-PCA excels on fixed portfolios; IPCA has the advantage for individual stocks with evolving characteristics.

### 2.4 Code and Implementation

| Resource | Language | Notes |
|---|---|---|
| [`bkelly-lab/ipca`](https://github.com/bkelly-lab/ipca) (★254) | Python | Official Kelly lab package; `pip install ipca`; supports elastic-net regularization |
| [Seth Pruitt's page](https://sethpruitt.net/downloads/) | MATLAB | Original IPCA code |
| Stata `xtnumfac` | Stata | Bai-Ng, Onatski, Ahn-Horenstein factor-number tests |
| RP-PCA | — | **No public code available**; requires custom penalized eigendecomposition |

**CRSP implementation notes:** IPCA uses 36 characteristics as instruments, expanded to L=73 via means and deviations, cross-sectionally rank-standardized to [-0.5, +0.5]. The managed-portfolio interpretation bypasses missing-data issues in unbalanced panels.

---

## 3. Kalman Filter and State-Space Models

### 3.1 The State-Space Framework for Time-Varying Betas

The standard formulation models factor loadings as latent states:

**Measurement:** $r_{i,t} = \alpha_i + \beta_{i,t} f_t + \varepsilon_{i,t}$, $\quad \varepsilon_{i,t} \sim \mathcal{N}(0, \sigma^2_\varepsilon)$

**State (random walk):** $\beta_{i,t} = \beta_{i,t-1} + \eta_{i,t}$, $\quad \eta_{i,t} \sim \mathcal{N}(0, \sigma^2_\eta)$

Or **mean-reverting:** $\beta_{i,t} = (1-F)B + F\beta_{i,t-1} + \eta_{i,t}$

The Kalman filter provides the optimal recursive estimator, outperforming rolling-window OLS by: (1) exponentially downweighting older observations (vs. flat kernel), (2) imposing mean-reversion structure, and (3) providing uncertainty quantification.

### 3.2 Key Empirical Results

| Study | Method | Key Finding | OOS Improvement |
|---|---|---|---|
| Adrian & Franzoni (2008) | KF with latent long-run beta | 45% reduction in Composite Pricing Error vs. unconditional CAPM | Yes — model not rejected where static CAPM is |
| Jostova & Philipov (2005) | Bayesian stochastic beta | SBETA outperforms rolling-OLS and GARCH-beta in beta forecasting | Yes — lower forecast MSE |
| Spears, Zohren & Roberts (2023) | KF conditional factor model | Annual Sharpe ~1.29 over 29 years on CRSP top-2000 | Yes — ~30 bps Sharpe improvement vs. OLS |
| SORT comparative study | 9 methods compared | KF with random coefficients outperforms DCC, BEKK, rolling OLS | Yes — lower GMV portfolio variance |

**Bottom line:** The linear Kalman filter consistently outperforms rolling-window OLS for beta estimation. The improvement is most pronounced for pricing tests (45-75% CPE reduction) and more modest for portfolio returns (~30 bps Sharpe). Non-linear extensions (EKF, UKF) add negligible value for typical equity factor models — the observation equation $r_t = \beta_t f_t + \varepsilon_t$ is linear when factors are observed.

### 3.3 Regime-Switching Models

The Kim filter (Kim 1994) combines Kalman filtering with Hamilton (1989) Markov switching, enabling discrete regime identification alongside continuous state evolution. Applications include:

- **Bull/bear market identification** with regime-dependent factor risk premia
- **Dynamic factor allocation** using regime-switching signals (Shu & Mulvey 2025, JPM)
- **Momentum crash prediction** — momentum crashes cluster in market rebounds after large drawdowns

### 3.4 Practical Implementation for CRSP

**Recommended approach:** Stock-by-stock filtering (embarrassingly parallel; each filter has state dimension 1-5). For a 5-factor model on 5,000 stocks, computation is trivial with parallelization.

| Library | Language | Best For |
|---|---|---|
| `statsmodels.tsa.statespace` | Python | Production-grade KF/smoother; `DynamicFactor` class for DFMs |
| `filterpy` (★3.8k) | Python | Full suite: KF, EKF, UKF, particle filters |
| `pykalman` | Python | Simple linear KF with EM parameter learning |
| `kimfilter` (CRAN) | R | Multivariate Kim filter for regime-switching |

---

## 4. Neural Network Models

### 4.1 The Benchmark: Gu, Kelly & Xiu (2020, RFS)

This foundational paper provides a horse race across machine learning methods for cross-sectional equity return prediction using 94 firm characteristics on the full CRSP universe (1957-2016).

**OOS monthly predictive R² (individual stocks):**

| Method | OOS R² | Relative to OLS |
|---|---|---|
| OLS (all 94 chars) | 0.02% | Baseline |
| Elastic Net | 0.11% | 5.5× |
| Random Forest | 0.17% | 8.5× |
| Gradient Boosted Trees | 0.21% | 10.5× |
| **NN3 (3-layer feedforward)** | **0.40%** | **20×** |
| NN5 (5-layer) | 0.36% | 18× |

The 3-layer neural network dominates. Key findings:

- **Most important characteristics:** Prior 1-month return (short-term reversal), momentum, market cap, and liquidity measures dominate variable importance
- **Nonlinearity matters:** The gain from neural nets over elastic net is primarily from capturing interaction effects between characteristics, not from single-variable nonlinearity
- **Size effect:** Most of the predictive R² is concentrated in micro-cap stocks (bottom NYSE size quintile). For large-cap stocks, predictability drops substantially

**Economic significance:** Long-short decile portfolios based on NN predictions earn monthly returns of ~2% (before costs). However, these portfolios require heavy trading in illiquid small stocks.

### 4.2 LSTM Networks: Fischer & Krauss (2018, EJOR)

Applied LSTM to S&P 500 constituent stocks using lagged returns as inputs (1992-2015). The LSTM strategy generates daily returns of ~0.46% (before costs) by going long stocks predicted to outperform the cross-sectional median and shorting those predicted to underperform.

**Key caveats:**
- Returns are gross of transaction costs; at estimated ~10 bps round-trip for S&P 500 stocks, profitability persists but is reduced
- Performance deteriorates sharply after 2001, consistent with increasing market efficiency
- The signal has significant alpha relative to Fama-French factors only in the earlier sub-period

### 4.3 Conditional Autoencoders: Chen, Pelger & Zhu (2024, Management Science)

The conditional autoencoder is the most principled bridge between deep learning and asset pricing theory. The model parameterizes the Stochastic Discount Factor (SDF) using neural networks while maintaining the no-arbitrage structure:

$$r_{i,t+1} = \beta_{i,t}(z_{i,t}; \theta) \cdot f_{t+1} + \varepsilon_{i,t+1}$$

where $\beta_{i,t}(\cdot)$ is a neural network mapping from firm characteristics $z_{i,t}$ to factor loadings. This generalizes IPCA by allowing nonlinear characteristic-to-loading mappings.

**Key results:**
- The conditional autoencoder achieves higher OOS Sharpe ratios than IPCA by capturing nonlinear interactions between characteristics
- The model identifies 3-5 latent factors with interpretable economic content (market, value, momentum-like)
- Code and pre-trained models available at [web.stanford.edu/~lych/demo-dlap.html](https://web.stanford.edu/~lych/demo-dlap.html)

### 4.4 Transformers for Equity Returns

Transformer architectures applied to equity time series are an active area but with **limited validated evidence**:

- Most published work (2023-2026) shows transformers performing comparably to or worse than simpler models (GBT, feedforward nets) for cross-sectional return prediction
- A practitioner study (Kinlay 2026) on a 25-asset cross-asset universe found: "while the Transformer generates a genuine return signal, it functions best as an alpha source within a traditional portfolio construction pipeline" — i.e., transformers as one signal among many, not standalone
- Graph neural networks with temporal attention (arxiv:2601.04602) show promise for forecasting equity correlations rather than returns directly
- **Inference:** Transformers have not yet demonstrated clear superiority over GBT/NN3 for cross-sectional equity return prediction on CRSP data. Their advantage may lie in multi-asset or correlation-forecasting tasks

### 4.5 The Transaction Cost Problem

This is the critical challenge for all neural network approaches:

| Study | Finding |
|---|---|
| Gu-Kelly-Xiu (2020) | Most predictive R² is in micro-caps; large-cap R² is much lower |
| Avramov, Cheng & Metzker (2023, Management Science) | ML models without economic restrictions overfit; imposing no-shorting and capacity constraints reduces apparent alpha dramatically |
| Detzel, Novy-Marx & Velikov (2023, JF) | Failing to account for transaction costs biases model comparison; net-of-cost, simpler models often win |
| General finding | Long-short portfolios from ML models require ~100-200% annual turnover; at realistic costs (10-50 bps), much of the gross alpha disappears |

**Practical implication:** Neural network models are most useful as signal generators within capacity-aware portfolio construction frameworks, not as standalone trading strategies.

### 4.6 Open-Source Code

| Repository | Architecture | Stars | Notes |
|---|---|---|---|
| [Tidy Finance GKX replication](https://tidy-finance.org/blog/gu-kelly-xiu-replication/) | FF-NN, Trees, EN | — | Full R replication guide |
| [RichardS0268/Autoencoder-Asset-Pricing-Models](https://github.com/RichardS0268/Autoencoder-Asset-Pricing-Models) | Autoencoder | ★140 | PyTorch; replicates GKX autoencoder architecture |
| [Jianeng/Deep-Learning-in-Asset-Pricing](https://github.com/Jianeng/Deep-Learning-in-Asset-Pricing) | Deep factor model | ★123 | Chen-Pelger-Zhu style; includes example data |
| [dkyol/Asset-Pricing-Model](https://github.com/dkyol/Asset-Pricing-Model) | Autoencoder | ★52 | PyTorch; simpler implementation |
| [Chen-Pelger-Zhu models](https://web.stanford.edu/~lych/demo-dlap.html) | Conditional AE | — | Official pre-trained SDF and beta models |

**CRSP implementation:** Standard pipeline uses 94 characteristics from GKX (or 153 from JKP), with expanding-window training, purged cross-validation to prevent look-ahead leakage, and value-weighted portfolio formation with NYSE breakpoints.

---

## 5. Cross-Asset Information Factors

### 5.1 Options-Implied Signals

#### Variance Risk Premium (VRP)

The VRP (Bollerslev, Tauchen & Zhou 2009) — defined as $\text{VRP}_t = \text{VIX}^2_t/12 - \text{RV}_t$ — is the strongest cross-asset equity predictor at the aggregate level. It captures investors' overpayment for variance insurance.

**In-sample quarterly R² ≈ 4-5%** for aggregate market returns, dominating the P/E ratio, default spread, dividend yield, and CAY. The VRP has moderate OOS survival (Byun 2018) and has been validated internationally (Bollerslev et al. 2015 — significant in 6/7 G7 markets).

**Data:** VIX from FRED (`VIXCLS`, free, 1990–present); realized variance from high-frequency data (Oxford-Man Institute or WRDS TAQ).

#### Firm-Level Implied Volatility Spread

Cremers & Weinbaum (2010): stocks with positive IV spread (calls more expensive than puts) outperform bottom quintile by **~50 bps per week**. The mechanism is informed trading migrating to options markets before equity prices adjust.

#### Implied Volatility Skew

Xing, Zhang & Zhao (2010): steep negative smirk (expensive OTM puts) predicts lower subsequent returns. Long-short alpha of **~10.9% per year** after FF3 adjustment. Reflects informed investors hedging against crash risk.

#### OOS Evidence Ranking for Options Signals

| Signal | OOS Quality | Horizon | Turnover |
|---|---|---|---|
| Variance Risk Premium (aggregate) | ★★★★★ | Quarterly | Low |
| IV Spread (firm-level) | ★★★★☆ | Weekly | High |
| IV Skew / Smirk | ★★★★☆ | Quarterly | Moderate |
| O/S Ratio (Johnson & So 2012) | ★★★☆☆ | Weekly | High |
| RN Skewness | ★★☆☆☆ | Monthly | Moderate |

### 5.2 Credit and Bond Signals

- **Corporate bond spreads** (Fama-French 1989): default spread (BAA−AAA) predicts equity returns, capturing business cycle variation. Weak OOS as standalone but useful as conditioning variable.
- **Momentum × credit rating** (Avramov et al. 2007): momentum profits concentrate almost entirely among low-credit-quality firms — credit quality acts as a filter for equity momentum.
- **Distance-to-default** (Vassalou & Xing 2004): Merton DD as cross-sectional factor. But **the distress risk puzzle** (Campbell, Hilscher & Szilagyi 2008) shows that distressed stocks earn anomalously LOW returns since 1981 — the opposite of risk-based predictions.
- **CDS-equity basis:** Capital structure arbitrage trading the gap between CDS-implied and observed equity values (Yu 2006). Positive returns but with significant tail risk.

### 5.3 Term Structure Signals

- **Term spread** (10Y−3M Treasury): positive slope predicts higher equity returns, reflecting business cycle dynamics
- **Stock-bond correlation regimes** (Campbell, Sunderam & Viceira 2017): correlation switches sign based on inflation/growth regime — negative post-1997, turning positive again post-2022
- Best used as **conditioning variables** for factor timing rather than standalone predictors

### 5.4 Integration with Factor Frameworks

The frontier of cross-asset factor research involves integrating options and credit signals into the IPCA/ML frameworks:

- **Büchner & Kelly (2022, JFE):** IPCA applied to option returns; latent factors span volatility, term structure, and skewness dimensions that also predict equity returns
- **Bali, Beckmeyer & Goyal (2023):** Joint IPCA across bonds, stocks, and options simultaneously — joint factors contain information about future equity returns not captured by equity-only models
- **In neural network models:** IV spread, IV skew, CDS spread change, and Merton DD serve as additional input features orthogonal to equity characteristics

### 5.5 Data Sources for Cross-Asset Integration

| Source | Content | Access | CRSP Linkage |
|---|---|---|---|
| OptionMetrics IvyDB (WRDS) | Firm-level IV, skew, volume | Subscription | OCLINK macro (SECID→PERMNO) |
| TRACE Enhanced (WRDS) | Corporate bond transactions | Subscription | CUSIP9→GVKEY→PERMNO |
| Markit CDS (WRDS) | CDS spreads, ~3,000 entities | Subscription | RedCode→GVKEY→PERMNO |
| FRED | VIX, Treasury yields, spreads | Free | Aggregate (by date) |
| CBOE | VIX history, SKEW index | Free | Aggregate |
| [openbondassetpricing.com](http://openbondassetpricing.com) | 108+ bond factors from TRACE | Free | Via GVKEY |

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
| **OOS Sharpe (L/S)** | 0.3–0.6 (individual factors) | ~2.55 (tangency, 4 factors) | Modest improvement (~+0.3 vs OLS) | ~0.4 R² but costs erode alpha | VRP: ~4-5% quarterly R² (timing) |
| **Turnover** | Low (annual/monthly rebal) | Moderate | Low | High (100-200%/yr) | Signal-dependent |
| **Capacity** | High (value-weighted) | Moderate-High | High | Low (micro-cap driven) | Moderate |
| **Interpretability** | High | Moderate (latent factors) | High | Low (black box) | Moderate-High |
| **Data Requirements** | CRSP + Compustat | CRSP + 36 characteristics | CRSP + factors | CRSP + 94-153 characteristics | CRSP + OptionMetrics/TRACE/FRED |
| **Implementation Complexity** | Low | Moderate | Moderate | High | Moderate-High |
| **Code Availability** | Excellent | Good (Python `ipca`) | Good (statsmodels, filterpy) | Good (multiple repos) | Moderate (OptionMetrics required) |
| **Robustness OOS** | Moderate (58% decay) | Strong (OOS SR still high) | Moderate | Questionable after costs | Signal-dependent |

### 6.2 Hybrid Approaches

Several promising hybrid approaches combine model families:

1. **IPCA + Cross-Asset Instruments:** Adding IV spread, CDS spread, and Merton DD as IPCA instruments alongside equity characteristics
2. **Kalman + Factor Models:** Time-varying betas on pre-specified factors via state-space estimation — combines fundamental factors with adaptive loadings
3. **Neural Net Feature → Traditional Portfolio:** Using NN predictions as one signal in a capacity-aware, cost-constrained optimizer (the Kinlay 2026 "hybrid pipeline" finding)
4. **Conditional Autoencoder:** Chen-Pelger-Zhu's framework bridges IPCA and deep learning by allowing nonlinear characteristic-to-loading mappings while maintaining factor structure
5. **Regime-Switching Factor Allocation:** Kim filter to identify regimes, then tilt factor exposures (Shu & Mulvey 2025)

### 6.3 Practical Recommendations by Use Case

| Use Case | Recommended Approach | Why |
|---|---|---|
| **Academic factor research** | FF5 or q-factor + IPCA comparison | Well-documented, replicable, publishable |
| **Long-only factor tilts** | Fundamental factors (RMW, r_ROE) | Low turnover, high capacity, interpretable |
| **Statistical arbitrage** | IPCA or Kalman-filtered factor model | Best risk-adjusted OOS performance |
| **Alpha signal generation** | NN3/GBT as one input in ensemble | Genuine signal but needs cost constraints |
| **Factor timing** | VRP + term spread + regime detection | Cross-asset signals for timing, not selection |
| **Research frontier** | Conditional autoencoder + cross-asset | Bridges deep learning and factor structure |

---

## 7. CRSP Replication Guide

### 7.1 Unified Data Pipeline

For all model families, the core CRSP pipeline is:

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
| Fundamental Factors | Compustat annual + quarterly | `openassetpricing`, `tidyfinance` |
| IPCA | 36-73 firm characteristics panel | `ipca` (Python) |
| Kalman Filter | Pre-specified factor returns | `statsmodels.tsa.statespace` |
| Neural Networks | 94-153 characteristics | PyTorch / TensorFlow |
| Cross-Asset | OptionMetrics, TRACE, FRED | `pandas_datareader` (FRED), WRDS API |

### 7.3 Validation Benchmarks

| Model | Validation Source | Target |
|---|---|---|
| FF3/FF5 factors | Ken French Data Library | R² ≥ 0.96 vs. published series |
| q-factor | global-q.org | Match factor means and t-stats |
| IPCA | Kelly-Pruitt-Su OOS R² | Predictive R² ~0.5-0.6% OOS |
| VRP | Hao Zhou's Fed website | Match quarterly R² ~4-5% |

---

## 8. Open Questions and Research Frontier

1. **IPCA post-2014:** The main IPCA paper ends in 2014. Updated replication through 2025 using OpenAssetPricing data is needed to confirm OOS stability.

2. **Transaction costs for IPCA portfolios:** The tangency portfolio Sharpe of 2.55 is gross. Realistic implementable Sharpe after costs is undocumented.

3. **Neural nets at scale:** Do neural network models provide alpha after costs for institutional-scale portfolios ($1B+)? Current evidence suggests no — the alpha is in micro-caps.

4. **Cross-asset IPCA robustness:** Bali-Beckmeyer-Goyal (2023) joint factor model is promising but has not been independently replicated.

5. **Kalman + IPCA hybrid:** Time-varying IPCA loadings with Kalman-filtered factor dynamics is theoretically appealing but computationally challenging at CRSP scale.

6. **Transformer architectures:** No convincing evidence yet that transformers outperform simpler architectures (GBT, NN3) for cross-sectional equity prediction on CRSP.

7. **VRP at firm level:** A standard firm-level VRP (individual stock IV minus realized vol) as a cross-sectional signal lacks a widely-cited validation study.

8. **Distress risk puzzle resolution:** Why do distressed stocks earn low returns (Campbell-Hilscher-Szilagyi 2008)? This directly challenges risk-based explanations of size and value premia.

9. **Post-COVID factor behavior:** Value's recovery (2021-2023), momentum crashes, and the return of positive stock-bond correlation all warrant fresh empirical analysis.

10. **OptionMetrics alternatives:** Firm-level options data remains a bottleneck for researchers without WRDS access. Open-source alternatives are inadequate.
