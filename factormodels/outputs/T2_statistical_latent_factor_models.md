# T2 — Statistical Latent-Factor Models for Equities: A Research Brief

> **Scope:** PCA variants, IPCA, RP-PCA, Sparse PCA — applied to equity (CRSP) cross-sections.  
> **Excludes:** Pre-specified fundamental factors (FF5), Kalman filters, neural nets, cross-asset signals.

---

## 1. Evidence Table

| Method | Paper | OOS R² or Sharpe | # Factors | Data | Code Available? |
|---|---|---|---|---|---|
| Asymptotic PCA | Connor & Korajczyk (1986, 1988) [S1][S2] | Not reported (in-sample R²) | 5 pervasive | CRSP monthly | No public repo |
| Bai-Ng IC test | Bai & Ng (2002) [S4] | N/A (selection criterion) | Selects ĸ | Simulations + macro | MATLAB/R routines |
| Eigenvalue tests | Onatski (2010) [S5]; Ahn & Horenstein (2013) [S6] | N/A (selection criterion) | ER/GR statistics | Large panels | Stata `xtnumfac` [S16] |
| IPCA | Kelly, Pruitt & Su — JFE 2019 [S7][S8] | OOS pred. R² = 0.57% (stocks); OOS tangency SR = 2.55 | 4 (preferred) | CRSP 1962–2014, 12,813 stocks, 36 chars | Python `ipca` [S9]; MATLAB [S10] |
| RP-PCA (empirical) | Lettau & Pelger — RFS 2020 [S11] | OOS max SR ≈ 2× PCA | 5 | 25/100 char-sorted portfolios, CRSP | No dedicated public repo |
| RP-PCA (theory) | Lettau & Pelger — JE 2020 [S12] | Sharpe ratio >2× PCA | 5 | Portfolio data | No dedicated public repo |
| Sparse Proximate Factors | Pelger & Xiong — JBES 2022 [S13] | Correlation w/ PCA ≈ 97.5% | Same as PCA | Equity portfolios + macro | No public repo |
| State-varying factors | Pelger & Xiong — JBES 2022b [S14] | Not reported vs baselines | Varies | S&P 500 + Treasuries | No public repo |

---

## 2. Standard PCA on Returns

### 2.1 Connor-Korajczyk Asymptotic PCA [S1][S2]

Standard principal components (PCA) operates on the **N×N** covariance matrix of returns, which is infeasible when N (number of stocks) is large relative to T (time periods). Connor and Korajczyk (1986) [S1] proposed **asymptotic principal components** (APC), which instead decomposes the **T×T** cross-product matrix:

$$\hat{M} = \frac{1}{N}\, R R',\quad R \in \mathbb{R}^{T \times N}$$

The first **K** eigenvectors of $\hat{M}$ provide consistent estimates of the **K×T** factor return matrix, exploiting the fact that as N→∞ the idiosyncratic terms diversify away. This is computationally advantageous when N >> T (common in CRSP monthly panels). [S1]

Key papers in the series:
- **Connor & Korajczyk (1986)** [S1], *JFE 15*: Develops APC from Chamberlain-Rothschild (1983) approximate factor model theory. Applied to CRSP monthly returns; identifies ≈5 pervasive factors.
- **Connor & Korajczyk (1988)** [S2], *JFE 21*: Extends APC to allow cross-sectional heteroskedasticity (non-scalar idiosyncratic covariance). Tests static and intertemporal APT restrictions on CRSP data.
- **Connor & Korajczyk (1993)**, *JF 48*: Proposes test for the **number of factors** $K$ based on the decline in average idiosyncratic variance as $K$ increases — the first rigorous factor-number test robust to approximate (non-strict) factor models.

Jones (2001) further extended APC to handle time-series heteroskedasticity. Stock & Watson (2002) provided a quasi-maximum likelihood interpretation and allowed time-varying loadings. Bai (2003) [S3] derived the asymptotic distributions of all estimated parameters.

### 2.2 Bai (2003) Inferential Theory [S3]

Bai (2003) [S3], *Econometrica 71*, establishes the **limiting distributions** of the factors, loadings, and common components estimated via principal components in an (N,T)→∞ asymptotic framework. Key results:
- Factor estimates converge at rate $\min(\sqrt{N}, \sqrt{T})$.
- Limiting distribution is **mixed normal**, enabling standard inference.
- Applies directly to the Connor-Korajczyk setup; allows confidence intervals for estimated betas.

### 2.3 Number-of-Factors Tests

Determining K is critical for practical implementation. Four main approaches exist:

| Test | Reference | Approach |
|---|---|---|
| Idiosyncratic variance decline | C&K (1993) | Test drop in residual variance as K increases |
| Information criteria (IC₁, IC₂, IC₃) | **Bai & Ng (2002)** [S4], *Econometrica 70* | Minimize $\sigma^2_\varepsilon(K) + K \cdot g(N,T)$ (AIC/BIC-type penalty) |
| Empirical eigenvalue distribution | **Onatski (2010)** [S5], *REStat 92* | Fit Marchenko-Pastur distribution to eigenvalues; robust to correlated idiosyncratic terms |
| Eigenvalue Ratio (ER/GR) | **Ahn & Horenstein (2013)** [S6], *Econometrica 81* | $\hat{K} = \arg\max_{k} \lambda_k/\lambda_{k+1}$; GR uses growth rate of eigenvalues |

The Ahn-Horenstein ER and GR statistics simply maximize ratios of **adjacent eigenvalues** from the covariance/correlation matrix, exploiting the fact that the $K$ systematic eigenvalues diverge while idiosyncratic eigenvalues remain bounded. [S6] Applied to equity data, these tests often suggest between 3–8 factors depending on the universe and time period.

---

## 3. IPCA — Instrumented PCA (Kelly, Pruitt & Su 2019)

### 3.1 Model [S7][S8]

**IPCA** (Instrumented PCA) nests latent factor models with time-varying loadings by parameterizing loadings as linear functions of observable firm characteristics.

The general model for excess return $r_{i,t+1}$ is:

$$r_{i,t+1} = \alpha_{i,t} + \beta_{i,t}' f_{t+1} + \varepsilon_{i,t+1}$$

where:
$$\beta_{i,t} = z_{i,t}' \Gamma_\beta + \nu_{\beta,i,t}, \qquad \alpha_{i,t} = z_{i,t}' \Gamma_\alpha + \nu_{\alpha,i,t}$$

- $z_{i,t} \in \mathbb{R}^{L}$: vector of **L observable firm characteristics** (instruments) for stock $i$ at time $t$.
- $\Gamma_\beta \in \mathbb{R}^{L \times K}$: **common mapping** from characteristics to factor loadings — identical across all stocks.
- $f_{t+1} \in \mathbb{R}^K$: vector of **K latent factors**.
- $\Gamma_\alpha \in \mathbb{R}^{L}$: anomaly intercept loadings (set to zero in the **restricted model**).

The restricted model ($\Gamma_\alpha = 0$) encodes the no-arbitrage restriction that all return predictability from characteristics operates through factor loadings, not "anomaly" alphas.

### 3.2 Estimation: Alternating Least Squares (ALS)

The objective is:

$$\min_{\Gamma_\beta,\, F} \;\; T^{-1} \sum_{t=1}^{T} \left(r_{t+1} - Z_t \Gamma_\beta f_{t+1}\right)'\left(r_{t+1} - Z_t \Gamma_\beta f_{t+1}\right)$$

where $r_{t+1} \in \mathbb{R}^N$, $Z_t \in \mathbb{R}^{N \times L}$.

The **first-order conditions** yield an ALS iteration:

1. **Factor step** (given $\Gamma_\beta$):
$$\hat{f}_{t+1} = \left(\Gamma_\beta' Z_t' Z_t \Gamma_\beta\right)^{-1} \Gamma_\beta' Z_t' r_{t+1}, \quad \forall t$$

2. **Loading step** (given $\{f_t\}$):
$$\text{vec}(\Gamma_\beta') = \left(\sum_{t} [Z_t \otimes f_t']' [Z_t \otimes f_t']\right)^{-1} \left(\sum_{t} [Z_t \otimes f_t']' r_t \right)$$

**Identification** is achieved by imposing $\Gamma_\beta' \Gamma_\beta = I_K$ with diagonal, descending unconditional factor covariance.

**Managed portfolio interpretation**: The algorithm is equivalent to running PCA on the $(T \times L)$ panel of **characteristic-managed portfolio returns** $x_{t+1} = Z_t' r_{t+1}$. This bypasses the unbalanced panel problem and vastly reduces computational cost.

### 3.3 How IPCA Nests Traditional Factor Models

IPCA nests both PCA and pre-specified factor models:
- **Static PCA**: special case where $Z_t = I_N$ (no characteristics, static loadings).
- **Observable factors** (e.g., FF5): nested via an augmented $\tilde{f}_{t+1} = [f_{t+1}', g_{t+1}']'$ where $g_{t+1}$ are pre-specified factors. Tests of $W_\delta = \|\hat{\Gamma}_\delta\|^2$ check incremental value of observable factors given IPCA.
- **Fama-MacBeth regression**: special case when $K = L$ (no dimension reduction).

### 3.4 Empirical Results [S7][S8]

**Data:** 12,813 CRSP stocks, July 1962 – May 2014 (monthly). 36 firm characteristics sourced from Freyberger-Neuhierl-Weber (2017), covering: market beta, size, book-to-market, momentum (short/medium/long), profitability, investment, leverage, accruals, idiosyncratic volatility, and related ratios. Instruments $z_{i,t}$ include a constant, time-series mean $\bar{c}_i$, and time deviation $(c_{i,t} - \bar{c}_i)$ for each characteristic → L = 73.

**In-sample R² (stock level, 4-factor restricted IPCA):**

| Model | Total R² | Predictive R² | # Params |
|---|---|---|---|
| IPCA K=4 (restricted) | 19.4% | 1.83% | 2,688 |
| Fama-French 5-factor | 21.9% | 0.29% | 57,260 |
| PCA K=4 (static) | 29.0% | **< 0%** | 53,648 |
| CAPM | 11.9% | 0.31% | 11,452 |

Key finding: static PCA achieves high **total R²** (systematic risk) but **negative predictive R²** (no cross-sectional return differentiation). IPCA dominates on predictive R² — the economically relevant metric. [S7]

**Out-of-sample (recursive estimation):**
- OOS total R² = 17.6% (K=4), OOS predictive R² = 0.57% — still exceeds FF5 **in-sample** predictive R² of 0.29%.

**Tangency portfolio Sharpe ratios (OOS, annualized):**

| Model | K=4 Tangency SR |
|---|---|
| IPCA | **2.55** |
| Fama-French 5 + Momentum | 1.37 |
| CAPM | 0.46 |

**Significant characteristics**: Only **8 of 36** at 5% level: market capitalization/size, total assets, short-term reversal, momentum, market beta, and a few others. Value measures (B/M, E/P) are insignificant once controlling for the IPCA factor structure. [S7]

**Zero-alpha test**: The restricted model ($\Gamma_\alpha = 0$) is rejected for $K = 1$ (p < 0.01%) but **not rejected** for $K \geq 2$ (p = 15.4% for K=2), implying that with two or more factors, the model absorbs all characteristic-based return predictability as risk compensation.

---

## 4. RP-PCA — Risk-Premium PCA (Lettau & Pelger 2020)

### 4.1 Two Related Papers [S11][S12]

Lettau & Pelger published two complementary papers:
1. **JE 2020** [S12]: *"Estimating Latent Asset-Pricing Factors"*, Journal of Econometrics 218(1), 1–31. Develops the theoretical and statistical properties of the RP-PCA estimator. Dennis Aigner Award 2021.
2. **RFS 2020** [S11]: *"Factors That Fit the Time Series and Cross-Section of Stock Returns"*, Review of Financial Studies 33(5), 2274–2325. Empirical application to characteristic-sorted portfolios.

### 4.2 Methodology

Standard PCA maximizes explained **variance** in returns, ignoring the cross-sectional pricing structure. RP-PCA generalizes this by adding a **penalty on expected-return pricing errors**:

$$\hat{F}^{\text{RP-PCA}} = \arg\max_{F} \; \text{tr}\!\left(F' \hat{\Sigma}_R F\right) + \rho \cdot \text{tr}\!\left(F' \hat{\mu}\hat{\mu}' F\right)$$

where $\hat{\Sigma}_R$ is the sample covariance of returns, $\hat{\mu}$ is the vector of sample mean returns, $\rho > 0$ is a penalty parameter that tilts the PCA criterion toward **high-Sharpe-ratio directions** in the return space, not just high-variance directions.

Equivalently, RP-PCA can be viewed as PCA applied to the **penalized covariance matrix**:

$$\hat{\Sigma}_R + \rho\, \hat{\mu}\hat{\mu}'$$

This additive structure reveals that RP-PCA upweights eigenvectors that are aligned with the mean-return vector. Factors with small variance but **high Sharpe ratios** that PCA would miss are detected by RP-PCA. [S12]

### 4.3 Key Results [S11]

- Applied to **25 and 100 characteristic-sorted portfolios** (size/value, size/momentum, size/investment, etc.) from CRSP.
- Discovers **5 factors** with clear economic interpretation.
- OOS maximum Sharpe ratio of RP-PCA factors is **≈ twice as large** as from standard PCA.
- **Substantially smaller pricing errors** (GRS test statistics) than PCA.
- RP-PCA dominates standard PCA on both time-series and cross-sectional fit.
- The five factors capture information that PCA would allocate to higher-order components with large variance but low risk premia.

### 4.4 Relation to IPCA

RP-PCA and IPCA both address PCA's failure to detect pricing-relevant factors:
- **RP-PCA** modifies the estimation objective (penalizes pricing errors) but retains **static loadings** and does not use characteristic instruments for the loading structure.
- **IPCA** uses firm characteristics to allow **time-varying loadings** but does not modify the variance-based criterion (it implicitly captures pricing through the characteristic instruments).
- Both outperform static PCA on cross-sectional predictability. Head-to-head comparisons (e.g., in Chen et al. 2023 [S15]) suggest RP-PCA and IPCA perform comparably on portfolio-based test assets, but IPCA has an edge at individual stock level due to time-varying loadings.

---

## 5. Sparse PCA and Variants

### 5.1 Pelger & Xiong (2022) — Interpretable Sparse Proximate Factors [S13]

**Citation:** Pelger & Xiong (2022), *JBES 40(4)*, 1642–1664.

**Problem:** Statistical PCA factors explain returns but are **portfolios of all N stocks** with dense, hard-to-interpret weights. Practitioners need interpretable alternatives.

**Method:** Construct **sparse proximate factors** by:
1. Estimate standard PCA factors $\hat{F}$ from the full return panel.
2. Construct a sparse approximation $\hat{F}^{\text{sparse}}$ by retaining only the **largest absolute weights** per eigenvector and setting the rest to zero.
3. Apply a correction for the truncation to preserve orthogonality.

**Key theoretical result**: Using **extreme value theory**, the paper shows why sparse factors can substitute for non-sparse PCA factors even though the true loadings are not sparse. The intuition is that equity returns have heavy tails and a small number of stocks contribute disproportionately to the variance-maximizing portfolios.

**Key empirical result**: Proximate factors constructed with only **5–10% of stocks** replicate the full PCA factors with average correlations of **≈97.5%** on both financial portfolios and macroeconomic data. This holds without assuming sparsity in the true structure.

**Important caveat**: The paper explicitly notes (and the literature confirms) that financial returns violate the sparsity assumption in loadings — notably, market-factor exposure is universal and non-sparse. The sparse approach applies to factor **weights** (portfolio construction), not to loadings per se. [S13]

### 5.2 Related Approaches

- **Bai & Ng (2017)**: Regularized PCA estimation with LASSO/ridge penalties on loadings for selection and estimation efficiency.
- **Rapach & Zhou (2021)**: Sparse PCA for 120 macroeconomic variables; different context but same toolkit.
- **Pelger & Xiong (2022b)** [S14]: *State-Varying Factor Models of Large Dimensions*, JBES 40(3), 1315–1333. Nonparametrically allows loadings to depend on a state variable (e.g., VIX), finding stronger cross-sectional pricing than constant-loading models for S&P 500 firms.

---

## 6. OOS Performance Comparison

### 6.1 The Central Tension: Total R² vs. Predictive R²

The IPCA paper [S7] provides the most credible head-to-head comparison because it evaluates **all methods on a matched sample**:

| Method | Total R² (stocks) | Predictive R² (stocks) |
|---|---|---|
| IPCA K=4 (restricted) | 19.4% | **1.83%** |
| PCA K=4 (static) | **29.0%** | < 0% |
| FF5 (static betas) | 21.9% | 0.29% |
| FF5 (instrumented betas) | 15.3% | 0.71% |
| CAPM | 11.9% | 0.31% |

Static PCA "wins" total R² because it overfits the covariance structure, but its negative predictive R² means it is **useless for cross-sectional expected return prediction**. IPCA achieves competitive total R² while dramatically outperforming on predictive R². [S7]

### 6.2 RP-PCA vs. Standard PCA

Lettau & Pelger [S11][S12] show on portfolio data that RP-PCA achieves:
- OOS Sharpe ratio ≈ **2× standard PCA** with the same K.
- Much smaller pricing errors in the cross-section.
- Recovers a "value" factor that is nearly invisible to standard PCA because it has modest variance but a high Sharpe ratio.

### 6.3 IPCA vs. RP-PCA

- Both address PCA's failure to identify high-Sharpe-ratio directions.
- Chen, Zhu, et al. (2023 arXiv:2303.12751) [S15] provide a head-to-head: on characteristic-sorted portfolios, RP-PCA and IPCA perform comparably; on individual stocks with time-varying characteristics, IPCA has a clear advantage.
- RP-PCA is better when test assets are **fixed portfolios**; IPCA is better when **individual stocks** with evolving characteristics are the test assets.

### 6.4 OOS Sharpe Ratio Summary

| Method | OOS Tangency SR (annualized) | Source |
|---|---|---|
| IPCA K=4 | ~2.55 | Kelly et al. [S7] |
| IPCA K=6 | ~3.60 | Kelly et al. [S7] |
| RP-PCA K=5 | ~2× PCA (≈1.0–1.5) | Lettau-Pelger [S11] |
| FF5 + Momentum | ~1.37 | Kelly et al. [S7] |
| Standard PCA K=5 | ~0.5–0.7 | Kelly et al. [S7] |

---

## 7. CRSP Implementation Details

### 7.1 Stock Universe and Return Frequency

- **Kelly, Pruitt & Su**: All CRSP common stocks (share codes 10/11), monthly excess returns. July 1962 – May 2014. **12,813 firms** in total panel (unbalanced). Filter: at least 60 non-missing months for observable-factor comparison analysis. [S7]
- **Lettau & Pelger**: CRSP-based characteristic-sorted portfolios (25 or 100 size/BM, size/momentum, size/investment, etc.) rather than individual stocks. Monthly frequency. [S11]
- **Connor & Korajczyk (1988)**: CRSP monthly, 1964–1983, NYSE/AMEX universe. [S2]

### 7.2 Missing Data Treatment

- **IPCA**: Constructs **characteristic-managed portfolios** $x_t = Z_t' r_{t+1}$ which are always fully observed even if the underlying stock panel is unbalanced. Within $Z_t$, missing observations are handled by evaluating the inner product only over non-missing pairs. [S7]
- **Bai-Ng / APC**: Require complete panels or EM-based imputation. Pelger & Xiong (2023) [S17] provide rigorous inferential theory for factor models with missing observations.

### 7.3 Characteristics Used as IPCA Instruments

The IPCA paper [S7] uses **36 firm characteristics** from Freyberger, Neuhierl & Weber (2017):

| Category | Characteristics |
|---|---|
| Size/Price | Market cap (`size`), total assets (`log_at`), assets-to-market (`a2me`) |
| Value | Book-to-market (`beme`), earnings-to-price (`e2p`), sales-to-price (`s2p`) |
| Momentum | Momentum 12-2 (`mom12_2`), 12-7 (`mom12_7`), short reversal (`mom2_1`), long reversal (`mom36_13`) |
| Profitability | Gross profitability (`prof`), ROA (`roa`), ROE (`roe`), RNOA (`rna`), profit margin (`pm`), PCM (`pcm`) |
| Investment | Capital expenditure ratio (`dpi2a`), investment (`investment`), capital intensity (`d2a`) |
| Risk/Liquidity | Market beta (`beta`), idiosyncratic volatility (`idio_vol`), bid-ask spread (`spread`), leverage (`lev`) |
| Accruals | Operating accruals (`oa`), NOA (`noa`), free cash flow (`free_cf`) |
| Other | Sales-to-assets (`ato`), turnover (`lturnover`), SG&A-to-sales (`sga2s`), Tobin's Q (`q`), unexplained volume (`suv`), operating leverage (`ol`), cash (`c`), capital turnover (`cto`), fixed-cost ratio (`fc2y`), `rel_high` |

**Instrument construction**: $z_{i,t} = [1,\, \bar{c}_i',\, (c_{i,t} - \bar{c}_i)']'$, giving **L = 73** instruments (constant + 36 time-series means + 36 deviations). Cross-sectionally rank-standardized to $[-0.5, +0.5]$ each period. [S7]

### 7.4 Estimation Choices

- **Number of factors K**: Chosen by examining the plateau in total R² and significance of the zero-alpha test (K=4 optimal in Kelly et al.). Can also use Bai-Ng or Ahn-Horenstein on managed portfolios.
- **Regularization**: The `ipca` Python package supports elastic-net regularization on $\Gamma_\beta$ via `alpha` and `l1_ratio` parameters, enabling sparse solutions.
- **Bootstrap inference**: 1,000 wild bootstrap draws; feasible because ALS is fast even for N=12,000.

---

## 8. Open-Source Code

### 8.1 Python `ipca` Package [S9]

```bash
pip install ipca
```

- **Repository**: https://github.com/bkelly-lab/ipca (MIT license, 254 stars, 96 forks)
- **Maintained by**: Bryan Kelly's lab
- **Key class**: `ipca.InstrumentedPCA(n_factors=K, intercept=False, alpha=0.0)`
- **Methods**: `.fit(X, y, indices)`, `.predict()`, `.predictOOS()`, `.score()`, `BS_Walpha()` (bootstrap alpha test), `BS_Wbeta(l)` (instrument significance test)
- **Data types**: handles both raw panel and portfolio-aggregated data; supports pre-specified factors (PSF parameter)
- **Documentation**: https://bkelly-lab.github.io/ipca/

**Usage example**:
```python
from ipca import InstrumentedPCA
ipca = InstrumentedPCA(n_factors=4, intercept=False)
ipca.fit(X=characteristics, y=returns, indices=entity_time_index)
Gamma, Factors = ipca.get_factors()
```

### 8.2 MATLAB Code [S10]

- Available from Seth Pruitt's website: https://sethpruitt.net/downloads/
- Includes example MATLAB folder for Kelly-Pruitt-Su IPCA
- Also includes Pruitt's Python version (separate from the `ipca` package)

### 8.3 Third-Party Implementations

- **jonasknappitsch/IPCA-asset-pricing** (GitHub): Full replication of Kelly-Pruitt-Su using CRSP + OpenAssetPricing characteristics. Attempts automated data download. Includes comparison with Freyberger-Neuhierl-Weber (FNW) dataset.
- **bkelly-lab/ipca** issues section: Community bug reports and extensions.

### 8.4 RP-PCA Code

- No dedicated public GitHub repository identified for Lettau-Pelger RP-PCA.
- The paper and internet appendix are available via NBER Working Paper 24858 [S11] and SSRN 3211106.
- **Stata `xtnumfac`** [S16]: Implements Bai-Ng (2002), Ahn-Horenstein (2013), Onatski (2010) number-of-factors tests in a single command.
- **R `PCA` and `factors`**: Base R `prcomp` can implement standard PCA; RP-PCA requires custom penalized eigenvalue decomposition.

### 8.5 Connor-Korajczyk APC

- No dedicated public replication code. The algorithm is:
  ```python
  # T×T cross-product matrix
  M = (1/N) * R @ R.T  # R is T×N returns matrix
  eigenvalues, eigenvectors = np.linalg.eigh(M)
  F_hat = eigenvectors[:, -K:]  # K largest, T×K factor estimates
  B_hat = R.T @ F_hat  # N×K loadings
  ```

---

## 9. Numbered Sources

1. **[S1]** Connor, G. & Korajczyk, R. (1986). "Performance measurement with the arbitrage pricing theory: A new framework for analysis." *Journal of Financial Economics* **15**, 373–394.

2. **[S2]** Connor, G. & Korajczyk, R. (1988). "Risk and return in an equilibrium APT: Application of a new test methodology." *Journal of Financial Economics* **21**, 255–289.

3. **[S3]** Bai, J. (2003). "Inferential theory for factor models of large dimensions." *Econometrica* **71**(1), 135–171.

4. **[S4]** Bai, J. & Ng, S. (2002). "Determining the number of factors in approximate factor models." *Econometrica* **70**(1), 191–221.

5. **[S5]** Onatski, A. (2010). "Determining the number of factors from empirical distribution of eigenvalues." *Review of Economics and Statistics* **92**(4), 1004–1016.

6. **[S6]** Ahn, S.C. & Horenstein, A.R. (2013). "Eigenvalue ratio test for the number of factors." *Econometrica* **81**(3), 1203–1227.

7. **[S7]** Kelly, B.T., Pruitt, S. & Su, Y. (2019). "Characteristics are covariances: A unified model of risk and return." *Journal of Financial Economics* **134**(3), 501–524. [JFE lead article; IPCA empirical paper]

8. **[S8]** Kelly, B.T., Pruitt, S. & Su, Y. (2017). "Instrumented principal components analysis." SSRN Working Paper 2983919. [IPCA methodology/theory paper; R&R Quantitative Economics]

9. **[S9]** bkelly-lab/ipca Python package. https://github.com/bkelly-lab/ipca (MIT license). Documentation: https://bkelly-lab.github.io/ipca/

10. **[S10]** Pruitt, S. IPCA MATLAB code and data. https://sethpruitt.net/downloads/

11. **[S11]** Lettau, M. & Pelger, M. (2020). "Factors that fit the time series and cross-section of stock returns." *Review of Financial Studies* **33**(5), 2274–2325. NBER WP 24858.

12. **[S12]** Lettau, M. & Pelger, M. (2020). "Estimating latent asset-pricing factors." *Journal of Econometrics* **218**(1), 1–31. Dennis Aigner Award 2021.

13. **[S13]** Pelger, M. & Xiong, R. (2022). "Interpretable sparse proximate factors for large dimensions." *Journal of Business and Economic Statistics* **40**(4), 1642–1664. arXiv:1805.03373.

14. **[S14]** Pelger, M. & Xiong, R. (2022). "State-varying factor models of large dimensions." *Journal of Business and Economic Statistics* **40**(3), 1315–1333. arXiv:1807.02248.

15. **[S15]** Chen et al. (2023). "Asset pricing factor model comparison: AP-Trees, IPCA, RP-PCA." arXiv:2303.12751. [Head-to-head comparison including IPCA, RP-PCA, and tree-based methods]

16. **[S16]** Ditzen, J. "xtnumfac: A battery of estimators for the number of common factors." Stata package implementing Bai-Ng, Ahn-Horenstein, Onatski, and Gagliardini-Ossola-Scaillet tests.

17. **[S17]** Pelger, M. & Xiong, R. (2023). "Large dimensional latent factor modeling with missing observations." *Journal of Econometrics* **233**(1), 271–301.

---

## 10. Gaps and Open Questions

1. **RP-PCA code**: No public replication code has been released for Lettau-Pelger RP-PCA; it requires a custom implementation of the penalized eigendecomposition.
2. **Direct IPCA vs RP-PCA on individual stocks OOS**: The published literature has not provided a clean apples-to-apples comparison at the individual stock level; Chen et al. [S15] comes closest but uses tree-based test assets.
3. **Number of factors under IPCA**: The paper presents results for K=1–6 but does not formally apply Bai-Ng or Onatski tests within the IPCA framework; practitioners must rely on cross-validated R² or tangency SR plateaus.
4. **Post-2014 data**: The main IPCA paper ends in 2014. The `ipca` package + OpenAssetPricing data can extend this, but no published replication with updated CRSP data (through 2022+) exists.
5. **CRSP delisting returns**: None of the papers explicitly document how they handle CRSP delisting returns — an important source of bias in long-horizon studies.
6. **Rotational indeterminacy**: IPCA and RP-PCA both impose normalization conventions; economic interpretation of individual factors requires post-rotation alignment with interpretable portfolios (as done in Lettau-Pelger [S11]).
