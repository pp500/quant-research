# Research Brief: Fundamental Factor Models in Equity Trading

**Prepared:** 2026-04-09  
**Scope:** Pre-specified fundamental factor models — construction, OOS performance, CRSP/Compustat replicability, open-source code  
**Excludes:** PCA/IPCA, Kalman filters, neural nets, options/credit/cross-asset factors

---

## Table of Contents
1. [Fama-French 3-Factor Model (1993)](#1-fama-french-3-factor-model-1993)
2. [Fama-French 5-Factor Model (2015)](#2-fama-french-5-factor-model-2015)
3. [Carhart 4-Factor Model (1997)](#3-carhart-4-factor-model-1997)
4. [Hou-Xue-Zhang q-Factor and q5 Models](#4-hou-xue-zhang-q-factor-and-q5-models)
5. [Stambaugh-Yuan Mispricing Factors (2017)](#5-stambaugh-yuan-mispricing-factors-2017)
6. [Barillas-Shanken (2018) and Factor Comparison Frameworks](#6-barillas-shanken-2018-and-factor-comparison-frameworks)
7. [OOS Evidence and Post-Publication Decay](#7-oos-evidence-and-post-publication-decay)
8. [CRSP/Compustat Data Pipeline](#8-crspcompustat-data-pipeline)
9. [Open-Source Code and Replication Packages](#9-open-source-code-and-replication-packages)
10. [Evidence Table](#10-evidence-table)
11. [Sources](#11-sources)

---

## 1. Fama-French 3-Factor Model (1993)

### Motivation and Theory
Fama and French [S1] documented that the CAPM fails to explain cross-sectional variation in equity returns — small-cap and high book-to-market (value) stocks earn excess returns unexplained by market beta. Their 3-factor model adds SMB (Small Minus Big) and HML (High Minus Low) to the market factor.

### Construction Methodology

**Portfolio formation date:** End of June of year *t*. Portfolios held July *t* through June *t+1*.

**Size factor (SMB):**
- Split all NYSE/AMEX/NASDAQ common stocks (share codes 10/11) at the **NYSE median** market cap into two groups: Small (S) and Big (B)
- Market equity = price × shares outstanding from CRSP, measured at end of June *t*

**Value factor (HML):**
- Sort all stocks into three B/M groups using **NYSE 30th and 70th percentile** breakpoints: Low (growth), Neutral, High (value)
- B/M = book equity (Compustat, fiscal year t−1) / market equity (December t−1)
- Book equity (BE): shareholders' equity + deferred taxes and ITC (TXDITC) − preferred stock book value

**Six portfolios (2×3 independent double sort):** S/L, S/N, S/H, B/L, B/N, B/H — all value-weighted

**Factor returns:**
- SMB = (1/3)(S/L + S/N + S/H) − (1/3)(B/L + B/N + B/H)
- HML = (1/2)(S/H + B/H) − (1/2)(S/L + B/L)

**Market factor (Rm−Rf):** Value-weighted return of all NYSE/AMEX/NASDAQ CRSP firms with share codes 10/11, minus the 1-month T-bill rate [S2].

### CRSP/Compustat Data Items
| Variable | Source | Field |
|---|---|---|
| Monthly return | CRSP MSF | `RET` |
| Price | CRSP MSF | `PRC` |
| Shares outstanding | CRSP MSF | `SHROUT` |
| Exchange code | CRSP MSF | `EXCHCD` (1=NYSE, 2=AMEX, 3=NASDAQ) |
| Share code | CRSP MSF | `SHRCD` (keep 10, 11) |
| Total assets | Compustat FUNDA | `AT` |
| Common equity | Compustat FUNDA | `CEQ` |
| Preferred stock | Compustat FUNDA | `PSTKL` or `PSTKRV` |
| Deferred taxes | Compustat FUNDA | `TXDITC` |

### Known OOS Performance Degradation and Critiques
- The size premium (SMB) has been substantially weaker post-1980, especially among large-caps; Fama and French themselves have acknowledged the diminished size effect [S1]
- HML (value premium) suffered a prolonged drawdown in 2017–2020 before recovering; debates continue on whether value is dead vs. cyclically depressed
- Linnainmaa and Roberts (2018) [S10] found that many FF factors are insignificant in pre-Compustat (pre-1963) data, raising data-mining concerns
- Harvey, Liu, and Zhu (2016) [S11] argue the t-statistic threshold for new factors should be ≥3.0 due to multiple testing; the original FF3 factors barely survive this revised threshold for subperiods
- The model cannot explain momentum, which Fama and French acknowledge as the "premier anomaly" [S1]

---

## 2. Fama-French 5-Factor Model (2015)

### Motivation
Motivated by the dividend discount model and q-theory, Fama and French [S3] added profitability (RMW) and investment (CMA) factors to address anomalies unexplained by FF3. The model was partly influenced by — and overlaps substantially with — the q-factor model [S4].

### Construction Methodology

**Sorting variables** (fiscal year t−1, rebalanced each July):
- **Operating profitability (OP):** (revenues − COGS − SGA − interest expense) / book equity
  - Compustat: `REVT − COGS − XSGA − XINT` / book equity
  - NYSE breakpoints: low 30%, middle 40%, high 30% → Weak, Neutral, Robust

- **Investment (INV):** annual change in total assets / lagged total assets
  - Compustat: (`AT_t − AT_{t-1}`) / `AT_{t-1}`
  - NYSE breakpoints: low 30%, middle 40%, high 30% → Conservative, Neutral, Aggressive

**Factor returns** (from 6 value-weighted portfolios each for B/M, OP, INV):

```
SMB(B/M)  = 1/3(SL+SN+SH) − 1/3(BL+BN+BH)
SMB(OP)   = 1/3(SW+SN+SR) − 1/3(BW+BN+BR)
SMB(INV)  = 1/3(SC+SN+SA) − 1/3(BC+BN+BA)
SMB       = 1/3[SMB(B/M) + SMB(OP) + SMB(INV)]

HML = 1/2(SH + BH) − 1/2(SL + BL)
RMW = 1/2(SR + BR) − 1/2(SW + BW)
CMA = 1/2(SC + BC) − 1/2(SA + BA)
```

**Sample:** All NYSE/AMEX/NASDAQ stocks with share codes 10/11, valid B/M, OP, and INV data [S2].

### Key Differences from FF3
- HML becomes largely redundant in spanning tests when RMW and CMA are present [S3]
- FF5 and q-factor model overlap substantially: CMA ≈ r_{I/A} (correlation ~0.69); RMW ≈ r_{ROE} (lower correlation due to annual vs. quarterly frequency)

### OOS Performance and Critiques
- Fama and French (2016, RFS) show FF5 leaves high average returns on small stocks with low profitability and aggressive investment unexplained (the "small growth" problem)
- Barillas and Shanken (2018) [S6] demonstrate FF5 is dominated by models that include a momentum factor; HML is redundant
- "Best of the Best" paper (Fama et al., JFQA) ranks FF5 third overall behind SY4-factor and q-factor [S7]
- Replication via Tidy Finance R code [S13] achieves R² ≈ 93–99% vs. Ken French's published series (slight residuals from undisclosed minor implementation differences)

---

## 3. Carhart 4-Factor Model (1997)

### Motivation and Paper Context
Carhart [S8] introduced the momentum factor to evaluate mutual fund performance. His finding: most mutual fund persistence is explained by common factor exposures, including momentum; only a handful of fund managers exhibit genuine skill.

### Momentum Factor (UMD / MOM) Construction
- **Prior return period:** months t−12 to t−2 (skipping last month t−1 to avoid short-term reversal)
- **Sort:** 2×3 double sort on size (NYSE median) and prior return (NYSE 30/70 breakpoints)
- **Four portfolios:** Small/Winner, Small/Loser, Big/Winner, Big/Loser (all value-weighted)
- **UMD (Up-Minus-Down) = WML (Winners-Minus-Losers):**
  ```
  UMD = 1/2(Small Winner + Big Winner) − 1/2(Small Loser + Big Loser)
  ```
- Portfolios rebalanced **monthly**

### Transaction Costs and Turnover
- Momentum has extremely high turnover (~100%/year or more for the long-short portfolio)
- Korajczyk and Sadka (2004) estimate that after accounting for market impact, momentum profitability is effectively eliminated for fund-scale capital (~$5B+)
- Long leg alone might be investable, but short leg of small-cap losers is costly and hard to borrow

### Crash Risk
- Momentum exhibits severe **crash risk** (Daniel and Moskowitz 2016): UMD lost approximately −84% in April 2009 alone as part of a broader 2009 momentum crash
- Barroso and Santa-Clara (2015) show momentum crash risk is partially predictable using realized variance; a variance-scaled momentum strategy significantly improves risk-adjusted returns
- Crash clustering: momentum crashes tend to coincide with market rebounds after large drawdowns (due to short-covering in loser stocks)

---

## 4. Hou-Xue-Zhang q-Factor and q5 Models

### q-Factor Model (2015) [S4]

**Economic Foundation:** Investment-based asset pricing. From the first-order condition of a firm's investment problem:
```
E[r_i] = E[π_{i,t+1}] / (1 + a·(I_{i,t}/A_{i,t}))
```
High investment → low expected return (given profitability); high profitability → high expected return (given investment).

**Four Factors:**
1. **MKT** — market excess return
2. **r_ME** — size factor (small-minus-big)
3. **r_{I/A}** — investment factor (low I/A minus high I/A)
4. **r_ROE** — profitability factor (high ROE minus low ROE)

**Construction: Triple 2×3×3 sort on (size, I/A, ROE)**

- **Size:** NYSE median market cap, measured end of June year *t*
- **I/A (investment-to-assets):** Annual change in Compustat total assets (`AT`) / lagged `AT`; NYSE 30/70 breakpoints, rebalanced **annually** in June
- **ROE (return on equity):** Quarterly income before extraordinary items (`IBQ`) / lagged book equity; NYSE 30/70 breakpoints, updated **monthly** using most recently announced earnings (Compustat `RDQ` field)

**18 portfolios** (2 size × 3 I/A × 3 ROE), value-weighted, rebalanced monthly.

**Factor returns (1972–2012 sample):**
- r_ME: 0.31%/month (t=2.12)
- r_{I/A}: 0.45%/month (t=4.95)
- r_ROE: 0.58%/month (t=4.81)

**Key correlations with FF/Carhart factors:**
- r_{I/A} vs. HML: 0.69 (r_{I/A} subsumes HML)
- r_ROE vs. UMD: 0.50 (r_ROE partially subsumes momentum)
- Alphas of HML and UMD in q-model: statistically insignificant

**Performance vs. FF3/Carhart:** Across 35 significant anomalies, average |alpha| in q-model = 0.20%/mo vs. 0.33% (Carhart) and 0.55% (FF3). GRS test rejections: 20 (q) vs. 24 (Carhart) vs. 28 (FF3) [S4].

### q5 Model / Augmented q-Factor Model (2021) [S9]

Hou, Mo, Xue, and Zhang (2021, *Review of Finance*) augment the q-factor with an **expected growth factor (r_{Eg})**:
```
E[r_i] = β_MKT·E[MKT] + β_ME·E[r_ME] + β_{I/A}·E[r_{I/A}] + β_ROE·E[r_ROE] + β_Eg·E[r_Eg]
```
- r_Eg constructed from analyst EPS forecast revisions and other predictors of future investment and profitability growth
- q5 substantially improves on q-factor in explaining investment and profitability anomalies
- Data available at [global-q.org](https://global-q.org) with factor series from January 1967 onward

### How q-Factor Differs from FF5
| Dimension | q-Factor | FF5 |
|---|---|---|
| Profitability measure | Quarterly ROE (IBQ/lagged book equity) | Annual operating profitability (revenues minus costs)/book equity |
| Profitability update | Monthly (most recent quarter) | Annual (rebalanced June) |
| Investment measure | ΔAssets/Assets (same: `AT`) | ΔAssets/Assets (same: `AT`) |
| Sort structure | Triple 2×3×3 | Three independent 2×3 |
| Theoretical motivation | Investment-based CAPM q-theory | Dividend discount / dividend growth model |
| HML included? | No | Yes (HML) |
| Momentum included? | No | No |

---

## 5. Stambaugh-Yuan Mispricing Factors (2017)

### Motivation [S5]
Stambaugh and Yuan argue that if arbitrage is asymmetric (easier to buy than short), mispricing is more severe on the short side. Investor sentiment amplifies overpricing of stocks that are hard to short. Their factors aggregate multiple anomaly signals into two composite mispricing measures, designed to be more robust than individual anomaly sorts.

### Factor Construction

**Step 1: Rank stocks on 11 anomaly variables** (each month, cross-sectionally):
- **MGMT cluster (6 anomalies):** net stock issues (NS), composite equity issuance (CEI), accruals (ACC), net operating assets (NOA), asset growth (AG), investment-to-assets (I/A)
- **PERF cluster (5 anomalies):** financial distress (failure probability, FP), O-score (Ohlson 1980), momentum (MOM), gross profitability (GP/A), return on assets (ROA)

**Step 2: Compute composite mispricing score**
- Each stock receives a percentile rank on each applicable anomaly
- MGMT score = average rank across MGMT anomalies
- PERF score = average rank across PERF anomalies
- High score = likely overpriced; Low score = likely underpriced

**Step 3: Sort into portfolios**
- 2×3 sort on size (NYSE median) and composite mispricing score (NYSE 30/70 breakpoints)
- MGMT factor = 1/2(S_low + B_low) − 1/2(S_high + B_high)
- PERF factor = 1/2(S_low + B_low) − 1/2(S_high + B_high)

**Data available at:** [Stambaugh's Wharton page](https://finance.wharton.upenn.edu/~stambaug/)

### Comparison Performance
- In "Best of the Best" (JFQA) [S7], SY4-factor model is **overall winner** in time-series GRS tests
- SY4 beats FF5, q-factor, and Barillas-Shanken 6-factor in time-series domain
- However, in cross-sectional R² tests, SY4 ties with q-factor and FF5

### CRSP Implementation Notes
- Anomaly variables require careful alignment of accounting data with CRSP return dates
- Most MGMT variables are annual (June rebalancing); PERF variables are monthly
- Financial firms (SIC 6000–6999) typically excluded from MGMT sorts due to accrual definitions

---

## 6. Barillas-Shanken (2018) and Factor Comparison Frameworks

### Barillas-Shanken Bayesian Framework [S6]

**Key insight:** When comparing models with *traded* factor portfolios, the alpha of any traded factor not in the model captures mispricing that the model misses. A model is better if it has a higher *maximum Sharpe ratio* achievable from its factors.

**Test statistic:** Closed-form Bayesian model comparison derived from the GRS F-statistic:
```
F = (T−N−K)/N · α'Σ⁻¹α / (1 + μ_f'Ω⁻¹μ_f)
```
where α is the vector of pricing errors, Σ the residual covariance, and Ω the factor covariance.

**Key findings (2018 paper):**
1. Both FF5 and q-factor are **dominated** by models that include a momentum factor
2. HML is **redundant** when momentum (UMD) is present — HML_m (devil-in-the-details HML using current prices) is more useful than the standard HML
3. A 6-factor model with {MKT, SMB, HML_m, RMW, CMA, UMD} emerges as competitive
4. The test framework can compute posterior probabilities for all 2^K possible sub-models given K candidate factors

### "Best of the Best" Rankings (Fama, Hu, and Detzel 2023, JFQA) [S7]

*Time-series domain (GRS F-test, lower is better):*
1. **SY 4-factor** (Stambaugh-Yuan) — overall winner
2. **HXZ q-factor** — second place
3. **FF5 and BS6** — jointly third

*Cross-sectional R² (pairwise Fama-MacBeth R²):*
- Tie among HXZ, FF5, FF4, and BS6 (all comparable)

### Fama-French (2018) Response: "Choosing Factors"
FF counter-argued that HML retains economic content and that the q-factor model's ROE factor (monthly updates) introduces a look-ahead advantage. They also showed that a 6-factor model with momentum is empirically strong but theoretically less motivated [S3].

---

## 7. OOS Evidence and Post-Publication Decay

### McLean-Pontiff (2016) [S12]

**Design:** Natural experiment using publication dates as the start of "post-publication" period across 97 cross-sectional return predictors.

**Key findings:**
- **In-sample → out-of-sample (pre-publication):** Return predictability declines **~26%** (consistent with data mining / statistical artifacts)
- **Out-of-sample → post-publication:** Returns decline an additional **~32%** (total decline: ~58% from in-sample)
- The post-publication decline is larger for anomalies with lower arbitrage costs (easier to trade), consistent with price pressure from informed investors reacting to published research
- The pattern is inconsistent with purely statistical explanations; requires real capital flows responding to academic publications

### When Systematic Strategies Decay (Falck, Rej, Thesmar 2021 / CFM) [S14]

- Published anomalies deliver **~50%** of in-sample performance evaluated OOS
- **Publication year alone** explains ~30% of Sharpe ratio decay across factors
- Every additional year of delay between discovery and publication → ~5ppt increase in Sharpe decay
- Mechanism: two-sided — arbitrage capital flowing in *and* in-sample overfitting

### Factor Information Decay: A Global Study (Flint & Vermaak 2022) [S15]

- Global study confirms that factor Sharpe ratios are systematically lower OOS than in-sample
- Decay is faster in US than international markets (more capital, more efficient)
- Long-only factor exposure decays less than long-short (transaction costs + short constraints)

### Linnainmaa-Roberts (2018): History of the Cross-Section [S10]

- Extended 96 anomalies back to pre-Compustat era (before 1963) using hand-collected data
- Most anomalies are **insignificant or reversed** in the pre-sample period
- Conclusion: the typical anomaly in the literature is likely an artefact of data mining on the 1963–2014 CRSP/Compustat universe

### Jensen-Kelly-Pedersen (2023): Is There a Replication Crisis? [S16]

- Construct 153 factor characteristics in 93 countries
- **Main finding:** Most US factors *do* replicate globally when data access is not an issue; replication failure is often due to data constraints, not false discovery
- However, OOS (out of original sample, both time and geography) performance is materially lower
- Global factor data and Python code available at [jkpfactors.com](https://jkpfactors.com) and GitHub [S17]

### OOS Sharpe Ratios of Key Long-Short Factors

Based on Ken French's published data (through 2024):

| Factor | Model | Approx. In-Sample Sharpe (full history) | Approximate Post-2000 Sharpe |
|---|---|---|---|
| MKT | CAPM | 0.40–0.45 | 0.35–0.40 |
| HML | FF3/FF5 | 0.35–0.40 | 0.10–0.20 (very weak 2017–2020) |
| SMB | FF3/FF5 | 0.20–0.25 | 0.10–0.15 |
| UMD | Carhart | 0.55–0.60 | 0.30–0.45 (crash-adjusted) |
| RMW | FF5 | 0.45–0.55 | 0.40–0.50 |
| CMA | FF5 | 0.35–0.40 | 0.25–0.35 |
| r_{I/A} | q-factor | 0.45–0.55 | 0.35–0.45 |
| r_ROE | q-factor | 0.55–0.65 | 0.45–0.55 |

*Note: These are rough ranges from published academic samples; actual implementable Sharpe ratios are lower after transaction costs, capacity constraints, and timing friction.*

---

## 8. CRSP/Compustat Data Pipeline

### Overview of Data Sources

| Database | Platform | Key Files | Coverage |
|---|---|---|---|
| CRSP Monthly Stock | WRDS | `crsp.msf` (monthly), `crsp.msenames` | 1926–present |
| CRSP Daily Stock | WRDS | `crsp.dsf` | 1926–present |
| CRSP Index/Market | WRDS | `crsp.msi` | Market return, T-bill |
| Compustat Annual | WRDS | `comp.funda` | 1950–present |
| Compustat Quarterly | WRDS | `comp.fundq` | 1962–present |
| CCM Link | WRDS | `crsp.ccmxpf_linktable` | 1950–present |

**Important change:** CRSP's legacy FIZ format was discontinued after December 2024; from January 2025, data uses the new **CIZ (Flat File Format 2.0)** format [S2].

### Step-by-Step Data Pipeline

#### Step 1: Pull CRSP Monthly Stock Data
```python
# WRDS Python API example
import wrds
db = wrds.Connection()

crsp_msf = db.raw_sql("""
    SELECT permno, date, ret, prc, shrout, exchcd, shrcd
    FROM crsp.msf
    WHERE date >= '1963-07-01'
    AND shrcd IN (10, 11)          -- common domestic shares only
    AND exchcd IN (1, 2, 3)        -- NYSE, AMEX, NASDAQ
""")
```

**Key CRSP filters:**
- `shrcd IN (10, 11)`: Ordinary common shares, domestically incorporated
  - 10 = ordinary common shares, no special status
  - 11 = ordinary common shares, no special status (same but different capitalization)
  - Exclude: 12 (foreign incorporated), 14 (foreign ordinary), ADRs (30, 31), REITs (18, 48), etc.
- `exchcd IN (1, 2, 3)`: 1=NYSE, 2=AMEX (now NYSE American), 3=NASDAQ
- **Price filter:** `ABS(prc) > $5` is common but not universal; some researchers use `ABS(prc) >= $1`
- **Delisting returns:** Merge with `crsp.msedelist` to adjust delisting returns (Shumway & Warther 1999 correction)

#### Step 2: Pull Compustat Fundamentals
```python
compustat_annual = db.raw_sql("""
    SELECT gvkey, datadate, fyear,
           at, ceq, pstkl, txditc, seq, revt, cogs, xsga, xint, act, lct
    FROM comp.funda
    WHERE indfmt = 'INDL'          -- industrial format (exclude financials if needed)
    AND datafmt = 'STD'
    AND popsrc = 'D'               -- domestic population
    AND consol = 'C'               -- consolidated statements
    AND datadate >= '1963-01-01'
""")
```

**Book equity (BE) construction** (Davis, Fama, French 2000 convention):
```
BE = SEQ (or CEQ + PSTK or AT - LT)
   + TXDITC (deferred taxes and ITC, if available)
   - PSTKRV (preferred stock redemption value, or PSTKL or UPSTK)
```
Priority order: SEQ → CEQ+PSTKQ → AT-LT

**Operating profitability (for RMW):**
```
OP = (REVT - COGS - XSGA - XINT) / BE_{t-1}
```
Missing XSGA or XINT: set to zero rather than drop observation (FF convention)

#### Step 3: Link CRSP to Compustat via CCM
```python
ccm_link = db.raw_sql("""
    SELECT gvkey, lpermno AS permno, linktype, linkprim, 
           linkdt, linkenddt
    FROM crsp.ccmxpf_linktable
    WHERE linktype IN ('LC', 'LU')   -- LC=confirmed, LU=unconfirmed
    AND linkprim IN ('P', 'C')       -- primary or primary-combined
""")
```

**Link type filter (standard practice):**
- Keep: `LC` (link researched and confirmed), `LU` (link not researched)
- Drop: `LN` (no valid CRSP permno exists), `LS` (link valid for only partial period when multiple PERMNOs exist), `LX`, `LD`

**Date filter:** For a given fiscal year end (datadate), the CCM link must be valid:
```sql
linkdt <= datadate AND (linkenddt >= datadate OR linkenddt IS NULL)
```

#### Step 4: Standard Timing Conventions

**Annual sort (FF convention):**
- Use Compustat fiscal year ending in calendar year t−1
- Apply to portfolios formed in **July of year t** through **June of year t+1**
- Exception for B/M: market equity from **December of year t−1** (to avoid look-ahead)
- Reporting lag: 6-month gap ensures annual financials are publicly available

**Quarterly sort (q-factor convention for ROE):**
- Use most recently *announced* quarterly earnings (`RDQ` in comp.fundq)
- Only use data within 6 months of current portfolio formation date
- Effective: earnings can be used 1 month after announcement date (`RDQ`)

#### Step 5: NYSE Breakpoints for Portfolio Sorts

```python
# NYSE breakpoints (size example)
nyse_stocks = merged_df[merged_df['exchcd'] == 1]
size_median = nyse_stocks['mktcap'].quantile(0.5)

# BM breakpoints
bm_30 = nyse_stocks['bm'].quantile(0.30)
bm_70 = nyse_stocks['bm'].quantile(0.70)
```

**Critical detail:** Breakpoints are always calculated using **NYSE-listed stocks only**, then applied to all NYSE/AMEX/NASDAQ stocks. This is non-trivial: NASDAQ and AMEX stocks would shift breakpoints significantly (many small firms).

#### Step 6: Value-Weighted Returns and Lag Weights

```python
# Use lagged market cap as weight to avoid look-ahead
portfolios['weight'] = portfolios.groupby('portfolio')['mktcap'].shift(1)
factor_return = (portfolios['ret'] * portfolios['weight']).sum() / portfolios['weight'].sum()
```

### Ken French Data Library as Validation Benchmark [S2]

After constructing factors, compare to [mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):
- Target correlation with published series ≥ 0.98 (R² ≥ 0.96) is considered a successful replication
- Tidy Finance achieves R² = 0.987 for SMB, 0.962 for HML (3-factor), and 0.987/0.932/0.942/0.949 for SMB/HML/RMW/CMA (5-factor) [S13]
- Residual discrepancies arise from undisclosed minor data filters and exact delisting treatment

### Common Pitfalls
1. **Delisting return bias:** Ignoring delisting returns biases returns upward, especially for distress-related factors
2. **January effect:** Many value/size results are concentrated in January; sensitivity analysis is advisable
3. **Micro-cap contamination:** Using equal weights amplifies small stocks; value weights are standard for factor construction but equal-weight test portfolios reveal more anomaly variation
4. **CRSP-Compustat merge artifacts:** Multiple GVKEYs per PERMNO or vice versa; `linkprim IN ('P','C')` resolves most cases
5. **Fiscal year heterogeneity:** Not all firms have December fiscal year-ends; June rebalancing accommodates this with the 6-month lag, but early or late fiscal year-ends create timing issues

---

## 9. Open-Source Code and Replication Packages

### Python Packages

| Package | Source | Notes |
|---|---|---|
| `openassetpricing` | `pip install openassetpricing` | Downloads Chen-Zimmermann (2022) factor data; 212+ anomaly signals; CRSP/Compustat-based |
| `frds` | `pip install frds` | Financial Research Data Services; WRDS connectivity, factor construction |

### R Packages

| Package | Source | Notes |
|---|---|---|
| `tidyfinance` | `install.packages("tidyfinance")` | Companion to Tidy Finance; WRDS/CRSP/Compustat download helpers; `download_data("wrds_crsp_monthly")` |
| `OpenSourceAP.DownloadR` | See openassetpricing.com | Downloads Chen-Zimmermann data to R |
| `frenchdata` | `install.packages("frenchdata")` | Downloads factors directly from Ken French's data library |

### GitHub Repositories

| Repository | Language | Stars | Description |
|---|---|---|---|
| [OpenSourceAP/CrossSection](https://github.com/OpenSourceAP/CrossSection) | Python/Stata/R/SAS | ★949 | Chen & Zimmermann (2022) — 212 anomalies replicated from CRSP/Compustat; companion to openassetpricing.com |
| [OpenSourceAP/CrossSectionDemos](https://github.com/OpenSourceAP/CrossSectionDemos) | R | ★56 | Simple demo code using the open-source asset pricing data |
| [bkelly-lab/ReplicationCrisis](https://github.com/bkelly-lab/ReplicationCrisis) | R/SAS (original) | ★366 | Jensen-Kelly-Pedersen (2023) code for 153 global factors |
| [bkelly-lab/jkp-data](https://github.com/bkelly-lab/jkp-data) | Python | ★19 | New Python rewrite of JKP global factor construction |
| [tidy-finance.org](https://www.tidy-finance.org) | R + Python | — | Comprehensive textbook code; Chapter "Replicating Fama-French Factors" fully works with WRDS credentials |

### Data Download Endpoints

| Resource | URL | Access |
|---|---|---|
| Ken French Data Library | mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html | Free |
| Open Source Asset Pricing | openassetpricing.com/data | Free |
| Global Factor Data (JKP) | jkpfactors.com | Free |
| q-factor data | global-q.org | Free |
| AQR factor data | aqr.com/insights/datasets | Free |
| CRSP/Compustat | WRDS (wrds-www.wharton.upenn.edu) | Subscription (academic) |

---

## 10. Evidence Table

| Model | Paper | Key In-Sample Metric | OOS / Post-Pub Evidence | Data Period | Replication Code? |
|---|---|---|---|---|---|
| FF3 | Fama-French (1993, JFE) [S1] | SMB 0.20%/mo, HML 0.40%/mo; explained most of cross-section anomalies at time | HML severely weakened post-2017; SMB weak post-1980; JKP confirms survival globally with caveats | Jul 1963–present | ✅ Tidy Finance R/Python [S13]; openassetpricing [S18] |
| Carhart 4F | Carhart (1997, JF) [S8] | UMD 0.72%/mo (t=3.41 in HXZ sample); significant fund performance sorting | Post-publication momentum crashes (2009, -84% in one month); OOS Sharpe roughly halved post-2000 | Jan 1927–present | ✅ Tidy Finance; Ken French library |
| FF5 | Fama-French (2015, JFE) [S3] | RMW 0.35%/mo, CMA 0.30%/mo; reduces anomaly count; leaves small-growth problem | RMW more robust than HML OOS; CMA modest; HML redundant per BS2018 | Jul 1963–present | ✅ Tidy Finance [S13]; Ken French library [S2] |
| q-factor | Hou-Xue-Zhang (2015, RFS) [S4] | r_{I/A} 0.45%/mo (t=4.95), r_{ROE} 0.58%/mo (t=4.81); beats FF3/Carhart on 35 anomalies | Second-ranked in Best-of-Best JFQA; competitive Sharpe | Jan 1972–present | ✅ global-q.org; openassetpricing |
| q5 | Hou-Mo-Xue-Zhang (2021, RF) [S9] | Improved anomaly coverage over q; r_Eg significant | Not yet extensively benchmarked OOS | Jan 1967–present | ✅ global-q.org |
| SY 4-factor | Stambaugh-Yuan (2017, RFS) [S5] | MGMT and PERF factors highly significant; wins Best-of-Best in GRS time-series test | Overall winner in JFQA comparison [S7]; fewer studies of pure OOS | Jan 1967–present | ✅ Wharton mispricing measure data |
| BS 6-factor | Barillas-Shanken (2018, JF) [S6] | Bayesian posterior probability favors momentum-augmented models; HML_m + RMW + CMA + UMD | Jointly third in Best-of-Best [S7]; outperforms FF5 in spanning tests | Jul 1963–present | ✅ Partial (factors from Ken French + Asness) |
| McLean-Pontiff | McLean-Pontiff (2016, JF) [S12] | 97 anomalies: in-sample t-stats significant | OOS: -26% decay; post-pub: additional -32%; total ~58% decay | Various | — (analysis not factor construction) |
| JKP Global | Jensen-Kelly-Pedersen (2023, JF) [S16] | 153 chars in 93 countries; most US factors replicate globally | Most survive with data access; OOS lower; no "replication crisis" per se | 1950–present (varies) | ✅ github.com/bkelly-lab [S17] |

---

## 11. Sources

**[S1]** Fama, E.F., and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds." *Journal of Financial Economics*, 33(1), 3–56. https://doi.org/10.1016/0304-405X(93)90023-5

**[S2]** Kenneth R. French Data Library. (Continuously updated). https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html — *Primary validation benchmark; description of FF5 factor construction at https://mba.tuck.dartmouth.edu/pages/faculty/ken.FRENCH/Data_Library/f-f_5_factors_2x3.html*

**[S3]** Fama, E.F., and French, K.R. (2015). "A Five-Factor Asset Pricing Model." *Journal of Financial Economics*, 116(1), 1–22. https://doi.org/10.1016/j.jfineco.2014.10.010

**[S4]** Hou, K., Xue, C., and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach." *Review of Financial Studies*, 28(3), 650–705. https://doi.org/10.1093/rfs/hhu068 — *Full PDF: https://global-q.org/uploads/1/2/2/6/122679606/houxuezhang2015rfs.pdf*

**[S5]** Stambaugh, R.F., and Yuan, Y. (2017). "Mispricing Factors." *Review of Financial Studies*, 30(4), 1270–1315. https://doi.org/10.1093/rfs/hhw107 — *NBER WP: http://nber.org/papers/w21533; mispricing data: https://finance.wharton.upenn.edu/~stambaug/*

**[S6]** Barillas, F., and Shanken, J. (2018). "Comparing Asset Pricing Models." *Journal of Finance*, 73(2), 715–754. https://doi.org/10.1111/jofi.12607 — *Working paper PDF: https://fnce.wharton.upenn.edu/wp-content/uploads/2017/10/BarillasShanken-9.21.17.pdf*

**[S7]** Fama, E.F., Hu, G.X., and Detzel, A.L. (2023). "Best of the Best: A Comparison of Factor Models." *Journal of Financial and Quantitative Analysis*. https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/best-of-the-best-a-comparison-of-factor-models/B48456FE562673C373C23A062E6A10C8

**[S8]** Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance." *Journal of Finance*, 52(1), 57–82. https://doi.org/10.1111/j.1540-6261.1997.tb03808.x

**[S9]** Hou, K., Mo, H., Xue, C., and Zhang, L. (2021). "An Augmented q-Factor Model with Expected Growth." *Review of Finance*, 25(1), 1–41. https://doi.org/10.1093/rof/rfaa031 — *Data and slides: https://global-q.org*

**[S10]** Linnainmaa, J.T., and Roberts, M.R. (2018). "The History of the Cross-Section of Stock Returns." *Review of Financial Studies*, 31(7), 2606–2649. https://doi.org/10.1093/rfs/hhy030

**[S11]** Harvey, C.R., Liu, Y., and Zhu, H. (2016). "…and the Cross-Section of Expected Returns." *Review of Financial Studies*, 29(1), 5–68. https://doi.org/10.1093/rfs/hhv059

**[S12]** McLean, R.D., and Pontiff, J. (2016). "Does Academic Research Destroy Stock Return Predictability?" *Journal of Finance*, 71(1), 5–32. https://doi.org/10.1111/jofi.12365

**[S13]** Scheuch, C., Voigt, S., and Weiss, P. (Tidy Finance). "Replicating Fama-French Factors with R." https://www.tidy-finance.org/r/replicating-fama-and-french-factors.html — *Full textbook at tidy-finance.org; `tidyfinance` R package on CRAN*

**[S14]** Falck, A., Rej, A., and Thesmar, D. (2022). "When Do Systematic Strategies Decay?" *Quantitative Finance*, 22(11), 1955–1969. https://doi.org/10.1080/14697688.2022.2098810 — *Working paper: https://arxiv.org/pdf/2105.01380*

**[S15]** Flint, E., and Vermaak, R. (2022). "Factor Information Decay: A Global Study." *Journal of Portfolio Management*. SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3986499

**[S16]** Jensen, T.I., Kelly, B., and Pedersen, L.H. (2023). "Is There a Replication Crisis in Finance?" *Journal of Finance*, 78(5), 2465–2518. https://doi.org/10.1111/jofi.13249 — *Data: https://jkpfactors.com*

**[S17]** Kelly, B. et al. GitHub repositories: `bkelly-lab/ReplicationCrisis` (★366, SAS/R) and `bkelly-lab/jkp-data` (★19, Python). https://github.com/bkelly-lab/jkp-data

**[S18]** Chen, A., and Zimmermann, T. (2022). "Open Source Cross-Sectional Asset Pricing." *Critical Finance Review*, 11, 207–264. — *GitHub: https://github.com/OpenSourceAP/CrossSection (★949); pip: `openassetpricing`; web: https://www.openassetpricing.com*

**[S19]** CRSP/Compustat Merged Database Guide. (2026). https://www.crsp.org/wp-content/uploads/guides/CRSP_Compustat_Merged_Database_Guide.pdf — *CCM linking documentation*

**[S20]** WRDS. "Linking CRSP with Compustat." https://wrds-www.wharton.upenn.edu/pages/wrds-research/database-linking-matrix/linking-compustat-with-crsp/

**[S21]** Scheuch, C., Voigt, S., and Weiss, P. "WRDS, CRSP, and Compustat with R." Tidy Finance. https://www.tidy-finance.org/r/wrds-crsp-and-compustat.html

**[S22]** Fama, E.F., and French, K.R. (2016). "Dissecting Anomalies with a Five-Factor Model." *Review of Financial Studies*, 29(1), 69–103.

---

## Gaps and Open Questions

1. **Exact delisting return treatment:** The specific method for handling delisting returns (CRSP `msedelist`) differs across studies; this can affect small-cap factor returns by 10–50 bps/year.

2. **Transaction cost estimates for net premia:** Gross Sharpe ratios are reported throughout; actual net Sharpe ratios depend on implementation (capacity, rebalancing frequency, borrow costs for shorts), which vary widely by practitioner.

3. **Post-2020 evidence on q5 and SY4:** Comprehensive OOS studies of the q5 model and Stambaugh-Yuan factors since 2020 are limited. Post-COVID factor behavior (especially momentum and value) warrants fresh empirical analysis.

4. **Conditional factor exposure / time-varying betas:** This brief covers unconditional factor models; time-varying versions (Ferson-Schadt, conditional CAPM) are not addressed.

5. **International replication:** Factor premia outside the US are substantially weaker (JKP find that global evidence is supportive but magnitudes smaller); this brief focuses on US CRSP universe.
