# Research Brief: Cross-Asset Information Factors in Equity Models

**Task ID:** T5  
**Date:** 2026-04-09  
**Scope:** Options-implied signals, credit/bond signals, term structure signals, integration with factor frameworks, data sourcing

---

## 1. Options-Implied Signals

### 1.1 VIX and the Variance Risk Premium (VRP)

**Canonical paper:** Bollerslev, Tauchen & Zhou (2009) [S1] — *Expected Stock Returns and Variance Risk Premia*, Review of Financial Studies 22(11).

**Construction:** VRP is defined as the difference between the risk-neutral (options-implied) expectation of future variance and the realized variance measured from high-frequency intraday data:

$$\text{VRP}_t = \underbrace{\text{IV}_t}_{\text{VIX}^2/12} - \text{RV}_t$$

where $\text{IV}_t$ is the CBOE "model-free" VIX squared (annualized, divided to monthly units) and $\text{RV}_t = \sum_{j=1}^{n} r_{t-1+j/n}^2$ is the realized variance from 5-minute intraday S&P 500 returns. The VRP is almost always positive (average ≈ 18.3 percentage points²), reflecting that investors systematically overpay for variance insurance.

**Theoretical grounding:** The BTZ model embeds Epstein-Zin-Weil recursive preferences with stochastic volatility-of-volatility ($q_t$). The equity risk premium decomposes into (i) a consumption risk term $\gamma\sigma^2_{g,t}$ and (ii) a volatility risk premium $(1-\theta)\kappa_1^2(A_q^2\phi_q^2 + A_\sigma^2)q_t$. The VRP isolates $q_t$ — the component driving intermediate-horizon predictability. The model calibrations predict a hump-shaped $R^2$ profile peaking at the quarterly horizon, exactly what is found empirically.

**In-sample results (1990–2007):**
| Horizon | $R^2$ (VRP alone) | $R^2$ (VRP + P/E) |
|---------|-------------------|-------------------|
| 1 month | ~1–2% | ~3% |
| 1 quarter | **~4–5%** | **~6–7%** |
| 6 months | ~2–3% | ~4% |
| 1 year | ~1% | ~2–3% |

VRP dominates the P/E ratio, default spread, dividend yield, term spread, and CAY (Lettau-Ludvigson consumption-wealth ratio) at the quarterly horizon.

**OOS evidence:** Byun (2018) [S2] conducts a comprehensive OOS evaluation of VRP predictability. The VRP survives OOS tests at the quarterly horizon, though with somewhat smaller $R^2$ than in-sample — consistent with the general Goyal-Welch (2008) [S3] finding that many predictors fade OOS. The VRP is more robust than most alternatives because it has a clean structural interpretation (q-measure minus p-measure variance). Bollerslev et al. (2015) extend to international markets, finding VRP-based equity premium predictability in 6 out of 7 G7 markets at quarterly horizons [S4].

**Cross-sectional use:** VRP is primarily a market-timing (time-series) signal. For cross-sectional applications, the firm-level analog — individual stock IV minus realized vol — has been proposed, but this is less standard. The aggregate VRP is more naturally used to time factor exposures (see §4.2).

**Data:** VIX from CBOE or FRED (`VIXCLS` series, daily 1990–present, free). Realized variance requires high-frequency data (e.g., Oxford-Man Institute, WRDS TAQ). VRP itself is downloadable from Hao Zhou's Fed website.

---

### 1.2 Firm-Level Implied Volatility Spread (IV Spread)

**Canonical paper:** Cremers & Weinbaum (2010) [S5] — *Deviations from Put-Call Parity and Stock Return Predictability*, Journal of Financial and Quantitative Analysis 45(2).

**Construction:** For each stock, compute the average IV difference between matched call and put options with the same strike and expiration:
$$\text{IV-Spread}_i = \overline{\text{IV}^{\text{call}}_{i,K,T} - \text{IV}^{\text{put}}_{i,K,T}}$$

Under strict put-call parity, calls and puts with identical strikes and maturities should have the same IV. Persistent deviations — especially positive (calls more expensive than puts) — reflect informed buying of calls by traders with positive private information.

**Results:** Stocks in the top quintile of IV spread outperform the bottom quintile by **50 bps per week** after controlling for size, book-to-market, and momentum. The effect is stronger for smaller stocks with higher information asymmetry.

**Economic interpretation:** Consistent with informed trading migrating to options before stock prices fully reflect information [S6] (Pan & Poteshman 2006), rather than pure mispricing. Stocks with high IV spread before earnings announcements show larger subsequent earnings surprises.

**OOS:** The IV spread is a high-turnover signal (weekly rebalancing). Given its informed-trading basis, partial persistence is expected as information gradually impounds into prices. No comprehensive OOS study exists, but the signal's economic mechanism is robust.

**CRSP mergeable:** Yes, via OptionMetrics SECID→PERMNO link (see §5.1).

---

### 1.3 Implied Volatility Skew (IV Smirk)

**Canonical paper:** Xing, Zhang & Zhao (2010) [S7] — *What Does the Individual Option Volatility Smirk Tell Us About Future Equity Returns?*, JFQA 45(3).

**Construction:** IV skew is defined as the difference between OTM put IV and ATM call IV:
$$\text{SKEW}_i = \text{IV}^{\text{put}}_{i, \Delta=0.20} - \text{IV}^{\text{call}}_{i, \Delta=0.50}$$

A steep negative smirk (expensive OTM puts) signals elevated crash risk or bearish sentiment.

**Results:** Stocks with the *steepest* smirks in the current quarter earn significantly lower returns in the subsequent quarter. The long-short portfolio based on IV skew earns approximately **10.9% per year** (alpha after Fama-French three-factor adjustment). The effect is not explained by earnings uncertainty, short-sale constraints, or liquidity.

**Economic mechanism:** OTM puts reflect informed investors hedging against known negative information. The skew predicts crashes and bad earnings. It thus serves as a forward-looking measure of downside risk.

**Cross-sectional use:** IV skew is a natural firm-level cross-sectional predictor. It is included in large-scale anomaly zoo studies (e.g., Green et al. 2017) and retains significance in double-sorts with size, momentum, and value.

---

### 1.4 Option-Implied Skewness and Kurtosis

**Canonical papers:**
- **Conrad, Dittmar & Ghysels (2013)** [S8] — *Ex Ante Skewness and Expected Stock Returns*, Journal of Finance. Uses the Bakshi-Kapadia-Madan (2003) method to extract risk-neutral skewness (SKEW) and kurtosis (KURT) from option prices across the full moneyness range. Finds **negative cross-sectional relationship**: stocks with higher (less negative / more positively skewed) risk-neutral return distributions earn *lower* future returns. Consistent with investors paying up for lottery-like payoffs.
- **Bali, Hu & Murray (2019)** [S9] — *Option Implied Volatility, Skewness, and Kurtosis and the Cross-Section of Expected Stock Returns*, SSRN #2322945 (Georgetown working paper). Jointly examines IV level, RN skewness, and RN kurtosis as cross-sectional predictors. Finds a negative skewness premium: low-skewness stocks earn 20–30 bps/month more than high-skewness stocks. Kurtosis has a positive premium (high kurtosis → high expected returns), suggesting compensation for tail risk.
- **Bali & Murray (2013)** [S10] — *Does Risk-Neutral Skewness Predict the Cross-Section of Equity Option Portfolio Returns?*, JFQA. Confirms the skewness premium in option portfolios.

**Bakshi-Kapadia-Madan (BKM) formulas:** Compute portfolio of OTM calls and puts weighted by $1/K^2$:
$$W_t = \int_F^\infty \frac{2(1-\ln(K/F))}{K^2} C_t(K) dK - \int_0^F \frac{2(1+\ln(F/K))}{K^2} P_t(K) dK$$

Then skewness $= E^Q[(r-\mu)^3]/\text{Var}^{3/2}$. Requires interpolation across strikes from OptionMetrics.

**OOS evidence:** Moderate. The lottery-demand mechanism (Barberis & Huang 2008) predicts this relationship should persist. The signal is relatively low turnover (monthly).

---

### 1.5 Option-Implied Correlations and Correlation Risk Premium

**Canonical paper:** Driessen, Maenhout & Vilkov (2009) [S11] — *The Price of Correlation Risk: Evidence from Equity Options*, Journal of Finance 64(3).

**Construction:** Compare the implied correlation from the S&P 100 index options to the average pairwise implied correlation of constituent stocks:
$$\text{CRP}_t = \text{Implied corr from index IV} - \overline{\text{Average pairwise stock IVs}}$$

The index straddle is more expensive than the portfolio of single-stock straddles, implying a positive price of correlation risk. A dispersion trade — short index variance, long single-stock variance — earns a risk premium.

**Results:** The correlation risk premium is large (approximately −0.10 per month for the dispersion strategy) and cannot be explained by standard risk factors. Straddle returns on stocks with higher factor loadings on the index (higher implied correlation) earn lower returns, consistent with a priced correlation risk factor.

**Equity factor application:** The level and change in implied correlation can serve as:
1. A macro conditioning variable for equity factor expected returns
2. A regime indicator for when diversification benefits collapse
3. Input to estimating dynamic correlations in portfolio construction

**Data:** S&P 100 index options from CBOE; constituent option data from OptionMetrics.

---

### 1.6 Options Order Flow and Volume Signals

#### Put-Call Ratio (Directional Flow)
**Canonical paper:** Pan & Poteshman (2006) [S12] — *The Information in Option Volume for Future Stock Prices*, Review of Financial Studies 19(3).

**Construction:** Using CBOE proprietary data, construct put-call ratios from volume initiated by buyers opening new positions (excludes closing trades and non-directional hedges):
$$\text{PC-Ratio}_i = \frac{\text{Volume}^{\text{put, buyer-initiated, open}}}{\text{Volume}^{\text{call, buyer-initiated, open}}}$$

**Results:** Stocks with *low* put-call ratios (more call buying) outperform stocks with *high* ratios by **>40 bps the next day** and **>1% over the next week**. The signal is strongest for stocks with higher concentrations of sophisticated (non-public) traders. The predictability stems from information, not market-wide sentiment.

**Limitation:** The full CBOE dataset (with trade initiator flags) is proprietary and not available through WRDS. Public signed-volume proxies (e.g., Lee-Ready algorithm applied to OPRA) are noisier alternatives.

#### Option-to-Stock Volume Ratio (O/S)
**Canonical paper:** Johnson & So (2012) [S13] — *The Option to Stock Volume Ratio and Future Returns*, Journal of Financial Economics 106(2).

**Construction:**
$$O/S_i = \frac{\text{Total option volume}_i}{\text{Total stock volume}_i}$$

**Logic:** When short-sale costs are high, informed bearish investors migrate to the options market. High O/S reflects relatively more trading in options vs. stocks, indicating negative private information that equity short-sellers cannot easily exploit.

**Results:** Firms in the lowest O/S decile outperform the highest decile by **0.34% per week** (after controls). O/S is more informative before earnings announcements and for stocks with high short-sale costs. The effect persists in both long and short legs.

**CRSP mergeable:** Yes, via OptionMetrics. O/S can be computed using OptionMetrics volume data merged with CRSP share volume.

---

## 2. Credit / Bond Signals

### 2.1 Corporate Bond Spreads and Equity Return Prediction

**Canonical work:** Fama & French (1989) [S14] first documented that the default spread (BAA minus AAA corporate yield) predicts both stock and bond returns, capturing business cycle variation in expected returns. High default spreads during recessions predict high subsequent equity returns.

**Gebhardt, Hvidkjaer & Swaminathan (2005)** [S15] — *The Cross-Section of Expected Corporate Bond Returns: Betas or Characteristics?*, Journal of Financial Economics 75(1). Establish that corporate bond pricing contains systematic risk exposures (default and term factors) that are related to equity market exposures. The link between bond and stock expected returns stems from shared exposure to macroeconomic state variables.

**Mechanism:** Credit spreads contain information about:
1. **Default probability** (firm-specific distress)
2. **Liquidity premium** (time-varying transaction costs)
3. **Systematic risk premium** (compensation for bearing recession risk)

For equity investors, *changes* in credit spreads are particularly informative. Firms whose credit spreads widen are experiencing either deteriorating fundamentals or tighter financial conditions — both of which predict lower equity returns.

**Avramov, Chordia, Jostova & Philipov (2007)** [S16] — *Momentum and Credit Rating*, Journal of Finance 62(5). Show that momentum profits concentrate almost entirely among low-credit-quality firms. This directly links credit information to equity factor returns: momentum is a credit phenomenon, not just a price phenomenon. The momentum-credit interaction is robust and suggests that credit ratings can be used as a conditioning variable for equity momentum strategies.

**Bai, Bali & Wen (2019)** [S17] — *Common Risk Factors in the Cross-Section of Corporate Bond Returns*, Journal of Financial Economics 131(3). Construct bond-specific risk factors (market, size, value, downside risk, liquidity, credit risk). The downside risk factor for bonds is the strongest predictor of future bond returns. These factors are linked to equity factors via shared firm characteristics, enabling cross-asset factor integration.

**Gomes & Schmid (2010)** [S18] — *Levered Returns*, Journal of Finance 65(2). Structural model: since equity is a call option on assets, financial leverage mechanically links credit spreads and expected equity returns. Firms with higher leverage/credit risk should have higher equity expected returns. This provides the theoretical justification for using credit spread changes as equity conditioning signals.

---

### 2.2 CDS-Equity Basis and Capital Structure Arbitrage

**Merton (1974)** [S19] model: In Merton's structural credit model, both equity and debt are contingent claims on firm asset value $V_t$ following:
$$dV_t = \mu V_t dt + \sigma_V V_t dW_t$$

Equity value: $E_t = V_t \cdot N(d_1) - D e^{-rT} N(d_2)$  
CDS spread ≈ $\lambda(1-\text{RR})$ where $\lambda$ is the default intensity implied by the model.

**CDS as equity signal:** CDS spreads provide a continuous, real-time measure of credit risk that can:
- Predict equity returns when they diverge from what structural models imply
- Serve as a high-frequency proxy for firm distress
- Enable *capital structure arbitrage* — trading the gap between CDS-implied equity value and observed equity price

**Capital structure arbitrage:** Yu (2006) [S20] constructs a strategy exploiting mispricing between CDS market spreads and Merton-model implied spreads. When CDS spreads exceed model-implied levels, the stock is "too cheap" (convergence trade: long equity, buy CDS protection). The strategy generates positive returns but with significant tail risk during credit crises.

**Markit CDS as conditioning variable:** IHS Markit CDS spreads (5-year senior unsecured, available on WRDS from 2001) allow construction of:
1. **CDS-implied default probability** (annualized hazard rate ≈ CDS spread / (1-RR))
2. **CDS spread change** as a momentum signal in the credit market
3. **CDS-equity divergence** for capital structure arbitrage signals

**CRSP merge:** Markit CDS links to CRSP via ticker and CUSIP matching. Cross-referencing via Compustat (gvkey→permno) is the most reliable method. The WRDS Markit CDS database (`markit_cds`) covers ≈3,000+ U.S. reference entities from 2001 with daily observations.

---

### 2.3 Distance-to-Default (Merton DD) as an Equity Factor

**Canonical paper:** Vassalou & Xing (2004) [S21] — *Default Risk in Equity Returns*, Journal of Finance 59(2).

**Construction (iterative KMV method):**
1. Use Merton model: $E = V N(d_1) - D e^{-rT} N(d_2)$; $\sigma_E E = N(d_1) \sigma_V V$
2. Iterative solving: use equity prices and balance sheet data to back out $V_t$ and $\sigma_V$
3. Distance-to-default: $\text{DD} = \frac{\ln(V/D) + (\mu - \sigma_V^2/2)T}{\sigma_V \sqrt{T}}$
4. Default probability: $N(-\text{DD})$

**Main findings:**
- High-DD firms (far from default) earn lower returns than low-DD firms in cross-section
- But the SIZE and B/M effects largely *disappear* once DD is controlled — Vassalou & Xing argue that size and value premia are *default risk premia*
- Firms with recent improvement in DD earn higher returns (DD momentum)

**Distress Risk Puzzle:** Campbell, Hilscher & Szilagyi (2008) [S22] — *In Search of Distress Risk*, Journal of Finance 63(6). Using a dynamic logit model with both accounting and market variables (leverage, profitability, past stock return, stock volatility, relative size), they construct a comprehensive failure probability measure. The puzzle: **financially distressed stocks have anomalously LOW returns** since 1981, even though they have high betas and high volatility. This is the opposite of what a risk-based story would predict.

**Comparison:**
| Approach | Measure | Equity signal direction | Puzzle? |
|----------|---------|------------------------|---------|
| Merton DD (KMV) | Structural: asset value / debt | High DD → low return (risk premium) | No |
| CHS logit | Reduced form: accounting + market | High failure prob → low return | Yes — distress puzzle |

The distress puzzle suggests behavioral or limits-to-arbitrage explanations: distressed stocks are harder to short (high short interest fees), and retail investors may overpay for lottery-like distressed stocks.

**Data requirements:** Balance sheet (Compustat) + equity prices (CRSP) for Merton DD. CHS failure probability requires: log net income to assets, log total liabilities to total assets, log cash-to-assets, log market equity, excess return over past year, stock return volatility (daily over past 3 months).

---

## 3. Term Structure Signals

### 3.1 Yield Curve Factors as Equity Predictors

**Fama & French (1989)** [S14] — *Business Conditions and Expected Returns on Stocks and Bonds*, Journal of Financial Economics 25(1). The **default spread** (BAA−AAA) and **term spread** (10Y−3M Treasury) jointly forecast equity returns. Both spreads are high during recessions/expansions transitions, when required returns are high. The term spread captures the slope of the yield curve and is associated with the investment opportunity set.

**Three yield curve factors:**
| Factor | Definition | Equity prediction |
|--------|-----------|-------------------|
| **Level** | 10Y Treasury yield | Negative: high rates → lower equity valuations |
| **Slope** (term spread) | 10Y − 3M yield | Positive: steep curve → high future equity returns |
| **Curvature** | 2×2Y − (10Y + 3M) | Moderate; hump signals uncertainty |

**Term spread as predictor:** A steep yield curve (positive term spread) predicts high future stock returns, both time-series (market) and in differential sector/factor returns:
- **Investment grade vs. high yield** bonds: term spread is particularly important for investment grade
- **Value vs. growth:** Value stocks have shorter cash flow duration; their premium is higher when term spreads are wide
- **Small vs. large:** Small-cap premium increases when the term spread widens

**OOS evidence:** Goyal & Welch (2008) [S3] find that the term spread has weak OOS predictive power for equity premium when evaluated in a simple AR benchmark. However, Faria & Verona (2019) [S23] show that long-run cycles in the term spread have robust OOS predictability. The term spread works better as a **conditioning variable** for factor timing than as a standalone return predictor.

**Data:** FRED provides `GS10` (10-year constant maturity), `TB3MS` (3-month bill), and the term spread series `T10Y3M`. No subscription required.

---

### 3.2 Stock-Bond Correlation Regimes and Equity Factor Timing

**Flight-to-quality regimes:** The stock-bond correlation is not constant. Campbell, Sunderam & Viceira (2017) [S24] show that the correlation switches sign depending on the inflation/growth regime:
- **Pre-1997:** Positive correlation (inflation-driven economy; bonds and stocks both suffer in inflation shocks)
- **Post-1997:** Negative correlation (growth-driven; bonds are safe haven during equity selloffs)
- **Post-2022:** Positive correlation re-emerging (inflation shocks drive both down simultaneously)

**Implications for equity factor timing:**
1. When stock-bond correlation turns negative (flight-to-quality), **momentum strategies** tend to crash (crowded positions unwind)
2. **Value stocks** (short-duration assets) hold up better than **growth stocks** (long-duration) when real rates rise
3. **Low-beta/defensive equity** can be timed using the 10-year Treasury yield as a conditional variable
4. **Crisis alpha factors** (tail-hedging strategies) activate specifically when stock-bond correlation is negative

**Regime detection:** Standard DCC-GARCH or Markov-switching models can be used to estimate the time-varying stock-bond correlation. The current correlation level (or its change) can serve as an input to factor allocation models.

---

## 4. Integration with Factor Frameworks

### 4.1 Cross-Asset Signals in IPCA and ML Models

**IPCA with cross-asset conditioning instruments:**

Kelly, Pruitt & Su (2019) [S25] — *Characteristics Are Covariances: A Unified Model of Risk and Return*, Journal of Financial Economics. In IPCA, latent factors $f_t$ are characterized via time-varying betas $\beta_{i,t} = Z_{i,t}\Gamma$, where $Z_{i,t}$ is the matrix of characteristics. Cross-asset signals enter as additional rows in $Z_{i,t}$:

| Standard IPCA instruments | Cross-asset extensions |
|--------------------------|----------------------|
| Book-to-market, size, momentum | IV spread (from OptionMetrics) |
| Profitability, investment | IV skew (crash risk) |
| Past returns | CDS-implied default probability |
| Analyst coverage | Bond credit spread level/change |
| | Distance-to-default (Merton DD) |

Including options-implied signals as conditioning instruments allows the model to identify factor betas that respond to information in derivative markets. For example, a firm's sensitivity to the aggregate market factor might be better estimated using its IV spread as a conditioning variable than using trailing equity returns alone.

**Büchner & Kelly (2022)** [S26] — *A Factor Model for Option Returns*, Journal of Financial Economics 143(3). Apply IPCA directly to *option* returns, using contract-level characteristics (moneyness, time-to-expiration, delta) as instruments. The resulting latent factors span information in option-implied quantities. The model's latent factors are interpretable as volatility, term structure, and skewness factors that also predict equity returns.

**Bali, Beckmeyer & Goyal (2023)** [S27] — *A Joint Factor Model for Bonds, Stocks, and Options*, Swiss Finance Institute working paper. Propose a parsimonious joint model motivated by structural credit risk theory. By extending IPCA across asset classes, they extract common latent factors that price bonds, stocks, and options simultaneously. Key finding: joint factors contain information about future equity returns that is not captured by equity-only factor models. This is the most direct application of cross-asset IPCA for equity prediction.

**Neural network / ML models:**
Cross-asset features have been incorporated as input variables in neural network equity models:
- **Gu, Kelly & Xiu (2020)** [S28] — *Empirical Asset Pricing via Machine Learning*: use 94 firm characteristics. Extensions adding IV spread, IV skew, and CDS spread as additional inputs show improved OOS $R^2$ (documented in working papers building on this framework)
- **Feng, He & Polson (2018)** [S29] — *Deep Learning for Predicting Asset Returns*: deep factor model using Fama-French + options-implied characteristics as inputs to a neural net
- **Best cross-asset features in ML models:** IV spread (high t-stat), IV skew, O/S ratio, CDS spread change, Merton DD — these all capture information orthogonal to pure equity characteristics

---

### 4.2 Hybrid Factor Timing Models

**VRP-based factor timing:**  
The aggregate VRP signals time-variation in the equity risk premium. When VRP is high:
- Expected excess equity return is high
- Factor diversification is lower (correlations rise)
- Optimal to increase equity exposure, tilt toward value

Harbourfronts Technologies (practitioner, 2024) [S30] and academic work document that using VRP as a market-timing mechanism for multi-asset portfolios improves Sharpe ratios compared to constant-weight allocations.

**Credit spread-based factor timing:**
- **Momentum timing with credit:** Avramov et al. (2007) [S16] show momentum is strongest among high-credit-risk firms. Practitioners time momentum exposures using high-yield spread levels as a regime indicator.
- **Value factor timing:** When high-yield spreads are wide and the term spread is steep, value stocks tend to outperform growth by more than average. This suggests a two-variable conditioning rule.
- **Low-volatility factor timing:** The low-vol anomaly weakens when interest rates rise sharply (rate-sensitive sectors). CDS spreads and Treasury yield changes can be used to anticipate this.

**Options-based factor timing:**
- **IV spread as a timing variable for momentum:** High IV spread stocks that also have strong past 12-month returns have the most predictable continuation. IV spread filters momentum signals.
- **Correlation risk premium and dispersion trading:** When the correlation risk premium is especially high (steep VIX/VVIX), single-stock volatility is cheap relative to index volatility — a dispersion trade is attractive.

**Macro conditioning:**  
Fama & French (1989) [S14] and subsequent work show that both default spread and term spread jointly predict time variation in expected returns across stocks and bonds. A simple hybrid model:

$$E_t[R_{t+1}^{e}] = \alpha + \beta_1 \cdot \text{VRP}_t + \beta_2 \cdot \text{Term Spread}_t + \beta_3 \cdot \text{Default Spread}_t$$

provides better in-sample $R^2$ (~8–10% quarterly) than any single predictor alone, and has moderate OOS performance.

---

## 5. Data Sources and CRSP Integration

### 5.1 OptionMetrics IvyDB (Firm-Level Options)

**Coverage:** All listed U.S. equity options from January 1996 onwards. OptionMetrics computes implied volatilities using a proprietary binomial tree model adjusted for early exercise and dividends.

**Key tables:**
| Table | Content |
|-------|---------|
| `optn.optionm.securd` | Security master (SECID, CUSIP, ticker, company name) |
| `optn.optionm.opprcd` | Daily option prices (bid, ask, volume, open interest, delta, IV, theta, vega) |
| `optn.optionm.vsurfd` | Volatility surface (standardized option prices across strike/maturity grid) |
| `optn.optionm.stdoptd` | Standardized implied volatility at fixed delta/maturity nodes |

**SECID→PERMNO linkage:**  
WRDS provides the `OCLINK` macro (`%OCLINK`) and a web-based linking table. The primary linking method uses CUSIP matching between OptionMetrics and CRSP name histories.

```sas
/* WRDS OCLINK macro */
%OCLINK(OPTIONMID=OPTIONM.SECNMD, CRSPID=CRSP.MSENAMES, OUTSET=WORK.OCLINK);

/* Step 1: Link by CUSIP (historical) */
/* Step 2: Fill gaps using ticker-company name fuzzy match */
/* Step 3: Apply effective-date filters for survivorship */
```

Key caveats:
- CUSIP-based match works for most common stocks; some ETFs and special securities require manual cleaning
- OptionMetrics and CRSP use different CUSIP vintages; use `EFFDATE`/`NAMEDT` range filters
- As of January 2025, OptionMetrics and CRSP announced a formal data partnership, improving the integrated linkage table [S31]

**Construction of IV spread from OptionMetrics:**
```python
# Load calls and puts at same strike/expiry for each SECID/date
# Filter: 10 < days_to_expiry < 60, 0.8 < moneyness < 1.2
# Require both call and put prices to be valid (non-zero bid)
iv_spread = calls_df.merge(puts_df, on=['secid', 'date', 'strike', 'expiration'])
iv_spread['iv_diff'] = iv_spread['impl_volatility_call'] - iv_spread['impl_volatility_put']
iv_spread = iv_spread.groupby(['secid', 'date'])['iv_diff'].mean()
```

**Open-source alternative:** No free substitute for firm-level OptionMetrics data. For aggregates (VIX, VVIX), CBOE provides daily data back to 1990 at https://www.cboe.com/tradable_products/vix/vix_historical_data/. For research replication, some authors share their processed OptionMetrics extracts; Turan Bali's Georgetown website provides skewness factor data [S9].

---

### 5.2 TRACE (Corporate Bond Transaction Data)

**Description:** FINRA Trade Reporting and Compliance Engine; mandatory reporting of all OTC corporate bond trades since July 2002 (investment grade) and October 2004 (high yield). Enhanced TRACE (with full dealer identifiers) available from WRDS.

**Key processing steps for credit spread construction:**
1. **Clean raw TRACE:** Apply Dickerson-Robotti-Rossetti [S32] or Dick-Nielsen (2009) cleaning algorithms (remove dealer internal transactions, corrected/cancelled trades, non-arm's-length). Open-source implementation: `Alexander-M-Dickerson/trace-data-pipeline` on GitHub.
2. **Compute daily prices:** Volume-weighted median of intraday transaction prices.
3. **Compute yield-to-maturity** from clean price and bond characteristics (coupon, maturity, call schedule).
4. **Compute credit spread** = YTM − interpolated Treasury yield at matching maturity (from FRED `GS` series).
5. **Merge with CRSP:** Via Compustat bond-equity link using CUSIP9→GVKEY→PERMNO chain.

**Compustat-CRSP bond-equity linkage:**
```python
# WRDS Compustat bond data: comp.fisd (Fixed Income Securities Database)
# FISD contains CUSIP9 for each bond issue, GVKEY for issuer
# CRSP-Compustat link: crsp.ccmxpf_linktable (GVKEY→PERMNO)
bonds = wrds.raw_sql("SELECT cusip, gvkey, maturity FROM comp.fisd")
link = wrds.raw_sql("SELECT gvkey, lpermno AS permno FROM crsp.ccmxpf_linktable")
bond_equity = bonds.merge(link, on='gvkey')
```

**Open-source resources:**
- `openbondassetpricing.com` [S33] — 108+ bond factors constructed from TRACE data, downloadable
- Replication data for Bai, Bali, Wen (2019) bond factors available on Turan Bali's website

---

### 5.3 Markit CDS Data

**Coverage:** ~3,000+ U.S. reference entities, daily from 2001 on WRDS (`markit_cds`). Maturities: 1, 2, 3, 5, 7, 10 years; 5Y senior unsecured is most liquid. Includes spread mid-quotes, implied ratings, restructuring clause.

**CRSP merge procedure:**  
Markit CDS does not include PERMNOs. The merge requires:
1. Match Markit `RedCode` (unique entity identifier) to company name
2. Match company name to Compustat `gvkey` (fuzzy string matching or manual)
3. Use `gvkey→permno` from CCM link table

Phil Reed (2016) [S34] documents a systematic approach: extract Markit CDS by `ticker` and `short_name`, match to CRSP/Compustat by ticker then CUSIP, apply date range filters for delistings.

**Key variables for equity signals:**
- `spread5y`: 5-year CDS mid-spread (most liquid tenor)
- `parspread5y`: Par spread (recovery-adjusted)
- `impliedrating`: Market-implied credit rating

**Signal construction:**
```python
# CDS-implied default probability (assuming 40% recovery)
cds['hazard_rate'] = cds['spread5y'] / (1 - 0.40)
# CDS change (momentum)
cds['cds_chg_1m'] = cds['spread5y'] / cds['spread5y'].shift(21) - 1
# Merge to CRSP equity returns on permno-date
```

---

### 5.4 FRED (Macro/Aggregate Variables)

Free, no subscription required. Key series for equity models:

| Series | Description | Use |
|--------|-------------|-----|
| `VIXCLS` | CBOE VIX (daily, 1990–) | Implied variance for VRP |
| `GS10`, `GS2`, `GS1` | Treasury yields (daily) | Term structure level/slope |
| `T10Y3M`, `T10Y2Y` | Term spreads (daily) | Business cycle factor |
| `BAMLH0A0HYM2` | ICE BofA HY OAS spread | Default spread proxy |
| `BAMLC0A0CM` | ICE BofA IG OAS spread | Investment grade spread |
| `BAA`, `AAA` | Moody's corporate yields | Fama-French default spread |
| `DFII10` | 10Y TIPS yield (real rate) | Real rate factor |
| `EXPINF1YR` | 1Y inflation expectations | Inflation regime |

---

### 5.5 Open-Source Alternatives to OptionMetrics

| OptionMetrics feature | Free alternative | Limitation |
|----------------------|-----------------|-----------|
| VIX (aggregate IV) | CBOE website / FRED `VIXCLS` | Aggregate only |
| Realized variance | Oxford-Man Institute RV library | Major indices only |
| VRP construction | Hao Zhou's Fed website (VRP series) | Aggregate market |
| Firm-level IV | WRDS CBOE LiveVol (subscription) | 2004+ |
| Option chain data | CBOE DataShop (fee-based) | Expensive per-request |
| Historical skew | CBOE SKEW Index | Aggregate only |
| Academic replication | Author-provided datasets (see Bali's Georgetown page) | Limited cross-section |

For full cross-sectional research, OptionMetrics IvyDB via WRDS remains essentially indispensable for firm-level implied volatility data back to 1996.

---

## 6. OOS Evidence Ranking

The following table summarizes OOS predictive quality across all signals reviewed:

| Rank | Signal | Paper | Horizon | OOS Quality | Notes |
|------|--------|-------|---------|-------------|-------|
| ★★★★★ | Variance Risk Premium (aggregate) | Bollerslev, Tauchen, Zhou (2009) [S1] | 1 quarter | Strong IS; moderate OOS | Best OOS of time-series signals at quarterly horizon; grounded in GE model |
| ★★★★☆ | IV Spread (firm-level) | Cremers & Weinbaum (2010) [S5] | 1 week | IS well-documented | Weekly turnover; economic mechanism robust; OOS less studied formally |
| ★★★★☆ | IV Skew / Smirk | Xing, Zhang & Zhao (2010) [S7] | 1 quarter | IS robust | Lower-cost signal; quarterly rebalancing; not fully replicated OOS |
| ★★★☆☆ | O/S Ratio | Johnson & So (2012) [S13] | 1 week | IS documented | Weekly; informed-trading mechanism; OOS unknown |
| ★★★☆☆ | Distance-to-Default | Vassalou & Xing (2004) [S21] | 1 month | IS moderate | Merton DD is noisy; CHS logit is more powerful but generates distress puzzle |
| ★★★☆☆ | Credit Rating (momentum filter) | Avramov et al. (2007) [S16] | 1 month | IS strong | Not standalone; used as conditioning filter for momentum |
| ★★★☆☆ | Term Spread | Fama & French (1989) [S14] | 1–12 months | Weak OOS | Goyal-Welch benchmark is hard to beat; works best as conditioning |
| ★★★☆☆ | Default Spread | Fama & French (1989) [S14] | 1–12 months | Weak OOS | Similar issues; better as conditioning variable |
| ★★☆☆☆ | RN Skewness | Conrad, Dittmar & Ghysels (2013) [S8] | 1 month | IS documented | Cross-sectional; BKM calculation requires careful implementation |
| ★★☆☆☆ | Correlation Risk Premium | Driessen, Maenhout, Vilkov (2009) [S11] | — | IS only | More useful as regime indicator than direct equity predictor |
| ★★☆☆☆ | CDS Spread Changes | Capital structure arbitrage [S20] | 1 week–1 month | Mixed | Sensitive to liquidity; best for highly liquid CDS names |

**Key insight on OOS quality:** The VRP is exceptional among cross-asset signals because:
1. It has a clean structural economic interpretation (BTZ GE model)
2. It is estimated from highly liquid, continuously traded instruments (VIX, S&P 500 intraday)
3. The quarterly predictive horizon is robust to minor specification changes
4. International evidence (Bollerslev et al. 2015) provides out-of-sample geographic validation

Firm-level options signals (IV spread, IV skew) have strong IS evidence but require careful implementation (filtering illiquid options, matching procedures) and have not been subject to the same rigorous OOS evaluation as the VRP.

---

## 7. Evidence Table

| Signal | Paper | Asset class source | Equity predictability (OOS?) | Data source | CRSP mergeable? |
|--------|-------|-------------------|------------------------------|-------------|-----------------|
| Variance Risk Premium | Bollerslev, Tauchen, Zhou (2009) [S1] | Options (index) | Time-series; quarterly R²≈4–5% IS; moderate OOS | FRED (VIX), TAQ/Oxford-Man (RV) | N/A (aggregate) |
| IV Spread (call−put IV) | Cremers & Weinbaum (2010) [S5] | Options (firm) | Cross-section; ~50bps/week IS | OptionMetrics IvyDB | Yes (OCLINK) |
| IV Skew / Smirk | Xing, Zhang & Zhao (2010) [S7] | Options (firm) | Cross-section; ~10.9%/yr alpha IS | OptionMetrics IvyDB | Yes (OCLINK) |
| RN Skewness | Conrad, Dittmar & Ghysels (2013) [S8]; Bali, Hu & Murray (2019) [S9] | Options (firm) | Cross-section; negative premium; IS | OptionMetrics IvyDB | Yes (OCLINK) |
| RN Kurtosis | Bali, Hu & Murray (2019) [S9] | Options (firm) | Cross-section; positive premium; IS | OptionMetrics IvyDB | Yes (OCLINK) |
| Correlation Risk Premium | Driessen, Maenhout, Vilkov (2009) [S11] | Options (index + single-stock) | Dispersion trade: ~−0.10/mo; IS | OptionMetrics + CBOE | Yes (for single-stocks) |
| Put-Call Ratio | Pan & Poteshman (2006) [S12] | Options (firm) | Cross-section; >40bps/day IS | CBOE proprietary / OptionMetrics | Yes (OCLINK) |
| O/S Ratio | Johnson & So (2012) [S13] | Options + equity (firm) | Cross-section; 0.34%/week IS | OptionMetrics + CRSP | Yes (direct) |
| Default Spread | Fama & French (1989) [S14] | Corp bonds (aggregate) | Time-series; IS yes; OOS weak | FRED (BAA−AAA) | N/A (aggregate) |
| Corp bond cross-section | Gebhardt, Hvidkjaer, Swaminathan (2005) [S15] | Corp bonds | Cross-section; IS | TRACE + Compustat | Yes (GVKEY→PERMNO) |
| Momentum × Credit Rating | Avramov et al. (2007) [S16] | Credit ratings | Cross-section conditioning; IS strong | Compustat ratings | Yes (direct) |
| Bond risk factors | Bai, Bali, Wen (2019) [S17] | Corp bonds | Cross-section; IS | TRACE/WRDS | Yes (GVKEY→PERMNO) |
| Distance-to-Default | Vassalou & Xing (2004) [S21] | Equity + balance sheet | Cross-section; IS | CRSP + Compustat | Yes (direct) |
| CHS Failure Probability | Campbell, Hilscher, Szilagyi (2008) [S22] | Equity + accounting | Cross-section (distress puzzle); IS | CRSP + Compustat | Yes (direct) |
| CDS spread changes | Capital structure arbitrage [S20] | CDS | Cross-section; mixed OOS | Markit CDS (WRDS) | Via GVKEY→PERMNO |
| Term Spread | Fama & French (1989) [S14] | Treasuries | Time-series; IS; OOS weak | FRED (T10Y3M) | N/A (aggregate) |
| Stock-Bond Correlation | Campbell, Sunderam, Viceira (2017) [S24] | Treasuries + equity | Regime conditioning; IS | CRSP + FRED | N/A (aggregate) |
| IPCA + options signals | Büchner & Kelly (2022) [S26] | Options | Cross-section; OOS superior to PCA | OptionMetrics | Yes |
| Joint bonds-stocks-options | Bali, Beckmeyer, Goyal (2023) [S27] | Options + bonds | Cross-section; IS and OOS vs. equity-only | OptionMetrics + TRACE | Yes |

---

## 8. Data Sourcing and CRSP Integration Pipeline

### Overview Architecture

```
OptionMetrics IvyDB (WRDS)
    └── SECID → PERMNO via OCLINK macro
    └── Firm-level: IV spread, IV skew, RN skewness, O/S

Markit CDS (WRDS)
    └── ticker/RedCode → GVKEY (fuzzy name match)
    └── GVKEY → PERMNO via CCM link table
    └── Firm-level: CDS spread, hazard rate, CDS change

TRACE (WRDS Enhanced)
    └── CUSIP9 → GVKEY via Compustat FISD
    └── GVKEY → PERMNO via CCM link table
    └── Firm-level: credit spread, bond yield

CRSP (WRDS)
    └── PERMNO master file: equity returns, shares, prices

Compustat (WRDS)
    └── GVKEY master: fundamentals, leverage, ratings
    └── CCM link: GVKEY ↔ PERMNO (with date ranges)

FRED (Free)
    └── Aggregate: VIX, Treasury yields, term spreads, HY OAS
```

### Step-by-Step Merge for Cross-Asset Equity Panel

**Step 1: Build CRSP equity universe**
```python
# Monthly equity returns, filter to common stocks (shrcd=10,11)
# share code and exchange code filters
crsp = wrds.raw_sql("""
    SELECT a.permno, a.date, a.ret, a.prc, a.shrout,
           b.shrcd, b.exchcd
    FROM crsp.msf a LEFT JOIN crsp.msenames b
    ON a.permno=b.permno AND b.namedt<=a.date AND a.date<=b.nameendt
    WHERE b.shrcd IN (10,11) AND b.exchcd IN (1,2,3)
""")
```

**Step 2: Add OptionMetrics signals**
```python
# Get OCLINK table
oclink = wrds.raw_sql("""
    SELECT secid, permno, sdate, edate FROM wrds.optionm.crsp_link
""")

# Compute IV spread from opprcd (daily → monthly aggregate)
iv_signals = wrds.raw_sql("""
    SELECT secid, date_trunc('month', date) AS month,
           AVG(iv_call - iv_put) AS iv_spread,
           AVG(iv_atm_skew) AS iv_skew
    FROM [derived_option_table]
    GROUP BY secid, month
""")
# Merge: iv_signals → permno via oclink (date-range filter)
```

**Step 3: Add CDS signals**
```python
cds = wrds.raw_sql("""
    SELECT ticker, datadate, spread5y, impliedrating
    FROM markit_cds.cds_composite
    WHERE tenor='5Y' AND docclause='MR'
""")
# Match to gvkey via Compustat
# Then gvkey → permno via CCM
```

**Step 4: Add bond credit spreads**
```python
# Use cleaned TRACE (Dickerson pipeline) or WRDS CBOND
# Aggregate to issuer-month level
bond_spreads = (trace_clean
    .groupby(['gvkey', 'month'])
    .agg({'credit_spread': 'mean', 'bond_yield': 'mean'}))
# Merge via gvkey → permno
```

**Step 5: Add macro variables from FRED**
```python
import pandas_datareader as pdr
vix = pdr.get_data_fred('VIXCLS', start='1990-01-01')
term_spread = pdr.get_data_fred('T10Y3M', start='1990-01-01')
hy_spread = pdr.get_data_fred('BAMLH0A0HYM2', start='1997-01-01')
```

**Step 6: Merge all into panel**
- Primary key: `(permno, month)`
- Macro variables: merge on `month` only (same value for all stocks)
- Options, CDS, bonds: merge via entity links with date-range validity checks
- Apply 6-month lag for accounting variables (avoid look-ahead bias)

**Common pitfalls:**
1. **Survivorship bias:** OptionMetrics covers all listed options including delisted firms. CRSP handles delistings — include delisting returns.
2. **Earnings windows:** Options signals can be mechanically elevated around earnings. Screen out stocks within ±3 days of earnings dates.
3. **Illiquid options:** Filter options with zero open interest, bid-ask spread >20% of midpoint, or IV implying negative time value.
4. **CDS liquidity:** Only ~2,000–3,000 U.S. firms have actively quoted CDS at any time. Coverage is biased toward large-cap, high-leverage firms.
5. **TRACE cleaning:** Must apply Dick-Nielsen or Dickerson-Robotti-Rossetti cleaning before computing yields. Raw TRACE contains ~30% erroneous trades.
6. **Date alignment:** Ensure all signals use *lagged* values relative to the return measurement period.

---

## Sources

**[S1]** Bollerslev, T., Tauchen, G., & Zhou, H. (2009). Expected stock returns and variance risk premia. *Review of Financial Studies*, 22(11), 4463–4492. https://public.econ.duke.edu/~boller/Published_Papers/rfs_09.pdf

**[S2]** Byun, S. J. (2018). A comprehensive look at the return predictability of variance risk premia. *Journal of Futures Markets*, 38(3), 363–380. https://onlinelibrary.wiley.com/doi/10.1002/fut.21882

**[S3]** Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455–1508. https://www.ivo-welch.info/research/journalcopy/2008-rfs.pdf

**[S4]** Bollerslev, T., Marrone, J., Xu, L., & Zhou, H. (2014). Stock return predictability and variance risk premia: statistical inference and international evidence. *Journal of Financial and Quantitative Analysis*, 49(3), 633–661.

**[S5]** Cremers, M., & Weinbaum, D. (2010). Deviations from put-call parity and stock return predictability. *Journal of Financial and Quantitative Analysis*, 45(2), 335–367. https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/deviations-from-putcall-parity-and-stock-return-predictability/

**[S6]** Pan, J., & Poteshman, A. M. (2006). The information in option volume for future stock prices. *Review of Financial Studies*, 19(3), 871–908. https://www.mit.edu/~junpan/volume.pdf

**[S7]** Xing, Y., Zhang, X., & Zhao, R. (2010). What does the individual option volatility smirk tell us about future equity returns? *Journal of Financial and Quantitative Analysis*, 45(3), 641–662. https://www.ruf.rice.edu/~yxing/option-skew-FINAL.pdf

**[S8]** Conrad, J., Dittmar, R. F., & Ghysels, E. (2013). Ex ante skewness and expected stock returns. *Journal of Finance*, 68(1), 85–124. https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2012.01795.x

**[S9]** Bali, T. G., Hu, J., & Murray, S. (2019). Option implied volatility, skewness, and kurtosis and the cross-section of expected stock returns. Georgetown McDonough Working Paper. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2322945

**[S10]** Bali, T. G., & Murray, S. (2013). Does risk-neutral skewness predict the cross-section of equity option portfolio returns? *Journal of Financial and Quantitative Analysis*, 48(4), 1145–1171.

**[S11]** Driessen, J., Maenhout, P. J., & Vilkov, G. (2009). The price of correlation risk: Evidence from equity options. *Journal of Finance*, 64(3), 1377–1406. https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2009.01467.x

**[S12]** Pan, J., & Poteshman, A. M. (2006). The information in option volume for future stock prices. *Review of Financial Studies*, 19(3), 871–908. [same as S6 — dual citation for volume signal]

**[S13]** Johnson, T. L., & So, E. C. (2012). The option to stock volume ratio and future returns. *Journal of Financial Economics*, 106(2), 262–286. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1624062

**[S14]** Fama, E. F., & French, K. R. (1989). Business conditions and expected returns on stocks and bonds. *Journal of Financial Economics*, 25(1), 23–49. https://www.sciencedirect.com/science/article/pii/0304405X89900950

**[S15]** Gebhardt, W. R., Hvidkjaer, S., & Swaminathan, B. (2005). The cross-section of expected corporate bond returns: betas or characteristics? *Journal of Financial Economics*, 75(1), 85–114. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=281209

**[S16]** Avramov, D., Chordia, T., Jostova, G., & Philipov, A. (2007). Momentum and credit rating. *Journal of Finance*, 62(5), 2503–2520. https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2007.01282.x

**[S17]** Bai, J., Bali, T. G., & Wen, Q. (2019). Common risk factors in the cross-section of corporate bond returns. *Journal of Financial Economics*, 131(3), 619–642. https://faculty.georgetown.edu/qw50/RiskFactor.pdf

**[S18]** Gomes, J. F., & Schmid, L. (2010). Levered returns. *Journal of Finance*, 65(2), 467–494. https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2009.01541.x

**[S19]** Merton, R. C. (1974). On the pricing of corporate debt: The risk structure of interest rates. *Journal of Finance*, 29(2), 449–470.

**[S20]** Yu, F. (2006). How profitable is capital structure arbitrage? *Financial Analysts Journal*, 62(5), 47–62. https://web-docs.stern.nyu.edu/salomon/docs/Credit2006/yucaparb.pdf

**[S21]** Vassalou, M., & Xing, Y. (2004). Default risk in equity returns. *Journal of Finance*, 59(2), 831–868. https://home.cerge-ei.cz/petrz/fm/VassalouXing2004JF.pdf

**[S22]** Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk. *Journal of Finance*, 63(6), 2899–2939. https://scholar.harvard.edu/files/campbell/files/campbellhilscherszilagyi_jf2008.pdf

**[S23]** Faria, G., & Verona, F. (2019). The yield curve and the stock market: mind the long run. SSRN. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3430161

**[S24]** Campbell, J. Y., Sunderam, A., & Viceira, L. M. (2017). Inflation bets or deflation hedges? The changing risks of nominal bonds. *Critical Finance Review*, 6(2), 263–301.

**[S25]** Kelly, B., Pruitt, S., & Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics*, 134(3), 501–524.

**[S26]** Büchner, M., & Kelly, B. T. (2022). A factor model for option returns. *Journal of Financial Economics*, 143(3), 1140–1161. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3444232

**[S27]** Bali, T. G., Beckmeyer, H., & Goyal, A. (2023). A joint factor model for bonds, stocks, and options. Swiss Finance Institute Research Paper No. 23-106. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4589282

**[S28]** Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.

**[S29]** Feng, G., He, J., & Polson, N. G. (2023). Deep learning for predicting asset returns. *arXiv:1805.01104*.

**[S30]** Harbourfront Technologies (2024). Portfolio timing and allocation with the variance risk premium. https://harbourfronts.com/portfolio-timing-allocation-variance-risk-premium/

**[S31]** OptionMetrics (2025). OptionMetrics and CRSP announce partnership. https://optionmetrics.com/news/optionmetrics-and-crsp-announce-partnership/

**[S32]** Dickerson, A. M., Robotti, C., & Rossetti, G. (2023). Noisy prices and return-based anomalies in corporate bonds. WRDS open-source TRACE pipeline. https://github.com/Alexander-M-Dickerson/trace-data-pipeline

**[S33]** Open Bond Asset Pricing (2024). Replication data and code. http://openbondassetpricing.com/

**[S34]** Reed, P. (2016). How I made Markit CDS play nice with other databases. https://philreeddata.wordpress.com/2016/02/02/how-i-made-markit-cds-play-nice-with-other-databases/

---

## Gaps and Limitations

1. **VRP OOS robustness post-2010:** The BTZ (2009) paper's sample ends in 2007. Subsequent research (Byun 2018) shows that OOS performance weakens in some specifications. The sensitivity to whether VRP is constructed using the VIX level (annualized) vs. the exact BKM model-free variance deserves attention.

2. **Firm-level VRP:** There is no standard, widely-cited paper establishing firm-level VRP as a robust cross-sectional signal. Bali & Murray's framework [S9] does this implicitly via the IV-minus-realized-vol term, but the comprehensive cross-sectional OOS test is an open area.

3. **CDS coverage bias:** Markit CDS covers only large, frequently traded entities (~2,000–3,000 U.S. firms). The sample is severely biased toward large-cap investment-grade/high-yield firms. The CDS equity signal cannot be applied to the full CRSP universe.

4. **Integration of IPCA + cross-asset:** The Bali-Beckmeyer-Goyal (2023) joint factor model [S27] is recent and has not yet been fully replicated by independent teams. The robustness of cross-asset IPCA to hyperparameter choices is an open question.

5. **HFT and signal decay:** The weekly-horizon options signals (IV spread, O/S ratio) face increasing signal decay as HFT and institutional options trading have grown. The signals documented pre-2010 may have partially been arbitraged away by now.

6. **Distress puzzle resolution:** The CHS (2008) distress puzzle remains unresolved. Behavioral vs. limits-to-arbitrage explanations have been proposed but no consensus has emerged. This matters for whether Merton DD is a compensated risk factor or a mispricing.

**Suggested next steps:**
- Implement a fresh OOS evaluation of VRP predictability post-2015 using FRED VIX and Oxford-Man RV
- Use the open-source TRACE pipeline [S32] to construct issuer-level credit spreads and test Avramov et al.'s credit-momentum interaction on post-2010 data
- Test whether OptionMetrics IV signals survive after the 2025 CBOE data fee changes that reduced retail options activity
