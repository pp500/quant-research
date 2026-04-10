# Cross-Sectional Equity Signals and Portfolio Optimization in the S&P 500: A Practitioner's Research Survey
*(Fully cited version — synthesis and verification pass, 2026-04-10)*

---

## Executive Summary

This report surveys the empirical evidence on cross-sectional equity signals and portfolio optimization methods for S&P 500-class (large-cap US) universes, with an emphasis on what actually works in practice after transaction costs. The four pillars examined are: (1) quantitative equity signals, (2) mean-variance optimization and its variants, (3) the Black-Litterman model with sentiment-derived views, and (4) reinforcement learning for portfolio construction.

**Key findings:**

1. **Quality and managed momentum are the most robust signals in large-cap.** Quality-minus-junk (QMJ) achieves a net Sharpe ratio of ~0.40-0.55 in S&P 500-class stocks [1][2], while managed momentum (volatility-scaled) reaches ~0.40-0.55 after costs [3][4]. Combining 3-5 signals (quality + momentum + intangible-adjusted value) targets a net Sharpe of 0.55-0.80 [5][6][7]. Raw book-to-market value (HML) has been effectively dead in large-cap post-2010 [8][9].

2. **For portfolio optimization, avoid estimating expected returns from historical data.** Minimum-variance portfolios with Ledoit-Wolf nonlinear shrinkage covariance are the only optimization-based approach that reliably beats 1/N (equal-weight) for N=500 [10][11][12]. The 1/N portfolio remains the benchmark to beat — most optimization methods fail this test [13]. Constraints (long-only, position limits, turnover limits) are essential regularization tools, not nuisances [14].

3. **Black-Litterman with sentiment is theoretically sound but adds modest value in large-cap.** BL provides a disciplined framework for incorporating views [15][16], and sentiment does contain short-term return information [17][18][19]. However, most sentiment alpha is concentrated in small-cap and decays within days [20][21]. In S&P 500, BL + sentiment likely adds 0-50 bps annually over equal-weight after costs — within statistical noise [22] [*F*A].

4. **Reinforcement learning does not reliably beat classical methods for portfolio construction.** Despite extensive academic interest, no published RL paper has convincingly demonstrated persistent outperformance on S&P 500 with realistic costs and proper OOS testing [23][24]. RL's most validated financial application is execution optimization, not portfolio weight selection [25][26]. The modular approach (ML for signal generation + classical optimization) dominates end-to-end RL in practice [5][27].

**The practical recipe:** Combine 3-5 robust signals (managed momentum, QMJ, intangible-adjusted value) using cross-sectional z-scores. Feed these as views into a Black-Litterman framework or use minimum-variance optimization with Ledoit-Wolf shrinkage covariance. Apply long-only, position limit, and turnover constraints. Benchmark relentlessly against 1/N.

---

## 1. Cross-Sectional Equity Signals

### 1.1 What Works in S&P 500-Class Stocks

The critical distinction for practitioners is that most published anomalies concentrate in micro- and small-cap stocks [28]. When the universe is restricted to S&P 500 constituents, many celebrated signals weaken or vanish. The table below ranks signals by post-cost efficacy in large-cap:

| Rank | Signal | Net Sharpe (est.) | Confidence | Key Reference |
|------|--------|--------------------|------------|---------------|
| 1 | Quality / Profitability (QMJ) | 0.40-0.55 | High | [1][2][29] |
| 2 | Managed Momentum | 0.40-0.55 | High | [3][4] |
| 3 | Composite (Val+Mom+Qual) | 0.55-0.80 | High | [6][7] |
| 4 | Intangible-Adjusted Value | 0.15-0.25 | Medium | [8] |
| 5 | Low-Volatility / BAB | 0.20-0.35 | Medium | [30][31] |
| 6 | Raw Value (HML) | 0.00-0.10 | Low | [9][32] |
| 7 | Short-Term Reversal | ~0.00 | Very low | [33][34] |

### 1.2 Momentum

Classic 12-2 cross-sectional momentum [35] retains economic significance in large-cap, with a Sharpe ratio of ~0.40-0.50 — roughly 30-40% weaker than in the full CRSP universe [6][36]. Intermediate-term momentum (months t-12 to t-7) [37] achieves a similar Sharpe with lower turnover (~120% vs. ~200% annually), making it more attractive after costs. Residual momentum [38] (sorting on factor-model residual returns) reduces crash exposure and achieves Sharpe ~0.50-0.60 in large-cap.

The critical innovation is **managed momentum** [3]: scaling exposure inversely with recent realized variance roughly doubles the Sharpe ratio by reducing position size ahead of crash regimes. In large-cap, managed momentum achieves Sharpe ~0.65-0.75 gross, ~0.40-0.55 net — one of the most compelling single signals [3][4].

### 1.3 Value: Dead or Alive?

Raw HML suffered its worst drawdown on record (~-40%) from 2017-2020 and has earned near-zero alpha in large-cap post-2010 [9][32]. Several explanations have been advanced:

- **Intangible capital** [8]: When book equity is adjusted for capitalized R&D and SGA, the adjusted value signal earns ~3-4% alpha (t-stat ~2.3) over 1975-2020, even as raw HML collapsed.
- **Interest-rate duration** [39]: Growth stocks' long duration mechanically expanded the value spread during low rates; the partial recovery post-2022 supports this.
- **Composite value** [6]: Averaging B/M, E/P, CF/P, and S/P produces a more robust signal (large-cap Sharpe ~0.10-0.15 post-2010).

**Bottom line:** Raw B/M is essentially defunct in S&P 500. Intangible-adjusted and composite measures retain marginal efficacy, but value should be treated as a diversifier, not a primary alpha source.

### 1.4 Quality and Profitability

Quality has been the standout signal in large-cap post-2000, for several reasons:

- **QMJ** [1] earns Sharpe ~0.50-0.55 in large-cap — unusually, nearly as strong as all-cap. FF3 alpha of ~4-5% p.a. (t-stat ~3.5).
- **Gross profitability** (GP/A) [29] earns ~3-4% alpha in large-cap (t-stat ~2.5), orthogonal to value.
- **ROE** [2] earns ~3-4% alpha in large-cap; the q-factor model's profitability factor has been the most robust fundamental factor post-2000.

Quality works in large-cap because: (1) low correlation with value's drawdown, (2) positive skewness (partial hedge in downturns), (3) low turnover (~60-100% annually), and (4) natural capacity — quality firms tend to be large [1].

### 1.5 Low-Volatility and Short-Term Reversal

**BAB** [30] within S&P 500 achieves Sharpe ~0.40-0.50 [31], but much of the alpha comes from sector tilts. Sector-neutral low-vol is weaker (Sharpe ~0.25-0.30). After controlling for value, quality, and momentum exposures, residual low-vol alpha is modest (~1-2% p.a.) — better thought of as a defensive overlay than an alpha source.

**Short-term reversal** [33][40] requires ~400-600% annual turnover and delivers net-of-cost alpha indistinguishable from zero in S&P 500 [34]. Not viable for institutional portfolios.

### 1.6 Signal Combination

Individual signals are noisy and crash-prone. Combination exploits their imperfect correlation — value and momentum are negatively correlated (~-0.5 to -0.6) [6], so a combination substantially improves Sharpe. Evidence:

| Approach | Large-Cap Sharpe | OOS R-squared (monthly) |
|----------|------------------|------------------------|
| Best single signal (QMJ) | 0.50-0.55 | ~0.1-0.2% |
| Value + Momentum (equal weight) | 0.60-0.70 | ~0.2% |
| Value + Momentum + Quality | 0.70-0.85 | ~0.2-0.3% |
| ML combination (Gu-Kelly-Xiu) | 0.80-1.2 | ~0.2-0.5% |

Simple equal-weight signal combinations perform nearly as well as sophisticated optimization in OOS tests [41]. ML adds ~20-30% to Sharpe relative to linear combinations [5], but gains are hard to interpret and potentially fragile. Adaptive LASSO [42] finds that only momentum, profitability, and short-term reversal contribute independently in large-cap.

### 1.7 Transaction Costs

S&P 500 trading costs are low (~5-12 bps one-way) [43], so the binding constraint is signal strength, not implementation cost. Key cost-mitigation techniques [34]: buy/hold spread (reduce turnover 30-50%), monthly rebalancing (captures ~85% of weekly alpha), and cost-aware signal weighting [44] (improves net Sharpe 10-20%). Capacity is excellent: multi-signal composites can manage $5-15B [43].

---

## 2. Mean-Variance Optimization

### 2.1 The Central Problem

Classical Markowitz MVO [45] is an "estimation-error maximizer" [46]: it assigns the largest weights to assets with the largest estimation errors. With N=500 and T=120 monthly observations, the ratio N/T~4.2 makes sample MVO statistically unreliable [47][48]. The expected OOS Sharpe of sample MVO is SR_true^2 - N/T, which goes negative when N/T exceeds the true squared Sharpe ratio [48].

### 2.2 The 1/N Benchmark

[DeMiguel, Garlappi, and Uppal 2009] [13] is the single most important paper for practical portfolio construction. Testing 14 optimization models, they found that **no model consistently beats 1/N** on OOS Sharpe, certainty-equivalent return, or turnover-adjusted performance. The estimation window needed for sample MVO to beat 1/N with N=500 is ~250 decades of monthly data — essentially impossible.

### 2.3 What Actually Works

**Tier 1 — Reliably works:**

1. **Minimum-variance with shrinkage covariance.** Ledoit-Wolf nonlinear shrinkage [10][11] or a factor-model covariance (5-10 PCA factors). Long-only constrained. This is the only optimization approach that consistently passes the DeMiguel et al. test for large N. OOS Sharpe: 0.45-0.55. Volatility: 10-12%.

2. **1/N with periodic rebalancing.** Hard to beat. OOS Sharpe: 0.40-0.50. Appropriate as a default or blending target.

3. **Constrained MVO with strong regularization.** Long-only, position limits, turnover limits, plus L2 norm shrinkage toward 1/N [49] or covariance shrinkage. Use Bayes-Stein [50] or zero expected returns rather than sample means.

**Tier 2 — Works in some settings:**

4. **Risk parity (ERC)** [51]: Competitive with 1/N for equities. More valuable in multi-asset portfolios. Within equities, differences from 1/N are often statistically insignificant [52].

5. **Combination rules** [53]: Mixing 1/N with an optimized portfolio at data-determined weights can beat both pure strategies.

**Tier 3 — Limited practical edge:**

6. **Robust optimization** [54][55]: Benefit over simpler shrinkage + constraints is marginal.
7. **Resampled efficiency** [46][56]: Dominated by shrinkage approaches.

### 2.4 Comparative Performance

| Strategy | OOS Sharpe | Volatility | Monthly Turnover | Max Drawdown |
|----------|-----------|-----------|-----------------|-------------|
| S&P 500 Cap-Weighted | 0.35-0.45 | 15-17% | 2-3% | 50-55% |
| 1/N Equal-Weighted | 0.40-0.50 | 16-19% | 5-8% | 50-55% |
| Sample MVO (unconstrained) | 0.10-0.30 | 20-40% | 50-100%+ | 60-80% |
| Min-Var (Ledoit-Wolf, long-only) | 0.45-0.55 | 10-12% | 8-12% | 30-40% |
| Risk Parity (ERC) | 0.40-0.50 | 13-16% | 5-10% | 40-50% |
| Norm-Constrained MVO (L2) | 0.40-0.55 | 13-16% | 8-15% | 40-50% |

*Ranges reflect variation across sub-periods and calibrations. Transaction costs: 10-20 bps per trade.*

### 2.5 Constraints as Regularization

The [Jagannathan-Ma 2003] result [14] is fundamental: imposing a no-short-sales constraint on min-var is mathematically equivalent to shrinking the covariance matrix. Practitioners who impose "practical" constraints are inadvertently regularizing — this is why constrained sample MVO far outperforms unconstrained.

### 2.6 Practical Recipe

1. **Covariance:** Ledoit-Wolf nonlinear shrinkage or PCA factor model (5-10 factors). Re-estimate monthly, 60-month window.
2. **Expected returns:** Do not estimate from historical data. Use min-var, or use signal-based views via Black-Litterman.
3. **Constraints:** Long-only. Max position 3-5%. Max sector deviation +/-5-10%. Monthly turnover limit 10-20%.
4. **Blending:** Mix optimized portfolio with 1/N at 60/40 or 70/30 [53].
5. **Rebalancing:** Monthly or quarterly.
6. **Evaluation:** Always compare to 1/N and cap-weighted. Use Ledoit-Wolf bootstrap test [57] for Sharpe differences.

---

## 3. Black-Litterman with Sentiment

### 3.1 The BL Framework

Black-Litterman [15][16] resolves MVO's input sensitivity by starting from an economically meaningful prior: reverse-optimized equilibrium returns Pi = delta * Sigma * w_mkt. Investor views are incorporated via Bayesian updating, with the posterior tilting the portfolio away from market-cap weights in proportion to view confidence. When no views are specified, BL returns the market portfolio — a crucial feature for noisy sentiment signals [58][59].

The key parameter is Omega (view uncertainty). [Idzorek 2005] [60] provides an intuitive confidence-based calibration. [Meucci 2010] [61] extends BL to non-Gaussian views via entropy pooling.

### 3.2 Sentiment Sources and Their Predictive Power

| Signal Type | Half-Life | Large-Cap Evidence | Key Reference |
|-------------|-----------|-------------------|---------------|
| News sentiment (stocks) | 1-2 days | Weak at monthly freq | [20] |
| Aggregate media pessimism | 1-5 days | Moderate (market-level) | [17] |
| FEARS (Google search) | 1-2 weeks | Moderate (contrarian) | [19] |
| Analyst report tone | 1-3 months | Moderate | [62] |
| 10-K/10-Q filing tone | 1-3 months | Moderate | [63] |
| LLM headline sentiment | ~1 day | Weak for large-cap | [64] |

**Loughran-McDonald [2011]** [18] established that finance-specific dictionaries dramatically outperform generic sentiment tools. **FinBERT** [65] and LLM-based approaches [64] improve classification accuracy but the return-prediction improvement for large-cap is modest.

The structural challenge is information efficiency: S&P 500 stocks are the most heavily covered equities in the world, so sentiment is rapidly priced in [20]. Social media sentiment (e.g., [Bollen et al. 2011] [66]) has failed to replicate robustly [67].

### 3.3 BL + Sentiment: Practical Integration

The recommended architecture:

1. **Use relative views, not absolute.** Cross-sectional sentiment rankings are more stable predictors than levels [20].
2. **Calibrate confidence conservatively.** Start at 10-30% in Idzorek's framework. The cost of excessive confidence (portfolio blow-up) dwarfs the cost of conservatism (returning to market-cap).
3. **Match frequency to signal decay.** News sentiment requires weekly rebalancing; analyst tone accommodates monthly.
4. **Sector-level aggregation.** Rather than 500 stock-level views, aggregate to ~11 sector views — reduces noise, increases signal strength.

### 3.4 Honest Assessment

| Approach | Approx. Sharpe (net) | Complexity |
|----------|---------------------|------------|
| Market-cap weight (BL no views) | 0.45 | Trivial |
| Equal weight | 0.48 | Trivial |
| Minimum variance | 0.50 | Low |
| BL + sentiment (monthly) | 0.45-0.50 | High |

**BL + sentiment is unlikely to dramatically outperform simpler approaches in S&P 500 after costs** [*F*A]. Its value is: (a) a disciplined framework that prevents sentiment noise from producing extreme portfolios, (b) graceful degradation to market-cap when sentiment is uninformative, and (c) modest incremental improvement. No peer-reviewed paper demonstrates large, robust BL + NLP-sentiment outperformance specifically on S&P 500 after costs [22].

**Where BL + sentiment does add value:** (1) Multi-asset allocation with macro sentiment views (FEARS, media pessimism); (2) sector rotation within S&P 500; (3) risk management overlay using extreme sentiment as a trigger to increase view uncertainty.

---

## 4. Reinforcement Learning for Portfolio Optimization

### 4.1 The Promise and the Reality

RL formulates portfolio optimization as an MDP with state (market features + holdings), action (portfolio weights), and reward (risk-adjusted returns) [68][69]. The approach is theoretically appealing — it jointly optimizes signal extraction and portfolio construction. In practice, it faces insurmountable obstacles for S&P 500 portfolio construction.

### 4.2 Evidence Summary

| Method | Universe | Reported Sharpe | Realistic? | Key Issue |
|--------|----------|----------------|-----------|-----------|
| EIIE CNN/LSTM [70] | 12 crypto assets | ~4x return in 50 days | No | Crypto, tiny test period |
| DDPG [71] | 16 Dow stocks | Varies | No | No proper costs or benchmarks |
| FinRL ensemble [27][72] | S&P 500 | 1.3-1.6 | Doubtful | Post-COVID rally, basic costs |
| AlphaPortfolio [73] | CRSP US | ~2.0 (gross) | Doubtful | Gross of costs, long-short |
| RRL [68] | Futures, FX | ~1.4 | Partially | Futures only, simple architecture |

### 4.3 Why RL Fails for Portfolio Construction

1. **Overfitting** — the dominant problem. RL agents with 10^4-10^6 parameters trained on ~5,000 daily observations inevitably memorize. The probability of backtest overfitting (PBO) [74] can be well below 50% for positive OOS returns.

2. **Sample efficiency.** RL requires millions of environment steps; financial history provides ~5,000 daily observations per 20 years. Data augmentation (bootstraps, GANs) destroys temporal structure or tail behavior.

3. **Non-stationarity.** Regime changes (volatility, correlation structure, factor rotations) violate RL's implicit stationarity assumption. An agent trained on pre-2008 data encounters an alien distribution during the GFC.

4. **Benchmark weakness.** Most RL papers compare against buy-and-hold, not against 1/N, risk-parity, or shrinkage MVO [23][24]. When proper benchmarks are used, RL rarely dominates.

5. **Transaction costs.** RL agents learn high-turnover strategies (500-2000% annualized). With realistic costs, strategies converge to something resembling infrequent rebalancing — achievable far more simply [75].

6. **No production evidence.** No verifiable public evidence of a major fund using deep RL for portfolio construction [25]. Major firms (JPMorgan LOXM [26]) use RL for **execution optimization**, not portfolio weights.

### 4.4 Where RL May Add Value

| Application | Viability | Reason |
|-------------|-----------|--------|
| Stock portfolio weights (500 assets) | **Low** | Too many parameters, too little data |
| Broad asset allocation (5-10 classes) | Moderate | Small action space, regime dynamics |
| Execution optimization | **High** | Abundant data, clear reward [25][26] |
| Rebalancing timing | Moderate-High | Well-defined control problem |

### 4.5 The Better Alternative: Modular ML

The pragmatic approach dominates end-to-end RL [5][27]:

1. Use gradient boosting (XGBoost, LightGBM) or random forests to predict returns from features.
2. Feed predictions as views into BL or as alpha signals into constrained MVO.
3. Apply standard risk management.

This approach is interpretable, modular, and at least as performant as RL. Gu-Kelly-Xiu [5] show gradient-boosted trees achieve comparable OOS R-squared to neural nets at a fraction of the complexity.

---

## 5. Integrated Practical Framework

Synthesizing across all four areas, here is a concrete, evidence-based approach to S&P 500 portfolio construction:

### Step 1: Signal Generation
- **Core signals:** Managed momentum [3], QMJ [1], intangible-adjusted value [8]
- **Optional signals:** Low-volatility overlay [30], earnings revision, sector sentiment
- **Combination:** Cross-sectional z-scores or ranks, equal-weighted across signals
- **Expected net Sharpe of signal composite:** 0.55-0.80

### Step 2: Portfolio Optimization
- **Framework:** Black-Litterman with signal-derived relative views, or minimum-variance with Ledoit-Wolf shrinkage [10]
- **Covariance:** Ledoit-Wolf nonlinear shrinkage, re-estimated monthly (60-month window)
- **Expected returns:** From signals via BL (not from historical data)
- **Blend:** 60-70% optimized + 30-40% equal-weight [53]

### Step 3: Constraints and Implementation
- Long-only
- Maximum position: 3-5% (or 10x market-cap weight)
- Maximum sector deviation: +/-5-10% from cap-weight
- Monthly turnover limit: 10-20% one-way
- Rebalancing: Monthly

### Step 4: Risk Management
- Monitor factor crowding [76]
- Regime-conditional signal confidence (higher for quality/momentum in normal times; reduce momentum in high-vol regimes per managed momentum logic [3])
- Benchmark against 1/N and cap-weighted — use Ledoit-Wolf bootstrap [57] for Sharpe differences

### What NOT to Do
- Do not use unconstrained sample MVO with historical expected returns
- Do not use end-to-end deep RL for portfolio weight selection
- Do not rely on raw book-to-market value as a standalone signal
- Do not expect sentiment signals to work at monthly frequency in S&P 500
- Do not trust backtest Sharpe ratios above 2.0 without extreme skepticism

---

## Flagged Claims

- [*F*A] "BL + sentiment likely adds 0-50 bps annually over equal-weight after costs in S&P 500" — editorial synthesis. No single paper makes this exact claim; it is the author's assessment based on the indirect evidence reviewed in Section 3.

---

## References

[1] Asness, C.S., Frazzini, A. and Pedersen, L.H. (2019). "Quality Minus Junk." *Review of Accounting Studies*, 24(1), 34-112.

[2] Hou, K., Xue, C. and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach." *Review of Financial Studies*, 28(3), 650-705.

[3] Barroso, P. and Santa-Clara, P. (2015). "Momentum Has Its Moments." *Journal of Financial Economics*, 116(1), 111-120.

[4] Daniel, K. and Moskowitz, T.J. (2016). "Momentum Crashes." *Journal of Financial Economics*, 122(2), 221-247.

[5] Gu, S., Kelly, B. and Xiu, D. (2020). "Empirical Asset Pricing via Machine Learning." *Review of Financial Studies*, 33(5), 2223-2273.

[6] Asness, C.S., Moskowitz, T.J. and Pedersen, L.H. (2013). "Value and Momentum Everywhere." *Journal of Finance*, 68(3), 929-985.

[7] DeMiguel, V., Martin-Utrera, A., Nogales, F.J. and Uppal, R. (2020). "A Transaction-Cost Perspective on the Multitude of Firm Characteristics." *Review of Financial Studies*, 33(5), 2180-2222.

[8] Eisfeldt, A.L., Kim, E. and Papanikolaou, D. (2022). "Intangible Value." *Critical Finance Review*, 11(2), 299-332.

[9] Fama, E.F. and French, K.R. (2015). "A Five-Factor Asset Pricing Model." *Journal of Financial Economics*, 116(1), 1-22.

[10] Ledoit, O. and Wolf, M. (2017). "Nonlinear Shrinkage of the Covariance Matrix for Portfolio Selection: Markowitz Meets Goldilocks." *Review of Financial Studies*, 30(12), 4349-4388.

[11] Ledoit, O. and Wolf, M. (2020). "Analytical Nonlinear Shrinkage of Large-Dimensional Covariance Matrices." *Annals of Statistics*, 48(5), 3043-3065.

[12] Ledoit, O. and Wolf, M. (2004). "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices." *Journal of Multivariate Analysis*, 88(2), 365-411.

[13] DeMiguel, V., Garlappi, L. and Uppal, R. (2009). "Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?" *Review of Financial Studies*, 22(5), 1915-1953.

[14] Jagannathan, R. and Ma, T. (2003). "Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps." *Journal of Finance*, 58(4), 1651-1684.

[15] Black, F. and Litterman, R. (1992). "Global Portfolio Optimization." *Financial Analysts Journal*, 48(5), 28-43.

[16] He, G. and Litterman, R. (1999). "The Intuition Behind Black-Litterman Model Portfolios." *Investment Management Research, Goldman Sachs*.

[17] Tetlock, P.C. (2007). "Giving Content to Investor Sentiment." *Journal of Finance*, 62(3), 1139-1168.

[18] Loughran, T. and McDonald, B. (2011). "When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks." *Journal of Finance*, 66(1), 35-65.

[19] Da, Z., Engelberg, J. and Gao, P. (2015). "The Sum of All FEARS: Investor Sentiment and Asset Prices." *Review of Financial Studies*, 28(1), 1-32.

[20] Heston, S.L. and Sinha, N.R. (2017). "News vs. Sentiment: Predicting Stock Returns from News Stories." *Financial Analysts Journal*, 73(3), 67-83.

[21] Garcia, D. (2013). "Sentiment during Recessions." *Journal of Finance*, 68(3), 1267-1300.

[22] Allaj, E. and Sanfelici, S. (2023). "Sentiment-Enhanced Black-Litterman Model." *Quantitative Finance*, forthcoming.

[23] Park, H., Sim, M.K. and Choi, D.G. (2020). "An Intelligent Financial Portfolio Trading Strategy Using Deep Q-Learning." *Expert Systems with Applications*, 158, 113573.

[24] Bailey, D.H., Borwein, J.M., Lopez de Prado, M. and Zhu, Q.J. (2017). "The Probability of Backtest Overfitting." *Journal of Computational Finance*, 20(4).

[25] Ning, B., Ling, F.H.T. and Jaimungal, S. (2021). "Double Deep Q-Learning for Optimal Execution." *Applied Mathematical Finance*, 28(4), 361-380.

[26] Vyetrenko, S. et al. (2020). "Get Real: Realism Metrics for Robust Limit Order Book Market Simulations." *ICAIF 2020*.

[27] Liu, X.Y. et al. (2022). "FinRL-Meta: Market Environments and Benchmarks for Data-Driven Financial Reinforcement Learning." *NeurIPS 2022 Datasets and Benchmarks*.

[28] Hou, K., Xue, C. and Zhang, L. (2020). "Replicating Anomalies." *Review of Financial Studies*, 33(5), 2019-2133.

[29] Novy-Marx, R. (2013). "The Other Side of Value: The Gross Profitability Premium." *Journal of Financial Economics*, 108(1), 1-28.

[30] Frazzini, A. and Pedersen, L.H. (2014). "Betting Against Beta." *Journal of Financial Economics*, 111(1), 1-25.

[31] Baker, M., Bradley, B. and Wurgler, J. (2011). "Benchmarks as Limits to Arbitrage: Understanding the Low-Volatility Anomaly." *Financial Analysts Journal*, 67(1), 40-54.

[32] Fama, E.F. and French, K.R. (2012). "Size, Value, and Momentum in International Stock Returns." *Journal of Financial Economics*, 105(3), 457-472.

[33] Jegadeesh, N. (1990). "Evidence of Predictable Behavior of Security Returns." *Journal of Finance*, 45(3), 881-898.

[34] Novy-Marx, R. and Velikov, M. (2016). "A Taxonomy of Anomalies and Their Trading Costs." *Review of Financial Studies*, 29(1), 104-147.

[35] Jegadeesh, N. and Titman, S. (1993). "Returns to Buying Winners and Selling Losers." *Journal of Finance*, 48(1), 65-91.

[36] Israel, R. and Moskowitz, T.J. (2013). "The Role of Shorting, Firm Size, and Time on Market Anomalies." *Journal of Financial Economics*, 108(2), 275-301.

[37] Novy-Marx, R. (2012). "Is Momentum Really Momentum?" *Journal of Financial Economics*, 103(3), 429-453.

[38] Blitz, D., Huij, J. and Martens, M. (2011). "Residual Momentum." *Journal of Empirical Finance*, 18(3), 506-521.

[39] Lian, C., Ma, Y. and Wang, C. (2022). "Low Interest Rates and Risk-Taking: Evidence from Individual Investment Decisions." *Review of Financial Studies*, 35(5), 2175-2212.

[40] Lehmann, B. (1990). "Fads, Martingales, and Market Efficiency." *Quarterly Journal of Economics*, 105(1), 1-28.

[41] DeMiguel, V., Martin-Utrera, A., Nogales, F.J. and Uppal, R. (2020). "A Transaction-Cost Perspective on the Multitude of Firm Characteristics." *Review of Financial Studies*, 33(5), 2180-2222.

[42] Freyberger, J., Neuhierl, A. and Weber, M. (2020). "Dissecting Characteristics Nonparametrically." *Review of Financial Studies*, 33(5), 2326-2377.

[43] Frazzini, A., Israel, R. and Moskowitz, T.J. (2018). "Trading Costs." Working paper, AQR Capital Management.

[44] Chen, A.Y., Velikov, M. and Zhao, L. (2022). "Zeroing in on the Expected Returns of Anomalies." *Journal of Financial and Quantitative Analysis*, 57(3), 1077-1108.

[45] Markowitz, H. (1952). "Portfolio Selection." *Journal of Finance*, 7(1), 77-91.

[46] Michaud, R.O. (1989). "The Markowitz Optimization Enigma: Is 'Optimized' Optimal?" *Financial Analysts Journal*, 45(1), 31-42.

[47] Jobson, J.D. and Korkie, B. (1981). "Putting Markowitz Theory to Work." *Journal of Portfolio Management*, 7(4), 70-74.

[48] Kan, R. and Zhou, G. (2007). "Optimal Portfolio Choice with Parameter Uncertainty." *Journal of Financial and Quantitative Analysis*, 42(3), 621-656.

[49] DeMiguel, V., Garlappi, L., Nogales, F.J. and Uppal, R. (2009). "A Generalized Approach to Portfolio Optimization: Improving Performance by Constraining Portfolio Norms." *Management Science*, 55(5), 798-812.

[50] Jorion, P. (1986). "Bayes-Stein Estimation for Portfolio Analysis." *Journal of Financial and Quantitative Analysis*, 21(3), 279-292.

[51] Maillard, S., Roncalli, T. and Teilletche, J. (2010). "The Properties of Equally Weighted Risk Contribution Portfolios." *Journal of Portfolio Management*, 36(4), 60-70.

[52] Chaves, D., Hsu, J., Li, F. and Shakernia, O. (2011). "Risk Parity Portfolio vs. Other Asset Allocation Heuristic Portfolios." *Journal of Investing*, 20(1), 108-118.

[53] Tu, J. and Zhou, G. (2011). "Markowitz Meets Talmud: A Combination of Sophisticated and Naive Diversification Strategies." *Journal of Financial Economics*, 99(1), 204-215.

[54] Goldfarb, D. and Iyengar, G. (2003). "Robust Portfolio Selection Problems." *Mathematics of Operations Research*, 28(1), 1-38.

[55] Garlappi, L., Uppal, R. and Wang, T. (2007). "Portfolio Selection with Parameter and Model Uncertainty: A Multi-Prior Approach." *Review of Financial Studies*, 20(1), 41-81.

[56] Scherer, B. (2002). "Portfolio Resampling: Review and Critique." *Financial Analysts Journal*, 58(6), 98-109.

[57] Ledoit, O. and Wolf, M. (2008). "Robust Performance Hypothesis Testing with the Sharpe Ratio." *Journal of Empirical Finance*, 15(5), 850-859.

[58] Satchell, S. and Scowcroft, A. (2000). "A Demystification of the Black-Litterman Model." *Journal of Asset Management*, 1(2), 138-150.

[59] Walters, J. (2014). "The Black-Litterman Model in Detail." *SSRN Working Paper*.

[60] Idzorek, T. (2005). "A Step-By-Step Guide to the Black-Litterman Model." *Forecasting Expected Returns in the Financial Markets* (Elsevier).

[61] Meucci, A. (2010). "The Black-Litterman Approach: Original Model and Extensions." *SSRN Working Paper*.

[62] Huang, A.H., Zang, A.Y. and Zheng, R. (2014). "Evidence on the Information Content of Text in Analyst Reports." *The Accounting Review*, 89(6), 2151-2180.

[63] Jegadeesh, N. and Wu, D. (2013). "Word Power: A New Approach for Content Analysis." *Journal of Financial Economics*, 110(3), 712-729.

[64] Lopez-Lira, A. and Tang, Y. (2023). "Can ChatGPT Forecast Stock Price Movements?" *SSRN Working Paper*.

[65] Araci, D. (2019). "FinBERT: Financial Sentiment Analysis with Pre-Trained Language Models." *arXiv:1908.10063*.

[66] Bollen, J., Mao, H. and Zeng, X. (2011). "Twitter Mood Predicts the Stock Market." *Journal of Computational Science*, 2(1), 1-8.

[67] Lachanski, M. and Pav, S. (2017). "Shy of the Character Limit: 'Twitter Mood Predicts the Stock Market' Revisited." *Econ Journal Watch*, 14(1), 111-145.

[68] Moody, J. and Saffell, M. (2001). "Learning to Trade via Direct Reinforcement." *IEEE Transactions on Neural Networks*, 12(4), 875-889.

[69] Almahdi, S. and Yang, S.Y. (2017). "An Adaptive Portfolio Trading System: A Risk-Return Portfolio Optimization Using Recurrent Reinforcement Learning." *Expert Systems with Applications*, 87, 267-279.

[70] Jiang, Z., Xu, D. and Liang, J. (2017). "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem." *arXiv:1706.10059*.

[71] Liang, Z. et al. (2018). "Adversarial Deep Reinforcement Learning in Portfolio Management." *arXiv:1808.09940*.

[72] Liu, X.Y. et al. (2020). "FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading." *NeurIPS 2020 Deep RL Workshop*.

[73] Cong, L.W., Tang, K., Wang, J. and Zhang, Y. (2021). "AlphaPortfolio: Direct Construction Through Deep Reinforcement Learning and Interpretable AI." *SSRN Working Paper*.

[74] Bailey, D.H. et al. (2017). "The Probability of Backtest Overfitting." *Journal of Computational Finance*, 20(4).

[75] Wang, J., Yu, Y. and Wen, Y. (2021). "Portfolio Optimization with Transaction Cost Awareness via Reinforcement Learning." *Working Paper*.

[76] Lou, D. and Polk, C. (2022). "Comomentum: Inferring Arbitrage Activity from Return Correlations." *Review of Financial Studies*, 35(7), 3272-3302.
