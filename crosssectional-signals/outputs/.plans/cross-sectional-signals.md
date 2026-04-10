# Research Plan: Cross-Sectional Equity Signals in S&P500

**Date:** 2026-04-10
**Scope:** Quantitative cross-sectional signals, portfolio optimization (MVO, Black-Litterman + sentiment, RL), with emphasis on practical evidence in S&P500-class universes.

---

## Research Topics

### T1: Cross-Sectional Equity Signals
- Momentum (time-series and cross-sectional, intermediate-term, residual)
- Value (book-to-market, earnings yield, composite)
- Quality / profitability (gross profitability, ROE, accruals)
- Low-volatility / low-beta anomaly
- Short-term reversal and seasonality
- Signal combination / composite alpha
- **Focus:** OOS evidence in large-cap / S&P500 universe; signal decay; transaction cost impact

### T2: Mean-Variance Optimization
- Classical Markowitz and its pathologies (estimation error, concentration)
- Shrinkage estimators (Ledoit-Wolf, factor-model covariance)
- Robust optimization (worst-case, resampled efficiency)
- Risk-parity and minimum-variance as MVO special cases
- Constraints and regularization in practice
- **Focus:** Which MVO variants actually beat 1/N in practice? DeMiguel et al. (2009) and subsequent literature

### T3: Black-Litterman with Sentiment Data
- Original BL framework (Black-Litterman 1992)
- View generation from NLP / sentiment (news, social media, analyst text)
- Calibrating confidence (tau, omega) with sentiment scores
- Empirical performance: BL vs. MVO vs. equal-weight
- **Focus:** Does BL + sentiment outperform simpler approaches net of costs?

### T4: Reinforcement Learning for Portfolio Optimization
- Deep RL formulations (DDPG, PPO, A2C for portfolio weights)
- State representation (signals, market features)
- Reward shaping (Sharpe, risk-adjusted returns)
- Sim-to-real gap and overfitting concerns
- Practical evidence: does RL beat simpler rules in live or realistic backtest?
- **Focus:** Honest assessment of RL in practice; comparison to classical methods

## Methodology
- 4 parallel researcher agents (one per topic)
- Each produces a source-heavy research file with inline citations
- Lead synthesizes into unified cited brief
- Verification pass checks all claims against sources
- Final output + provenance sidecar

## Output
- `outputs/cross-sectional-signals-cited.md` — final cited brief
- `outputs/cross-sectional-signals.provenance.md` — provenance sidecar
- `outputs/T1_equity_signals.md` through `outputs/T4_reinforcement_learning.md` — raw research files
