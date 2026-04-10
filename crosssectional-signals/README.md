# Cross-Sectional Equity Signals and Portfolio Optimization in S&P 500

Research survey covering quantitative cross-sectional signals (momentum, value, quality, low-volatility), portfolio optimization methods (mean-variance, Black-Litterman with sentiment, reinforcement learning), with emphasis on what works in practice for S&P 500-class universes after transaction costs.

## Key Findings

- **Quality (QMJ) and managed momentum** are the most robust signals in large-cap (net Sharpe ~0.40-0.55 each)
- **Minimum-variance with Ledoit-Wolf shrinkage** is the only optimizer that reliably beats equal-weight for N=500
- **Black-Litterman + sentiment** is theoretically sound but adds modest value (~0-50 bps) in S&P 500 after costs
- **Reinforcement learning** does not reliably beat classical methods for portfolio construction; its validated use is execution optimization

## Contents

| File | Description |
|------|-------------|
| `outputs/cross-sectional-signals-cited.md` | Final cited research brief (76 references) |
| `outputs/cross-sectional-signals.provenance.md` | Provenance and verification sidecar |
| `outputs/T1_equity_signals.md` | Research file: cross-sectional equity signals |
| `outputs/T2_mean_variance_optimization.md` | Research file: mean-variance optimization |
| `outputs/T3_black_litterman_sentiment.md` | Research file: Black-Litterman + sentiment |
| `outputs/T4_reinforcement_learning.md` | Research file: reinforcement learning |
| `outputs/.plans/cross-sectional-signals.md` | Research plan |
