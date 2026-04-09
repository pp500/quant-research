# Factor Models

A research survey of time-series and factor models for equity return prediction, covering five model families evaluated through the lens of out-of-sample performance and replicability using CRSP data. Produced using [Feynman](https://www.feynman.is/).

## Contents

### Main Output

- **[`outputs/equity-factor-timeseries.md`](outputs/equity-factor-timeseries.md)** — Final cited research brief covering all five model families (66 sources).

### Individual Research Briefs

| File | Topic |
|------|-------|
| [`outputs/fundamental_factor_models.md`](outputs/fundamental_factor_models.md) | Fundamental factor models: Fama-French 3/5, Carhart 4, q-factor, q5, Stambaugh-Yuan mispricing factors. Construction, OOS performance, CRSP/Compustat replication pipeline. |
| [`outputs/T2_statistical_latent_factor_models.md`](outputs/T2_statistical_latent_factor_models.md) | Statistical latent-factor models: PCA, IPCA, RP-PCA, Sparse PCA applied to equity cross-sections. |
| [`outputs/T3_kalman_state_space_equity.md`](outputs/T3_kalman_state_space_equity.md) | Kalman filter and state-space models for time-varying beta estimation (KF, EKF, UKF, regime-switching). |
| [`outputs/T5_cross_asset_equity_factors.md`](outputs/T5_cross_asset_equity_factors.md) | Cross-asset information factors: variance risk premium, implied volatility spreads, credit signals, term structure. |

### Supporting Files

- **[`outputs/equity-factor-timeseries.provenance.md`](outputs/equity-factor-timeseries.provenance.md)** — Provenance and source tracking for the main brief.
- **[`outputs/equity-factor-timeseries-verification.md`](outputs/equity-factor-timeseries-verification.md)** — Reviewer verification report (0 FATAL, 5 MAJOR fixed, 7 MINOR).
- **[`CHANGELOG.md`](CHANGELOG.md)** — Research session log and open questions.

## Key Findings

1. **Fundamental factors** — The q-factor and Stambaugh-Yuan models outperform FF5 in spanning tests. Post-publication factor decay averages ~58%. Profitability (RMW / r_ROE) is the most robust OOS performer.
2. **IPCA** — Achieves OOS tangency Sharpe of ~2.55 vs ~1.37 for FF5+momentum using only 4 latent factors with 36 firm characteristics as instruments.
3. **Kalman filters** — 45% reduction in pricing error vs rolling-window OLS for time-varying betas, but modest portfolio performance gains (~0.30 Sharpe improvement).
4. **Neural networks** — Deep learning outperforms linear models on OOS R^2, but gains concentrate in micro-caps and erode after transaction costs.
5. **Cross-asset factors** — Variance risk premium and firm-level IV spreads provide information orthogonal to equity-only signals.

## Open Questions

- IPCA post-2014 OOS validation needed
- IPCA implementable Sharpe after costs undocumented
- Transformer vs GBT/NN3 comparison on CRSP lacks rigorous peer-reviewed evidence
- Cross-asset IPCA (Bali-Beckmeyer-Goyal 2023) awaits independent replication
