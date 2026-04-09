# CHANGELOG

## 2026-04-09 — Deep Research: Equity Factor & Time-Series Models

### Completed
- Full deep research workflow on 5 model families: fundamental factors (FF3/5, q-factor, SY4), statistical latent factors (PCA, IPCA, RP-PCA), Kalman/state-space (KF, EKF, UKF, regime-switching), neural networks (NN3, LSTM, autoencoders, transformers), and cross-asset information factors (VRP, IV spread, credit, term structure)
- 5 parallel researchers launched; 4 completed successfully, T4 (neural nets) handled by lead
- Citation verification pass: 66 unified sources across all research files
- Reviewer verification pass: 0 FATAL, 5 MAJOR (all fixed), 7 MINOR (key ones fixed)
- Key MAJOR fixes applied: IPCA R² in-sample vs OOS disambiguation, Sharpe ratio terminology correction, single-study flags on LSTM and autoencoder claims, Kinlay 2026 marked non-peer-reviewed

### Artifacts
- `outputs/equity-factor-timeseries.md` — Final cited research brief (55KB, 66 sources)
- `outputs/equity-factor-timeseries.provenance.md` — Provenance record
- `outputs/equity-factor-timeseries-verification.md` — Reviewer report
- `outputs/.plans/equity-factor-timeseries.md` — Research plan with task ledger
- 4 research files in `outputs/` (T1, T2, T3, T5)

### Open Questions
- IPCA post-2014 OOS validation needed
- IPCA implementable Sharpe after costs undocumented
- Transformer vs GBT/NN3 comparison on CRSP lacks rigorous peer-reviewed evidence
- Cross-asset IPCA (Bali-Beckmeyer-Goyal 2023) awaits independent replication
