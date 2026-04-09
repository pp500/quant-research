# Research Plan: Time Series & Factor Models in Equity Trading

## Research Question
Comprehensive survey of time-series and factor model approaches for equity trading, spanning fundamental factor models, statistical latent-factor models, Kalman filter / state-space models, neural-network-based models, and cross-asset information factors (options-implied, credit, term structure). Focus on approaches validated in practice (out-of-sample, real-world usage, or CRSP-replicable results).

## Questions
1. **Fundamental factor models:** What are the current best-practice specifications (Fama-French 3/5, Carhart 4, q-factor, mispricing factors)? How do they compare OOS? What CRSP + Compustat pipelines reproduce them?
2. **Statistical latent-factor models:** How do PCA and IPCA (Kelly, Pruitt & Su) extract latent factors from returns? What performance do they achieve vs. pre-specified factors? Are there public codebases?
3. **Kalman filter & state-space models:** How are linear (Kalman) and non-linear (EKF, UKF, particle) filters used for time-varying betas/factor loadings or regime detection? Which implementations work with CRSP panel data?
4. **Neural-network models:** How are LSTMs, autoencoders, and transformers applied to return prediction and factor extraction? Which papers show genuine OOS alpha after transaction costs? Are there replicable codebases?
5. **Cross-asset information factors:** How do options-implied signals (VIX, variance risk premium, implied volatility, skewness), corporate bond/credit spreads, CDS data, and term structure variables improve equity factor models? Which cross-asset factors have survived OOS testing?
6. **Cross-cutting:** How do these families compare on OOS Sharpe, turnover, capacity, and robustness? Are hybrid approaches (e.g., deep factors + Kalman, cross-asset + IPCA) gaining traction?
7. **CRSP replication:** For each family, what is the concrete data pipeline (CRSP/Compustat fields, filtering, frequency, supplemental data sources for options/bonds) and what open-source code exists?

## Strategy
- **5 parallel researchers**, each owning one model family
- **Round 1:** Broad evidence gathering across papers, web, and code
- **Round 2 (if needed):** Fill gaps, resolve contradictions, chase replication code
- **Time horizon:** Foundational papers (1990s–2010s) + recent advances (2018–2026)
- **Source types:** Academic papers (arXiv, SSRN, top finance journals), open-source repos (GitHub), practitioner sources (AQR, MSCI, blogs), official CRSP/OptionMetrics documentation

## Acceptance Criteria
- [ ] All 7 questions answered with ≥2 independent sources
- [ ] At least 1 replicable codebase identified per model family
- [ ] OOS performance numbers cited from ≥2 papers per family
- [ ] Contradictions between families explicitly surfaced
- [ ] No single-source claims on critical performance findings
- [ ] Cross-asset data sources (OptionMetrics, TRACE, FRED) documented where relevant

## Task Ledger
| ID | Owner | Task | Status | Output |
|---|---|---|---|---|
| T1 | researcher-1 | Fundamental factor models | done | fundamental_factor_models.md (35KB) |
| T2 | researcher-2 | Statistical latent-factor models | done | T2_statistical_latent_factor_models.md (26KB) |
| T3 | researcher-3 | Kalman filter & state-space | done | T3_kalman_state_space_equity.md (42KB) |
| T4 | lead | Neural-network models (researcher failed; done by lead) | done | (synthesized in draft) |
| T5 | researcher-5 | Cross-asset information factors | done | T5_cross_asset_equity_factors.md (52KB) |
| T6 | lead | Cross-family comparison, synthesis, draft | done | .drafts/equity-factor-timeseries-draft.md |
| T7 | verifier | Citation verification and URL checking | in-progress | equity-factor-timeseries-brief.md |
| T8 | reviewer | Verification of claims, logical gaps | done | equity-factor-timeseries-verification.md |

## Verification Log
| Item | Method | Status | Evidence |
|---|---|---|---|
| FF5 OOS Sharpe estimates | Cross-read ≥2 papers | ✅ verified | T1 note + French library ranges consistent; labeled "approximate" |
| IPCA vs PCA performance gap | Cross-read Kelly et al. + replications | ⚠️ partial | In-sample R² (1.83%) conflated with OOS (0.57%) in draft table — MAJOR-1 |
| Kalman filter for time-varying beta — real OOS benefit | Cross-read papers + any backtest | ✅ verified | Adrian-Franzoni (45% CPE) + Spears et al. (Sharpe 1.29 vs 0.99) + SORT study |
| Transformer/LSTM OOS alpha after costs | Cross-read ≥2 independent studies | ⚠️ partial | LSTM single-source (Fischer-Krauss only); transformers properly hedged |
| Variance risk premium equity premium predictability | Cross-read Bollerslev et al. + replications | ✅ verified | BTZ 2009 + Byun 2018 OOS + Bollerslev et al. 2015 international |
| Cross-asset factors OOS survival rate | Cross-read ≥2 papers | ✅ verified | VRP, IV spread, IV skew all have independent sourcing |
| Each family has ≥1 open-source codebase | Direct GitHub/repo check | ✅ verified | All 5 families have repos listed; RP-PCA correctly flagged as no public code |

## Decision Log
(Updated as the workflow progresses)
