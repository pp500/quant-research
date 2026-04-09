# Verification Report: Equity Factor Time-Series Draft

**Reviewer:** Research Verification Agent  
**Date:** 2026-04-09  
**Draft:** `outputs/.drafts/equity-factor-timeseries-draft.md`  
**Plan:** `outputs/.plans/equity-factor-timeseries.md`

---

## 1. Research Question Coverage

All 7 plan questions checked against draft sections:

| # | Question | Draft Section | Verdict |
|---|---|---|---|
| Q1 | Fundamental factor models: specifications, OOS comparison, CRSP pipeline | §1 (1.1–1.5) | ✅ Fully covered |
| Q2 | Statistical latent-factor models: PCA, IPCA, performance vs. pre-specified | §2 (2.1–2.4) | ✅ Fully covered |
| Q3 | Kalman filter & state-space: linear/non-linear, time-varying betas, CRSP | §3 (3.1–3.4) | ✅ Fully covered |
| Q4 | Neural networks: LSTM, autoencoders, transformers, OOS alpha after costs | §4 (4.1–4.6) | ✅ Fully covered |
| Q5 | Cross-asset information factors: options, credit, term structure, OOS | §5 (5.1–5.5) | ✅ Fully covered |
| Q6 | Cross-family comparison: Sharpe, turnover, capacity, hybrids | §6 (6.1–6.3) | ✅ Fully covered |
| Q7 | CRSP replication: data pipeline, open-source code per family | §7 (7.1–7.3) | ✅ Fully covered |

**All 7 questions answered.** No gaps in topic coverage.

---

## 2. Acceptance Criteria Audit

| Criterion | Status | Notes |
|---|---|---|
| All 7 questions answered with ≥2 independent sources | ✅ | Each section cites multiple papers |
| ≥1 replicable codebase per model family | ✅ | §1.5, §2.4, §3.4, §4.6, §5.5 all list repos |
| OOS performance from ≥2 papers per family | ⚠️ PARTIAL | Neural nets section (§4) relies heavily on GKX 2020; see Issue #3 below |
| Contradictions between families explicitly surfaced | ✅ | §6.1 comparison matrix, §8 open questions |
| No single-source claims on critical findings | ⚠️ PARTIAL | Several issues identified below |
| Cross-asset data sources documented | ✅ | §5.5 comprehensive table with linkage pipeline |

---

## 3. Issue Log

### FATAL Issues

**None identified.** The draft is substantively sound and well-structured.

---

### MAJOR Issues

#### MAJOR-1: IPCA Predictive R² table conflates in-sample and OOS numbers
- **Location:** §2.2 table and surrounding text
- **Problem:** The table reports IPCA predictive R² = 1.83% and OOS Tangency SR = 2.55 in the same row, but 1.83% is the **in-sample** predictive R². The OOS predictive R² is 0.57% per the research note (T2, citing Kelly-Pruitt-Su directly). The draft text below the table states "IPCA's 1.83% vs. FF5's 0.29%" without clarifying both are in-sample.
- **Risk:** Reader could interpret 1.83% as an OOS figure, which would be misleading. The OOS R² (0.57%) is still impressive but ~3× smaller.
- **Source cross-check:** T2 research note confirms in-sample = 1.83%, OOS = 0.57%.
- **Fix required:** Label the table columns clearly as "In-Sample" vs "OOS", or split into two tables. Add the OOS predictive R² = 0.57% explicitly.

#### MAJOR-2: Post-2000 Sharpe ratio table lacks rigorous sourcing
- **Location:** §1.3, "Approximate post-2000 long-short Sharpe ratios"
- **Problem:** The table is attributed to "Ken French data library" but the French library provides raw factor returns, not Sharpe ratios. These are author-computed estimates (acknowledged as "approximate"). The ranges are consistent with the T1 research note, but neither the draft nor the note cites a specific published study computing these exact post-2000 Sharpe ranges.
- **Risk:** These numbers could be mistaken for published findings. Since they're used to rank factors (r_ROE "most robust"), this shapes key conclusions.
- **Recommendation:** Add explicit caveat: "Author-computed from Ken French Data Library monthly returns, [date range]. These are approximate and will vary with exact sample period and cost assumptions." **Currently labeled "approximate" which partially mitigates, but should be stronger.**
- **Severity:** MAJOR (shapes a key conclusion, but the "approximate" hedge partially mitigates).

#### MAJOR-3: Fischer & Krauss (2018) LSTM results are single-source
- **Location:** §4.2
- **Problem:** The LSTM section relies entirely on one paper (Fischer & Krauss 2018). The claim of "daily returns of ~0.46% before costs" rests on a single study. No independent replication or confirmation is cited. The draft does note performance deterioration post-2001, which is appropriate hedging, but the headline number is still single-source.
- **Risk:** This is a critical performance claim for an entire model family subsection.
- **Recommendation:** Either find a second LSTM study on equity returns, or explicitly flag this as a single-study finding. Note that GKX 2020 (§4.1) does not test LSTM specifically, so it doesn't serve as independent confirmation.

#### MAJOR-4: Conditional autoencoder claims lack specific OOS numbers
- **Location:** §4.3
- **Problem:** The draft states the conditional autoencoder "achieves higher OOS Sharpe ratios than IPCA" but provides **no specific numbers**. This is the only model family subsection without a concrete performance table. The claim of superiority over IPCA is strong but unquantified.
- **Source check:** The T5 cross-asset note references Chen-Pelger-Zhu but also doesn't provide specific Sharpe numbers. The claim appears to come from the paper itself but is not cross-validated.
- **Recommendation:** Either add the specific OOS Sharpe ratios from Chen-Pelger-Zhu (2024), or downgrade the claim to "shows promise for capturing nonlinear effects" without asserting dominance over IPCA.

#### MAJOR-5: "Kinlay 2026" transformer reference is unverifiable
- **Location:** §4.4, §6.2
- **Problem:** "Kinlay 2026" is cited twice as evidence for the transformer-as-signal-generator finding. This reference does not appear in any of the research notes (T1–T5), suggesting it was introduced during draft synthesis without underlying sourced evidence. The quoted text ("while the Transformer generates a genuine return signal...") appears to be a direct quotation but from an unverified source.
- **Risk:** If this is a fabricated or misattributed citation, it undermines the transformer section. The conclusion it supports (transformers as one signal among many) is reasonable and supported by other evidence, but the specific citation is problematic.
- **Recommendation:** Either verify and provide a full bibliographic reference (author first name, journal/venue, DOI), or remove the specific quote and attribute the finding more generally to practitioner experience.

---

### MINOR Issues

#### MINOR-1: "arxiv:2601.04602" graph neural network reference lacks author names
- **Location:** §4.4
- **Problem:** Cited only by arXiv ID with no author names. This is inconsistent with the citation style used throughout the rest of the draft (Author Year format).
- **Fix:** Add author names and title.

#### MINOR-2: Kalman filter "~30 bps Sharpe improvement" framing
- **Location:** §3.2 table and executive summary
- **Problem:** The draft says "~30 bps Sharpe improvement vs. OLS" but the research note (T3) shows Sharpe of ~1.29 vs ~0.99 for the Spears et al. study, which is a ~0.30 Sharpe ratio improvement, not 30 basis points. Sharpe ratio differences are unitless, not in bps. The executive summary also uses "~30 bps Sharpe improvement" which is technically incorrect terminology.
- **Fix:** Change to "~0.30 Sharpe ratio improvement" or "~30% relative Sharpe improvement."

#### MINOR-3: Chen-Pelger-Zhu year inconsistency
- **Location:** §4.3 header says "2024" but the paper has been circulating since ~2019 as a working paper
- **Risk:** Minor — Management Science publication date may indeed be 2024. Verify exact publication year.

#### MINOR-4: RP-PCA "~2× standard PCA" claim lacks specific numbers
- **Location:** §2.3
- **Problem:** The "~2×" multiplier is consistent with the T2 research note but no absolute Sharpe numbers are given for RP-PCA. This is a relative claim without anchoring.
- **Recommendation:** Add the approximate absolute Sharpe for context if available.

#### MINOR-5: Missing hedge on VRP OOS survival
- **Location:** §5.1
- **Problem:** The draft says VRP has "moderate OOS survival (Byun 2018)" but the research note (T5) provides more nuance: "somewhat smaller R² than in-sample — consistent with the general Goyal-Welch (2008) finding that many predictors fade OOS." The draft's phrasing is adequate but could be strengthened.
- **Recommendation:** Consider adding "with reduced magnitude" after "moderate OOS survival."

#### MINOR-6: Cremers & Weinbaum "~50 bps per week" claim
- **Location:** §5.1
- **Problem:** This extraordinary return (~26% annualized from a single signal) is cited from a single paper. The T5 research note confirms this is the paper's finding. Given the magnitude, a brief note about whether this has been replicated or decayed would strengthen the section. The weekly rebalancing requirement and concentration in small stocks are noted as caveats in the OOS ranking table, which helps.

#### MINOR-7: Executive summary IPCA comparison to FF5+momentum
- **Location:** Executive Summary point 2
- **Problem:** States "OOS tangency Sharpe ratios of ~2.55 versus ~1.37 for FF5+momentum." This correctly cites OOS numbers. However, the tangency portfolio Sharpe is a theoretical construct (requires knowing the full covariance matrix) and may not be implementable. The open questions (§8, point 2) correctly flag this. No fix needed, but worth noting.

---

## 4. Logical Consistency Check

| Check | Result |
|---|---|
| Do section conclusions align with executive summary? | ✅ Yes — all 5 family summaries are consistent |
| Does §6 comparison matrix match individual sections? | ✅ Yes — numbers trace back correctly |
| Are open questions (§8) consistent with gaps identified in body? | ✅ Yes — IPCA post-2014, transaction costs, transformer evidence all flagged |
| Does the CRSP guide (§7) cover all families mentioned? | ✅ Yes — §7.2 table maps each family to extensions |
| Any contradictions between sections? | ⚠️ One: §2.2 implies IPCA decisively dominates FF5, but §6.1 rates IPCA "Moderate-High" capacity vs. fundamental factors "High" — the capacity caveat doesn't appear in §2 |

---

## 5. Overstated Confidence Assessment

| Claim | Confidence Level in Draft | Appropriate? |
|---|---|---|
| "IPCA is the standout statistical method" | Strong | ⚠️ Slightly overstated — should note sample ends 2014, no post-2014 OOS validation cited |
| "NN3 dominates" (GKX) | Strong | ✅ Appropriate — well-documented in the paper, properly caveated by cost discussion |
| "Linear Kalman filter suffices for most equity applications" | Strong | ✅ Appropriate — supported by Spears et al. UKF vs KF comparison |
| "Transformers have not yet demonstrated clear superiority" | Hedged | ✅ Appropriately cautious |
| "Most predictive R² is in micro-caps" | Strong | ✅ Directly from GKX |
| "r_ROE most robust" post-2000 | Strong | ⚠️ Based on author-computed Sharpe ranges, not a published robustness study |

---

## 6. Missing Perspectives

| Gap | Severity | Notes |
|---|---|---|
| **No discussion of ESG/climate factor interactions** | MINOR | Increasingly relevant but tangential to core scope |
| **Limited discussion of international replication** | MINOR | Jensen-Kelly-Pedersen (2023) is cited but international results not systematically covered per family |
| **No mention of data snooping corrections** | MINOR | Harvey-Liu-Zhu (2016) t>3 threshold is mentioned, but no systematic discussion of multiple-testing adjustments across the 212+ anomalies |
| **Survivorship bias in CRSP** | MINOR | Delisting returns mentioned as a pitfall (§1.4) but not quantified |
| **Alternative to CRSP** (e.g., TAQ, LOBSTER) | MINOR | Out of scope but worth noting for HFT applications |

---

## 7. Replicability Assessment (CRSP Guidance)

| Component | Quality | Notes |
|---|---|---|
| SQL queries (§7.1) | ✅ Good | Correct CRSP table names, join logic, filters |
| Book equity formula | ✅ Good | Standard construction with fallback cascade noted |
| NYSE breakpoints caveat | ✅ Excellent | Explicitly flagged as "critical detail many replications miss" |
| Validation targets | ✅ Good | R² ≥ 0.96 vs. French library; specific targets per model |
| Common pitfalls | ✅ Good | Delisting bias, January effect, micro-cap, GVKEY-PERMNO merge |
| Missing: RDQ date handling | ⚠️ Gap | q-factor quarterly ROE timing via RDQ is mentioned but the SQL for quarterly Compustat with RDQ is not provided |
| Missing: Characteristic construction | ⚠️ Gap | The 36/94 characteristics used by IPCA/GKX are not individually defined — reader is pointed to packages but no construction SQL |

**Overall replicability: GOOD for fundamental factors; ADEQUATE for other families (relies on external packages).**

---

## 8. Summary

| Severity | Count | Action Required |
|---|---|---|
| FATAL | 0 | — |
| MAJOR | 5 | Fix MAJOR-1 (IPCA R² labeling); note MAJOR-2,3,4 in Open Questions; verify or remove MAJOR-5 (Kinlay 2026) |
| MINOR | 7 | Fix MINOR-2 (bps→Sharpe units); others acceptable |

### Recommended Priority Fixes

1. **MAJOR-1 (IPCA table):** Relabel the §2.2 table to clearly distinguish in-sample predictive R² (1.83%) from OOS predictive R² (0.57%). Add OOS row or column. This is the single most misleading element in the draft.

2. **MAJOR-5 (Kinlay 2026):** Verify this reference exists or remove the direct quote. The underlying claim is supportable from other evidence — rephrase as general practitioner consensus if the citation cannot be verified.

3. **MINOR-2 (bps terminology):** Change "~30 bps Sharpe improvement" to "~0.30 Sharpe ratio improvement" in both the executive summary and §3.2.

4. **MAJOR-3, MAJOR-4:** Add brief "(single-study finding)" flags to the Fischer-Krauss LSTM and Chen-Pelger-Zhu claims, or add corroborating references.

### Overall Assessment

The draft is **comprehensive, well-structured, and substantively sound**. It covers all 7 research questions thoroughly with appropriate sourcing for the vast majority of claims. The five MAJOR issues are all addressable — none require restructuring the document. The IPCA in-sample/OOS conflation (MAJOR-1) is the most important fix. After addressing the priority fixes above, this draft meets the acceptance criteria defined in the research plan.
