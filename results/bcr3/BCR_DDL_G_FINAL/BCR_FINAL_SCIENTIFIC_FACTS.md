# BCR final scientific facts for RNO writing

## Design, denominator, and exposure definition

- Cohort source: TCIA CFB-GBM Version 4, using the existing 68-patient W2 mapped dose subset, 68 mapped patients and 4,147 region-level records; DDL primary analysis is the fixed intersection of the prespecified 1,005 low-local-dose units, legal physical 95%-Rx envelope, and complete zero-shift TRK/GEO/G_iso support: **978 patient×region units from 61 patients**. The fixed low-local-dose set contains 1,009 units/62 patients; the envelope-valid sensitivity set contains 982/61. The 36 TRK≥30 Gy units are descriptive only.
- Dose: existing mapped physical dose and planned-assumed EQD2, α/β=2 Gy; the 95%-Rx envelope is defined in physical dose using 0.95×physical prescription. These are completed-plan dose metrics.
- DDL kernel exposures use existing normalized TRK585, historical GEO585, and legal radial GISO585 region kernels on the W05/template grid after the frozen valid-dose/non-lesion support restriction. μ is a kernel-independent physical-volume-weighted EQD2 mean over atlas-covered brain within distance bands; `N=Σ_b m_b μ_b+ε`. ε is a distance-unexplained residual, not a proven biological direction effect. No missing support was filled with zero.

## R1: patient-within explanatory performance

On the same 978/61 primary cells, P1 pooled / within R² were TRK–GEO 0.873/0.877; TRK–G_iso 0.916/0.921. P3 LOPO pooled / within R² were TRK–GEO 0.870/0.873; TRK–G_iso 0.914/0.920. Patient-block bootstrap: 10,000 resamples, seed 20261206 (phase-specific deterministic seeds are recorded in `DDL_R1_WITHIN.csv`). Patient-level results, including negative R² and n<8 estimates, are in `DDL_R1_PATIENT_LEVEL.csv` and its distribution summary. Within-centering is an explanatory metric, not a claim that a patient's true mean is known prospectively.

## R2: distance-band granularity

K2/K3/K14 pooled R², with K6 historical-shell results added: TRK–GEO historical K2 0.579, K3 0.783, K6 0.869, K14 0.873; TRK–G_iso K2 0.753, K3 0.883, K6 0.918, K14 0.916. K14−K2 pooled R² gain and paired patient-bootstrap CI are in `DDL_R2_NESTED.csv`; the shell means are physical-volume weighted and were computed independently of kernel mass. GEO_Ve remains a named sensitivity, not substituted for historical GEO.

## R3: common-scale error statistics

Patient-equal actual |ΔN| MAE: TRK–GEO 2.707 Gy; TRK–G_iso 3.680 Gy. Residual |Δε| MAE: 1.049 and 1.148 Gy. Residual >3 Gy: 48/978 and 66/978 units; patient-equal exceedance fractions 0.059 and 0.064. The approximately 1 Gy residual MAE is an empirical residual scale, not a strict upper bound on connectivity information.

## DDL-G: independent lesion-anchor supplement

Source audit: all 61 primary patients have an original t0 GTV NIfTI, existing mapped GTV, and existing transform. Dataset source code describes the t0 GTV as T1Gd-based; local RTSTRUCT was not found. DDL-G is described as baseline-imaging-GTV anchored, not RTSTRUCT anchored; individual calendar dates versus first treatment were not independently verified. No new registration or segmentation was run.

Same-support G1 pooled R², envelope vs lesion GTV: TRK–GEO 0.808 vs 0.808; TRK–G_iso 0.881 vs 0.881. Lesion-anchor within R²: TRK–GEO 0.814; TRK–G_iso 0.886.

G2 lesion-anchored LOPO ΔN pooled R²: TRK–GEO 0.773 (95% CI 0.707–0.822); TRK–G_iso 0.859 (0.810–0.890). N_TRK LOPO pooled R² 0.703 (95% CI 0.570–0.818); within R² 0.843. G3 paired pooled ΔR²=R²_envelope−R²_GTV: TRK–GEO 0.065 (95% CI 0.040–0.100); TRK–G_iso 0.034 (95% CI 0.016–0.075). The actual-plan envelope anchor performed better; this is not evidence of a plan-ahead predictor because the envelope depends on the completed plan.

## Conclusions and restrictions

R1 supports strong within-cohort explanatory behavior of distance reduction, while R2 quantifies added descriptive information from finer distance partitions. R3 shows residuals remain nontrivial. The independent baseline-imaging lesion anchor retains moderate-to-strong, but lower, explanatory transfer; it does not replace the completed-plan envelope result. The analysis is dosimetric and retrospective, not a clinical injury, safety, prospective prediction, or treatment-benefit validation. See the DDL final report for tissue/atlas coverage limitations and lack of independent target labels.

## Chronology and source files

Original DDL: `BCR_DDL_FINAL` was frozen and produced before this supplement. R1–R4 are post hoc summaries of its fixed results; DDL-G is the only new scientific experiment and was specified before computing its outcomes (`DDL_G_SPEC.md`, SHA-256 beside it). See `FINAL_ASSET_INDEX.csv` for code, data, outputs, kernels, figures, and decisions.
