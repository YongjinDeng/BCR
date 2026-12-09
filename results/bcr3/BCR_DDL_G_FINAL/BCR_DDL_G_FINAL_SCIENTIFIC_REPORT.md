# BCR-DDL-G-FINAL scientific closure

## Main fixed-plan result

The frozen original DDL analysis contains 978 patient×region units from 61 patients. Its primary envelope-anchored distance reduction remains strong: pooled R² 0.873 (95% patient bootstrap CI 0.829–0.909) for TRK–GEO and 0.916 (0.889–0.936) for TRK–G_iso. The within-patient estimands are 0.877 and 0.921; their CIs are in `DDL_R1_WITHIN.csv`. P3 LOPO envelope-conditional R² is 0.870 for TRK–GEO and 0.914 for TRK–G_iso. It conditions on the held-out patient's completed-plan envelope, so it is not pre-plan prediction.

## R1–R4 additions

R1 now reports patient-within pooled explanatory performance plus patient-level R². Among patients with at least 8 units, the median (IQR) within-R² was 0.868 (0.711–0.931) for TRK–GEO and 0.944 (0.890–0.964) for TRK–G_iso. Negative patient R² are retained.

R2 pooled R² by K=2/3/6/14: TRK–GEO 0.579/0.783/0.869/0.873; TRK–G_iso 0.753/0.883/0.918/0.916. The paired K14−K2 gain was 0.294 (95% CI 0.232–0.369) for TRK–GEO and 0.163 (0.130–0.200) for TRK–G_iso. Exact volume-weighted shell means were recomputed from existing dose maps.

R3 patient-equal residual |Δε| MAE was 1.049 Gy for TRK–GEO and 1.148 Gy for TRK–G_iso. This is an empirical residual magnitude, not an upper bound on all connection-specific information. R4 derived tables are cleaned without collapsing distinct parameter states; d* is supplementary.

## DDL-G independent imaging-lesion anchor

All 61 primary patients had a traceable t0 GTV NIfTI, mapped GTV, and existing mapping transform. The source is T1Gd-derived imaging GTV, not RTSTRUCT and not dose/95%-Rx-derived. Dataset-level source defines t0 as pretreatment, but individual calendar date order was not independently recovered. No registration, segmentation, W1/W2 production, or Y access occurred. The analysis is therefore a baseline-imaging lesion anchored retrospective geometry test.

On the exact same 978/61 support, G1 lesion-anchor pooled R² was 0.808 (95% CI 0.740–0.853) for TRK–GEO and 0.881 (0.832–0.906) for TRK–G_iso. Patient-within R²: 0.814 and 0.886.

G2 lesion-anchor LOPO ΔN R²: 0.773 (95% CI 0.707–0.822) and 0.859 (0.810–0.890); N_TRK LOPO R² 0.703 (95% CI 0.570–0.818; within R² 0.843). G3 envelope-minus-lesion ΔR²: TRK–GEO 0.065 (95% CI 0.040–0.100); TRK–G_iso 0.034 (95% CI 0.016–0.075). Both anchors retain explanatory signal, but the completed-plan envelope fits better; the lesson anchor does not validate an injury predictor.

The literal frozen G-strong branch is met by both G2 ΔR² lower confidence limits (≥0.70) and the N_TRK LOPO point estimate (0.703≥0.70). The N_TRK confidence interval lower bound is 0.570, below 0.70, so report this threshold as narrowly met by its point estimate, not as a robust lower-bound pass.

## Interpretation and RNO boundary

Evidence supports an empirical dosimetric distance-reduction relation and a baseline imaging lesion anchored transfer signal on this selected completed-plan cohort. It does not establish clinical tissue injury, an injury threshold, causal direction, prospective plan prediction, safety, or treatment benefit. The 95%-Rx envelope depends on actual plan dose; the original fixed low-local-dose set also uses plan information. The primary manuscript should lead with the completed-plan envelope result and state DDL-G as retrospective geometric transport evidence with the temporal provenance limitation.

See `DDL_G_NUMERICAL_VALIDATION.csv`, `DDL_G_SUMMARY.csv`, R1–R4 tables, `FINAL_ASSET_INDEX.csv`, and the reused DDL Figures 1–5.
