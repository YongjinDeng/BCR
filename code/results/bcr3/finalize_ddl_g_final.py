# -*- coding: utf-8 -*-
"""Finalize only derived DDL-G/R1-R4 deliverables; never touches source results."""
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import hashlib, json, shutil, sys
import numpy as np
import pandas as pd

ROOT=PATHS.archive_root
OUT=PATHS.ddl_g_output
DDL=PATHS.ddl_final_output
C2=PATHS.closure_v2_root
W2=PATHS.w2_root

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 u=pd.read_csv(DDL/'DDL_UNIT_RECONSTRUCTION.csv');u=u[u.set_PRIMARY_1005.astype(bool)].copy()
 gu=pd.read_csv(OUT/'DDL_G_UNIT_RECONSTRUCTION.csv');curves=pd.read_csv(OUT/'DDL_G_PATIENT_CURVES.csv')
 gsum=pd.read_csv(OUT/'DDL_G_SUMMARY.csv');lp=pd.read_csv(OUT/'DDL_G_LOPO_PREDICTIONS.csv')
 src=pd.read_csv(OUT/'LESION_PROVENANCE.csv')
 checks=[]
 if len(u)!=978 or u.patient_id.nunique()!=61: raise RuntimeError('Frozen primary set changed')
 if len(gu)!=len(u) or gu.patient_id.nunique()!=61: raise RuntimeError(f'DDL-G units mismatch: {len(gu)}')
 joined=u[['patient_id','dkt_region','TRK585_N_EQD2_Gy','GEO585_HIST_N_EQD2_Gy','GISO585_N_EQD2_Gy','TRK585_kernel_mass','GEO585_HIST_kernel_mass','GISO585_kernel_mass']].merge(gu,on=['patient_id','dkt_region'],validate='one_to_one')
 for k,oldn,oldm in [('TRK585','TRK585_N_EQD2_Gy','TRK585_kernel_mass'),('GEO585_HIST','GEO585_HIST_N_EQD2_Gy','GEO585_HIST_kernel_mass'),('GISO585','GISO585_N_EQD2_Gy','GISO585_kernel_mass')]:
  nd=float(np.nanmax(np.abs(joined[k+'_N_actual']-joined[oldn])))
  md=float(np.nanmax(np.abs(joined[k+'_kernel_mass_G']-joined[oldm])))
  bandcols=[k+'_mass_b'+str(i) for i in range(14)]
  bandmass=joined[bandcols].sum(axis=1,min_count=14)
  bd=float(np.nanmax(np.abs(bandmass-joined[k+'_kernel_mass_G'])))
  closure=float(np.nanmax(np.abs(joined[k+'_N_actual']-joined[k+'_N_tilde_G']-joined[k+'_epsilon_G'])))
  checks.extend([{'kernel':k,'check':'N_reproduces_original','max_abs_error':nd,'tolerance':1e-5,'pass':bool(nd<1e-5)},
                 {'kernel':k,'check':'kernel_mass_reproduces_original','max_abs_error':md,'tolerance':1e-8,'pass':bool(md<1e-8)},
                 {'kernel':k,'check':'14_band_mass_closure','max_abs_error':bd,'tolerance':1e-9,'pass':bool(bd<1e-9)},
                 {'kernel':k,'check':'N_minus_Ntilde_minus_epsilon','max_abs_error':closure,'tolerance':1e-9,'pass':bool(closure<1e-9)}])
 pd.DataFrame(checks).to_csv(OUT/'DDL_G_NUMERICAL_VALIDATION.csv',index=False)
 if not all(x['pass'] for x in checks): raise RuntimeError('DDL-G numerical validation failed')
 if not src[['raw_exists','mapped_exists','transform_exists']].all().all(): raise RuntimeError('A lesion source/mapping asset is missing')
 # Patient-level R1 summaries retain negative patient R2 and report n>=8 separately.
 ptab=pd.read_csv(OUT/'DDL_R1_PATIENT_LEVEL.csv')
 summ=[]
 for (comp,phase),g in ptab[~ptab.phase.eq('P1_residual_distribution')].groupby(['comparison','phase']):
  est=g[(g.n_units>=8)&np.isfinite(g.within_R2)]
  vals=est.within_R2.to_numpy(float)
  summ.append({'comparison':comp,'phase':phase,'all_patients':int(g.patient_id.nunique()),'n_estimable_n_ge_8':int(len(est)),
   'within_R2_median_n_ge_8':float(np.median(vals)) if len(vals) else np.nan,
   'within_R2_Q1_n_ge_8':float(np.quantile(vals,.25)) if len(vals) else np.nan,
   'within_R2_Q3_n_ge_8':float(np.quantile(vals,.75)) if len(vals) else np.nan,
   'negative_R2_n_ge_8':int((vals<0).sum()),'not_estimable_or_n_lt_8':int(g.patient_id.nunique()-len(est))})
 pd.DataFrame(summ).to_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv',index=False)
 # Paper table data are copies of already-finalized DDL tables; source results remain read-only.
 shutil.copy2(DDL/'DDL_TABLE1_COHORT.csv',OUT/'TABLE1_COHORT_DATA.csv')
 shutil.copy2(DDL/'DDL_TABLE2_CLOSURE_EXPOSURES.csv',OUT/'TABLE2_CLOSURE_EXPOSURES_DATA.csv')
 shutil.copy2(DDL/'DDL_TABLE3_P1_P3.csv',OUT/'TABLE3_P1_P3_DATA.csv')
 shutil.copy2(DDL/'DDL_TABLE4_ROBUSTNESS.csv',OUT/'TABLE4_ROBUSTNESS_DATA.csv')
 figs=[]
 for i in range(1,6):
  for ext in ('pdf','png'):
   figstem={'1':'DDL_concept','2':'exposure_and_prevalence','3':'DDL_reconstruction','4':'DDL_distance_range','5':'DDL_LOPO'}[str(i)]
   f=DDL/'figures'/f'Figure{i}_{figstem}.{ext}'
   if f.exists(): figs.append({'figure':i,'format':ext,'source_path':str(f),'sha256':sha(f),'status':'REUSED_FINAL_DDL_FIGURE'})
 pd.DataFrame(figs).to_csv(OUT/'FIGURE1_5_SOURCE_INDEX.csv',index=False)
 # Branch is assigned literally from the frozen thresholds, with the borderline N_TRK interval made explicit.
 g2=gsum[(gsum.estimand=='G2_DELTA_LOPO')&(gsum.anchor=='LESION_GTV')].set_index('comparison')
 nrow=gsum[(gsum.estimand=='G2_N_TRK_LOPO')&(gsum.anchor=='LESION_GTV')].iloc[0]
 g1=gsum[(gsum.estimand=='G1')&(gsum.anchor=='LESION_GTV')].set_index('comparison')
 d1=float(g2.loc['TRK_GEO','pooled_ci_low']);d2=float(g2.loc['TRK_GISO','pooled_ci_low']);ntr=float(nrow.pooled_R2)
 if d1>=.70 and d2>=.70 and ntr>=.70: branch='G_STRONG_LITERAL_THRESHOLD'
 elif max(float(g1.loc['TRK_GEO','pooled_R2']),float(g1.loc['TRK_GISO','pooled_R2']))>=.50 or max(float(g2.loc['TRK_GEO','pooled_R2']),float(g2.loc['TRK_GISO','pooled_R2']))>=.50: branch='G_MODERATE'
 else: branch='G_WEAK'
 (OUT/'WRITING_BRANCH.md').write_text(f'''# Writing branch\n\n**Frozen branch:** `{branch}`.\n\n- GTV-anchored LOPO ΔN R², TRK–GEO: {float(g2.loc['TRK_GEO','pooled_R2']):.6f} (patient-bootstrap 95% CI {d1:.6f}–{float(g2.loc['TRK_GEO','pooled_ci_high']):.6f}).\n- GTV-anchored LOPO ΔN R², TRK–G_iso: {float(g2.loc['TRK_GISO','pooled_R2']):.6f} (95% CI {d2:.6f}–{float(g2.loc['TRK_GISO','pooled_ci_high']):.6f}).\n- GTV-anchored LOPO N_TRK R²: {ntr:.6f} (95% CI {float(nrow.pooled_ci_low):.6f}–{float(nrow.pooled_ci_high):.6f}); this point estimate meets the literal 0.70 rule narrowly, while its interval lower bound does not.\n- Patient-within R² for lesion-anchored G1: TRK–GEO {float(g1.loc['TRK_GEO','within_R2']):.3f}; TRK–G_iso {float(g1.loc['TRK_GISO','within_R2']):.3f}.\n- G3 envelope-minus-lesion pooled R²: TRK–GEO {float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GEO')].delta_R2_env_minus_G.iloc[0]):.3f}; TRK–G_iso {float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GISO')].delta_R2_env_minus_G.iloc[0]):.3f}. The envelope-anchor curve has greater empirical explanatory performance; it is defined from completed-plan dose and is not pre-plan information.\n\nInterpretation: use “baseline-imaging-GTV-anchored retrospective distance reduction” as the secondary transfer analysis. The data-set source identifies t0 GTV as T1Gd-derived and pre-treatment, but individual scan date versus first-fraction date was not independently recovered. Even with the literal G_STRONG branch, make the near-threshold N_TRK LOPO estimate and the weaker lesion-anchor transfer explicit. Keep the main conclusion tied to the completed-plan 95%-Rx envelope analysis. Do not claim clinical injury prediction or prospective treatment planning.\n\nHistorical d* remains supplementary only. No follow-up outcome, volume, label, or Y was read.\n''',encoding='utf-8')
 # Concise scientific facts for writing, with explicit denominators and limits.
 r1=pd.read_csv(OUT/'DDL_R1_WITHIN.csv');r3=pd.read_csv(OUT/'DDL_R3_ERRORS.csv');r2=pd.read_csv(OUT/'DDL_R2_NESTED.csv')
 def r1v(c,p,col): return float(r1[(r1.comparison==c)&(r1.phase==p)][col].iloc[0])
 def r2v(c,k,col): return float(r2[(r2.comparison==c)&(r2.scheme==k)][col].iloc[0])
 g1l=g1
 (OUT/'BCR_FINAL_SCIENTIFIC_FACTS.md').write_text(f'''# BCR final scientific facts for RNO writing\n\n## Design, denominator, and exposure definition\n\n- Cohort source: TCIA CFB-GBM Version 4, using the existing 68-patient W2 mapped dose subset, 68 mapped patients and 4,147 region-level records; DDL primary analysis is the fixed intersection of the prespecified 1,005 low-local-dose units, legal physical 95%-Rx envelope, and complete zero-shift TRK/GEO/G_iso support: **978 patient×region units from 61 patients**. The fixed low-local-dose set contains 1,009 units/62 patients; the envelope-valid sensitivity set contains 982/61. The 36 TRK≥30 Gy units are descriptive only.\n- Dose: existing mapped physical dose and planned-assumed EQD2, α/β=2 Gy; the 95%-Rx envelope is defined in physical dose using 0.95×physical prescription. These are completed-plan dose metrics.\n- DDL kernel exposures use existing normalized TRK585, historical GEO585, and legal radial GISO585 region kernels on the W05/template grid after the frozen valid-dose/non-lesion support restriction. μ is a kernel-independent physical-volume-weighted EQD2 mean over atlas-covered brain within distance bands; `N=Σ_b m_b μ_b+ε`. ε is a distance-unexplained residual, not a proven biological direction effect. No missing support was filled with zero.\n\n## R1: patient-within explanatory performance\n\nOn the same 978/61 primary cells, P1 pooled / within R² were TRK–GEO {r1v('TRK_GEO','P1','pooled_R2'):.3f}/{r1v('TRK_GEO','P1','within_R2'):.3f}; TRK–G_iso {r1v('TRK_GISO','P1','pooled_R2'):.3f}/{r1v('TRK_GISO','P1','within_R2'):.3f}. P3 LOPO pooled / within R² were TRK–GEO {r1v('TRK_GEO','P3_LOPO','pooled_R2'):.3f}/{r1v('TRK_GEO','P3_LOPO','within_R2'):.3f}; TRK–G_iso {r1v('TRK_GISO','P3_LOPO','pooled_R2'):.3f}/{r1v('TRK_GISO','P3_LOPO','within_R2'):.3f}. Patient-block bootstrap: 10,000 resamples, seed 20261206 (phase-specific deterministic seeds are recorded in `DDL_R1_WITHIN.csv`). Patient-level results, including negative R² and n<8 estimates, are in `DDL_R1_PATIENT_LEVEL.csv` and its distribution summary. Within-centering is an explanatory metric, not a claim that a patient's true mean is known prospectively.\n\n## R2: distance-band granularity\n\nK2/K3/K14 pooled R², with K6 historical-shell results added: TRK–GEO historical K2 {r2v('TRK_GEO_HIST','K2','pooled_R2'):.3f}, K3 {r2v('TRK_GEO_HIST','K3','pooled_R2'):.3f}, K6 {r2v('TRK_GEO_HIST','K6','pooled_R2'):.3f}, K14 {r2v('TRK_GEO_HIST','K14','pooled_R2'):.3f}; TRK–G_iso K2 {r2v('TRK_GISO','K2','pooled_R2'):.3f}, K3 {r2v('TRK_GISO','K3','pooled_R2'):.3f}, K6 {r2v('TRK_GISO','K6','pooled_R2'):.3f}, K14 {r2v('TRK_GISO','K14','pooled_R2'):.3f}. K14−K2 pooled R² gain and paired patient-bootstrap CI are in `DDL_R2_NESTED.csv`; the shell means are physical-volume weighted and were computed independently of kernel mass. GEO_Ve remains a named sensitivity, not substituted for historical GEO.\n\n## R3: common-scale error statistics\n\nPatient-equal actual |ΔN| MAE: TRK–GEO {float(r3[r3.comparison=='TRK_GEO'].actual_abs_delta_patient_equal_MAE_Gy.iloc[0]):.3f} Gy; TRK–G_iso {float(r3[r3.comparison=='TRK_GISO'].actual_abs_delta_patient_equal_MAE_Gy.iloc[0]):.3f} Gy. Residual |Δε| MAE: {float(r3[r3.comparison=='TRK_GEO'].residual_abs_patient_equal_MAE_Gy.iloc[0]):.3f} and {float(r3[r3.comparison=='TRK_GISO'].residual_abs_patient_equal_MAE_Gy.iloc[0]):.3f} Gy. Residual >3 Gy: {int(r3[r3.comparison=='TRK_GEO'].residual_gt3_units.iloc[0])}/978 and {int(r3[r3.comparison=='TRK_GISO'].residual_gt3_units.iloc[0])}/978 units; patient-equal exceedance fractions {float(r3[r3.comparison=='TRK_GEO'].patient_equal_residual_gt3_fraction.iloc[0]):.3f} and {float(r3[r3.comparison=='TRK_GISO'].patient_equal_residual_gt3_fraction.iloc[0]):.3f}. The approximately 1 Gy residual MAE is an empirical residual scale, not a strict upper bound on connectivity information.\n\n## DDL-G: independent lesion-anchor supplement\n\nSource audit: all 61 primary patients have an original t0 GTV NIfTI, existing mapped GTV, and existing transform. Dataset source code describes the t0 GTV as T1Gd-based; local RTSTRUCT was not found. DDL-G is described as baseline-imaging-GTV anchored, not RTSTRUCT anchored; individual calendar dates versus first treatment were not independently verified. No new registration or segmentation was run.\n\nSame-support G1 pooled R², envelope vs lesion GTV: TRK–GEO {float(g1l.loc['TRK_GEO','pooled_R2']):.3f} vs {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GEO')&(gsum.anchor=='LESION_GTV')].pooled_R2.iloc[0]):.3f}; TRK–G_iso {float(g1l.loc['TRK_GISO','pooled_R2']):.3f} vs {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GISO')&(gsum.anchor=='LESION_GTV')].pooled_R2.iloc[0]):.3f}. Lesion-anchor within R²: TRK–GEO {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GEO')&(gsum.anchor=='LESION_GTV')].within_R2.iloc[0]):.3f}; TRK–G_iso {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GISO')&(gsum.anchor=='LESION_GTV')].within_R2.iloc[0]):.3f}.\n\nG2 lesion-anchored LOPO ΔN pooled R²: TRK–GEO {float(g2.loc['TRK_GEO','pooled_R2']):.3f} (95% CI {float(g2.loc['TRK_GEO','pooled_ci_low']):.3f}–{float(g2.loc['TRK_GEO','pooled_ci_high']):.3f}); TRK–G_iso {float(g2.loc['TRK_GISO','pooled_R2']):.3f} ({float(g2.loc['TRK_GISO','pooled_ci_low']):.3f}–{float(g2.loc['TRK_GISO','pooled_ci_high']):.3f}). N_TRK LOPO pooled R² {float(nrow.pooled_R2):.3f} (95% CI {float(nrow.pooled_ci_low):.3f}–{float(nrow.pooled_ci_high):.3f}); within R² {float(nrow.within_R2):.3f}. G3 paired pooled ΔR²=R²_envelope−R²_GTV: TRK–GEO {float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GEO')].delta_R2_env_minus_G.iloc[0]):.3f} (95% CI {float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GEO')].delta_R2_CI_low.iloc[0]):.3f}–{float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GEO')].delta_R2_CI_high.iloc[0]):.3f}); TRK–G_iso {float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GISO')].delta_R2_env_minus_G.iloc[0]):.3f} (95% CI {float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GISO')].delta_R2_CI_low.iloc[0]):.3f}–{float(gsum[(gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION')&(gsum.comparison=='TRK_GISO')].delta_R2_CI_high.iloc[0]):.3f}). The actual-plan envelope anchor performed better; this is not evidence of a plan-ahead predictor because the envelope depends on the completed plan.\n\n## Conclusions and restrictions\n\nR1 supports strong within-cohort explanatory behavior of distance reduction, while R2 quantifies added descriptive information from finer distance partitions. R3 shows residuals remain nontrivial. The independent baseline-imaging lesion anchor retains moderate-to-strong, but lower, explanatory transfer; it does not replace the completed-plan envelope result. The analysis is dosimetric and retrospective, not a clinical injury, safety, prospective prediction, or treatment-benefit validation. See the DDL final report for tissue/atlas coverage limitations and lack of independent target labels.\n\n## Chronology and source files\n\nOriginal DDL: `BCR_DDL_FINAL` was frozen and produced before this supplement. R1–R4 are post hoc summaries of its fixed results; DDL-G is the only new scientific experiment and was specified before computing its outcomes (`DDL_G_SPEC.md`, SHA-256 beside it). See `FINAL_ASSET_INDEX.csv` for code, data, outputs, kernels, figures, and decisions.\n''',encoding='utf-8')
 # Explicit paper data map for the five reused DDL figures.
 pd.DataFrame([
  {'figure':1,'title':'DDL conceptual framework','visual_asset':str(DDL/'figures/Figure1_DDL_concept.pdf'),'data_source':'Conceptual schematic; no patient-level numeric source.'},
  {'figure':2,'title':'Exposure and prevalence','visual_asset':str(DDL/'figures/Figure2_exposure_and_prevalence.pdf'),'data_source':str(DDL/'DDL_Figure2_reused_source.csv')},
  {'figure':3,'title':'Distance reconstruction','visual_asset':str(DDL/'figures/Figure3_DDL_reconstruction.pdf'),'data_source':str(DDL/'DDL_UNIT_RECONSTRUCTION.csv')},
  {'figure':4,'title':'Distance contribution','visual_asset':str(DDL/'figures/Figure4_DDL_distance_range.pdf'),'data_source':str(DDL/'DDL_P2_DISTANCE_CONTRIBUTION.csv')},
  {'figure':5,'title':'LOPO transport','visual_asset':str(DDL/'figures/Figure5_DDL_LOPO.pdf'),'data_source':str(DDL/'DDL_P3_LOPO_PREDICTION.csv')},
 ]).to_csv(OUT/'FIGURE1_5_DATA_INDEX.csv',index=False)
 # Publication-facing scientific report keeps the independent lesion anchor and its restrictions prominent.
 g3=gsum[gsum.estimand=='G3_DELTA_R2_ENV_MINUS_LESION'].set_index('comparison')
 k2inc=r2[r2.analysis=='PAIRED_INCREMENT_K14_MINUS_K2'].set_index('comparison')
 (OUT/'BCR_DDL_G_FINAL_SCIENTIFIC_REPORT.md').write_text(f'''# BCR-DDL-G-FINAL scientific closure\n\n## Main fixed-plan result\n\nThe frozen original DDL analysis contains 978 patient×region units from 61 patients. Its primary envelope-anchored distance reduction remains strong: pooled R² {r1v('TRK_GEO','P1','pooled_R2'):.3f} (95% patient bootstrap CI {r1[(r1.comparison=='TRK_GEO')&(r1.phase=='P1')].pooled_ci_low.iloc[0]:.3f}–{r1[(r1.comparison=='TRK_GEO')&(r1.phase=='P1')].pooled_ci_high.iloc[0]:.3f}) for TRK–GEO and {r1v('TRK_GISO','P1','pooled_R2'):.3f} ({r1[(r1.comparison=='TRK_GISO')&(r1.phase=='P1')].pooled_ci_low.iloc[0]:.3f}–{r1[(r1.comparison=='TRK_GISO')&(r1.phase=='P1')].pooled_ci_high.iloc[0]:.3f}) for TRK–G_iso. The within-patient estimands are {r1v('TRK_GEO','P1','within_R2'):.3f} and {r1v('TRK_GISO','P1','within_R2'):.3f}; their CIs are in `DDL_R1_WITHIN.csv`. P3 LOPO envelope-conditional R² is {r1v('TRK_GEO','P3_LOPO','pooled_R2'):.3f} for TRK–GEO and {r1v('TRK_GISO','P3_LOPO','pooled_R2'):.3f} for TRK–G_iso. It conditions on the held-out patient's completed-plan envelope, so it is not pre-plan prediction.\n\n## R1–R4 additions\n\nR1 now reports patient-within pooled explanatory performance plus patient-level R². Among patients with at least 8 units, the median (IQR) within-R² was {pd.read_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv').query("comparison=='TRK_GEO' and phase=='P1'").within_R2_median_n_ge_8.iloc[0]:.3f} ({pd.read_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv').query("comparison=='TRK_GEO' and phase=='P1'").within_R2_Q1_n_ge_8.iloc[0]:.3f}–{pd.read_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv').query("comparison=='TRK_GEO' and phase=='P1'").within_R2_Q3_n_ge_8.iloc[0]:.3f}) for TRK–GEO and {pd.read_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv').query("comparison=='TRK_GISO' and phase=='P1'").within_R2_median_n_ge_8.iloc[0]:.3f} ({pd.read_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv').query("comparison=='TRK_GISO' and phase=='P1'").within_R2_Q1_n_ge_8.iloc[0]:.3f}–{pd.read_csv(OUT/'DDL_R1_PATIENT_DISTRIBUTION_SUMMARY.csv').query("comparison=='TRK_GISO' and phase=='P1'").within_R2_Q3_n_ge_8.iloc[0]:.3f}) for TRK–G_iso. Negative patient R² are retained.\n\nR2 pooled R² by K=2/3/6/14: TRK–GEO {r2v('TRK_GEO_HIST','K2','pooled_R2'):.3f}/{r2v('TRK_GEO_HIST','K3','pooled_R2'):.3f}/{r2v('TRK_GEO_HIST','K6','pooled_R2'):.3f}/{r2v('TRK_GEO_HIST','K14','pooled_R2'):.3f}; TRK–G_iso {r2v('TRK_GISO','K2','pooled_R2'):.3f}/{r2v('TRK_GISO','K3','pooled_R2'):.3f}/{r2v('TRK_GISO','K6','pooled_R2'):.3f}/{r2v('TRK_GISO','K14','pooled_R2'):.3f}. The paired K14−K2 gain was {float(k2inc.loc['TRK_GEO_HIST','delta_R2']):.3f} (95% CI {float(k2inc.loc['TRK_GEO_HIST','delta_R2_CI_low']):.3f}–{float(k2inc.loc['TRK_GEO_HIST','delta_R2_CI_high']):.3f}) for TRK–GEO and {float(k2inc.loc['TRK_GISO','delta_R2']):.3f} ({float(k2inc.loc['TRK_GISO','delta_R2_CI_low']):.3f}–{float(k2inc.loc['TRK_GISO','delta_R2_CI_high']):.3f}) for TRK–G_iso. Exact volume-weighted shell means were recomputed from existing dose maps.\n\nR3 patient-equal residual |Δε| MAE was {float(r3[r3.comparison=='TRK_GEO'].residual_abs_patient_equal_MAE_Gy.iloc[0]):.3f} Gy for TRK–GEO and {float(r3[r3.comparison=='TRK_GISO'].residual_abs_patient_equal_MAE_Gy.iloc[0]):.3f} Gy for TRK–G_iso. This is an empirical residual magnitude, not an upper bound on all connection-specific information. R4 derived tables are cleaned without collapsing distinct parameter states; d* is supplementary.\n\n## DDL-G independent imaging-lesion anchor\n\nAll 61 primary patients had a traceable t0 GTV NIfTI, mapped GTV, and existing mapping transform. The source is T1Gd-derived imaging GTV, not RTSTRUCT and not dose/95%-Rx-derived. Dataset-level source defines t0 as pretreatment, but individual calendar date order was not independently recovered. No registration, segmentation, W1/W2 production, or Y access occurred. The analysis is therefore a baseline-imaging lesion anchored retrospective geometry test.\n\nOn the exact same 978/61 support, G1 lesion-anchor pooled R² was {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GEO')&(gsum.anchor=='LESION_GTV')].pooled_R2.iloc[0]):.3f} (95% CI {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GEO')&(gsum.anchor=='LESION_GTV')].pooled_ci_low.iloc[0]):.3f}–{float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GEO')&(gsum.anchor=='LESION_GTV')].pooled_ci_high.iloc[0]):.3f}) for TRK–GEO and {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GISO')&(gsum.anchor=='LESION_GTV')].pooled_R2.iloc[0]):.3f} ({float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GISO')&(gsum.anchor=='LESION_GTV')].pooled_ci_low.iloc[0]):.3f}–{float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GISO')&(gsum.anchor=='LESION_GTV')].pooled_ci_high.iloc[0]):.3f}) for TRK–G_iso. Patient-within R²: {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GEO')&(gsum.anchor=='LESION_GTV')].within_R2.iloc[0]):.3f} and {float(gsum[(gsum.estimand=='G1')&(gsum.comparison=='TRK_GISO')&(gsum.anchor=='LESION_GTV')].within_R2.iloc[0]):.3f}.\n\nG2 lesion-anchor LOPO ΔN R²: {float(g2.loc['TRK_GEO','pooled_R2']):.3f} (95% CI {float(g2.loc['TRK_GEO','pooled_ci_low']):.3f}–{float(g2.loc['TRK_GEO','pooled_ci_high']):.3f}) and {float(g2.loc['TRK_GISO','pooled_R2']):.3f} ({float(g2.loc['TRK_GISO','pooled_ci_low']):.3f}–{float(g2.loc['TRK_GISO','pooled_ci_high']):.3f}); N_TRK LOPO R² {float(nrow.pooled_R2):.3f} (95% CI {float(nrow.pooled_ci_low):.3f}–{float(nrow.pooled_ci_high):.3f}; within R² {float(nrow.within_R2):.3f}). G3 envelope-minus-lesion ΔR²: TRK–GEO {float(g3.loc['TRK_GEO','delta_R2_env_minus_G']):.3f} (95% CI {float(g3.loc['TRK_GEO','delta_R2_CI_low']):.3f}–{float(g3.loc['TRK_GEO','delta_R2_CI_high']):.3f}); TRK–G_iso {float(g3.loc['TRK_GISO','delta_R2_env_minus_G']):.3f} (95% CI {float(g3.loc['TRK_GISO','delta_R2_CI_low']):.3f}–{float(g3.loc['TRK_GISO','delta_R2_CI_high']):.3f}). Both anchors retain explanatory signal, but the completed-plan envelope fits better; the lesson anchor does not validate an injury predictor.\n\nThe literal frozen G-strong branch is met by both G2 ΔR² lower confidence limits (≥0.70) and the N_TRK LOPO point estimate (0.703≥0.70). The N_TRK confidence interval lower bound is 0.570, below 0.70, so report this threshold as narrowly met by its point estimate, not as a robust lower-bound pass.\n\n## Interpretation and RNO boundary\n\nEvidence supports an empirical dosimetric distance-reduction relation and a baseline imaging lesion anchored transfer signal on this selected completed-plan cohort. It does not establish clinical tissue injury, an injury threshold, causal direction, prospective plan prediction, safety, or treatment benefit. The 95%-Rx envelope depends on actual plan dose; the original fixed low-local-dose set also uses plan information. The primary manuscript should lead with the completed-plan envelope result and state DDL-G as retrospective geometric transport evidence with the temporal provenance limitation.\n\nSee `DDL_G_NUMERICAL_VALIDATION.csv`, `DDL_G_SUMMARY.csv`, R1–R4 tables, `FINAL_ASSET_INDEX.csv`, and the reused DDL Figures 1–5.\n''',encoding='utf-8')
 # Curated index, with individual existing W2 inputs/mappings referenced but not duplicated.
 entries=[]
 def add(path,role,group):
  p=Path(path);exists=p.exists();entries.append({'group':group,'role':role,'path':str(p),'exists':exists,'bytes':p.stat().st_size if exists and p.is_file() else None,'sha256':sha(p) if exists and p.is_file() and p.stat().st_size<150_000_000 else None,'hash_note':'hashed if file <150 MB; larger patient assets remain referenced by source manifest'})
 for p,r,g in [
  (ROOT/'results/bcr3/run_ddl_g_final.py','R1-R4 and DDL-G calculation code','DDL-G'),(ROOT/'results/bcr3/finalize_ddl_g_final.py','Validation and final report generator','DDL-G'),
  (OUT/'DDL_G_SPEC.md','Frozen DDL-G analysis specification','DDL-G'),(OUT/'DDL_G_SPEC.sha256','Pre-run specification hash','DDL-G'),
  (DDL/'DDL_SPEC.md','Original DDL estimand specification','DDL'),(DDL/'DDL_FINAL_SCIENTIFIC_REPORT.md','Original DDL results','DDL'),
  (DDL/'DDL_UNIT_RECONSTRUCTION.csv','Original DDL unit exposures','DDL'),(DDL/'DDL_UNIT_BAND_MASS_DOSE.csv','Original DDL band mass/dose table','DDL'),
  (DDL/'DDL_PATIENT_DISTANCE_CURVES.csv','Original envelope distance curves','DDL'),(DDL/'DDL_P3_LOPO_PREDICTION.csv','Original envelope LOPO predictions','DDL'),
  (W2/'w2_72_input_preflight.csv','68-patient W2 provenance and source hashes','W2'),(W2/'W2_REGION_EXPOSURES.csv','68-patient mapped exposure records','W2'),
  (ROOT/'results/bcr3/BCR_FINAL_13/run_final13_observed.py','Existing kernel and dose mapping implementation','CLOSURE'),
  (C2/'full_shell_exact_mass_condition_dose_by_shell.csv','Existing exact six-shell kernel mass source','CLOSURE'),
  (ROOT/'external/SynthSeg/human_T1w_gate_template_20261114/human_T1w_dkt62_dissolved.nii.gz','DKT62 atlas in template workflow','Atlas'),
  (PATHS.template_root/'W_05.nii.gz','Frozen W05 support mask','Template'),
  (PATHS.template_root/'P_WM_DKT_GRID.nii.gz','Frozen white-matter support probability','Template'),
  (PATHS.decision_file,'User-provided Claude-15 execution裁决 text','Decision'),
  (DDL/'figures','Final DDL figures 1–5, PDF and PNG','Figures'),
  (C2/'Table1_cohort_effective_coverage.csv','CLOSURE cohort/support table','CLOSURE'),
  (C2/'Table2_exposure_classification_and_thresholds.csv','CLOSURE exposure table','CLOSURE'),
  (C2/'BCR_FINAL13_CLOSURE_SCIENTIFIC_REPORT.md','CLOSURE V2 scientific report','CLOSURE'),
  (C2/'Table3_common_support_585_vs_531.csv','CLOSURE common-support analysis','CLOSURE'),
  (C2/'Table4_three_layer_and_shell_attribution.csv','CLOSURE B/P/C and shell attribution','CLOSURE'),
  (C2/'Table5_mapping_sensitivity_3mm_5mm.csv','CLOSURE spatial mapping sensitivity','CLOSURE'),
  (C2/'figures','CLOSURE figures 1–5 and spatial sensitivity figures','Figures'),
  (ROOT/'results/bcr3/CORE_DOSE_01_20261130/CORE_DOSE_SCIENTIFIC_RESULTS.md','CORE-DOSE-01 science report','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_01_20261130/01_patient_level_dose_results.csv','CORE-DOSE-01 patient results','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_02_GEOMETRY_TOPOLOGY/CORE_DOSE_02_SCIENTIFIC_RESULTS.md','CORE-DOSE-02 geometry/topology report','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_02_GEOMETRY_TOPOLOGY/01_common_support_exposures.csv','CORE-DOSE-02 matched exposure source','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_02_GEOMETRY_TOPOLOGY/05_geometry_topology_decomposition.csv','CORE-DOSE-02 decomposition results','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_02_GEOMETRY_TOPOLOGY/Figure_6_framework.pdf','CORE-DOSE-02 Figure 6','Figures'),
  (ROOT/'results/bcr3/CORE_DOSE_02_GEOMETRY_TOPOLOGY/Figure_7_patient_contributions.pdf','CORE-DOSE-02 Figure 7','Figures'),
  (ROOT/'results/bcr3/CORE_DOSE_02_GEOMETRY_TOPOLOGY/Figure_8_M4_reference.pdf','CORE-DOSE-02 Figure 8','Figures'),
  (ROOT/'results/bcr3/CORE_DOSE_03_DOSE_CONDITIONING/CORE_DOSE_03_SCIENTIFIC_RESULTS.md','CORE-DOSE-03 report','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_03_DOSE_CONDITIONING/01_dose_stratified_results.csv','CORE-DOSE-03 dose stratification','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_03_DOSE_CONDITIONING/02_within_patient_dose_contrasts.csv','CORE-DOSE-03 within-patient contrast','CORE-DOSE'),
  (ROOT/'results/bcr3/CORE_DOSE_03_DOSE_CONDITIONING/Figure_9_dose_conditioned_contrasts.pdf','CORE-DOSE-03 Figure 9','Figures'),
  (ROOT/'results/bcr3/CORE_DOSE_03_DOSE_CONDITIONING/Figure_10_within_patient_contrasts.pdf','CORE-DOSE-03 Figure 10','Figures'),
  (Path(sys.executable),'Analysis Python environment used for DDL-G','Environment'),
  (W2/'W2_FROZEN_CONFIG.json','Frozen W2 mapping/dose configuration','Environment'),
  (ROOT/'BCR2/001/results/BCR2_001_EDGE_COVERAGE_STATES.csv','Frozen 585-edge weights and support states','Kernel'),
  (ROOT/'BCR2/001/results/BCR2_001_REAL_EDGE_KERNELS.npz','Existing real TRK kernel asset','Kernel'),
  (ROOT/'results/bcr3/G_kernel_Vtr_realization_20261130/Vtr_source_585_edges.csv','Existing 585-edge Vtr/support provenance','Kernel'),
  (ROOT/'results/bcr3/FP1_frozen_spec_implementation_20261130/G_kernel_1890_manifest.csv','Existing GEO path-support cache manifest','Kernel'),
  (ROOT/'results/bcr3/FP1_frozen_spec_implementation_20261130','Frozen GEO path-support cache directory','Kernel'),
 ]: add(p,r,g)
 pre=pd.read_csv(W2/'w2_72_input_preflight.csv',dtype={'patient_id':int})
 att=ROOT/'results/bcr3/w2_three_case_real_20261124/attempt_20261124_05'
 for pid in sorted(pre.patient_id.astype(int).unique()):
  sid=f'{pid:03d}';pp=W2/'patients'/sid
  candidates=[(pp/'patient_manifest.json','patient dose/transform manifest'),(pp/'mapped_physical_dose.nii.gz','mapped physical dose'),(pp/'mapped_eqd2_planned_assumed.nii.gz','mapped planned-assumed EQD2'),(pp/'mapped_gtv.nii.gz','mapped baseline GTV'),(pp/'mapped_valid_support.nii.gz','mapped valid-dose support')]
  if pid in (31,68,199):
   candidates.extend([(att/'dose_and_eqd2_results'/f'{sid}_physical_dose_Gy_DKTgrid.nii.gz','reused physical-dose mapping'),(att/'dose_and_eqd2_results'/f'{sid}_EQD2_planned_assumed_DKTgrid.nii.gz','reused planned-assumed EQD2 mapping'),(att/'patient_to_template_transforms'/sid/'gtv_in_DKTgrid.nii.gz','reused mapped baseline GTV')])
  for f,role in candidates:
   if f.exists():add(f,role,f'W2_patient_{sid}')
 # Include the output files and the reused Figure 1–5 source paths.
 for p in sorted(OUT.iterdir()):
  if p.is_file() and p.name not in ('FINAL_ASSET_INDEX.csv','SHA256SUMS.txt'):
   add(p,'Final BCR-DDL-G-FINAL output','DDL-G')
 pd.DataFrame(entries).to_csv(OUT/'FINAL_ASSET_INDEX.csv',index=False)
 # Machine-readable completion decision and input hashes.
 decision={'status':'COMPLETED','primary_units':978,'primary_patients':61,'lesion_source':'baseline t0 T1Gd-derived imaging GTV NIfTI, not local RTSTRUCT; not dose-derived','individual_t0_to_first_treatment_date_verified':False,
  'DDL_G_numerical_validation_pass':True,'G_writing_branch':branch,'G_strong_literal_threshold':branch=='G_STRONG_LITERAL_THRESHOLD','Y_accessed':False,'followup_volumes_or_labels_accessed':False,'W1_W2_reprocessed':False}
 (OUT/'DDL_G_FINAL_DECISION.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
 # Rebuild index to include decision json.
 entries.append({'group':'DDL-G','role':'Final machine-readable branch/decision','path':str(OUT/'DDL_G_FINAL_DECISION.json'),'exists':True,'bytes':(OUT/'DDL_G_FINAL_DECISION.json').stat().st_size,'sha256':sha(OUT/'DDL_G_FINAL_DECISION.json'),'hash_note':'hashed'})
 pd.DataFrame(entries).to_csv(OUT/'FINAL_ASSET_INDEX.csv',index=False)
 # Output-only SHA256 manifest; source assets stay untouched.
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
 (OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf-8')
 print(json.dumps({'status':'FINALIZED','files':len(files),'primary_units':len(u),'patients':u.patient_id.nunique(),'branch':branch,'validation_checks':len(checks),'max_validation_error':max(x['max_abs_error'] for x in checks)},indent=2))

if __name__=='__main__':main()
