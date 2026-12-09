# BCR-DDL-FINAL frozen implementation specification

Frozen before computing DDL outcomes. Based on the user-supplied BCR-DDL-FINAL instruction (Claude decision 14, F1–F9 as referenced there) and its mathematical clarifications.

## Estimands and populations
- Reuse the 68 W2 mapped patients and historical fixed cell identifiers; no outcome data are read.
- Primary population: intersection of the fixed 1,005 TRK/GEO all-translation-complete low-local-dose units, a present physical 95%-Rx envelope, and complete zero-shift TRK585/GEO585/GISO585 support on the shared W05 grid. Actual count is determined by asset intersection, not assumed.
- Sensitivity: fixed 982 envelope-present low-local-dose units, restricted only by prespecified support/coverage requirements. Secondary: all 4,147 W2 PASS cells, actual valid intersection reported. The historical 36 TRK-high cells are descriptive only.
- GISO uses its actual support intersection and is never filled with zero.

## Dose, envelope, brain support, kernels
- Use existing mapped physical dose, existing planned-assumed EQD2 (alpha/beta 2 Gy), patient prescription and fraction count.
- Physical envelope E={v: valid(v) and Dphys(v)>=0.95 Rxphys}. Distances are signed physical-mm distances to the voxelized envelope, negative inside, using the existing half-voxel boundary convention. The primary envelope is not clipped to W05/white matter before construction.
- Brain support is the union of existing resampled DKT cortical, DKT tissue and DKT subcortical labels, intersected with valid dose and non-lesion support. Atlas support is stated as atlas coverage, not a whole-brain segmentation. W05 is retained as a named sensitivity support only.
- Primary kernels are existing TRK585, historical GEO585, and current legal GISO585 radial kernels, each after the existing patient-valid/nonlesion restriction and regional normalization. V_e-weighted GEO is a normalization sensitivity. 531-edge analyses are secondary and only use existing legal edge assets.
- Frozen bands: (-inf,-10],(-10,-5],(-5,-2],(-2,0],(0,2],(2,4],(4,6],(6,8],(8,10],(10,15],(15,20],(20,30],(30,40],(40,+inf) mm.

## DDL quantities
For patient p and region i, mu[p,b] is the volume-weighted EQD2 mean over atlas brain support in distance band b; it is independent of tract kernels. m[p,i,k,b] is the normalized kernel mass in that band. N=sum_v wD; N_tilde=sum_b m_b mu_b; epsilon=N-N_tilde. A nonzero kernel mass in a band with no legal brain-support dose makes N_tilde unavailable for that unit; it is never silently imputed.

For pair A/B, deltaN=N_A-N_B, deltaN_tilde=sum_b(m_A,b-m_B,b)mu_b, and deltaEpsilon=deltaN-deltaN_tilde. P1 R2 is the patient-equal weighted pooled R2, weighting each cell 1/n_p and centering around the corresponding weighted grand mean. Bootstrap resamples patients in blocks (10,000 replicates, seed 20261206); duplicated patient draws are counted with multiplicity.

P2 uses the uncentered cumulative contribution prescribed by Claude and additionally reports a centered-dose-constant sensitivity. Cumulative R2 is not forced monotone. d* is only reported when full-band R2 is positive and interpretable; it is the first prespecified boundary reaching 80% of full-band R2, with later threshold recrossings shown.

P3 leave-one-patient-out curves use training-only per-band medians of mu/EQD2-prescription, multiplied by held-out EQD2 prescription. The baseline is a training-only median of each training patient’s whole atlas-support mean EQD2 / EQD2 prescription, applied as a constant curve. Predictions condition on the held-out patient’s completed-plan 95%-Rx envelope and are not called pre-plan predictions. No held-out curve value fills a missing training band.

## Robustness
- Tissue increment: W05>=0.5 versus other atlas-supported brain tissue, reported as an added descriptive stratification.
- GEO V_e-weighting, band edge multipliers 0.5 and 2, existing 3/5-mm six-direction shifts (dose and distance fields shifted jointly by sampling; kernels fixed), alpha/beta=3 recalculated from existing physical dose/fractions, fixed-seed 34/34 patient split, all W2 PASS cells.
- Existing reliable independent PTV masks are checked; no mask is created. If none exists, the independent-target analysis is omitted.

## No-goal changes
No new kernels, patients, registration, DIJ, optimization, clinical outcomes, rotations, or model families. All history is read-only. No Y, sealed volumes, or follow-up labels are read. Outputs are descriptive model-dose results and do not establish tissue injury or clinical benefit.
