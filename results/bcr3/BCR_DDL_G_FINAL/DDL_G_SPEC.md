# DDL-G frozen analysis spec

Anchor: existing CFB baseline t0 T1Gd-derived GTV NIfTI, mapped by the already frozen patient-to-template transform. The GTV is not derived from dose or the 95%-Rx envelope. The analysis is described as baseline-imaging-GTV anchored; patient-specific calendar timing is not independently verified.

Population: fixed DDL primary set (original 978 patient×region units, 61 patients), restricted only to source/mapping and DDL-G support validity. All envelope-anchored comparisons are re-extracted on the exact same valid units. No Y, follow-up volumes, follow-up labels, registration, new segmentation, or new kernel generation.

Distance: exterior physical Euclidean distance to mapped lesion mask boundary, using existing half-minimum-voxel boundary convention; lesion voxels excluded. Bands are (0,2], (2,4], (4,6], (6,8], (8,10], (10,15], (15,20], (20,25], (25,30], (30,35], (35,40], (40,50], (50,60], (60,+∞) mm. Atlas brain support, valid dose, lesion exclusion, and kernel normalization exactly follow DDL_SPEC.

Estimands: G1 same patient-equal pooled and patient-within R² for TRK−GEO, TRK−G_iso; G2 LOPO curves using training-only median μ/Rx_EQD2 per band, including N_TRK; G3 paired patient-bootstrap ΔR²=R²_envelope−R²_G on the identical units. Bootstrap B=10,000, seed=20261206.

Validation: |N−Nhat−epsilon|<1e-9 Gy; band mass sums to existing legal kernel mass; original N agrees with DDL unit values within 1e-5 Gy. Empty band μ is never imputed.
