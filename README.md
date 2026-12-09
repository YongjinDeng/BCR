# BCR DDL-FINAL / DDL-G public code and aggregate results

This release contains path-sanitized analysis code, frozen specifications, selected aggregate tables, plotting/finalization code, and figures. It contains no patient-level dataset, MRI, RTDOSE, lesion mask, follow-up label, or follow-up volume.

## Reproduction

Use Python 3.11 and `requirements-lock.txt`. The code requires locally authorized controlled inputs and reference assets; these are not bundled. Configure `config/DATA_PATHS.json` or environment variables before running. Set `BCR_REPRO_ROOT` to this repository root; `BCR_CONTROLLED_ARCHIVE_ROOT`, `BCR_DATA_ROOT`, `BCR_RAW_DATA_ROOT`, `BCR_TEMPLATE_ROOT`, and `BCR_OUTPUT_ROOT` identify local inputs and outputs. Do not commit local paths or controlled data.

The complete cohort workflows were not run as part of this release preparation. Aggregate numerical validation and syntax/import smoke checks are not a claim of end-to-end reproduction.

## Data availability

CFB and derived patient-level data remain controlled and are not included. See `DATA_AVAILABILITY.md` and the study-specific data access conditions. Reference atlas/template redistribution may be subject to third-party terms; authors must verify permission before public release.

## Citation and license

`CITATION.cff` is a metadata draft. Authors must confirm authorship and choose a license before publication. No license is asserted here.

## Figure 3

Figure 3 uses the final patient-equal source data resolved on 2026-12-09. Zero-mass distance-band contributions are zero under the frozen product definition. See igures/Figure3_source_data.csv and code/figures/draw_figure3_final.m. The older NaN-omitting aggregation is not included.

## License

Original project software is released under MIT; see LICENSE. This does not relicense third-party data or resources.

