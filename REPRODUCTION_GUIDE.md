# Reproduction guide

1. Install Python 3.11 and the pinned packages in `requirements-lock.txt`.
2. Obtain authorized CFB/W2/CORE-DOSE/CLOSURE inputs separately; this repository intentionally excludes patient-level data.
3. Set `BCR_REPRO_ROOT` to this repository and configure `config/DATA_PATHS.json` or environment overrides.
4. Point output to an isolated writable directory.
5. Run only the documented workflow matching the target frozen analysis; validate the emitted numerical checks against the included frozen aggregate tables.

A complete cohort run was not performed for this packaging task.
