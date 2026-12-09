# Reproducibility scope

Saved aggregate outputs can be checked with the included validation scripts, and limited syntax/import and function-level checks have been run. Upstream registration, dose mapping, MRI/CT processing, and controlled patient inputs are not included. A complete independent end-to-end rerun of the cohort analyses has not been established.

Use Python 3.11 and `requirements-lock.txt`. Configure input locations locally through `config/DATA_PATHS.json` or documented `BCR_*` environment variables. Do not commit local paths or controlled data.
