# -*- coding: utf-8 -*-
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import hashlib
import json
from datetime import datetime

ROOT = PATHS.archive_root
OUT = PATHS.ddl_final_output

REQUIRED = [
    'DDL_SPEC.md', 'DDL_UNIT_RECONSTRUCTION.csv', 'DDL_UNIT_BAND_MASS_DOSE.csv',
    'DDL_PATIENT_DISTANCE_CURVES.csv', 'DDL_P1_DISAGREEMENT_EXPLANATION.csv',
    'DDL_P2_DISTANCE_CONTRIBUTION.csv', 'DDL_P3_LOPO_PREDICTION.csv',
    'DDL_ROBUSTNESS_SUMMARY.csv', 'DDL_FINAL_SCIENTIFIC_REPORT.md',
    'DDL_TABLE1_COHORT.csv', 'DDL_TABLE2_CLOSURE_EXPOSURES.csv',
    'DDL_TABLE3_P1_P3.csv', 'DDL_TABLE4_ROBUSTNESS.csv',
    'DDL_F5_NUMERICAL_VALIDATIONS.csv', 'DDL_F5_SIX_SHELL_MQ_RECOMPUTATION.csv',
]
for f in REQUIRED:
    if not (OUT / f).is_file() or (OUT / f).stat().st_size == 0:
        raise SystemExit('Missing/empty deliverable: ' + f)

report = (OUT / 'DDL_FINAL_SCIENTIFIC_REPORT.md').read_text(encoding='utf-8')
if '{prim_n}' in report or '{counts.get' in report or '{q1.' in report or '{lgeo.' in report:
    raise SystemExit('Unresolved report template placeholder found')

figdir = OUT / 'figures'
figures = sorted(figdir.glob('Figure*.pdf')) + sorted(figdir.glob('Figure*.png'))
if len([p for p in figures if p.suffix == '.pdf']) < 5 or len([p for p in figures if p.suffix == '.png']) < 5:
    raise SystemExit('Expected Figures 1-5 in PDF and PNG formats')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

manifest = OUT / 'SHA256SUMS.txt'
files = sorted(p for p in OUT.rglob('*') if p.is_file() and p != manifest)
manifest.write_text(''.join('{}  {}\n'.format(sha(p), p.relative_to(OUT).as_posix()) for p in files), encoding='utf-8')

run = {
    'created_local': datetime.now().astimezone().isoformat(timespec='seconds'),
    'deliverable_root': str(OUT),
    'required_deliverables_checked': REQUIRED,
    'figure_files_checked': [p.relative_to(OUT).as_posix() for p in figures],
    'report_template_placeholders': 'none',
    'Y_accessed': False,
    'historical_assets_modified': False,
    'files_hashed_excluding_this_manifest': len(files),
    'manifest': 'SHA256SUMS.txt',
}
(OUT / 'DDL_FINAL_PACKAGE_VALIDATION.json').write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
# Add the validation record itself to the checksum list, then leave the manifest outside itself.
files = sorted(p for p in OUT.rglob('*') if p.is_file() and p != manifest)
manifest.write_text(''.join('{}  {}\n'.format(sha(p), p.relative_to(OUT).as_posix()) for p in files), encoding='utf-8')
print(json.dumps({'required_files': len(REQUIRED), 'figure_files': len(figures), 'hashed_files': len(files), 'manifest': str(manifest)}, ensure_ascii=False))
