"""Portable runtime path resolver for the frozen BCR reproducibility package."""
from __future__ import annotations
import json
import os
from dataclasses import dataclass
from pathlib import Path


def _path(value: str, root: Path) -> Path:
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def _find_repro_root(script_file: str | Path) -> Path:
    override = os.environ.get("BCR_REPRO_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not (root / "config" / "DATA_PATHS.json").is_file():
            raise FileNotFoundError(f"BCR_REPRO_ROOT lacks config/DATA_PATHS.json: {root}")
        return root
    for parent in Path(script_file).resolve().parents:
        if (parent / "config" / "DATA_PATHS.json").is_file():
            return parent
    raise FileNotFoundError("Could not locate BCR reproducibility root; set BCR_REPRO_ROOT")


@dataclass(frozen=True)
class RuntimePaths:
    repro_root: Path
    source_tree_root: Path
    archive_root: Path
    data_root: Path
    raw_data_root: Path
    template_root: Path
    output_root: Path
    decision_file: Path

    @classmethod
    def from_script(cls, script_file: str | Path) -> "RuntimePaths":
        repro = _find_repro_root(script_file)
        config_file = Path(os.environ.get("BCR_DATA_PATHS", repro / "config" / "DATA_PATHS.json"))
        cfg = json.loads(config_file.read_text(encoding="utf-8"))
        def get(name: str, env: str, default: str) -> Path:
            return _path(os.environ.get(env, cfg.get(name, default)), repro)
        return cls(
            repro_root=repro,
            source_tree_root=repro / "source_tree",
            archive_root=get("controlled_archive_root", "BCR_CONTROLLED_ARCHIVE_ROOT", "../BCR_HISTORY_ARCHIVE/source_tree/code/BCR"),
            data_root=get("data_root", "BCR_DATA_ROOT", "../../../../../../C:/BCRdata"),
            raw_data_root=get("raw_data_root", "BCR_RAW_DATA_ROOT", "C:/BCRdata/00_RAW_DATA/BCR_download"),
            template_root=get("template_root", "BCR_TEMPLATE_ROOT", "dependencies/BCR_W2_TEMPLATE_V2_20261124"),
            output_root=get("output_root", "BCR_OUTPUT_ROOT", "C:/BCRdata/03_EXTERNAL_WORK/BCR_external_work/BCR_reproduction_runs"),
            decision_file=get("decision_file", "BCR_DECISION_FILE", "provenance/CLAUDE_15_FINAL_DECISION.txt"),
        )

    @property
    def results_root(self) -> Path:
        return self.archive_root / "results" / "bcr3"

    @property
    def w2_root(self) -> Path:
        return self.results_root / "w2_production_final"

    @property
    def closure_v2_root(self) -> Path:
        return self.results_root / "BCR_FINAL_13_CLOSURE_V2"

    @property
    def final13_root(self) -> Path:
        return self.results_root / "BCR_FINAL_13"

    @property
    def fp_root(self) -> Path:
        return self.results_root / "FP1_frozen_spec_implementation_20261130"

    @property
    def core_dose_01_root(self) -> Path:
        return self.results_root / "CORE_DOSE_01_20261130"

    @property
    def core_dose_02_root(self) -> Path:
        return self.results_root / "CORE_DOSE_02_GEOMETRY_TOPOLOGY"

    @property
    def rno_code_root(self) -> Path:
        return self.source_tree_root / "results" / "bcr3" / "RNO_FINAL"

    @property
    def atlas_root(self) -> Path:
        return self.archive_root / "external" / "SynthSeg" / "human_T1w_gate_template_20261114"

    @property
    def edge_weights(self) -> Path:
        return self.archive_root / "BCR2" / "001" / "results" / "BCR2_001_EDGE_COVERAGE_STATES.csv"

    @property
    def real_kernel(self) -> Path:
        return self.template_root / "BCR2_001_REAL_EDGE_KERNELS_V2.npz"

    @property
    def attempt_root(self) -> Path:
        return self.archive_root / "results" / "bcr3" / "w2_three_case_real_20261124" / "attempt_20261124_05"

    @property
    def ddl_final_output(self) -> Path:
        return self.output_root / "DDL_FINAL"

    @property
    def ddl_g_output(self) -> Path:
        return self.output_root / "DDL_G_FINAL"

    @property
    def final13_output(self) -> Path:
        return self.output_root / "BCR_FINAL_13"

    @property
    def rno_output(self) -> Path:
        return self.output_root / "RNO_FINAL"


def load_paths(script_file: str | Path) -> RuntimePaths:
    return RuntimePaths.from_script(script_file)
