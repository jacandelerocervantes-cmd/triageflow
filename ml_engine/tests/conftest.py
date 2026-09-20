"""Shared Phase 3A test fixtures."""
from pathlib import Path

import numpy as np
import pandas as pd

from core.data_governance.manifest import (
    CohortManifest,
    DataType,
    GroupIdentifierRole,
    PermittedUse,
    PHIAssessmentStatus,
    PromotionZone,
    compute_file_sha256,
)
from ml_engine.training_contracts import APPROVED_LABEL_COLUMN, RECORD_ID_COLUMN


def make_manifest(path: Path, declare_group: bool = True) -> CohortManifest:
    """Build an authorized synthetic manifest for an immutable test source."""
    return CohortManifest(
        name="synthetic_esi_triage_hackathon",
        version="1.0.0",
        path=str(path),
        sha256_hash=compute_file_sha256(path),
        size_bytes=path.stat().st_size,
        file_format="csv",
        license="MunichTech Hackathon Internal",
        provenance="MunichTech Synthetic Generator v1.0",
        data_type=DataType.SYNTHETIC,
        phi_assessment_status=PHIAssessmentStatus.PASSED_NO_PHI,
        permitted_uses=[PermittedUse.MODEL_TRAINING],
        responsible_steward="MunichTech AI Safety Team",
        promotion_zone=PromotionZone.TRAINING,
        group_identifier_column=RECORD_ID_COLUMN if declare_group else None,
        group_identifier_role=(
            GroupIdentifierRole.SYNTHETIC_SUBJECT_OR_GROUP if declare_group else None
        ),
    )


def write_source_csv(path: Path, extra_column: str = "", extra_value: str = "") -> None:
    """Write a valid source, including authorized non-feature metadata."""
    header = (
        "record_id,arrival_hour,age,sex,chief_complaint,heart_rate,systolic_bp,diastolic_bp,"
        "respiratory_rate,spo2,temperature_c,pain_score,consciousness,esi_level,esi_label,"
        "triage_note,is_synthetic"
    )
    row = "MTE-0001,10,45,F,Chest pain,80,120,80,16,98,36.8,3,Alert,3,ESI-3,synthetic,true"
    if extra_column:
        header = f"{header},{extra_column}"
        row = f"{row},{extra_value}"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")


def make_prepared_dataframe(n: int = 30) -> pd.DataFrame:
    """Build a prepared dataframe with one declared group per synthetic row."""
    rng = np.random.default_rng(11)
    rows = []
    for index in range(n):
        heart_rate = float(rng.integers(60, 120))
        systolic_bp = float(rng.integers(90, 160))
        diastolic_bp = float(rng.integers(50, 90))
        temperature = float(rng.uniform(36.0, 38.5))
        rows.append({
            RECORD_ID_COLUMN: f"MTE-{index:04d}", "age": 45.0, "sex": "F",
            "chief_complaint": "Chest pain", "heart_rate": heart_rate,
            "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
            "respiratory_rate": 16.0, "spo2": 98.0, "temperature_c": temperature,
            "pain_score": 3.0, "consciousness": "Alert", APPROVED_LABEL_COLUMN: (index % 5) + 1,
            "shock_index": heart_rate / systolic_bp,
            "mean_arterial_pressure": (systolic_bp + 2 * diastolic_bp) / 3,
            "pulse_pressure": systolic_bp - diastolic_bp, "qsofa_score": 0,
            "is_hypoxic": 0, "is_hypotensive": 0, "is_tachycardic": int(heart_rate > 100),
            "is_febrile": int(temperature >= 38), "altered_consciousness": 0,
        })
    return pd.DataFrame(rows)
