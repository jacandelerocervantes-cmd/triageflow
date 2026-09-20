"""
Carga, limpieza e ingeniería de características para datos de triaje clínico ESI.
"""
import os

import pandas as pd

from core.hemodynamics import (
    compute_mean_arterial_pressure,
    compute_pulse_pressure,
    compute_quick_sofa,
    compute_shock_index,
)

DEFAULT_CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "synthetic_esi_triage.csv"
)


def load_triage_dataset(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """
    Carga el dataset sintético ESI y añade características hemodinámicas derivadas.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset no encontrado en: {csv_path}")

    df = pd.read_csv(csv_path)

    # Conversión numérica y limpieza
    numeric_cols = [
        "age", "heart_rate", "systolic_bp",
        "diastolic_bp", "respiratory_rate", "spo2", "temperature_c", "pain_score"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Imputación de seguridad si hubiera nulos
    df["age"] = df["age"].fillna(df["age"].median())
    df["heart_rate"] = df["heart_rate"].fillna(80.0)
    df["systolic_bp"] = df["systolic_bp"].fillna(120.0)
    df["diastolic_bp"] = df["diastolic_bp"].fillna(80.0)
    df["respiratory_rate"] = df["respiratory_rate"].fillna(16.0)
    df["spo2"] = df["spo2"].fillna(98.0)
    df["temperature_c"] = df["temperature_c"].fillna(36.8)
    df["pain_score"] = df["pain_score"].fillna(0)
    df["consciousness"] = df["consciousness"].fillna("Alert")
    df["sex"] = df["sex"].fillna("X")
    df["chief_complaint"] = df["chief_complaint"].fillna("General malaise")

    # Ingeniería de características fisiológicas (inspirado en HSELITH)
    df["shock_index"] = df.apply(
        lambda r: compute_shock_index(r["heart_rate"], r["systolic_bp"]), axis=1
    )
    df["mean_arterial_pressure"] = df.apply(
        lambda r: compute_mean_arterial_pressure(r["systolic_bp"], r["diastolic_bp"]), axis=1
    )
    df["pulse_pressure"] = df.apply(
        lambda r: compute_pulse_pressure(r["systolic_bp"], r["diastolic_bp"]), axis=1
    )
    df["qsofa_score"] = df.apply(
        lambda r: compute_quick_sofa(r["respiratory_rate"], r["systolic_bp"], str(r["consciousness"])), axis=1
    )

    # Banderas clínicas binarias
    df["is_hypoxic"] = (df["spo2"] < 90.0).astype(int)
    df["is_hypotensive"] = (df["systolic_bp"] < 90.0).astype(int)
    df["is_tachycardic"] = (df["heart_rate"] > 100.0).astype(int)
    df["is_febrile"] = (df["temperature_c"] >= 38.0).astype(int)
    df["altered_consciousness"] = (df["consciousness"].str.lower() != "alert").astype(int)

    return df


def get_feature_matrix(df: pd.DataFrame):
    """
    Retorna X (DataFrame con características seleccionadas) y y (Series con esi_level).
    """
    feature_cols = [
        "age",
        "sex",
        "chief_complaint",
        "heart_rate",
        "systolic_bp",
        "diastolic_bp",
        "respiratory_rate",
        "spo2",
        "temperature_c",
        "pain_score",
        "consciousness",
        "shock_index",
        "mean_arterial_pressure",
        "pulse_pressure",
        "qsofa_score",
        "is_hypoxic",
        "is_hypotensive",
        "is_tachycardic",
        "is_febrile",
        "altered_consciousness",
    ]
    X = df[feature_cols].copy()
    y = df["esi_level"].astype(int).copy()
    return X, y
