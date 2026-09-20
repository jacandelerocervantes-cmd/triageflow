"""
Script de entrenamiento y serialización del modelo Explainable Boosting Machine (EBM).
Aplica ponderación de clases asimétrica para castigar severamente el sub-triaje crítico (ESI 1 y 2).
"""

import os
from typing import Optional

import joblib
from interpret.glassbox import ExplainableBoostingClassifier

from ml_engine.dataset import get_feature_matrix, load_triage_dataset

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "ebm_triage_model.joblib")


def train_and_save_ebm_model(
    csv_path: Optional[str] = None,
    model_output_path: str = MODEL_PATH,
    random_state: int = 42
):
    """
    Entrena el modelo Explainable Boosting Machine sobre los datos de triaje y lo guarda en disco.
    """
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)

    df = load_triage_dataset(csv_path) if csv_path else load_triage_dataset()
    X, y = get_feature_matrix(df)

    # Ponderación sensible a costo (penalización asimétrica de sub-triaje)
    # ESI 1 (inmediato) y ESI 5 (no urgente) son minorías; ESI 1 y 2 son de máxima gravedad clínica
    cost_weights = {
        1: 4.0,   # Penalización máxima por error en resucitación
        2: 2.2,   # Penalización alta por error en emergencias
        3: 1.0,   # Clase mayoritaria (45.75%)
        4: 1.3,   # Clase intermedia
        5: 3.5,   # Minoría no urgente
    }
    sample_weights = y.map(cost_weights).values

    print("Iniciando entrenamiento del modelo EBM (Caja de Cristal)...")
    ebm = ExplainableBoostingClassifier(
        random_state=random_state,
        max_bins=128,
        interactions=0,  # Aditivo puro para multiclase, máxima transparencia
        outer_bags=8,
        inner_bags=0,
    )
    ebm.fit(X, y, sample_weight=sample_weights)

    joblib.dump(ebm, model_output_path)
    print(f"Modelo EBM guardado exitosamente en: {model_output_path}")
    return ebm


if __name__ == "__main__":
    train_and_save_ebm_model()
