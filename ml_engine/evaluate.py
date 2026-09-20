"""
Evaluación rigurosa del modelo de triaje clínico contra los baselines auditados:
- Kappa Ponderado Cuadrático (κw)
- F1-Macro (5 clases)
- AUROC (OVR, enfoque ESI 1 y 2)
- Precisión Bruta (Raw Accuracy)
- Brier Score
- Error Esperado de Calibración (ECE)
"""

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from ml_engine.dataset import get_feature_matrix, load_triage_dataset
from ml_engine.safety_guardrails import evaluate_clinical_safety_guardrails


def calculate_ece(y_true, y_prob, n_bins=10):
    """
    Calcula el Expected Calibration Error (ECE) para clasificación multiclase.
    """
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1) + 1  # Clases 1 a 5
    accuracies = predictions == y_true

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        bin_count = np.sum(bin_mask)
        if bin_count > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += (bin_count / len(y_true)) * np.abs(bin_acc - bin_conf)

    return ece


def run_rigorous_evaluation(n_splits: int = 5, random_state: int = 42):
    df = load_triage_dataset()
    X, y = get_feature_matrix(df)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    kappas = []
    f1_macros = []
    accuracies = []
    auroc_esi1 = []
    auroc_esi2 = []
    brier_scores = []
    eces = []

    cost_weights = {1: 4.0, 2: 2.2, 3: 1.0, 4: 1.3, 5: 3.5}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        weights = y_train.map(cost_weights).values

        ebm = ExplainableBoostingClassifier(
            random_state=random_state + fold,
            max_bins=128,
            interactions=0,
            outer_bags=8,
            inner_bags=0,
        )
        ebm.fit(X_train, y_train, sample_weight=weights)

        probs = ebm.predict_proba(X_val)
        raw_preds = ebm.predict(X_val)

        # Aplicar Safety Guardrails deterministas en validación
        final_preds_list = []
        for i, idx in enumerate(val_idx):
            row = df.iloc[idx]
            override_lvl, _, _ = evaluate_clinical_safety_guardrails(
                heart_rate=row["heart_rate"],
                systolic_bp=row["systolic_bp"],
                diastolic_bp=row["diastolic_bp"],
                respiratory_rate=row["respiratory_rate"],
                spo2=row["spo2"],
                temperature_c=row["temperature_c"],
                consciousness=str(row["consciousness"]),
                chief_complaint=str(row["chief_complaint"]),
                shock_index=row["shock_index"]
            )
            if override_lvl is not None:
                # El override solo eleva prioridad si la regla detecta mayor riesgo (número menor)
                final_preds_list.append(min(raw_preds[i], override_lvl))
            else:
                final_preds_list.append(raw_preds[i])

        final_preds = np.array(final_preds_list)

        # Métricas
        kappa = cohen_kappa_score(y_val, final_preds, weights="quadratic")
        f1_m = f1_score(y_val, final_preds, average="macro")
        acc = accuracy_score(y_val, final_preds)

        # AUROC binario One-vs-Rest para ESI 1 y ESI 2
        classes = list(ebm.classes_)
        c1_idx = classes.index(1) if 1 in classes else 0
        c2_idx = classes.index(2) if 2 in classes else 1

        y_val_bin1 = (y_val == 1).astype(int)
        y_val_bin2 = (y_val == 2).astype(int)

        auc_1 = roc_auc_score(y_val_bin1, probs[:, c1_idx]) if len(np.unique(y_val_bin1)) > 1 else 1.0
        auc_2 = roc_auc_score(y_val_bin2, probs[:, c2_idx]) if len(np.unique(y_val_bin2)) > 1 else 1.0

        # Brier score promedio
        brier_per_class = []
        for c_i, cls in enumerate(classes):
            brier_per_class.append(brier_score_loss((y_val == cls).astype(int), probs[:, c_i]))
        mean_brier = np.mean(brier_per_class)

        ece = calculate_ece(y_val.values, probs)

        kappas.append(kappa)
        f1_macros.append(f1_m)
        accuracies.append(acc)
        auroc_esi1.append(auc_1)
        auroc_esi2.append(auc_2)
        brier_scores.append(mean_brier)
        eces.append(ece)

    # Resumen
    results = {
        "kappa_weighted": (np.mean(kappas), np.std(kappas)),
        "f1_macro": (np.mean(f1_macros), np.std(f1_macros)),
        "raw_accuracy": (np.mean(accuracies), np.std(accuracies)),
        "auroc_esi1": (np.mean(auroc_esi1), np.std(auroc_esi1)),
        "auroc_esi2": (np.mean(auroc_esi2), np.std(auroc_esi2)),
        "brier_score": (np.mean(brier_scores), np.std(brier_scores)),
        "ece": (np.mean(eces), np.std(eces)),
    }

    print("\n" + "=" * 80)
    print("CLINICAL BENCHMARK REPORT (5-FOLD STRATIFIED CV)")
    print("=" * 80)
    print(f"{'Scientific Metric':<32} | {'Obtained (Mean +/- Std)':<24} | {'Baseline':<10} | {'SOTA Target'}")
    print("-" * 80)
    print(f"{'Quadratic Weighted Kappa (Kw)':<32} | {results['kappa_weighted'][0]:.3f} +/- {results['kappa_weighted'][1]:.3f}{'':<8} | > 0.650    | 0.80 - 0.85+")
    print(f"{'Macro-F1 (5 Classes)':<32} | {results['f1_macro'][0]:.3f} +/- {results['f1_macro'][1]:.3f}{'':<8} | > 0.600    | 0.75 - 0.80+")
    print(f"{'Raw Accuracy':<32} | {results['raw_accuracy'][0]*100:.1f}% +/- {results['raw_accuracy'][1]*100:.1f}%{'':<7} | > 70.0%    | 82.0 - 87.0%")
    print(f"{'AUROC (ESI-1 Resuscitation)':<32} | {results['auroc_esi1'][0]:.3f} +/- {results['auroc_esi1'][1]:.3f}{'':<8} | > 0.850    | > 0.950")
    print(f"{'AUROC (ESI-2 Emergent)':<32} | {results['auroc_esi2'][0]:.3f} +/- {results['auroc_esi2'][1]:.3f}{'':<8} | > 0.850    | > 0.950")
    print(f"{'Brier Score':<32} | {results['brier_score'][0]:.3f} +/- {results['brier_score'][1]:.3f}{'':<8} | < 0.150    | < 0.050")
    print(f"{'Calibration Error (ECE)':<32} | {results['ece'][0]:.3f} +/- {results['ece'][1]:.3f}{'':<8} | < 0.100    | < 0.030")
    print("=" * 80 + "\n")

    return results


if __name__ == "__main__":
    run_rigorous_evaluation()
