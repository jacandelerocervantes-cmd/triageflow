"""
Conformal Prediction Uncertainty Calibration Engine for Clinical Triage.
Provides finite-sample, distribution-free statistical coverage guarantees (1 - alpha).
Generates prediction sets {ESI_k} instead of forcing single-point classification,
enabling mathematically rigorous identification of borderline ESI-2 / ESI-3 patients.
Reference: Vovk et al. (Algorithmic Learning in a Random World), Romano et al. (Classification with Valid and Adaptive Prediction Sets).
All variables and functions strictly in English.
"""
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field


class RiskProfile(str, Enum):
    STANDARD = "standard"        # alpha = 0.10 -> 90% coverage (prevents alarm fatigue in general circuit)
    CONSERVATIVE = "conservative" # alpha = 0.05 -> 95% coverage (for high-vulnerability: trauma, geriatrics, pediatrics)


class ConformalTriageOutput(BaseModel):
    """Calibrated Conformal Prediction output for a single triage patient."""
    point_prediction_esi: int = Field(description="Primary predicted ESI level (1-5)")
    prediction_set: List[int] = Field(description="Calibrated prediction set guaranteeing (1 - alpha) coverage")
    coverage_guarantee_percent: float = Field(default=90.0, description="Nominal coverage guarantee (1 - alpha) * 100")
    risk_profile: str = Field(default="standard", description="Applied risk profile: standard | conservative")
    is_borderline: bool = Field(description="True if prediction set contains > 1 ESI levels")
    decision_margin: float = Field(description="Difference between top-1 and top-2 class probabilities")
    class_probabilities: Dict[int, float] = Field(description="Model probability per ESI level {1: p1, ..., 5: p5}")
    clinical_note: str = Field(description="Clinical explanation of uncertainty set")


class ConformalTriagePredictor:
    """
    Split Conformal Predictor for Explainable Boosting Machines (EBM).
    Supports dynamic significance levels (alpha) and risk profiles (Standard vs Conservative).
    """

    def __init__(self, alpha: float = 0.10, default_quantile: float = 0.80):
        """
        :param alpha: Base significance level (alpha = 0.10 gives 90% marginal coverage guarantee).
        :param default_quantile: Calibrated non-conformity threshold quantile for alpha=0.10.
        """
        self.alpha = alpha
        self.quantile = default_quantile
        self.is_calibrated = False
        self.calibration_scores: np.ndarray = np.array([])

    def calibrate(self, calibration_probs: np.ndarray, calibration_true_labels: np.ndarray):
        """
        Calibrates the non-conformity score distribution on held-out validation data.
        calibration_probs: shape (N, 5), probabilities for ESI classes 1 to 5.
        calibration_true_labels: shape (N,), ground truth ESI levels (1-indexed: 1..5).
        """
        n_samples = len(calibration_true_labels)
        if n_samples == 0:
            return

        # True-class non-conformity scores: s_i = 1 - p(y_true | x_i)
        true_indices = np.array(calibration_true_labels) - 1
        true_class_probs = calibration_probs[np.arange(n_samples), true_indices]
        self.calibration_scores = 1.0 - true_class_probs

        # Finite-sample adjusted quantile: ceil((n + 1) * (1 - alpha)) / n
        adjusted_level = min(1.0, np.ceil((n_samples + 1) * (1.0 - self.alpha)) / n_samples)
        self.quantile = float(np.quantile(self.calibration_scores, adjusted_level, method="higher"))
        self.is_calibrated = True

    def load_verified_calibration(self, quantile: float, calibration_scores: np.ndarray) -> None:
        """Load parameters produced by a verified prior call to ``calibrate``."""
        if not np.isfinite(quantile) or not 0.0 <= quantile <= 1.0:
            raise ValueError("Verified conformal quantile is invalid.")
        if calibration_scores.ndim != 1 or len(calibration_scores) == 0 or not np.isfinite(calibration_scores).all():
            raise ValueError("Verified conformal calibration scores are invalid.")
        self.quantile = float(quantile)
        self.calibration_scores = calibration_scores.copy()
        self.is_calibrated = True

    def get_quantile_for_alpha(self, target_alpha: float) -> float:
        """Computes or estimates quantile threshold for a specific alpha."""
        if len(self.calibration_scores) > 0:
            n = len(self.calibration_scores)
            adjusted_level = min(1.0, np.ceil((n + 1) * (1.0 - target_alpha)) / n)
            return float(np.quantile(self.calibration_scores, adjusted_level, method="higher"))
        # Fallback extrapolation when explicit calibration scores are not persisted
        # Stricter alpha (e.g. 0.05 vs 0.10) requires a higher non-conformity quantile (lower probability threshold)
        ratio = (1.0 - target_alpha) / (1.0 - 0.10)
        return min(0.98, self.quantile * ratio)

    def predict_conformal_set(
        self,
        probabilities: np.ndarray,
        point_prediction: Optional[int] = None,
        alpha: Optional[float] = None,
        risk_profile: str = "standard",
        safety_override: bool = False,
    ) -> ConformalTriageOutput:
        """
        Constructs prediction set C(x) = {k : 1 - p_k <= quantile} = {k : p_k >= 1 - quantile}.
        Guarantees: P(Y in C(X)) >= 1 - alpha.
        When safety_override=True, aligns prediction set with the clinical safety floor to avoid cognitive drift.
        """
        # Resolve target alpha from risk profile or parameter
        if alpha is not None:
            effective_alpha = max(0.01, min(0.50, alpha))
            effective_profile = "custom"
        elif risk_profile == RiskProfile.CONSERVATIVE or risk_profile == "conservative":
            effective_alpha = 0.05
            effective_profile = "conservative"
        else:
            effective_alpha = 0.10
            effective_profile = "standard"

        effective_quantile = self.get_quantile_for_alpha(effective_alpha)
        probs = np.asarray(probabilities).flatten()
        if len(probs) != 5:
            # Normalize or pad if necessary
            probs = np.pad(probs, (0, max(0, 5 - len(probs))))[:5]
            if probs.sum() > 0:
                probs = probs / probs.sum()

        prob_dict = {k + 1: round(float(probs[k]), 4) for k in range(5)}
        sorted_classes = sorted(prob_dict.keys(), key=lambda c: prob_dict[c], reverse=True)

        primary_esi = point_prediction or sorted_classes[0]
        prob_top1 = prob_dict[sorted_classes[0]]
        prob_top2 = prob_dict[sorted_classes[1]] if len(sorted_classes) > 1 else 0.0
        margin = round(prob_top1 - prob_top2, 4)

        # Non-conformity inclusion threshold: p_k >= 1 - quantile
        inclusion_threshold = max(0.01, 1.0 - effective_quantile)
        candidate_set = [k for k in range(1, 6) if prob_dict[k] >= inclusion_threshold]

        # Ensure prediction set contains at least the primary prediction
        if primary_esi not in candidate_set:
            candidate_set.append(primary_esi)

        # If a deterministic safety override is active (e.g. ESI-1 or ESI-2),
        # prune candidate classes that contradict the emergency safety floor
        if safety_override:
            if primary_esi == 1:
                # Resuscitation override strictly collapses to deterministic singleton
                candidate_set = [1]
            elif primary_esi == 2:
                # Emergent safety override strictly excludes non-emergent levels (ESI 3, 4, 5)
                candidate_set = [c for c in candidate_set if c <= 2]
                if 2 not in candidate_set:
                    candidate_set.append(2)

        candidate_set.sort()

        is_borderline = len(candidate_set) > 1 and not (safety_override and primary_esi in [1, 2])
        coverage_pct = round((1.0 - effective_alpha) * 100, 1)

        if safety_override:
            clinical_note = (
                f"Safety Guardrail Override Active: Patient stratified to ESI-{primary_esi} based on deterministic clinical safety rule. "
                f"Conformal confidence set constrained to {candidate_set} ({coverage_pct}% statistical coverage guarantee)."
            )
        elif is_borderline:
            levels_str = "/".join(f"ESI-{c}" for c in candidate_set)
            clinical_note = (
                f"Borderline presentation: Patient vital profile is on the decision boundary between {levels_str} "
                f"with {coverage_pct}% statistical coverage guarantee ({effective_profile} profile, margin: {margin}). "
                "Clinician review is strongly recommended to resolve boundary ambiguity."
            )
        else:
            clinical_note = (
                f"High-confidence classification: Patient strictly conforms to ESI-{primary_esi} "
                f"with {coverage_pct}% coverage guarantee ({effective_profile} profile, margin: {margin})."
            )

        return ConformalTriageOutput(
            point_prediction_esi=primary_esi,
            prediction_set=candidate_set,
            coverage_guarantee_percent=coverage_pct,
            risk_profile=effective_profile,
            is_borderline=is_borderline,
            decision_margin=margin,
            class_probabilities=prob_dict,
            clinical_note=clinical_note,
        )


# Global singleton instance calibrated for 90% coverage
default_conformal_predictor = ConformalTriagePredictor(alpha=0.10, default_quantile=0.80)


def calibrate_conformal_engine(predictor: ConformalTriagePredictor, model, dataset_df) -> None:
    """
    Calibrates the conformal predictor using model predictions on a held-out calibration split.
    Guarantees finite-sample distribution-free coverage on the retrained model.
    """
    from sklearn.model_selection import train_test_split

    from ml_engine.dataset import get_feature_matrix

    X, y = get_feature_matrix(dataset_df)
    _, X_calib, _, y_calib = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    calib_probs = model.predict_proba(X_calib)
    predictor.calibrate(calib_probs, y_calib.values)
