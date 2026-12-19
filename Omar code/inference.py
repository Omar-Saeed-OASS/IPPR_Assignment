import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# Default artifacts folder = classification_outputs/ next to this file (written by classifier_training.py)
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "classification_outputs"

CLASS_IDS = [0, 1, 2]
CLASS_NAMES = {
    0: "Healthy Kidney",
    1: "Renal Tumor",
    2: "Unknown / Non-Kidney",
}


def load_classifier(artifacts_dir=DEFAULT_ARTIFACTS_DIR):
    """Load the trained Phase 4 pipeline and metadata once at app startup."""
    
    artifacts_path = Path(artifacts_dir)
    model = joblib.load(artifacts_path / "phase4_best_model.joblib")

    with open(artifacts_path / "phase4_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "model": model,
        "model_name": metadata["best_model_name"],
        "feature_columns": metadata["feature_columns"],
        "class_names": {int(k): v for k, v in metadata["class_names"].items()},
        "heldout_test_metrics": metadata.get("heldout_test_metrics"),
    }


def predict_from_features(features, classifier_bundle, confidence_threshold=0.0):
    """Classify one Phase 3 feature dict using the shared Phase 4 model.

    Args:
        features: dict with the exact 10 FEATURE_COLUMNS, or None if no ROI was found.
        classifier_bundle: dict returned by load_classifier().
        confidence_threshold: optional Gate 2 floor (e.g., 0.55); 0.0 disables Gate 2.

    Returns:
        dict with label, class_name, confidence, probabilities, and gate_status.
    """
    class_names = classifier_bundle["class_names"]

    # Gate 1: No segmented ROI -> Unknown
    if features is None:
        return {
            "label": 2,
            "class_name": class_names[2],
            "confidence": 1.0,
            "probabilities": {0: 0.0, 1: 0.0, 2: 1.0},
            "gate_status": "Gate 1: No valid ROI segmented -> Unknown",
        }

    # Strict schema and finite-value validation
    feature_columns = classifier_bundle["feature_columns"]
    missing_cols = [col for col in feature_columns if col not in features]
    if missing_cols:
        raise KeyError(
            f"Feature dict is missing required columns: {missing_cols}. "
            f"Expected exact schema: {feature_columns}"
        )

    ordered_values = [float(features[col]) for col in feature_columns]
    if not all(np.isfinite(ordered_values)):
        bad_cols = [
            col for col, val in zip(feature_columns, ordered_values) if not np.isfinite(val)
        ]
        raise ValueError(f"Non-finite (NaN/Inf) feature values in columns: {bad_cols}")

    # Predict with the fitted scaler + classifier pipeline
    X_live = pd.DataFrame([ordered_values], columns=feature_columns)
    model = classifier_bundle["model"]
    probs = model.predict_proba(X_live)[0]
    classes = [int(c) for c in model.classes_]
    prob_map = {cid: float(p) for cid, p in zip(classes, probs)}

    best_idx = int(np.argmax(probs))
    pred_label = classes[best_idx]
    confidence = float(probs[best_idx])

    # Gate 2: Optional low-confidence rejection -> Unknown
    if confidence < confidence_threshold:
        return {
            "label": 2,
            "class_name": class_names[2],
            "confidence": confidence,
            "probabilities": prob_map,
            "gate_status": (
                f"Gate 2: Low confidence ({confidence:.1%} < {confidence_threshold:.0%}) "
                f"on {class_names[pred_label]} -> Unknown"
            ),
        }

    return {
        "label": pred_label,
        "class_name": class_names[pred_label],
        "confidence": confidence,
        "probabilities": prob_map,
        "gate_status": "Direct Classifier Prediction",
    }


def evaluate_classification_batch(y_true, y_pred):
    """Compute Accuracy, Macro Recall, Macro Specificity, Macro F1, and 3x3 Confusion Matrix."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(yt, yp, labels=CLASS_IDS)
    total = int(cm.sum())
    present_classes = sorted(set(yt.tolist()))

    per_class_rows = []
    for idx, cid in enumerate(CLASS_IDS):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(total - tp - fn - fp)

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_denom = (2 * tp) + fp + fn
        f1 = (2 * tp / f1_denom) if f1_denom > 0 else 0.0

        per_class_rows.append({
            "class_id": cid,
            "class_name": CLASS_NAMES[cid],
            "support": tp + fn,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
        })

    per_class_df = pd.DataFrame(per_class_rows)
    active_df = per_class_df[per_class_df["class_id"].isin(present_classes)]

    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_recall": float(active_df["recall"].mean()) if len(active_df) else 0.0,
        "macro_specificity": float(active_df["specificity"].mean()) if len(active_df) else 0.0,
        "macro_f1": float(
            f1_score(yt, yp, labels=present_classes, average="macro", zero_division=0)
        ) if present_classes else 0.0,
        "confusion_matrix": cm,
        "per_class_df": per_class_df,
    }