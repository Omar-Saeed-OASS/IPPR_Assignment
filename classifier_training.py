import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# --- Configuration ---
TRAIN_CSV_PATH = Path("training.csv")
TEST_CSV_PATH = Path("testing.csv") 
OUTPUT_DIR = Path("classification_outputs")
RANDOM_SEED = 42
CV_FOLDS = 5

FEATURE_COLUMNS = [
    "intensity_mean",
    "intensity_variance",
    "intensity_skewness",
    "area_ratio",
    "circularity",
    "solidity",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]
REQUIRED_COLUMNS = ["case_id", "label"] + FEATURE_COLUMNS

CLASS_IDS = [0, 1, 2]
CLASS_NAMES = {
    0: "Healthy Kidney",
    1: "Renal Tumor",
    2: "Unknown / Non-Kidney",
}


def load_and_validate_splits(train_path: Path, test_path: Path):
    """Load train/test CSVs and enforce schema, finite-value, and zero-leakage checks."""

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    for split_name, df in [("Train", train_df), ("Test", test_df)]:
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"{split_name} CSV missing columns: {missing_cols}")

        if df[FEATURE_COLUMNS].isna().any().any():
            raise ValueError(f"{split_name} CSV contains NaN feature values.")

        if np.isinf(df[FEATURE_COLUMNS].to_numpy()).any():
            raise ValueError(f"{split_name} CSV contains Inf feature values.")

        invalid_labels = set(df["label"].unique()) - set(CLASS_IDS)
        if invalid_labels:
            raise ValueError(f"{split_name} CSV has unexpected labels: {invalid_labels}")

    overlapping_cases = sorted(set(train_df["case_id"]).intersection(set(test_df["case_id"])))
    if overlapping_cases:
        raise ValueError(
            f"Patient-level data leakage detected! {len(overlapping_cases)} case_id(s) "
            f"appear in both Train and Test (first 5: {overlapping_cases[:5]})."
        )

    total_rows = len(train_df) + len(test_df)
    print("=== Dataset Split Audit ===")
    print(f"Train rows : {len(train_df)} ({len(train_df) / total_rows:.1%})")
    print(f"Test rows  : {len(test_df)} ({len(test_df) / total_rows:.1%})")
    for cid in CLASS_IDS:
        n_train = int((train_df["label"] == cid).sum())
        n_test = int((test_df["label"] == cid).sum())
        print(f"  Class {cid} ({CLASS_NAMES[cid]:<20}): Train={n_train:>3} | Test={n_test:>3}")
    print("Patient leakage check: PASSED (0 overlapping case_ids)\n")

    return train_df, test_df


def build_classical_model_specs():
    """Define the Dummy baseline + 8 classical model pipelines and small-N CV grids."""
    
    return {
        "Dummy (Baseline)": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)),
            ]),
            "param_grid": {
                "classifier__strategy": ["most_frequent", "stratified"],
            },
        },
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]),
            "param_grid": {
                "scaler": [StandardScaler(), RobustScaler()],
                "classifier__C": [0.05, 0.2, 1.0, 5.0],
            },
        },
        "K-Nearest Neighbors": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier()),
            ]),
            "param_grid": {
                "scaler": [StandardScaler(), RobustScaler()],
                "classifier__n_neighbors": [3, 5, 7, 9, 11],
                "classifier__weights": ["uniform", "distance"],
            },
        },
        "RBF SVM": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]),
            "param_grid": {
                "scaler": [StandardScaler(), RobustScaler()],
                "classifier__C": [0.5, 2.0, 10.0],
                "classifier__gamma": ["scale", 0.05, 0.1],
            },
        },
        "Gaussian Naive Bayes": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", GaussianNB()),
            ]),
            "param_grid": {
                "scaler": [StandardScaler(), RobustScaler()],
                "classifier__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1],
            },
        },
        "Decision Tree": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]),
            "param_grid": {
                "classifier__max_depth": [2, 3, 4, 5, None],
                "classifier__min_samples_leaf": [2, 4, 6],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]),
            "param_grid": {
                "classifier__max_depth": [3, 5, None],
                "classifier__min_samples_leaf": [2, 4, 6],
                "classifier__max_features": ["sqrt", 0.5],
            },
        },
        "Extra Trees": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]),
            "param_grid": {
                "classifier__max_depth": [3, 5, None],
                "classifier__min_samples_leaf": [2, 4, 6],
                "classifier__max_features": ["sqrt", 0.5],
            },
        },
        "HistGradientBoosting": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]),
            "param_grid": {
                "classifier__max_depth": [2, 3],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_iter": [50, 100],
                "classifier__min_samples_leaf": [5, 10, 20],
            },
        },
    }   

def compute_diagnostic_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Compute 3x3 confusion matrix plus Accuracy, Sensitivity (Recall), Specificity, and F1."""

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    total_samples = cm.sum()

    per_class_rows = []
    for idx, cid in enumerate(CLASS_IDS):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(total_samples - tp - fn - fp)

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_denom = (2 * tp) + fp + fn
        f1 = (2 * tp / f1_denom) if f1_denom > 0 else 0.0

        per_class_rows.append({
            "class_id": cid,
            "class_name": CLASS_NAMES[cid],
            "support": tp + fn,
            "sensitivity_recall": sensitivity,
            "specificity": specificity,
            "f1_score": f1,
        })

    per_class_df = pd.DataFrame(per_class_rows)
    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_sensitivity": float(per_class_df["sensitivity_recall"].mean()),
        "macro_specificity": float(per_class_df["specificity"].mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "tumor_sensitivity": float(
            per_class_df.loc[per_class_df["class_id"] == 1, "sensitivity_recall"].iloc[0]
        ),
    }
    return cm, per_class_df, summary


def save_confusion_matrix_plot(cm: np.ndarray, model_name: str, save_path: Path):
    """Save a labeled 3x3 confusion matrix figure for report documentation."""
    
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    display_labels = [f"{cid}: {CLASS_NAMES[cid]}" for cid in CLASS_IDS]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Test Confusion Matrix — {model_name}")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

def run_phase4_benchmark():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_and_validate_splits(TRAIN_CSV_PATH, TEST_CSV_PATH)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["label"].astype(int).to_numpy()
    train_groups = train_df["case_id"].to_numpy()

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label"].astype(int).to_numpy()

    cv_splitter = StratifiedGroupKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    model_specs = build_classical_model_specs()

    comparison_records = []
    trained_pipelines = {}
    test_outputs = {}

    for model_name, spec in model_specs.items():
        grid_search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            cv=cv_splitter,
            scoring="f1_macro",
            refit=True,
            n_jobs=-1,
        )
        grid_search.fit(X_train, y_train, groups=train_groups)

        best_pipeline = grid_search.best_estimator_
        best_idx = grid_search.best_index_
        cv_f1_mean = float(grid_search.cv_results_["mean_test_score"][best_idx])
        cv_f1_std = float(grid_search.cv_results_["std_test_score"][best_idx])

        # Single held-out evaluation on the 30% test split
        y_test_pred = best_pipeline.predict(X_test)
        cm, per_class_df, test_summary = compute_diagnostic_metrics(y_test, y_test_pred)

        safe_filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("(", "")
            .replace(")", "")
        )
        save_confusion_matrix_plot(
            cm, model_name, OUTPUT_DIR / f"cm_{safe_filename}.png"
        )

        trained_pipelines[model_name] = best_pipeline
        test_outputs[model_name] = {
            "cm": cm,
            "per_class_df": per_class_df,
            "y_pred": y_test_pred,
            "best_params": {k: str(v) for k, v in grid_search.best_params_.items()},
        }
        comparison_records.append({
            "model": model_name,
            "cv_macro_f1_mean": cv_f1_mean,
            "cv_macro_f1_std": cv_f1_std,
            "test_accuracy": test_summary["accuracy"],
            "test_macro_sensitivity": test_summary["macro_sensitivity"],
            "test_macro_specificity": test_summary["macro_specificity"],
            "test_macro_f1": test_summary["macro_f1"],
            "test_tumor_sensitivity": test_summary["tumor_sensitivity"],
        })

    # Rank models strictly by 5-fold CV Macro F1 
    comparison_df = pd.DataFrame(comparison_records).sort_values(
        by=["cv_macro_f1_mean", "cv_macro_f1_std"],
        ascending=[False, True],
    ).reset_index(drop=True)

    comparison_df.to_csv(OUTPUT_DIR / "phase4_model_comparison.csv", index=False)

    print("=== 8-Model Classical Comparison (+ Dummy Baseline, Ranked by 5-Fold CV Macro F1) ===")
    print(comparison_df.round(4).to_string(index=False))

    # Select the highest-ranked real classifier 
    best_model_name = comparison_df.loc[
        comparison_df["model"] != "Dummy (Baseline)", "model"
    ].iloc[0]
    best_pipeline = trained_pipelines[best_model_name]
    best_details = test_outputs[best_model_name]

    print(f"\n=== Selected Best Model: {best_model_name} ===")
    print("Best Hyperparameters:", best_details["best_params"])
    print("\nPer-Class Test Diagnostics:")
    print(best_details["per_class_df"].round(4).to_string(index=False))
    print("\n3x3 Confusion Matrix (Rows=True [0,1,2], Cols=Pred [0,1,2]):")
    print(best_details["cm"])

    # Log misclassified test cases for error analysis
    misclassified_mask = y_test != best_details["y_pred"]
    misclassified = test_df.loc[misclassified_mask, ["case_id", "label"]].copy()
    misclassified["predicted_label"] = best_details["y_pred"][misclassified_mask]
    print(f"\nMisclassified Test Cases ({len(misclassified)} / {len(test_df)}):")
    if len(misclassified) > 0:
        print(misclassified.to_string(index=False))
    else:
        print("  None")

    # Export deployable pipeline + metadata for live prototype inference
    model_artifact_path = OUTPUT_DIR / "phase4_best_model.joblib"
    joblib.dump(best_pipeline, model_artifact_path)

    metadata = {
        "best_model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "best_params": best_details["best_params"],
    }
    with open(OUTPUT_DIR / "phase4_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved best pipeline to: {model_artifact_path.resolve()}")

run_phase4_benchmark()