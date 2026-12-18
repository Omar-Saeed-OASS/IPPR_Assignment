from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from kidney_pipeline_om import run_kidney_pipeline, extract_roi_features
from inference import load_classifier, predict_from_features, evaluate_classification_batch

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

clf_bundle = load_classifier()
test_df = pd.read_csv(BASE_DIR / "testing.csv")

test_ids = {
    0: set(test_df.query("label == 0")["case_id"]),
    1: set(test_df.query("label == 1")["case_id"]),
    2: set(test_df.query("label == 2")["case_id"]),
}

slices_img_dir = PROJECT_ROOT / "extracted_slices" / "images_png"
slices_mask_dir = PROJECT_ROOT / "extracted_slices" / "masks_png"
unk_img_dir = PROJECT_ROOT / "extracted_unknown_slices" / "images_png"

y_true, y_pred = [], []


def run_class_eval(title, true_label, paths, get_features_fn):
    hits, total = 0, 0
    print(f"\n=== {title} (label={true_label}) ===")
    for p in paths:
        cid = "_".join(p.name.split("_")[:2])
        feats = get_features_fn(p)
        pred = predict_from_features(feats, clf_bundle)

        y_true.append(true_label)
        y_pred.append(pred["label"])
        total += 1
        hits += int(pred["label"] == true_label)
        print(
            f"{cid} | pred={pred['label']} | "
            f"p{true_label}={pred['probabilities'][true_label]:.3f} | {pred['gate_status']}"
        )
    print(f"Live {title} Recall: {hits} / {total}")


healthy_paths = [
    p for p in sorted(slices_img_dir.glob("*_kidney_img.png"))
    if "_".join(p.name.split("_")[:2]) in test_ids[0]
]
run_class_eval(
    "Healthy Kidney",
    true_label=0,
    paths=healthy_paths,
    get_features_fn=lambda p: run_kidney_pipeline(p)["features"],
)


def extract_gt_tumor_features(img_path):
    mask_path = slices_mask_dir / img_path.name.replace("_img.png", "_mask.png")
    raw_ct = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw_ct is None or gt_mask is None:
        return None
    tumor_mask = (gt_mask == 2).astype(np.uint8) * 255
    return extract_roi_features(raw_ct, tumor_mask)


all_tumor_pngs = sorted(slices_img_dir.glob("*_tumor_img.png"))
tumor_paths = [
    p for p in all_tumor_pngs
    if "_".join(p.name.split("_")[:2]) in test_ids[1]
]

if not tumor_paths:
    tumor_paths = [
        p for p in all_tumor_pngs
        if "_".join(p.name.split("_")[:2]) in test_ids[0]
    ]

run_class_eval(
    "Renal Tumor",
    true_label=1,
    paths=tumor_paths,
    get_features_fn=extract_gt_tumor_features,
)


unknown_paths = [
    p for p in sorted(unk_img_dir.glob("*_unknown_img.png"))
    if "_".join(p.name.split("_")[:2]) in test_ids[2]
]
run_class_eval(
    "Unknown / Non-Kidney",
    true_label=2,
    paths=unknown_paths,
    get_features_fn=lambda p: run_kidney_pipeline(p)["features"],
)


if y_true:
    metrics = evaluate_classification_batch(y_true, y_pred)
    print("\n=== OVERALL LIVE 3-CLASS METRICS ===")
    print(f"Accuracy         : {metrics['accuracy']:.4f}")
    print(f"Macro Recall     : {metrics['macro_recall']:.4f}")
    print(f"Macro Specificity: {metrics['macro_specificity']:.4f}")
    print(f"Macro F1         : {metrics['macro_f1']:.4f}")
    print("\n3x3 Confusion Matrix (Rows=True [0,1,2], Cols=Pred [0,1,2]):")
    print(metrics["confusion_matrix"])