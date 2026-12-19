"""
Shared prototype logic, done once for every member: loading the test slices, building the ground truth,
mask validation (Dice, IoU, precision, recall), contour overlays and the group classifier.

Test sets (each member module names its set in DATASET; built by prepare_data.py)
    data/<set>/images/<case>_{kidney,tumor}_img.png   slice image (16-bit from reading.py, or Omar's 8-bit)
    data/<set>/masks/<case>_{kidney,tumor}_mask.png   labels 0 background, 1 kidney, 2 tumour, 3 cyst
    data/<set>/spacing.csv                            pixel spacing (mm) from each case's NIfTI header (optional)
    sets: shared (cases 440-449: Remy), aslam (Aslam's test patients), omar (cases 50-59),
          waled (Waled's own 15 test slices, kidney only)
"""

import base64
import csv
import json
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from members import MEMBERS, MemberError

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR / "data"
SLICES = {"kidney": "Kidney slice (largest kidney area)", "tumor": "Tumour slice (largest tumour area)"}
ORGAN_SLICE = {"kidney": "kidney", "tumour": "tumor"}

RED, GREEN = (255, 0, 0), (0, 255, 0)          # RGB: predicted contour red, ground truth green
CONTOUR_PX = 2

_lock = threading.Lock()      # pipelines run one at a time (CPU bound; keeps the cache consistent)
_cache = {}                   # (member, set, case, slice) -> run result


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def dataset_cases(dataset):
    """Cases of a test set = every case with at least one slice image on disk."""
    folder = DATA / dataset / "images"
    return sorted({p.name[:10] for p in folder.glob("case_*_img.png")}) if folder.is_dir() else []


def dataset_slices(dataset, case):
    return [k for k in SLICES if (DATA / dataset / "images" / f"{case}_{k}_img.png").exists()]


def check_request(dataset, case, kind, member=None):
    if member is not None and member not in MEMBERS:
        raise ValueError(f"Unknown student {member!r}")
    if case not in dataset_cases(dataset):
        raise ValueError(f"Unknown case {case!r}")
    if kind not in SLICES:
        raise ValueError(f"Unknown slice {kind!r}")
    if kind not in dataset_slices(dataset, case):
        other = dataset_slices(dataset, case)
        raise ValueError(f"{case} has no separate {SLICES[kind].split(' (')[0].lower()}"
                         + (f"; use the {other[0]} slice" if other else ""))


@lru_cache(maxsize=None)
def load_slice(dataset, case, kind):
    raw = cv2.imread(str(DATA / dataset / "images" / f"{case}_{kind}_img.png"), cv2.IMREAD_UNCHANGED)
    labels = cv2.imread(str(DATA / dataset / "masks" / f"{case}_{kind}_mask.png"), cv2.IMREAD_UNCHANGED)
    if raw is None or labels is None:
        raise FileNotFoundError(f"Missing slice files for {case} ({kind}) in data/{dataset}")
    return raw, labels


@lru_cache(maxsize=None)
def pixel_spacing(dataset):
    """{case: pixel mm}; empty for a set without spacing.csv (Waled's PNG set has no NIfTI header)."""
    path = DATA / dataset / "spacing.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["case_id"]: float(r["pixel_mm"]) for r in csv.DictReader(f)}


@lru_cache(maxsize=None)
def display_image(dataset, case, kind):
    """The original slice for display only: a linear stretch between the P1 and P99 of the body pixels
    (Otsu body mask), so soft tissue is visible. No pipeline uses this image."""
    raw, _ = load_slice(dataset, case, kind)
    f = raw.astype(np.float64)
    valid = f > f.min()
    scaled = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t, _ = cv2.threshold(scaled[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    body = valid & (scaled > t)
    lo, hi = np.percentile(f[body if body.any() else valid], (1, 99))
    return np.round((np.clip(f, lo, hi) - lo) / max(hi - lo, 1e-9) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Metrics and images
# ---------------------------------------------------------------------------
def mask_metrics(pred, gt):
    """Dice = 2|A∩B| / (|A|+|B|), IoU = |A∩B| / |A∪B|, precision = |A∩B| / |A|, recall = |A∩B| / |B|."""
    if pred is None or gt is None or not gt.any():
        return None
    tp = int((pred & gt).sum())
    fp, fn = int((pred & ~gt).sum()), int((~pred & gt).sum())
    return {"dice": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "pred_px": int(pred.sum()), "gt_px": int(gt.sum())}


def draw_contours(rgb, mask, colour):
    if mask is not None and mask.any():
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, colour, CONTOUR_PX, cv2.LINE_AA)
    return rgb


def overlay(base, pairs):
    """pairs: [(pred, gt), ...]; ground truth in green first, prediction in red on top."""
    rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    for _, gt in pairs:
        draw_contours(rgb, gt, GREEN)
    for pred, _ in pairs:
        draw_contours(rgb, pred, RED)
    return rgb


def png(img):
    """Encode a grey, boolean or RGB image as a PNG data URI."""
    if img is None:
        return None
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# ---------------------------------------------------------------------------
# Running a member
# ---------------------------------------------------------------------------
def run_member(member, dataset, case, kind):
    """Run one member's frozen pipeline on one slice (cached). Returns masks, ground truth and metrics."""
    key = (member, dataset, case, kind)
    with _lock:
        if key in _cache:
            return _cache[key]
        m = MEMBERS[member]
        raw, labels = load_slice(dataset, case, kind)
        gt = m.ground_truth(labels)
        gt = gt if gt.any() else None
        t0 = time.perf_counter()
        try:
            out = m.run(raw, gt, pixel_spacing(dataset).get(case))
            error = None
        except MemberError as exc:
            out, error = {"enhanced": None, "best": None, "second": None, "features": None}, str(exc)
        result = {**out, "gt": gt, "error": error, "seconds": time.perf_counter() - t0,
                  "metrics_best": mask_metrics(out["best"], gt),
                  "metrics_second": mask_metrics(out["second"], gt)}
        _cache[key] = result
        return result


def member_info(m):
    return {"key": m.KEY, "name": m.NAME, "organ": m.ORGAN, "true_label": m.TRUE_LABEL,
            "phase1": m.PHASE1, "best": m.BEST, "second": m.SECOND, "gt_rule": m.GT_RULE,
            "note": m.NOTE, "default_slice": ORGAN_SLICE[m.ORGAN], "dataset": m.DATASET,
            "dataset_note": m.DATASET_NOTE,
            "cases": [{"case": c, "slices": dataset_slices(m.DATASET, c)} for c in dataset_cases(m.DATASET)]}


# ---------------------------------------------------------------------------
# Classifier (Omar code/inference.py, model trained offline by Omar code/classifier_training.py)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def classifier():
    from inference import load_classifier
    return load_classifier()


def classify(features):
    from inference import predict_from_features
    bundle = classifier()
    pred = predict_from_features(features, bundle)
    return {"label": int(pred["label"]), "class_name": pred["class_name"],
            "confidence": float(pred["confidence"]), "gate": pred["gate_status"],
            "probabilities": [{"label": int(k), "class_name": bundle["class_names"][int(k)], "p": float(v)}
                              for k, v in sorted(pred["probabilities"].items())]}


@lru_cache(maxsize=None)
def classifier_report():
    """Fixed offline evaluation of the saved model: held-out 30 % test split (testing.csv) and the
    5-fold CV model comparison written by classifier_training.py. Nothing is trained here."""
    from inference import DEFAULT_ARTIFACTS_DIR, evaluate_classification_batch
    bundle = classifier()
    folder = Path(DEFAULT_ARTIFACTS_DIR)               # Omar code/classification_outputs
    test = pd.read_csv(folder.parent / "testing.csv")
    y_pred = bundle["model"].predict(test[bundle["feature_columns"]])
    ev = evaluate_classification_batch(test["label"].to_numpy(), y_pred)
    comparison = pd.read_csv(folder / "phase4_model_comparison.csv")
    train = pd.read_csv(folder.parent / "training.csv")
    meta_params = json.loads((folder / "phase4_metadata.json").read_text())["best_params"]
    return {
        "model_name": bundle["model_name"], "params": meta_params,
        "class_names": {int(k): v for k, v in bundle["class_names"].items()},
        "n_train": int(len(train)), "n_test": int(len(test)),
        "accuracy": ev["accuracy"], "macro_recall": ev["macro_recall"],
        "macro_specificity": ev["macro_specificity"], "macro_f1": ev["macro_f1"],
        "confusion_matrix": ev["confusion_matrix"].tolist(),
        "per_class": ev["per_class_df"].to_dict(orient="records"),
        "comparison": comparison.to_dict(orient="records"),
    }


def json_safe(obj):
    """numpy scalars -> Python numbers, NaN -> None (for jsonify)."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    return obj
