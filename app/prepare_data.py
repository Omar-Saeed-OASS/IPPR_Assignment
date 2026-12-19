"""
Build the test slices the prototype shows for each member (run once; downloads the KiTS23 cases first).

    python app/prepare_data.py

Test sets (app/data/<set>/images, masks, spacing.csv)
    shared  cases 440-449  Remy and Waled   16-bit slices from Remy code/reading.py (already in the repo)
    aslam   Aslam's own test patients 509, 510, 529, 533, 543, 545, 558, 575, 576, 583
            -> tumour slice: one per patient from his test set (aslam_tumour/splits/run8_slices.csv),
               the largest-tumour slice of each patient, i.e. the slice his features file uses;
               kidney slice: largest kidney area. Saved as in Remy code/reading.py: 16-bit,
               min-max rescaled, no HU window
    omar    cases 50-59 -> extracted with Omar code/extract_slices.py (Omar's own HU-free 8-bit slices)
    waled   Waled's own test split, copied from Waled_Kidney/Kidney_Dataset/Testing (15 kidney slices,
            16-bit). That folder is git-ignored, so it has to be on this machine; no spacing.csv

The CT volumes are downloaded into Remy code/dataset/ (git-ignored) with Remy code/download_cases.py.
"""

import csv
import shutil
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

APP = Path(__file__).resolve().parent
REPO = APP.parent
REMY = REPO / "Remy code"
DATASET = REMY / "dataset"
DATA = APP / "data"

ASLAM_CASES = [509, 510, 529, 533, 543, 545, 558, 575, 576, 583]
ASLAM_SPLIT = REPO / "aslam_tumour" / "splits" / "run8_slices.csv"   # Aslam's slice list (test rows used)
OMAR_CASES = list(range(50, 60))
WALED_TEST = REPO / "Waled_Kidney" / "Kidney_Dataset" / "Testing"   # Waled's own split (git-ignored)

sys.path.insert(0, str(REMY))
sys.path.insert(0, str(REPO / "Omar code"))
import download_cases          # noqa: E402  Remy code/download_cases.py
import reading                 # noqa: E402  Remy code/reading.py
from extract_slices import extract as omar_extract   # noqa: E402  Omar code/extract_slices.py


def case_id(n):
    return f"case_{n:05d}"


def download(nums):
    for n in nums:
        print(f"download {case_id(n)} ...", flush=True)
        download_cases.download_case(n)          # skips files that are already there


def write_spacing(out, nums):
    rows = []
    for n in nums:
        zooms = nib.load(DATASET / case_id(n) / "segmentation.nii.gz").header.get_zooms()
        rows.append({"case_id": case_id(n), "slice_mm": round(float(zooms[0]), 4),
                     "pixel_mm": round(float(zooms[1]), 6)})
    with open(out / "spacing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def aslam_tumour_slices():
    """{case number: slice index} for Aslam's test patients: the largest-tumour slice of each patient
    among his test slices (the same slice his Phase 3 features file uses, one image per patient)."""
    best = {}
    with open(ASLAM_SPLIT, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            n, z, area = int(r["case"][5:10]), int(r["stem"].rsplit("_s", 1)[1]), float(r["tumour_mm2"])
            if n not in best or area > best[n][1]:
                best[n] = (z, area)
    return {n: z for n, (z, _) in best.items()}


def extract_like_reading(nums, out, tumour_z=None):
    """Largest-kidney and largest-tumour slice of each case, saved as in Remy code/reading.py.
    tumour_z: optional {case number: slice index} that sets the tumour slice instead (Aslam's set)."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for n in nums:
        cid = case_id(n)
        ct = nib.load(DATASET / cid / "imaging.nii.gz")
        mask = np.asarray(nib.load(DATASET / cid / "segmentation.nii.gz").dataobj).astype(np.uint8)
        for kind, label in (("kidney", 1), ("tumor", 2)):
            counts = np.sum(mask == label, axis=(1, 2))
            if counts.max() == 0:
                continue
            z = int(np.argmax(counts))
            if kind == "tumor" and tumour_z is not None:
                z = tumour_z[n]
            cv2.imwrite(str(out / "images" / f"{cid}_{kind}_img.png"), reading.to_uint16(np.asarray(ct.dataobj[z])))
            cv2.imwrite(str(out / "masks" / f"{cid}_{kind}_mask.png"), mask[z])
        print(f"extracted {cid}", flush=True)


def copy_waled(out):
    """Waled's own test split (Waled_Kidney/Kidney_Dataset/Testing, 15 kidney slices, 16-bit, KiTS labels;
    git-ignored, so it must be on this machine). Copied as kidney slices; the PNGs carry no pixel spacing."""
    src = WALED_TEST
    if not (src / "Images").is_dir():
        print(f"skip Waled: {src} not found (his dataset is not in git; copy Kidney_Dataset there)")
        return
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for img in sorted((src / "Images").glob("case_*.png")):
        cid = img.stem
        shutil.copyfile(img, out / "images" / f"{cid}_kidney_img.png")
        shutil.copyfile(src / "Masks" / img.name, out / "masks" / f"{cid}_kidney_mask.png")
    print(f"copied Waled's test set -> {out}", flush=True)


def extract_omar(nums, out):
    """Omar's own extraction; its folder names (images_png, masks_png) are renamed to the app layout."""
    tmp = out / "_omar"
    omar_extract(DATASET, tmp, cases={case_id(n) for n in nums})
    for src, dst in (("images_png", "images"), ("masks_png", "masks")):
        (out / dst).mkdir(parents=True, exist_ok=True)
        for f in (tmp / src).glob("*.png"):
            f.replace(out / dst / f.name)
        (tmp / src).rmdir()
    tmp.rmdir()


if __name__ == "__main__":
    download(ASLAM_CASES + OMAR_CASES)
    extract_like_reading(ASLAM_CASES, DATA / "aslam", tumour_z=aslam_tumour_slices())
    write_spacing(DATA / "aslam", ASLAM_CASES)
    extract_omar(OMAR_CASES, DATA / "omar")
    write_spacing(DATA / "omar", OMAR_CASES)
    copy_waled(DATA / "waled")
    print("Done:", ", ".join(str(DATA / s) for s in ("aslam", "omar", "waled")))
