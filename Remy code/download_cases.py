"""Download only a range of KiTS23 cases (imaging + segmentation).

NOTE: KiTS23 case IDs are 00000-00299 and 00400-00588. IDs 00300-00399 do NOT exist (that range was
the hidden KiTS21 test set), so the case block used is 400-439 (40 cases).
"""
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
CASE_START = 400
CASE_END = 449            # inclusive -> 400-439 train + 440-449 Phase 3 test
WORKERS = 4               # parallel downloads

# CT scans are hosted on Hugging Face (same source the official kits23 downloader uses)
IMAGING_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/{case_id}.nii.gz"
# Segmentation masks live in the official GitHub repo
SEG_URL = "https://github.com/neheller/kits23/raw/main/dataset/{case_id}/segmentation.nii.gz"


def download(url, dest):
    if dest.exists():
        return
    tmp = dest.parent / f".partial.{dest.name}"
    try:
        urllib.request.urlretrieve(url, str(tmp))
        # Sanity check: a real .nii.gz starts with the gzip magic bytes
        with open(tmp, "rb") as f:
            if f.read(2) != b"\x1f\x8b":
                raise ValueError(f"Downloaded file is not gzip data: {url}")
        shutil.move(str(tmp), str(dest))
    finally:
        if tmp.exists():
            tmp.unlink()


def download_case(num):
    case_id = f"case_{num:05d}"
    case_dir = DATASET_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    download(SEG_URL.format(case_id=case_id), case_dir / "segmentation.nii.gz")
    download(IMAGING_URL.format(case_id=case_id), case_dir / "imaging.nii.gz")
    return case_id


if __name__ == "__main__":
    failed = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(download_case, n): n for n in range(CASE_START, CASE_END + 1)}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading cases"):
            try:
                fut.result()
            except Exception as e:
                failed.append(futures[fut])
                print(f"\nFailed case_{futures[fut]:05d}: {e}")

    print(f"\nDone. Files are in {DATASET_DIR}")
    if failed:
        print(f"Failed cases (re-run the script to retry): {sorted(failed)}")
