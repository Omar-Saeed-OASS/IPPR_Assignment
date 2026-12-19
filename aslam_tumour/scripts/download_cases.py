"""
download_cases.py
Download only the KiTS23 cases you need (instead of all 489).

For each case it fetches:
  - imaging.nii.gz       from the official KiTS Hugging Face host (the same place kits23_download_data uses)
  - segmentation.nii.gz  from the official kits23 GitHub repo

Files that already exist are skipped, so you can stop with Ctrl+C and run it again later.

Usage (from tumour_cad; the main run's 50 patients):
    python -m scripts.download_cases --cases-file splits\\run8_slices.csv
"""
import argparse
import sys
import urllib.request
from pathlib import Path

from ippr import paths
from ippr.ct_utils import case_id

IMAGING_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/{cid}.nii.gz"
SEG_URL = "https://raw.githubusercontent.com/neheller/kits23/main/dataset/{cid}/segmentation.nii.gz"


def fetch(url, dest: Path, attempts=5):
    """Download with retries: connections to the scan host sometimes drop part-way (cases 45, 52, 59)."""
    for i in range(1, attempts + 1):
        try:
            return _fetch_once(url, dest)
        except KeyboardInterrupt:
            raise
        except Exception as e:                       # incomplete read, timeout, reset connection
            print(f"\n  attempt {i}/{attempts} failed: {e}")
            if i == attempts:
                raise


def _fetch_once(url, dest: Path):
    """Download url to dest via a temporary .partial file, so a cancelled download never looks complete."""
    if dest.exists():
        print(f"  already have {dest.name}")
        return
    tmp = dest.with_name(dest.name + ".partial")

    def progress(blocks, block_size, total):
        if total > 0:
            pct = min(100, blocks * block_size * 100 // total)
            sys.stdout.write(f"\r  {dest.name}: {pct:3d}% of {total / 1e6:.1f} MB")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=progress)
        tmp.replace(dest)
        print()
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, help="first case number, e.g. 40")
    p.add_argument("--last", type=int, help="last case number (inclusive), e.g. 59")
    p.add_argument("--cases-file", help="CSV with a case_num or a case (case_00XXX) column; downloads those cases")
    p.add_argument("--out", default=str(paths.DATASET), help="dataset folder")
    p.add_argument("--seg-only", action="store_true", help="only download the small mask files")
    a = p.parse_args()

    if a.cases_file:
        import pandas as pd
        df = pd.read_csv(a.cases_file)
        col = df.case_num if "case_num" in df else df.case.str.slice(5, 10)
        numbers = sorted(set(col.astype(int)))
    elif a.first is not None and a.last is not None:
        numbers = list(range(a.first, a.last + 1))
    else:
        p.error("give --cases-file, or --first and --last")

    for k, n in enumerate(numbers, 1):
        print(f"[{k}/{len(numbers)}] ", end="")
        cid = case_id(n)
        folder = Path(a.out) / cid
        folder.mkdir(parents=True, exist_ok=True)
        print(cid)
        fetch(SEG_URL.format(cid=cid), folder / "segmentation.nii.gz")
        if not a.seg_only:
            fetch(IMAGING_URL.format(cid=cid), folder / "imaging.nii.gz")


if __name__ == "__main__":
    main()
