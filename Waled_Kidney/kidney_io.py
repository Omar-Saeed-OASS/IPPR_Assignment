"""Read a single slice or stream the existing split from a folder or ZIP."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
SPLITS = ("Training", "Testing")


def read_slice(source):
    """Read a 2D array or grayscale image, preserving the stored intensities."""
    if isinstance(source, (str, Path, BytesIO)):
        with Image.open(source) as im:
            source = np.array(im)
    array = np.asarray(source)
    if array.ndim != 2 or not array.size or array.dtype.kind not in "buif":
        raise ValueError("Expected one non-empty 2D grayscale slice.")
    if not np.isfinite(array).all():
        raise ValueError("Image values must be finite.")
    return array


def binary_mask(source, shape):
    mask = read_slice(source)
    if mask.shape != shape:
        raise ValueError(f"Expected a mask of shape {shape}, received {mask.shape}.")
    if not np.isin(mask, (0, 1, 255)).all():
        raise ValueError("Expected a binary mask (0/1 or 0/255).")
    return mask != 0


def kidney_reference(mask):
    """KiTS 1 denotes kidney. A binary 0/255 kidney mask is also accepted."""
    if np.isin(mask, (0, 255)).all():
        return mask != 0
    if not np.isin(mask, (0, 1, 2, 3)).all():
        raise ValueError("Expected KiTS labels 0, 1, 2, 3 or a binary kidney mask.")
    return mask == 1


def dataset_path(path=None):
    if path is not None:
        path = Path(path)
        if path.exists():
            return path
        raise FileNotFoundError(path)
    for parent in (ROOT / "data", ROOT):
        for name in ("Kidney_Dataset", "Kidney_Dataset.zip"):
            if (parent / name).exists():
                return parent / name
    raise FileNotFoundError(f"Place Kidney_Dataset.zip in {ROOT / 'data'} or pass --dataset.")


def iter_cases(dataset=None, *, split=None, case_id=None):
    """Yield (split, case_id, raw_ct, original_mask) without extracting any archive."""
    path = dataset_path(dataset)
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {SPLITS}.")
    splits = (split,) if split else SPLITS
    archive = ZipFile(path) if path.is_file() else None
    try:
        if archive:
            entries = set(archive.namelist())
            prefix = "Kidney_Dataset/" if any(n.startswith("Kidney_Dataset/") for n in entries) else ""

            def names(part):
                base = prefix + part + "/Images/"
                return sorted(n[len(base):] for n in entries if n.startswith(base)
                              and n.endswith(".png") and "/" not in n[len(base):])

            def load(name):
                if prefix + name not in entries:
                    raise FileNotFoundError(f"Missing {name} inside {path.name}.")
                return read_slice(BytesIO(archive.read(prefix + name)))
        else:
            root = path / "Kidney_Dataset" if (path / "Kidney_Dataset").is_dir() else path

            def names(part):
                return sorted(p.name for p in (root / part / "Images").glob("*.png"))

            def load(name):
                return read_slice(root / name)

        found = set()
        for part in splits:
            for filename in names(part):
                stem = Path(filename).stem
                if case_id is not None and stem != case_id:
                    continue
                if stem in found:
                    raise ValueError(f"Repeated patient ID across splits: {stem}")
                found.add(stem)
                yield (part, stem, load(f"{part}/Images/{filename}"),
                       load(f"{part}/Masks/{filename}"))
        if not found:
            raise FileNotFoundError(f"No matching case {case_id or ''} in {path}.")
    finally:
        if archive is not None:
            archive.close()
