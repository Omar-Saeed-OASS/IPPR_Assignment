"""Local paths for the kidney dataset and the three processing stages."""

from pathlib import Path
from shutil import make_archive
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
SPLITS = ("Training", "Testing")


def load_folder(name, scratch):
    """Use an existing folder or unpack one named archive for this run."""
    folders = [ROOT / "data", ROOT]
    if name != "Kidney_Dataset":
        folders.insert(0, OUTPUTS)
    for base in folders:
        folder = base / name
        if folder.is_dir():
            return folder
        path = base / (name + ".zip")
        if not path.is_file():
            copies = list(base.glob(name + "(*).zip"))
            if len(copies) > 1:
                raise ValueError(f"Rename the intended {name} archive to {path}")
            if not copies:
                continue
            path = copies[0]
        with ZipFile(path) as archive:
            members = [f for f in archive.namelist() if f.startswith(name + "/")]
            if not members:
                raise ValueError(f"{path.name} should contain {name}/")
            archive.extractall(scratch, members=members)
        return Path(scratch) / name
    if name == "Kidney_Dataset":
        raise FileNotFoundError(f"Place Kidney_Dataset.zip in {ROOT / 'data'}")
    raise FileNotFoundError(f"Run {name.split('_')[0].lower()}.py first or put {name}.zip in data/")


def read_png(path):
    with Image.open(path) as image:
        array = np.array(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a grayscale PNG at {path}")
    return array


def write_png(path, image):
    Image.fromarray(image).save(path)


def get_cases(dataset, *required):
    """Match files by case ID and retain the project's original split."""
    cases = {}
    for split, expected in zip(SPLITS, (35, 15)):
        images = sorted((dataset / split / "Images").glob("*.png"))
        names = {p.name for p in images}
        if len(names) != expected:
            raise ValueError(f"Expected {expected} images in {split}, found {len(names)}")
        for root, kind in [(dataset, "Masks"), *required]:
            folder = root / split / kind
            if names != {p.name for p in folder.glob("*.png")}:
                raise ValueError(f"Case IDs do not match the images in {folder}")
        cases[split] = images
        print(split, len(images))
    if {p.name for p in cases["Training"]} & {p.name for p in cases["Testing"]}:
        raise ValueError("Training and testing have overlapping case IDs.")
    return cases


def export_results(work):
    """Write a completed archive without deleting previous results on failure."""
    OUTPUTS.mkdir(exist_ok=True)
    output = OUTPUTS / (work.name + ".zip")
    temp = work.parent / output.name
    make_archive(str(temp.with_suffix("")), "zip", work.parent, work.name)
    temp.replace(output)
    print("Saved", output)
