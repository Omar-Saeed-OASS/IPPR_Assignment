"""Contour views for registered predictions on one original CT slice. All images are RGB."""

from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .kidney_io import binary_mask, read_slice
else:
    from kidney_io import binary_mask, read_slice


RED = (255, 0, 0)
GREEN = (0, 255, 0)
COMBINED = "All organs"


def _display_rgb(raw_ct):
    """Use only linear grey-level scaling for the display. Never alter the CT array."""
    raw = read_slice(raw_ct)
    if raw.dtype == np.uint8:
        gray = raw
    else:
        gray = cv2.normalize(raw.astype(np.float64), None, 0, 255,
                             cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _boundaries(mask, *, inside):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    lines = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(lines, contours, -1, 1, 2, lineType=cv2.LINE_8)
    # Draw red just inside the prediction. Green remains visible on shared edges.
    return (lines.astype(bool) & mask) if inside else lines.astype(bool)


def make_overlays(raw_ct, predictions, references=None):
    """Return a separate view per organ plus 'All organs'.

    Supply mappings such as {"Kidney": kidney_pred, "Tumor": tumor_pred} and
    the corresponding reference masks. All masks must be binary and on the
    same slice and pixel grid. Omit references for an unlabelled slice.
    """
    if not predictions or COMBINED in predictions:
        raise ValueError("Provide at least one named prediction. 'All organs' is reserved.")
    if references is not None and set(predictions) != set(references):
        raise ValueError("Prediction and reference names must match.")
    base = _display_rgb(raw_ct)
    shape = base.shape[:2]
    red_all = np.zeros(shape, bool)
    green_all = np.zeros(shape, bool)
    views = {}

    def paint(red, green):
        rgb = base.copy()
        rgb[green] = GREEN
        rgb[red] = RED
        return rgb

    for organ, mask in predictions.items():
        red = _boundaries(binary_mask(mask, shape), inside=True)
        green = np.zeros(shape, bool)
        if references is not None:
            green = _boundaries(binary_mask(references[organ], shape), inside=False)
        views[organ] = paint(red, green)
        # Combine boundaries, not regions, so touching organs retain their borders.
        red_all |= red
        green_all |= green
    views[COMBINED] = paint(red_all, green_all)
    return views


def _by_image_side(mask):
    """Assign whole connected regions by centroid, without cutting a contour in half."""
    count, labels, _, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    left = np.zeros(count, dtype=bool)
    left[1:] = centroids[1:, 0] < mask.shape[1] / 2
    left_mask = left[labels]
    return {"Kidney (image left)": left_mask, "Kidney (image right)": mask & ~left_mask}


def kidney_views(result, tumor_mask=None):
    """Display both kidney sides, or the kidney and a team-provided tumour prediction."""
    gt = result.kidney_gt
    if tumor_mask is None:
        predictions = _by_image_side(result.pipeline_mask)
        refs = None if gt is None else _by_image_side(gt)
    else:
        predictions = {"Kidney": result.pipeline_mask, "Tumor": tumor_mask}
        refs = None if gt is None else {"Kidney": gt, "Tumor": result.original_mask == 2}
    return make_overlays(result.raw_ct, predictions, refs)


def save_figure(views, case_id, kidney_dice, output):
    """Save a labelled comparison. The underlying RGB arrays are also available directly."""
    from matplotlib.figure import Figure

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    n = len(views)
    width = max(1100, 530 * n + 20)
    panel = (width - 20) / n
    height = panel + 125
    fig = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor="#10171f")
    fig.text(24 / width, 1 - 32 / height, str(case_id), color="#f1f6fa",
             fontsize=17, weight="bold", va="center")
    score = "No reference" if kidney_dice is None else f"Kidney Dice  {kidney_dice:.2%}"
    fig.text(1 - 24 / width, 1 - 32 / height, score, fontsize=14,
             va="center", ha="right", color="#f1f6fa")
    legend = [("Prediction", "#ff3939")]
    if kidney_dice is not None:
        legend.append(("Ground truth", "#20ed5c"))
    for j, (name, color) in enumerate(legend):
        x = 0.5 + (j - len(legend)/2) * 176 / width
        fig.text(x, 1 - 32 / height, "━━", color=color, fontsize=15, va="center")
        fig.text(x + 43 / width, 1 - 32 / height, name, color="#f1f6fa", fontsize=12, va="center")
    for i, (name, rgb) in enumerate(views.items()):
        ax = fig.add_axes([(18 + i * panel) / width, 20 / height,
                           (panel - 16) / width, (panel - 16) / height])
        ax.imshow(rgb, interpolation="nearest")
        ax.set_axis_off()
        title = "Both kidneys" if name == COMBINED and "Kidney (image left)" in views else name
        ax.set_title(title, fontsize=13, color="#cddce9", pad=11)
    fig.savefig(output, facecolor=fig.get_facecolor(), dpi=100)
    fig.clear()
    return output
