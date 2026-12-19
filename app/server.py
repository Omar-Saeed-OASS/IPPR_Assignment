"""
Group prototype: automated abdominal CT kidney / tumour CAD pipeline (KiTS23, CT036-3-3-IPPR).

Self-hosted web app: this Flask server runs the members' Python pipelines and serves the HTML / CSS /
JavaScript front end in static/.

    python app/server.py          then open http://127.0.0.1:5000

API (JSON)
    GET  /api/meta       students (methods, test set, cases), fixed classifier evaluation
    POST /api/run        {case, student, slice}            one student's pipeline on a slice of their test set
    POST /api/combined   {case, slice, kidney, tumour}     all-organ overlay on a slice of the tumour
                                                           student's test set
"""

import sys
import traceback
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
from members import MEMBERS  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
app = Flask(__name__, static_folder=None)


# ---------------------------------------------------------------------------
# Pages and static files
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


@app.get("/favicon.ico")
def favicon():
    return "", 204          # no icon; answer quietly instead of a 404 on every page load


# ---------------------------------------------------------------------------
# Errors: always JSON, with the real status code
# ---------------------------------------------------------------------------
@app.errorhandler(HTTPException)
def on_http_error(exc):
    return jsonify({"error": exc.description}), exc.code


@app.errorhandler(Exception)
def on_error(exc):
    if isinstance(exc, (ValueError, KeyError)):          # bad request body or unknown case / student
        return jsonify({"error": f"Bad request: {exc}"}), 400
    traceback.print_exc()                                 # a real bug: keep the traceback in the console
    return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


def body(*keys):
    data = request.get_json(silent=True) or {}
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"missing field(s) {missing}")
    return data


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/meta")
def meta():
    return jsonify(core.json_safe({
        "slices": [{"key": k, "label": v} for k, v in core.SLICES.items()],
        "students": [core.member_info(m) for m in MEMBERS.values()],
        "classifier": core.classifier_report(),
    }))


@app.post("/api/run")
def run():
    data = body("case", "student", "slice")
    case, kind, key = data["case"], data["slice"], data["student"]
    core.check_request(MEMBERS[key].DATASET if key in MEMBERS else "", case, kind, key)
    m = MEMBERS[key]
    r = core.run_member(key, m.DATASET, case, kind)
    base = core.display_image(m.DATASET, case, kind)
    gt = r["gt"]

    def overlay(mask):
        return core.png(core.overlay(base, [(mask, gt)])) if mask is not None else None

    out = {
        "student": core.member_info(m), "case": case, "slice": kind,
        "error": r["error"], "seconds": r["seconds"], "has_gt": gt is not None,
        "images": {
            "original": core.png(base),
            "best": core.png(r["best"]),
            "second": core.png(r["second"]),
            "gt": core.png(gt) if gt is not None else None,
            "overlay_best": overlay(r["best"]),
            "overlay_second": overlay(r["second"]),
        },
        "metrics": {"best": r["metrics_best"], "second": r["metrics_second"]},
        "features": r["features"],
        "classification": None,
    }
    if r["error"] is None:
        out["classification"] = {**core.classify(r["features"]), "true_label": m.TRUE_LABEL,
                                 "true_name": core.classifier()["class_names"][m.TRUE_LABEL]}
    return jsonify(core.json_safe(out))


@app.post("/api/combined")
def combined():
    """All organs in one view: a kidney student's and a tumour student's best masks on the same slice."""
    data = body("case", "slice", "kidney", "tumour")
    case, kind = data["case"], data["slice"]
    if data["tumour"] not in MEMBERS:
        raise ValueError(f"Unknown student {data['tumour']!r}")
    dataset = MEMBERS[data["tumour"]].DATASET          # the slice comes from the tumour student's test set
    pairs, rows = [], []
    for organ in ("kidney", "tumour"):
        key = data[organ]
        core.check_request(dataset, case, kind, key)
        m = MEMBERS[key]
        if m.ORGAN != organ:
            raise ValueError(f"{m.NAME} works on the {m.ORGAN}, not the {organ}")
        r = core.run_member(key, dataset, case, kind)
        pairs.append((r["best"], r["gt"]))
        rows.append({"organ": organ, "student": m.NAME, "algorithm": m.BEST, "error": r["error"],
                     **(r["metrics_best"] or {})})
    image = core.overlay(core.display_image(dataset, case, kind), pairs)
    return jsonify(core.json_safe({"image": core.png(image), "rows": rows}))


if __name__ == "__main__":
    print("Loading the classifier and member pipelines...")
    core.classifier_report()
    print("Open http://127.0.0.1:5000  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
