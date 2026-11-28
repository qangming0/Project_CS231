from __future__ import annotations
import argparse
import json
import time
from threadpoolctl import threadpool_limits
from pathlib import Path
import joblib
import numpy as np
from .common import load_config
from .leakage import require_review, manifest_digest


def load_selected(config_path="configs/vlr40.yaml"):
    cfg = load_config(config_path)
    folder = Path(cfg["artifact_dir"])
    require_review(cfg)
    selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    name = selection["selected_experiment"]
    model_path = folder / f"{name}.joblib"
    if selection.get("smoke", True):
        raise ValueError("Smoke selection cannot serve as final logo model")
    if selection.get("manifest_sha256") != manifest_digest(Path(cfg["processed_dir"]) / "manifest.csv"):
        raise ValueError("Selected model has stale dataset identity")
    if selection.get("model_sha256") and selection["model_sha256"] != manifest_digest(model_path):
        raise ValueError("Selected model bytes changed after validation selection")
    artifact = joblib.load(model_path)
    if artifact.get("smoke", True) or artifact.get("manifest_sha256") != selection["manifest_sha256"]:
        raise ValueError("Model identity or final/smoke status disagrees with selection")
    return artifact


def predict_image(artifact, image, top_k=3):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        result = _predict_image(artifact, image, top_k)
    display_labels = {"Huyndai": "Hyundai", **artifact.get("config", {}).get("display_labels", {})}
    result["display_prediction"] = display_labels.get(result["prediction"], result["prediction"])
    for row in result["top"]:
        row["display_brand"] = display_labels.get(row["brand"], row["brand"])
    result["inference_ms"] = 1000 * (time.perf_counter() - started)
    return result


def _predict_image(artifact, image, top_k):
    features = artifact["extractor"].transform([image])
    model = artifact["model"]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)[0]
        score_type = "probability (uncalibrated)"
    elif hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(features))
        if decision.ndim == 1:
            decision = np.column_stack([-decision, decision])
        scores = decision[0]
        score_type = "decision score (not probability)"
    else:
        return {"prediction": str(model.predict(features)[0]), "top": [], "score_type": "none"}
    classes = model.classes_
    order = np.argsort(scores)[::-1][:top_k]
    return {"prediction": str(model.predict(features)[0]), "score_type": score_type,
            "top": [{"brand": str(classes[i]), "score": float(scores[i])} for i in order]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--config", default="configs/vlr40.yaml")
    args = ap.parse_args()
    artifact = load_selected(args.config)
    print(json.dumps(predict_image(artifact, args.image), indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
