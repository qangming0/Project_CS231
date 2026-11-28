from __future__ import annotations
import argparse
import time
import platform
import importlib.metadata
from threadpoolctl import threadpool_limits
from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from .features import ImageFeatures
from .cache import cached_features
from .leakage import validate_manifest, manifest_digest, require_review
from .common import load_config, dump_json, seed_everything


def models(seed):
    return {
        "knn": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7], "clf__weights": ["uniform", "distance"]}),
        "logreg": (LogisticRegression(max_iter=2000, random_state=seed), {"clf__C": [0.1, 1, 10]}),
        "svm": (LinearSVC(max_iter=5000, random_state=seed), {"clf__C": [0.1, 1, 10]}),
        "sgd": (SGDClassifier(loss="hinge", max_iter=3000, random_state=seed), {"clf__alpha": [1e-4, 1e-3, 1e-2]}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--experiment", help="Run a single experiment by name")
    ap.add_argument("--smoke", action="store_true", help="Small diagnostic only; isolated outputs and no final selection")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    manifest = pd.read_csv(Path(cfg["processed_dir"]) / "manifest.csv")
    validate_manifest(manifest)
    if not args.smoke:
        require_review(cfg)
        # Detect source edits even when the manifest bytes are unchanged.
        import hashlib
        for row in manifest.itertuples(index=False):
            if hashlib.sha256(Path(row.path).read_bytes()).hexdigest() != row.sha256:
                raise ValueError(f"Image changed since manifest verification: {row.path}")
    tr, va = (manifest[manifest.split == s] for s in ("train", "val"))
    if tr.empty or va.empty:
        raise ValueError("Train/validation data missing; run prepare first")
    if args.smoke:
        tr = tr.groupby("label", group_keys=False).sample(n=min(8, int(tr.label.value_counts().min())), random_state=cfg["seed"])
        va = va.groupby("label", group_keys=False).sample(n=min(3, int(va.label.value_counts().min())), random_state=cfg["seed"])
    features_cfg = cfg["features"]
    model_options = models(cfg["seed"])
    experiments = cfg["training"]["experiments"]
    if args.experiment:
        experiments = [x for x in experiments if x["name"] == args.experiment]
        if not experiments:
            raise ValueError("Experiment name not found in config")
    artifact_dir = Path(cfg["artifact_dir"])
    if args.smoke:
        artifact_dir = artifact_dir / "smoke"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke and (artifact_dir / "heldout_evaluation.json").exists():
        raise ValueError("Final test already started; training/selection is frozen")
    cache = {}
    outcomes = []
    for exp in experiments:
        started = time.perf_counter()
        name, kind, model_kind = exp["name"], exp["feature"], exp["model"]
        print(f"\nRunning {name} ({kind} + {model_kind})", flush=True)
        if kind not in cache:
            extractor = ImageFeatures(kind=kind, image_size=cfg["image_size"], **features_cfg)
            cache[kind] = (extractor, cached_features(extractor.fit(tr.path), tr, artifact_dir / "feature_cache"), cached_features(extractor, va, artifact_dir / "feature_cache"))
        extractor, X_train, X_val = cache[kind]
        estimator, grid = model_options[model_kind]
        if model_kind == "svm" and cfg["training"].get("linear_svm_backend") == "svc":
            estimator = SVC(kernel="linear", cache_size=256, random_state=cfg["seed"])
        grid = exp.get("param_grid", grid)
        if args.smoke:
            grid = {key: values[:1] for key, values in grid.items()}
        pipeline = Pipeline([("scale", StandardScaler()), ("clf", clone(estimator))])
        cv_class = StratifiedGroupKFold if "group_id" in tr.columns else StratifiedKFold
        cv = cv_class(n_splits=cfg["training"]["cv_folds"], shuffle=True, random_state=cfg["seed"])
        groups = tr.group_id if "group_id" in tr.columns else None
        gs = GridSearchCV(pipeline, grid, scoring=cfg["training"]["scoring"], cv=cv,
                          n_jobs=max(1, min(2, cfg["training"]["n_jobs"])), pre_dispatch=2, verbose=2, refit=True, error_score="raise")
        with threadpool_limits(limits=1):
            gs.fit(X_train, tr.label, groups=groups)
        pred = gs.predict(X_val)
        row = {"experiment": name, "feature": kind, "model": model_kind,
               "cv_macro_f1": float(gs.best_score_),
               "val_macro_f1": float(f1_score(va.label, pred, average="macro", zero_division=0)),
               "val_accuracy": float(accuracy_score(va.label, pred)), "best_params": str(gs.best_params_),
               "runtime_seconds": time.perf_counter() - started,
               "train_images": len(tr), "val_images": len(va), "feature_dimensions": X_train.shape[1], "cv_strategy": cv_class.__name__, "estimator": type(estimator).__name__,
               "manifest_sha256": manifest_digest(Path(cfg["processed_dir"]) / "manifest.csv"),
               "smoke": args.smoke}
        outcomes.append(row)
        pd.DataFrame(gs.cv_results_).to_csv(artifact_dir / f"{name}_cv.csv", index=False)
        joblib.dump({"extractor": extractor, "model": gs.best_estimator_, "name": name,
                     "classes": sorted(manifest.label.unique()),
                     "manifest_sha256": row["manifest_sha256"], "smoke": args.smoke,
                     "versions": {k: importlib.metadata.version(k) for k in ("scikit-learn", "numpy", "scikit-image", "Pillow")},
                     "python": platform.python_version(), "config": cfg}, artifact_dir / f"{name}.joblib")
        dump_json({**row, "config": cfg}, artifact_dir / f"{name}_experiment.json")
        print(row, flush=True)
    results = pd.DataFrame(outcomes).sort_values("val_macro_f1", ascending=False)
    if args.experiment and (artifact_dir / "validation_results.csv").exists():
        old = pd.read_csv(artifact_dir / "validation_results.csv")
        results = pd.concat([old[~old.experiment.isin(results.experiment)], results], ignore_index=True)
        results = results.sort_values("val_macro_f1", ascending=False)
    # Reject mixed-manifest comparisons from previous incremental runs.
    if results.manifest_sha256.nunique() != 1:
        raise ValueError("Results contain different manifests; use a new artifact_dir")
    results.to_csv(artifact_dir / "validation_results.csv", index=False)
    chosen = results.iloc[0].experiment
    dump_json({"selected_experiment": chosen, "selection_metric": "val_macro_f1", "smoke": args.smoke, "manifest_sha256": results.iloc[0].manifest_sha256, "model_sha256": manifest_digest(artifact_dir / f"{chosen}.joblib"), "validation_results_sha256": manifest_digest(artifact_dir / "validation_results.csv")}, artifact_dir / "selection.json")
    if args.smoke:
        print(f"\nSmoke diagnostics complete: {len(results)} experiments, train={len(tr)}, val={len(va)}. No final model selected; held-out test untouched.")
    else:
        print(f"\nSelected by validation Macro-F1: {chosen}. Test is untouched; run evaluate separately.")

if __name__ == "__main__":
    main()
