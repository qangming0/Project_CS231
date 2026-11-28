from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from .common import load_config, dump_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def inspect_dataset(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {raw_dir}")
    rows = []
    invalid = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        rel = p.relative_to(raw_dir)
        # Expected: raw/BrandName/image.jpg (nested subfolders within a brand are allowed)
        if len(rel.parts) < 2:
            invalid.append(str(p))
            continue
        label = rel.parts[0]
        if label.startswith("."):
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            rows.append({"path": str(p.resolve()), "label": label, "sha256": digest})
        except (OSError, ValueError, UnidentifiedImageError):
            invalid.append(str(p))
    if not rows:
        raise ValueError("No valid images found. Expected data/raw/<brand>/<image>.jpg")
    df = pd.DataFrame(rows)
    # Ambiguous identical files assigned to different brands are excluded entirely.
    conflict_hashes = df.groupby("sha256")["label"].nunique()
    conflict_hashes = set(conflict_hashes[conflict_hashes > 1].index)
    conflicts = df[df.sha256.isin(conflict_hashes)]
    df = df[~df.sha256.isin(conflict_hashes)]
    before = len(df)
    df = df.drop_duplicates(subset="sha256", keep="first").reset_index(drop=True)
    report = {
        "valid_files_before_dedup": len(rows),
        "invalid_files": invalid,
        "conflicting_label_files": len(conflicts),
        "exact_duplicates_removed": before - len(df),
        "retained_images": len(df),
        "class_counts": dict(Counter(df.label)),
        "warning": "SHA-256 removes exact file duplicates only. Visually near-duplicate images require manual/perceptual-hash review."
    }
    return df, report


def stratified_splits(df: pd.DataFrame, ratios: dict, seed: int) -> pd.DataFrame:
    if abs(sum(ratios.values()) - 1.0) > 1e-8:
        raise ValueError("train/val/test ratios must sum to 1")
    counts = df.label.value_counts()
    if len(counts) < 2 or counts.min() < 7:
        raise ValueError("Need >=2 classes and >=7 unique images per class for this split; inspect counts or collect more data.")
    train, rest = train_test_split(df, test_size=1-ratios["train"], stratify=df.label, random_state=seed)
    val, test = train_test_split(rest, test_size=ratios["test"]/(ratios["val"]+ratios["test"]), stratify=rest.label, random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")], ignore_index=True)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def inspect_presplit_dataset(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Build a clean manifest while preserving Kaggle split assignments."""
    rows = []
    invalid = []

    for split in ("train", "val", "test"):
        split_dir = raw_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split: {split_dir}")

        for p in sorted(split_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
                continue

            rel = p.relative_to(split_dir)
            if len(rel.parts) < 2 or rel.parts[0].startswith("."):
                invalid.append(str(p))
                continue

            try:
                with Image.open(p) as im:
                    im.verify()

                rows.append({
                    "path": str(p.resolve()),
                    "label": rel.parts[0],
                    "split": split,
                    "sha256": hashlib.sha256(
                        p.read_bytes()
                    ).hexdigest(),
                })
            except (OSError, ValueError, UnidentifiedImageError):
                invalid.append(str(p))

    if not rows:
        raise ValueError("No valid images found")

    df = pd.DataFrame(rows)
    original = df.copy()

    # Find SHA-256 hashes assigned to multiple labels.
    label_counts = df.groupby("sha256")["label"].nunique()
    conflicting_hashes = set(
        label_counts[label_counts > 1].index
    )

    # Remove all records belonging to conflicting hashes.
    df = df[~df["sha256"].isin(conflicting_hashes)].copy()
    after_conflicts = len(df)

    # Preserve evaluation images when duplicates cross splits.
    priority = {"test": 0, "val": 1, "train": 2}
    df.loc[:, "priority"] = df["split"].map(priority)
    df = df.sort_values(["priority", "label", "path"])

    # Retain one file per exact duplicate group.
    df = df.drop_duplicates("sha256", keep="first")
    df = df.drop(columns=["priority"]).reset_index(drop=True)

    # Verify SHA-256 groups are disjoint.
    assert not df["sha256"].duplicated().any()

    split_counts = df["split"].value_counts().to_dict()
    class_split = (
        df.groupby(["label", "split"])
        .size()
        .unstack(fill_value=0)
    )

    report = {
        "original_images": len(original),
        "retained_images": len(df),
        "conflicting_label_hashes": len(conflicting_hashes),
        "conflicting_label_rows_removed": (
            len(original) - after_conflicts
        ),
        "duplicate_rows_removed": after_conflicts - len(df),
        "split_counts_before": original[
            "split"
        ].value_counts().to_dict(),
        "split_counts_after": split_counts,
        "classes": int(df["label"].nunique()),
        "classes_missing_in_any_split": class_split.index[
            (class_split.reindex(
                columns=["train", "val", "test"],
                fill_value=0
            ) == 0).any(axis=1)
        ].tolist(),
        "invalid_files": invalid,
        "warning": (
            "Only exact SHA-256 duplicates were removed. "
            "Near-duplicate review is still required."
        ),
    }

    return df, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg.get("dataset_layout") == "train_test":
        from .vlr40 import prepare
        prepare(cfg)
        return
    if (Path(cfg["processed_dir"]) / "review_decisions.csv").exists():
        raise ValueError("Reviewed manifest is frozen; use a new processed_dir for new preparation")
    raw_dir = Path(cfg["raw_dir"])

    present_splits = [(raw_dir / split).is_dir() for split in ("train", "val", "test")]
    if any(present_splits) and not all(present_splits):
        raise ValueError("Partial pre-split dataset: train, val and test must all exist")
    # Dataset has predefined train/val/test splits
    if all((raw_dir / s).is_dir() for s in ("train", "val", "test")):
        print("Detected pre-split dataset. Preserving original splits.")
        df, report = inspect_presplit_dataset(raw_dir)

    else:
        print("Detected unsplit dataset. Creating stratified splits.")
        df, report = inspect_dataset(raw_dir)
        df = stratified_splits(df, cfg["splits"], cfg["seed"])

    dest = Path(cfg["processed_dir"])
    dest.mkdir(parents=True, exist_ok=True)

    # Preserve old manifests as content-addressed snapshots before updating the pointer.
    from .leakage import snapshot_manifest
    if (dest / "manifest.csv").exists():
        snapshot_manifest(dest / "manifest.csv")
    df.to_csv(dest / "manifest.csv", index=False)
    report["manifest_sha256"], snapshot = snapshot_manifest(dest / "manifest.csv")
    report["snapshot"] = str(snapshot)

    report["split_counts"] = df["split"].value_counts().to_dict()
    dump_json(report, dest / "dataset_report.json")

    print(f"\nRetained images: {len(df)}")
    print(f"Number of classes: {df['label'].nunique()}")
    print("Split counts:", report["split_counts"])
    print(f"Saved manifest to: {dest / 'manifest.csv'}")


if __name__ == "__main__":
    main()
