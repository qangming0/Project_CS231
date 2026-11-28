
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from .common import load_config
from .prepare import EXTENSIONS


def compute_dhash(image: Image.Image) -> int:
    """64-bit difference hash for near-duplicate detection."""
    gray = image.convert("L").resize((9, 8))
    pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]

    result = 0
    for bit in bits.flatten():
        result = (result << 1) | int(bit)
    return result


def scan_dataset(raw_dir: Path):
    if not raw_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_dir}")

    records = []
    invalid_files = []
    unlabeled_files = []

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in EXTENSIONS:
            continue

        relative = path.relative_to(raw_dir)

        if len(relative.parts) < 3:
            unlabeled_files.append(str(path))
            continue

        split = relative.parts[0].lower()
        label = relative.parts[1]

        if split not in {"train", "val", "test"}:
            unlabeled_files.append(str(path))
            continue
        if label.startswith("."):
            continue

        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                dhash = compute_dhash(image)
                mode = image.mode

            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

            records.append({
                "split": split,
                "path": str(path.resolve()),
                "label": label,
                "width": width,
                "height": height,
                "aspect_ratio": width / height,
                "mode": mode,
                "sha256": sha256,
                "dhash": f"{dhash:016x}",
            })

        except (OSError, ValueError, UnidentifiedImageError) as exc:
            invalid_files.append({
                "path": str(path),
                "error": str(exc),
            })

    return pd.DataFrame(records), invalid_files, unlabeled_files


def find_exact_duplicates(df: pd.DataFrame):
    return (
        df[df.duplicated("sha256", keep=False)]
        .sort_values("sha256")
        .copy()
    )


def find_near_duplicates(
    df: pd.DataFrame,
    max_distance: int = 5,
    max_pairs: int = 1000,
):
    """Find potential near-duplicates within each brand.

    Uses dHash Hamming distance. These pairs require manual review.
    """
    results = []

    for label, group in df.groupby("label"):
        records = list(group[["path", "dhash"]].itertuples(index=False, name=None))

        for i in range(len(records)):
            path_a, hash_a = records[i]
            int_a = int(hash_a, 16)

            for j in range(i + 1, len(records)):
                path_b, hash_b = records[j]

                distance = (int_a ^ int(hash_b, 16)).bit_count()

                if distance <= max_distance:
                    results.append({
                        "label": label,
                        "image_a": path_a,
                        "image_b": path_b,
                        "hamming_distance": distance,
                    })

                    if len(results) >= max_pairs:
                        return pd.DataFrame(results)

    return pd.DataFrame(
        results,
        columns=["label", "image_a", "image_b", "hamming_distance"],
    )


def plot_class_distribution(df: pd.DataFrame, output_dir: Path):
    counts = df["label"].value_counts().sort_values()

    plt.figure(figsize=(12, max(6, len(counts) * 0.35)))
    counts.plot(kind="barh")
    plt.xlabel("Number of images")
    plt.ylabel("Car brand")
    plt.title("Car Logo Dataset - Class Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=180)
    plt.close()


def plot_image_sizes(df: pd.DataFrame, output_dir: Path):
    plt.figure(figsize=(8, 5))
    plt.scatter(
        df["width"],
        df["height"],
        alpha=0.25,
        s=10,
    )
    plt.xlabel("Width (pixels)")
    plt.ylabel("Height (pixels)")
    plt.title("Image Resolution Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "image_resolutions.png", dpi=180)
    plt.close()


def run_audit(config_path: str, max_distance: int, max_pairs: int):
    config = load_config(config_path)

    raw_dir = Path(config["raw_dir"])
    output_dir = Path(config["artifact_dir"]) / "eda"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning dataset: {raw_dir}")

    df, invalid_files, unlabeled_files = scan_dataset(raw_dir)

    if df.empty:
        raise ValueError(
            "No valid images found. Expected raw_dir/{train,val,test}/<brand>/<image>"
        )

    counts = df["label"].value_counts()
    exact_duplicates = find_exact_duplicates(df)
    near_duplicates = find_near_duplicates(
        df,
        max_distance=max_distance,
        max_pairs=max_pairs,
    )

    conflict_hashes = (
        df.groupby("sha256")["label"].nunique()
    )
    conflict_hashes = set(conflict_hashes[conflict_hashes > 1].index)

    summary = {
        "split_counts": {
            key: int(value)
            for key, value in df["split"].value_counts().items()
        },
        "cross_split_exact_duplicate_groups": int(
            (df.groupby("sha256")["split"].nunique() > 1).sum()
        ),
        "total_valid_images": int(len(df)),
        "number_of_classes": int(df["label"].nunique()),
        "min_images_per_class": int(counts.min()),
        "max_images_per_class": int(counts.max()),
        "mean_images_per_class": float(counts.mean()),
        "exact_duplicate_rows": int(len(exact_duplicates)),
        "unique_exact_duplicate_groups": int(
            exact_duplicates["sha256"].nunique()
        ),
        "conflicting_label_hashes": len(conflict_hashes),
        "potential_near_duplicate_pairs": int(len(near_duplicates)),
        "near_duplicate_search_limited": len(near_duplicates) >= max_pairs,
        "invalid_image_count": len(invalid_files),
        "unlabeled_image_count": len(unlabeled_files),
        "image_modes": dict(Counter(df["mode"])),
    }

    df.to_csv(output_dir / "image_metadata.csv", index=False)
    counts.rename_axis("brand").reset_index(
        name="count"
    ).to_csv(output_dir / "class_counts.csv", index=False)

    exact_duplicates.to_csv(
        output_dir / "exact_duplicates.csv", index=False
    )
    near_duplicates.to_csv(
        output_dir / "near_duplicates.csv", index=False
    )

    pd.DataFrame(
        invalid_files, columns=["path", "error"]
    ).to_csv(output_dir / "invalid_images.csv", index=False)

    pd.DataFrame({
        "path": unlabeled_files
    }).to_csv(output_dir / "unlabeled_images.csv", index=False)

    plot_class_distribution(df, output_dir)
    plot_image_sizes(df, output_dir)

    with open(output_dir / "audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n===== DATASET AUDIT SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/baseline.yaml",
    )
    parser.add_argument("--max-distance", type=int, default=5)
    parser.add_argument("--max-pairs", type=int, default=1000)
    args = parser.parse_args()

    run_audit(args.config, args.max_distance, args.max_pairs)


if __name__ == "__main__":
    main()
