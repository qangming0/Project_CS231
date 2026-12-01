import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torchvision import models, tv_tensors
from torchvision.transforms import v2 as T

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "cnn_results"
IMAGE_SIZE = 128
BATCH_SIZE = 64
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PAD_RGB = tuple(int(round(255 * m)) for m in MEAN)


def find_upwards(rel_path):
    for base in [HERE, *HERE.parents]:
        if (base / rel_path).exists():
            return (base / rel_path).resolve()
    return None


def locate_vlr40(custom):
    custom = custom or os.environ.get("VLR40_ROOT")
    root = Path(custom).expanduser().resolve() if custom else find_upwards(Path("data/dr233ns3g6-3/VLR-40"))
    if root is None or not (root / "test").is_dir():
        sys.exit("Không tìm thấy VLR-40: giải nén vào data/dr233ns3g6-3/VLR-40 ở gốc repo, "
                 "hoặc truyền --data /đường/dẫn/VLR-40 (thư mục chứa train/ và test/).")
    return root


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def letterbox(rgb, size=IMAGE_SIZE):
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    return cv2.copyMakeBorder(resized, top, size - new_h - top, left, size - new_w - left,
                              borderType=cv2.BORDER_CONSTANT, value=PAD_RGB)


def to_color_mode(images, color_mode):
    if color_mode == "rgb":
        return images
    gray = np.stack([cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in images])
    return np.repeat(gray[..., None], 3, axis=-1)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes, width=32, dropout=0.3):
        super().__init__()

        def conv_bn(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]

        w = width
        self.features = nn.Sequential(
            *conv_bn(3, w), nn.MaxPool2d(2),
            *conv_bn(w, 2 * w), nn.MaxPool2d(2),
            *conv_bn(2 * w, 4 * w), *conv_bn(4 * w, 4 * w), nn.MaxPool2d(2),
            *conv_bn(4 * w, 8 * w), *conv_bn(8 * w, 8 * w),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(8 * w, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, num_classes):
    if arch == "simple_cnn":
        return SimpleCNN(num_classes)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def predict(model, images, precision):
    transform = T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    amp = torch.autocast(device_type="cpu", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    model.eval()
    probs = []
    for start in range(0, len(images), BATCH_SIZE):
        batch = torch.stack([
            transform(tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)))
            .as_subclass(torch.Tensor) for img in images[start:start + BATCH_SIZE]])
        with amp:
            logits = model(batch)
        probs.append(logits.float().softmax(dim=1))
    probs = torch.cat(probs).numpy()
    return probs.argmax(axis=1), probs


def load_test_split(data_root, v3_dir, expected_manifest_sha):
    manifest_path = v3_dir / "split_manifest.csv"
    if file_sha256(manifest_path) != expected_manifest_sha:
        sys.exit("split_manifest.csv khác bản đã dùng khi train checkpoint: hãy git pull bản đúng của repo.")
    manifest = pd.read_csv(manifest_path)
    classes = sorted(manifest[manifest.split == "development"].label.unique())
    test = (manifest[manifest.split == "test"].rename(columns={"relative_path": "rel_path"})
            .sort_values("rel_path", kind="stable").reset_index(drop=True))
    bad = [rel for rel, sha in zip(test.rel_path, test.sha256)
           if not (data_root / rel).is_file() or file_sha256(data_root / rel) != sha]
    if bad:
        sys.exit(f"{len(bad)} ảnh test thiếu hoặc khác SHA-256 so với manifest, ví dụ: {bad[:3]}")
    images = np.stack([letterbox(read_rgb(data_root / rel)) for rel in test.rel_path])
    return test, images, classes


def evaluate(file_name, record, args, data_root, v3_dir, cache):
    key = record["key"]
    name, cfg = key["name"], key["cfg"]
    ckpt = RESULTS / "checkpoints" / file_name
    print(f"\n== {name} ({file_name})")
    if not ckpt.exists():
        print(f"   Thiếu file {ckpt.relative_to(HERE)}: tải checkpoint theo README rồi chép vào cnn_results/checkpoints/.")
        return False
    sha = file_sha256(ckpt)
    if sha != record["sha256"]:
        print(f"   SHA-256 KHÔNG khớp checkpoints.json ({sha[:12]}… ≠ {record['sha256'][:12]}…): file bị thay hoặc hỏng.")
        return False
    print(f"   SHA-256 khớp checkpoints.json ({sha[:12]}…)")
    if "test" not in cache:
        t0 = time.time()
        cache["test"] = load_test_split(data_root, v3_dir, key["manifest_sha256"])
        print(f"   Đọc {len(cache['test'][0])} ảnh test, kiểm SHA-256 từng ảnh: {time.time() - t0:.0f} giây")
    test, images, classes = cache["test"]
    precision = args.precision or key["precision"]
    if precision == "fp16":
        precision = "fp32"
    model = build_model(cfg["arch"], len(classes))
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    t0 = time.time()
    pred, probs = predict(model, to_color_mode(images, cfg["color"]), precision)
    y = test.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
    acc = float((pred == y).mean())
    f1 = float(f1_score(y, pred, labels=list(range(len(classes))), average="macro", zero_division=0))
    print(f"   Độ chính xác số: {precision} (lúc train: {key['precision']}) | suy luận {time.time() - t0:.0f} giây")
    print(f"   Accuracy {acc:.4f} | Macro-F1 {f1:.4f} | đúng {int((pred == y).sum())}/{len(y)}")
    summary = pd.read_csv(RESULTS / "test_summary.csv", index_col=0)
    ok = True
    if name in summary.index:
        row = summary.loc[name]
        print(f"   Đã báo cáo: Accuracy {row.test_accuracy:.4f} | Macro-F1 {row.test_macro_f1:.4f} | đúng {int(row.n_correct)}")
        ok = abs(f1 - row.test_macro_f1) < 5e-5 and int((pred == y).sum()) == int(row.n_correct)
    saved_path = RESULTS / f"test_predictions_{name}.csv"
    if saved_path.exists():
        saved = pd.read_csv(saved_path)
        same_order = saved.rel_path.tolist() == test.rel_path.tolist()
        if same_order:
            diff = int((saved.pred.to_numpy() != np.array(classes)[pred]).sum())
            conf_gap = float(np.abs(saved.confidence.to_numpy() - probs.max(axis=1)).max())
            print(f"   So với {saved_path.name}: {diff} ảnh đoán khác, độ tin cậy lệch tối đa {conf_gap:.4f}")
            ok = ok and diff == 0
    if ok:
        print("   KẾT LUẬN: KHỚP với kết quả đã báo cáo.")
    else:
        print("   KẾT LUẬN: LỆCH. Nếu chỉ lệch 1–2 ảnh thì thường do khác CPU hoặc độ chính xác số "
              "(bf16/fp32): vài ảnh có xác suất hai lớp gần bằng nhau sẽ đổi nhãn.")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Đánh giá lại checkpoint CNN trên tập test VLR-40, không cần mở notebook.")
    parser.add_argument("--model", default="all", help="tên cấu hình, ví dụ resnet18_rgb hoặc scratch_gray (mặc định: all)")
    parser.add_argument("--precision", choices=["bf16", "fp32"], help="mặc định: dùng đúng độ chính xác số lúc train")
    parser.add_argument("--data", help="thư mục VLR-40 chứa train/ và test/ (mặc định: tự tìm hoặc VLR40_ROOT)")
    args = parser.parse_args()
    registry = json.loads((RESULTS / "checkpoints.json").read_text(encoding="utf-8"))
    v3_dir = find_upwards(Path("edge_knn_results") / "cs231_v3")
    if v3_dir is None:
        sys.exit("Không tìm thấy edge_knn_results/cs231_v3: hãy chạy script trong repo Project_CS231.")
    data_root = locate_vlr40(args.data)
    items = [(f, r) for f, r in registry.items() if args.model in ("all", r["key"]["name"])]
    if not items:
        sys.exit(f"Không có checkpoint nào tên {args.model} trong checkpoints.json.")
    cache = {}
    results = [evaluate(f, r, args, data_root, v3_dir, cache) for f, r in items]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
