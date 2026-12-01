import argparse
import json
import platform
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

from evaluate import MEAN, RESULTS, STD, build_model, find_upwards, letterbox, locate_vlr40, to_color_mode

MODELS = {"resnet18_rgb": ("resnet18", "rgb"), "scratch_gray": ("simple_cnn", "gray")}


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def decode(paths):
    return [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in paths]


def preprocess(rgbs, color):
    transform = T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    images = to_color_mode(np.stack([letterbox(rgb) for rgb in rgbs]), color)
    return torch.stack([transform(tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)))
                        .as_subclass(torch.Tensor) for img in images])


@torch.no_grad()
def forward(model, x, precision, batch):
    amp = torch.autocast(device_type="cpu", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        for start in range(0, len(x), batch):
            model(x[start:start + batch])


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description="Đo tốc độ suy luận của các CNN trên ảnh test VLR-40 (CPU).")
    parser.add_argument("--images", type=int, default=200, help="số ảnh test dùng để đo (mặc định 200, giống Edge-KNN v3)")
    parser.add_argument("--threads", type=int, default=1, help="số luồng CPU (mặc định 1, giống Edge-KNN v3)")
    parser.add_argument("--repeats", type=int, default=5, help="số lần đo, báo cáo trung vị")
    parser.add_argument("--precision", nargs="+", default=["fp32", "bf16"], choices=["fp32", "bf16"])
    parser.add_argument("--data", help="thư mục VLR-40 chứa train/ và test/")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    v3_dir = find_upwards(Path("edge_knn_results") / "cs231_v3")
    manifest = pd.read_csv(v3_dir / "split_manifest.csv")
    test = manifest[manifest.split == "test"].sort_values("relative_path", kind="stable")
    paths = [locate_vlr40(args.data) / rel for rel in test.relative_path.head(args.images)]
    rows = []
    for name, (arch, color) in MODELS.items():
        model = build_model(arch, 40).eval()
        for precision in args.precision:
            forward(model, preprocess(decode(paths[:16]), color), precision, 16)
            runs = []
            for _ in range(args.repeats):
                rgbs, t_decode = timed(lambda: decode(paths))
                x, t_pre = timed(lambda: preprocess(rgbs, color))
                _, t_model = timed(lambda: forward(model, x, precision, 64))
                single = [timed(lambda: forward(model, x[i:i + 1], precision, 1))[1] for i in range(20)]
                runs.append((t_decode, t_pre, t_model, float(np.median(single))))
            d, p, m, s = np.median(np.array(runs), axis=0)
            rows.append({"model": name, "precision": precision, "images": len(paths), "threads": args.threads,
                         "decode_s": d, "preprocess_s": p, "model_s": m,
                         "ms_per_image": 1000 * (d + p + m) / len(paths), "latency_ms_batch1": 1000 * s})
            print(f"{name:13s} {precision}: {rows[-1]['ms_per_image']:.1f} ms/ảnh (đọc {1000 * d / len(paths):.2f}, "
                  f"tiền xử lý {1000 * p / len(paths):.2f}, mô hình {1000 * m / len(paths):.2f}); "
                  f"1 ảnh lẻ: {1000 * s:.1f} ms")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "timing_medians.csv", index=False)
    hardware = {"platform": platform.platform(), "cpu": cpu_name(), "threads": args.threads,
                "torch": torch.__version__, "opencv": cv2.__version__}
    (RESULTS / "timing_hardware.json").write_text(json.dumps(hardware, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    knn = v3_dir / "timing_medians.csv"
    if knn.exists():
        k = pd.read_csv(knn)
        k["ms_per_image"] = 1000 * (k.decode_s + k.preprocess_s + k.feature_s + k.prediction_s) / k.images
        print("Edge-KNN v3 (đo trên máy khác, xem edge_knn_results/cs231_v3/hardware.json): "
              + ", ".join(f"{r.model} {r.ms_per_image:.2f} ms/ảnh" for r in k.itertuples()))
    print(f"Đã ghi {RESULTS / 'timing_medians.csv'} và timing_hardware.json ({hardware['cpu']}, {args.threads} luồng)")


if __name__ == "__main__":
    main()
