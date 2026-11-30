# CNN – Phân loại logo ô tô (VLR-40)

Phần CNN của đồ án CS231. Notebook `CS231_CNN.ipynb` train và so sánh các mô hình CNN với baseline Edge-KNN v3 của nhóm, trên **cùng dữ liệu, cùng 5 fold và cùng tập test**:

| Nhóm | Mô hình | Ảnh vào |
|---|---|---|
| Baseline | Edge-KNN v3: kết quả chính thức, đọc từ `../edge_knn_results/cs231_v3/` | Xám (chính) / RGB + căn chỉnh (bổ sung) |
| CNN train từ đầu | `SimpleCNN`: 6 lớp tích chập + BatchNorm | Xám / RGB |
| CNN pretrained | ResNet18 ImageNet, fine-tune toàn bộ | Xám / RGB |

Cấu hình CNN được chọn bằng 5-fold cross-validation, sau đó train lại trên toàn bộ dữ liệu phát triển và đánh giá trên test đúng một lần.

```
cnn/
├── README.md
├── CS231_CNN.ipynb      ← notebook đã chạy, có sẵn output
└── cnn_results/         ← bảng, hình, kết luận (summary.md) và cache các lần train
```

## Dữ liệu và chia fold

Notebook không tự lọc ảnh trùng mà dùng đúng kết quả audit của Edge-KNN v3:

- `../edge_knn_results/cs231_v3/split_manifest.csv`: 1.970 ảnh phát triển (đã loại 30 ảnh train trùng hoặc gần trùng với test) và 2.000 ảnh test.
- `../edge_knn_results/cs231_v3/final_cv_folds.csv`: 5 fold `StratifiedGroupKFold`; các ảnh gần trùng nhau luôn nằm chung một fold.
- `../edge_knn_results/cs231_v3/selection_before_test.json`: mã băm của hai file trên ở thời điểm v3 khóa cấu hình trước khi chạy test. Notebook so mã băm này và kiểm tra SHA-256 của từng ảnh.

Vì vậy cần **git pull bản mới nhất của repo** và có ảnh VLR-40 ở `data/dr233ns3g6-3/VLR-40/{train,test}` trong thư mục gốc của repo. Notebook tự tìm thư mục này ở thư mục cha; hoặc đặt biến môi trường `VLR40_ROOT` trỏ tới thư mục chứa `train/` và `test/`. Tải VLR-40 tại <https://data.mendeley.com/datasets/dr233ns3g6/3> (**Download All**) rồi giải nén vào `data/`.

Nếu sau này v3 cập nhật danh sách ảnh hoặc fold, notebook sẽ báo mã băm khác bản đã khóa và tự train lại khi chạy lại (cache gắn với dữ liệu và fold).

## Cài môi trường

Python 3.10 trở lên:

```bash
pip install numpy pandas matplotlib opencv-python scikit-learn torch torchvision ipykernel
```

- **GPU NVIDIA:** trên Windows, `pip install torch` mặc định là bản chỉ chạy CPU. Lấy lệnh cài bản CUDA tại <https://pytorch.org/get-started/locally/>.
- Lần chạy đầu cần Internet để tải trọng số ResNet18 ImageNet: mặc định là bản Gluon ResNet18-v1b của thư viện timm, tải từ GitHub (~45 MB). Muốn dùng bản của torchvision thì đặt `RESNET18_WEIGHTS = "torchvision_v1"` trong ô cấu hình.

## Chạy

1. Mở `CS231_CNN.ipynb` và chọn **Restart & Run All**. Jupyter và VS Code mặc định lấy thư mục chứa notebook (`cnn/`) làm thư mục làm việc, nên kết quả được ghi vào `cnn/cnn_results/`.
2. Chạy thử trước: đặt `QUICK_TEST = True` (hoặc biến môi trường `CS231_QUICK_TEST=1`). Chế độ này chạy 2 fold × 2 epoch, lưu vào `cnn_results_quick/` và chỉ để kiểm tra pipeline.
3. Chạy đầy đủ gồm 20 lần train cho cross-validation và 2 lần train lại: vài chục phút trên GPU, nhiều giờ trên CPU. CPU có hỗ trợ bfloat16 (AMX / AVX512-BF16) thì đặt `CS231_CPU_BF16=1` để nhanh khoảng 2 lần.
4. Mỗi lần train được lưu trong `cnn_results/cv_runs/` và `cnn_results/checkpoints/`. Chạy lại sẽ dùng kết quả đã lưu (không train lại) nếu cấu hình và dữ liệu không đổi; đặt `FORCE_RETRAIN = True` để train lại từ đầu.

## Kết quả

- `cnn_results/summary.md`: bảng so sánh CNN với Edge-KNN v3 và kết luận, sinh tự động từ kết quả.
- `cv_summary.csv`, `cnn_cv_per_fold.csv`: kết quả cross-validation, kèm điểm Edge-KNN v3 trên cùng các fold.
- `test_summary.csv`, `test_predictions_*.csv`, `classification_report_*.csv`: kết quả trên test.
- `bootstrap_intervals.csv`: khoảng tin cậy 95% bootstrap theo cụm (như v3), gồm hiệu số ghép cặp CNN − Edge-KNN v3.
- Hình: so sánh cấu hình, đường học, F1 từng hãng, confusion matrix, Grad-CAM ảnh sai, bộ lọc lớp đầu.
- `checkpoints/`: trọng số đã train, không commit (khai báo trong `cnn/.gitignore`).

## Trích dẫn dữ liệu

Truong Hoang, Vinh (2020), "VLR-40", Mendeley Data, V3, doi: [10.17632/dr233ns3g6.3](https://doi.org/10.17632/dr233ns3g6.3). Giấy phép CC BY 4.0.
