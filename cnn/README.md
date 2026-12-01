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
├── evaluate.py          ← chấm lại tập test từ checkpoint, không cần notebook
├── benchmark.py         ← đo tốc độ suy luận trên CPU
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

Python 3.10 trở lên. Kết quả trong `cnn_results/` được tạo bằng Python 3.13 với đúng các phiên bản ghi trong `requirements-cnn.txt` ở thư mục gốc của repo. Đứng ở thư mục `cnn/`:

```bash
pip install -r ../requirements-cnn.txt
```

Phiên bản thư viện khác thường vẫn chạy được, nhưng nếu train lại thì chữ số cuối của kết quả có thể lệch.

- **GPU NVIDIA:** trên Windows, `pip install torch` mặc định là bản chỉ chạy CPU. Lấy lệnh cài bản CUDA tại <https://pytorch.org/get-started/locally/>.
- Lần chạy đầu cần Internet để tải trọng số ResNet18 ImageNet: mặc định là bản Gluon ResNet18-v1b của thư viện timm, tải từ GitHub (~45 MB). Muốn dùng bản của torchvision thì đặt `RESNET18_WEIGHTS = "torchvision_v1"` trong ô cấu hình.

## Chạy

1. Mở `CS231_CNN.ipynb` và chọn **Restart & Run All**. Jupyter và VS Code mặc định lấy thư mục chứa notebook (`cnn/`) làm thư mục làm việc, nên kết quả được ghi vào `cnn/cnn_results/`.
2. Chạy thử trước: đặt `QUICK_TEST = True` (hoặc biến môi trường `CS231_QUICK_TEST=1`). Chế độ này chạy 2 fold × 2 epoch, lưu vào `cnn_results_quick/` và chỉ để kiểm tra pipeline.
3. Chạy đầy đủ gồm 20 lần train cho cross-validation và 2 lần train lại: vài chục phút trên GPU, nhiều giờ trên CPU. CPU có hỗ trợ bfloat16 (AMX / AVX512-BF16) thì đặt `CS231_CPU_BF16=1` để nhanh khoảng 2 lần.
4. Mỗi lần train được lưu trong `cnn_results/cv_runs/` và `cnn_results/checkpoints/`. Khi chạy lại, notebook chỉ dùng kết quả đã lưu nếu khóa cache khớp: mã nguồn các hàm train và tiền xử lý, cấu hình, dữ liệu, fold, seed và độ chính xác số (bf16/fp32). Không khớp thì notebook in lý do rồi train lại. Đặt `FORCE_RETRAIN = True` để luôn train lại.
5. **Dùng lại kết quả có sẵn, không train lại:** kết quả trong `cnn_results/` được train bằng bf16 trên CPU, nên phải đặt `CS231_CPU_BF16=1` trước khi mở notebook (hoặc sửa `CPU_BF16 = True` trong ô cấu hình). Nếu không, khóa tính ra là fp32 và notebook sẽ train lại toàn bộ. Chạy trên máy khác (Windows, phiên bản thư viện khác) vẫn dùng lại được; notebook chỉ in cảnh báo về môi trường.
6. Trọng số `checkpoints/*.pt` không nằm trong git. Muốn kiểm chứng đúng hai mô hình đã báo cáo, chép hai file `.pt` vào `cnn_results/checkpoints/`; notebook so SHA-256 của chúng với `checkpoints.json`. Thiếu file thì notebook train lại hai mô hình cuối.
7. **Train lại mà muốn ra sát số đã lưu:** kết quả được tạo trên Linux, CPU, bf16, DataLoader 2 worker. Phép tăng cường ngẫu nhiên lấy số ngẫu nhiên theo từng worker, nên cùng seed mà khác số worker thì kết quả train lại sẽ khác. Trên Linux đặt `CS231_CPU_BF16=1` và `CS231_NUM_WORKERS=2`. Trên Windows/macOS notebook luôn dùng 0 worker, nên train lại sẽ lệch nhẹ so với số đã lưu; khi đó notebook in cảnh báo nêu rõ số worker khác. Khác CPU hoặc phiên bản thư viện cũng có thể làm lệch chữ số cuối. Dùng lại kết quả đã lưu (mục 5) thì không bị ảnh hưởng.

## Chấm lại test và đo tốc độ, không cần notebook

Đứng ở thư mục `cnn/`, cần ảnh VLR-40 như trên và hai file `.pt` trong `cnn_results/checkpoints/`:

```bash
python evaluate.py
python evaluate.py --precision fp32
python benchmark.py
```

- `evaluate.py` kiểm SHA-256 của checkpoint và của từng ảnh test, tính lại Accuracy và Macro-F1 rồi so với `test_summary.csv` và `test_predictions_*.csv`. Mặc định dùng đúng độ chính xác số lúc train (bf16); trên máy đã tạo kết quả, cả hai mô hình khớp 2.000/2.000 ảnh. Với `--precision fp32`, ResNet18 RGB ra 0,9890: lệch 1 ảnh có xác suất hai lớp gần bằng nhau. Chọn một mô hình bằng `--model resnet18_rgb`.
- `benchmark.py` đo thời gian suy luận trên CPU theo cách đo của Edge-KNN v3 (200 ảnh test, 1 luồng, lấy trung vị 5 lần), ghi `cnn_results/timing_medians.csv` và `timing_hardware.json`. Số trong repo đo trên Intel Xeon 2,80 GHz, 1 luồng, fp32: ResNet18 RGB 19,6 ms/ảnh, SimpleCNN xám 24,6 ms/ảnh (gồm đọc ảnh và tiền xử lý). Edge-KNN v3 đo được 0,83 ms/ảnh nhưng trên máy khác (i7-13620H), nên muốn so công bằng phải chạy hai bên trên cùng một máy.

## Kết quả

- `cnn_results/summary.md`: bảng so sánh CNN với Edge-KNN v3 và kết luận, sinh tự động từ kết quả.
- `cv_summary.csv`, `cnn_cv_per_fold.csv`: kết quả cross-validation, kèm điểm Edge-KNN v3 trên cùng các fold.
- `test_summary.csv`, `test_predictions_*.csv`, `classification_report_*.csv`: kết quả trên test.
- `bootstrap_intervals.csv`: khoảng tin cậy 95% bootstrap theo cụm (như v3), gồm hiệu số ghép cặp CNN − Edge-KNN v3.
- Hình: so sánh cấu hình, đường học, F1 từng hãng, confusion matrix, Grad-CAM ảnh sai, bộ lọc lớp đầu.
- `checkpoints/`: trọng số đã train, không commit (khai báo trong `cnn/.gitignore`).
- `checkpoints.json`: SHA-256, kích thước, khóa cache và môi trường của từng checkpoint; notebook kiểm SHA-256 mỗi lần nạp.
- `cv_runs/*.json`: kết quả từng lần train trong CV, kèm khóa cache và môi trường đã tạo ra nó.
- `timing_medians.csv`, `timing_hardware.json`: tốc độ suy luận do `benchmark.py` đo, kèm thông tin CPU.

## Trích dẫn dữ liệu

Truong Hoang, Vinh (2020), "VLR-40", Mendeley Data, V3, doi: [10.17632/dr233ns3g6.3](https://doi.org/10.17632/dr233ns3g6.3). Giấy phép CC BY 4.0.
