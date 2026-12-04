# Nhận diện logo ô tô — CS231

Đồ án môn Thị giác máy tính, UIT. Nhóm thử nghiệm Edge-KNN, SVM và CNN để phân loại 40 hãng xe từ ảnh logo đã cắt sẵn, sử dụng bộ dữ liệu VLR-40.

## Chạy demo

Dùng Python 3.11 hoặc 3.12, chạy từ thư mục gốc repo:

```bash
cd CS231_Demo_Compact
python demo.py
```

Lần đầu cần Internet để cài thư viện. Demo tự tạo môi trường `.demo-venv` và mở trình duyệt. Nhấn `Ctrl+C` trong terminal để dừng.

Demo có dữ liệu mẫu, mô hình Edge-KNN và SVM. CNN dùng dự đoán đã lưu cho các ảnh tương ứng; chạy CNN trên ảnh mới cần checkpoint. Xem thêm [hướng dẫn demo](CS231_Demo_Compact/README.md).

## Nội dung repo

| Đường dẫn | Nội dung |
|---|---|
| `CS231_Edge_KNN_Baseline.ipynb` | Edge Projection + KNN, tìm đồng thời padding, bộ dò biên và tham số KNN |
| `SVM/` | SVM tuyến tính với LoG, HOG và histogram HSV |
| `cnn/` | SimpleCNN train từ đầu và ResNet18 pretrained |
| `CS231_Demo_Compact/` | Ứng dụng demo Streamlit |
| `src/car_logo/` | Mã xử lý dữ liệu, đặc trưng và đánh giá |
| `edge_knn_results/` | Kết quả Edge-KNN; `cs231_joint/` là bản Joint mới, `cs231_v3/` là bản đối chứng cũ |

## Dữ liệu và chạy notebook

Tải [VLR-40 v3 trên Mendeley Data](https://data.mendeley.com/datasets/dr233ns3g6/3), giải nén theo cấu trúc:

```text
data/dr233ns3g6-3/VLR-40/
├── train/<hãng xe>/*.JPG
└── test/<hãng xe>/*.JPG
```

Bộ dữ liệu có 4.000 ảnh, 40 hãng. Sau khi loại 30 ảnh train trùng hoặc gần trùng với test, nhóm dùng 1.970 ảnh phát triển và 2.000 ảnh test. Các phương pháp dùng chung manifest và 5 fold chia theo nhóm ảnh. Dữ liệu gốc không kèm trong repo.

Cài thư viện cho Edge-KNN rồi mở notebook, chọn **Run All**:

```bash
python -m pip install -r requirements-edge-knn.txt
```

Cách cài và chạy riêng từng phần: [Edge-KNN](docs/EDGE_KNN_V3_REPORT.md), [SVM](SVM/README.md), [CNN](cnn/README.md). Mỗi phần có môi trường và cấu hình riêng.

## Kết quả đã lưu

| Mô hình | Accuracy test | Macro-F1 test |
|---|---:|---:|
| Edge-KNN v3 · ảnh xám | 41,70% | 0,4252 |
| Edge-KNN Joint · ảnh xám | 42,70% | 0,4352 |
| LoG + SVM | 49,55% | 0,4973 |
| HOG + SVM | 85,75% | 0,8600 |
| SimpleCNN · ảnh xám | 96,25% | 0,9626 |
| ResNet18 pretrained · RGB | 98,95% | 0,9895 |

Số liệu lấy từ [báo cáo Edge-KNN](docs/EDGE_KNN_V3_REPORT.md), [kết quả SVM](SVM/README.md) và [kết quả CNN](cnn/cnn_results/summary.md). SVM và CNN dùng Edge-KNN v3 làm đối chứng. Test đã được xem ở các phiên bản trước; kết quả này không đại diện cho khả năng nhận diện trên ảnh ngoài thực tế.

Dữ liệu: Truong Hoang, Vinh (2020), “VLR-40”, Mendeley Data, V3, DOI: [10.17632/dr233ns3g6.3](https://doi.org/10.17632/dr233ns3g6.3), CC BY 4.0.
