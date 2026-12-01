# SVM nhận diện logo 40 hãng xe — audit v3

Phần SVM của Project_CS231, cập nhật 01/12/2026 từ lượt Kaggle đã chạy và kiểm tra.
Đầu vào: logo đã cắt; đầu ra: một trong 40 hãng xe VLR-40.

## Các tệp chính

| Tệp / thư mục | Nội dung |
|---|---|
| `2_SVM.ipynb` | Notebook đã chạy, giữ output Kaggle; có thể import để chạy lại |
| `svm_run.py` | Grouped CV, chọn cấu hình, test và benchmark |
| `svm_features.py` | 9 biểu diễn; VGG16 theo batch |
| `svm_protocol.py` | Kiểm tra dữ liệu, manifest và fold |
| `protocol/` | Manifest audit v3 và fold chung mà code yêu cầu |
| `results/` | Bảng CV/test, dự đoán, F1 từng lớp, benchmark và thông tin lượt chạy |
| `results/figures/` | 5 hình chính để báo cáo |
| `docs/SVM_PHUONG_PHAP_VA_KET_QUA.md` | Đặc trưng, cách tinh chỉnh và phân tích kết quả |
| `tests/test_svm_v3.py` | 11 kiểm tra code/protocol |

Đây là gói gọn cho GitHub. Không kèm 315 checkpoint riêng, bản sao source snapshot, notebook sạch trùng lặp,
dataset, cache đặc trưng hoặc trọng số. Toàn bộ 315 kết quả fold vẫn có trong `results/svm_cv_per_fold.csv`.

## Phương pháp và kết quả

Pipeline: **đặc trưng → StandardScaler → SVC(kernel="linear", C)**.
Scaler fit trong train của từng fold. Dùng **1970 development đã audit**, 5-fold phân tầng theo nhãn và tách theo group của nhóm;
giữ **2000 official test**. Khảo sát 9 biểu diễn × 7 C × 5 fold = 315 lượt fit.
Chọn hai biểu diễn theo Macro-F1 CV, ưu tiên C nhỏ hơn khi đồng hạng; khóa lựa chọn trước test,
rồi fit lại trên đủ 1970 ảnh development.

| Biểu diễn | C | Macro-F1 selection CV | Accuracy test | Macro-F1 test |
|---|---:|---:|---:|---:|
| VGG16 | 0.01 | 94.7736% | 95.3500% | 95.3454% |
| HOG | 0.001 | 85.2129% | 85.9000% | 86.1868% |

VGG16 dự đoán đúng 1907/2000 ảnh. Cả hai bảng dự đoán đều đủ 2000 dòng, đã tính lại metric để kiểm tra.
Trích test lại từ ảnh, không cache, cho kết quả đặc trưng khớp và 0 dự đoán khác biệt theo nhật ký Kaggle.
Thông tin môi trường, hash mã nguồn, kiểm tra ảnh và replay được gom trong `results/RUN_INFO.json`.

## Chạy lại

**Kaggle:** import `2_SVM.ipynb`, thêm VLR-40 đã giải nén có `train/` và `test/`, bật GPU + Internet,
giữ `QUICK_TEST=False`, `FORCE_REEXTRACT=True`, rồi Save & Run All.
Notebook có sẵn code/protocol và không cần tải GitHub lúc chạy. Output của lượt mới tải trong `svm_v3_results.zip`.
Nếu tự tìm dataset thất bại, đặt DATA_ROOT là đường dẫn chứa train/test. VGG16 dùng batch32; thiếu VRAM hạ xuống16.

**Module:** Python 3.11 trở lên, tại thư mục `SVM/`:

```bash
python -m pip install -r requirements.txt
python svm_run.py --data-root /path/to/VLR-40 --output svm_v3_results
python -m unittest discover -s tests -v
```

Notebook và module là hai cách chạy cùng phiên bản mã nguồn đã kiểm tra.
Nếu sửa các module để phát triển tiếp, dùng lệnh module để chạy phiên bản vừa sửa;
notebook chứa một snapshot code nhúng riêng và cần cập nhật snapshot nếu muốn dùng các sửa đổi đó trên Kaggle.

## Giới hạn và tái lập

- CV trên là selection CV; **nested CV chưa chạy**. Đặt RUN_NESTED_CV=True trong notebook hoặc thêm --nested khi chạy module
  để dùng outer5/inner3 của nhóm, thêm945 lượt fit.
- Official test đã được xem trong lịch sử đồ án; audit v3 còn4 cặp chưa kết luận.
- Benchmark trong `results/benchmark_summary.csv` là median3 lần trên200 ảnh, warmup1; chỉ so khi cùng phần cứng/thiết bị/batch.
  Không phải đo cold disk; tên chính xác CPU/GPU chưa được ghi lại.
- SAVE_MODELS=False ở lượt chạy này nên không có model joblib. VGG16 là trích đặc trưng frozen ImageNet, không fine-tune.
- Giữ `.gitattributes` và nguyên bytes của protocol; `MANIFEST.sha256` ghi hash các tệp trong gói gọn này.

Protocol từ [Project_CS231](https://github.com/qangming0/Project_CS231), commit
`6c09bc1ff59a31d906f7f6d8c889d5c870a2b4d9`; chi tiết trong `protocol/snapshot.json`.
