# SVM phân loại logo xe — LoG, HOG và HSV

Bản thay thế phần `SVM/` của Project_CS231, cập nhật 03/12/2026. Chỉ chạy SVM tuyến tính
trên ba đặc trưng thủ công; dùng lại audit v3 và các group folds của nhóm.

**Dữ liệu:** 1.970 development, 2.000 official test, 40 hãng. Ảnh đầu vào đã crop logo.
**Pipeline:** trích LoG/HOG/HSV → chuẩn hóa L2 riêng từng vector → `SVC(kernel="linear", C)`.
Khảo sát riêng từng đặc trưng: 3 × 7 C × 5 group folds = **105 lượt fit CV**.

## Kết quả Kaggle đã chạy

| Đặc trưng | C | Macro-F1 selection CV ± SD | Accuracy test | Macro-F1 test | Đúng/test |
|---|---:|---:|---:|---:|---:|
| HOG | 10 | 0.8490 ± 0.0140 | 85.75% | 0.8600 | 1,715/2,000 |
| LoG Projection | 10 | 0.4875 ± 0.0309 | 49.55% | 0.4973 | 991/2,000 |
| HSV Histogram | 100 | 0.1117 ± 0.0150 | 14.00% | 0.1341 | 280/2,000 |

Run: `dc523f77d7763c25284b42afb447557867d828c8e6c58355b20b8ea2d87ac5d2`. Đã kiểm tra 159 artifact gốc, tính lại metrics/confusion
từ đủ 2.000 dự đoán mỗi mô hình; tái trích test không cache cho 0 dự đoán thay đổi.
HOG có điểm cao nhất trong ba biểu diễn được khảo sát. HSV được giữ làm đối chứng về màu.

![Macro-F1 selection CV](results/figures/svm_features_cv.png)
![Macro-F1 trên test](results/figures/svm_test.png)

## Đối chiếu với KNN

LoG dùng **ảnh xám, sigma=1, P2, Edge Projection 256 chiều, L2** như baseline KNN hiện có.
Trên cùng test, LoG-KNN đạt 41,70% Accuracy và 0,4252 Macro-F1; LoG-SVM đạt 49,55% và 0,4973.
Chênh Accuracy là **+7,85 điểm phần trăm**, tương ứng **+157 ảnh đúng**.
KNN không được huấn luyện lại trong gói này. HOG/HSV-SVM là khảo sát bổ sung;
không dùng chúng để kết luận riêng về ưu thế classifier so với LoG-KNN.

## Tệp chính

| Tệp | Nội dung |
|---|---|
| `2_SVM.ipynb` | Notebook chạy lại trên Kaggle, dưới 1 MB, hiển thị đầy đủ code; chỉ manifest/fold được nén; output được xóa sạch |
| `svm_run.py` | Chọn C theo group CV, khóa cấu hình, test, replay và báo cáo |
| `shared_features.py` | LoG Projection 256, HOG 8100, HSV 512; L2 toàn vector |
| `svm_protocol.py`, `protocol/` | Xác minh ảnh, manifest và fold bất biến |
| `results/` | Kết quả FULL đã chạy, 105 dòng CV, 3 bảng dự đoán đầy đủ và 8 hình |
| `docs/SVM_PHUONG_PHAP_VA_KET_QUA.md` | Phương pháp, kết quả và phạm vi kết luận |
| `tests/test_svm.py` | Kiểm tra feature, chống group leakage, metrics, checksum và giới hạn Kaggle |
| `scripts/build_kaggle_notebook.py` | Đóng lại snapshot notebook khi sửa module |

Không kèm dataset, cache, trọng số, CV checkpoint riêng hoặc CV checkpoint riêng.
Code hiện tại đã rút gọn ghi chú và tách riêng các hàm LoG/HOG/HSV. Kết quả công bố thuộc
lần chạy gốc; mã nguồn gốc được giữ ở `results/source_snapshot/`, checksum tại `results/run_identity.json`.
Đã kiểm tra vector ba đặc trưng giống nhau trên 30 ảnh; logic SVM/protocol giữ nguyên khi bỏ docstring.

## Chạy lại

**Kaggle:** import `2_SVM.ipynb`, thêm VLR-40 đã giải nén có `train/` và `test/`.
Chọn CPU; giữ `QUICK_TEST=False`, `RUN_NESTED_CV=False`, rồi **Save & Run All**.
Notebook tự chứa code và protocol, không cần tải GitHub hoặc trọng số. Kết quả mới:
`svm_log_hog_hsv_results.zip`. Nếu có nhiều thư mục dữ liệu, đặt `DATA_ROOT` rõ ràng.
`QUICK_TEST=True` chỉ kiểm tra đường chạy với C=0.01, không dùng số QUICK làm báo cáo.

**Module**, Python ≥3.10, chạy từ thư mục gốc repository:

```bash
python -m pip install -r SVM/requirements.txt
python SVM/svm_run.py --data-root /path/to/VLR-40 --output SVM/svm_log_hog_hsv_results
python -m unittest discover -s SVM/tests -v
```

Khi sửa module, cập nhật notebook trước khi import lại Kaggle:

```bash
python SVM/scripts/build_kaggle_notebook.py
```

Các ô code hiển thị trong notebook tạo đúng ba module bên ngoài, theo từng phần tiền xử lý,
LoG, HOG, HSV, SVM, CV và đánh giá. Chỉ manifest/fold được nén; không giấu code trong payload.
Script dựng lại notebook kiểm tra file và tổng source đều dưới 1.000.000 byte.
Sau khi sửa source hoặc notebook, cần cập nhật `MANIFEST.sha256` nếu muốn xác minh checksum phiên bản mới.

## Giới hạn

- Đây là **selection CV** để chọn C; nested CV chưa chạy. `--nested` thêm 315 inner-CV fit và 15 outer refit.
- Official test đã được xem trong các phiên bản trước; còn 4 cặp audit chưa kết luận.
- Chỉ khảo sát kernel tuyến tính, các descriptor và lưới C đã nêu. HSV chọn C=100 tại biên lưới.
- `fit_seconds`/`predict_seconds` chỉ là thời gian của lần chạy, không phải benchmark lặp có kiểm soát.
- `SAVE_MODELS=False`, vì vậy gói không chứa `.joblib`. Không đổi thứ tự/bytes của protocol.

Protocol từ [Project_CS231](https://github.com/qangming0/Project_CS231), commit
`6c09bc1ff59a31d906f7f6d8c889d5c870a2b4d9`; xem `protocol/snapshot.json`.
