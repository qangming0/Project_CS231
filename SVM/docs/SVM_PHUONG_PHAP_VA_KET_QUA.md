# SVM: phương pháp và kết quả LoG/HOG/HSV

## 1. Dữ liệu và quy trình

VLR-40 v3 gồm 4.000 ảnh thuộc 40 hãng. Audit loại 30 ảnh development trùng/gần trùng đã xác minh;
còn 1.970 development và giữ 2.000 official test (50 ảnh/hãng).
Sử dụng nguyên manifest, group ID và final folds: validation lần lượt 394, 392, 394, 396, 394 ảnh.
Không có group chung giữa train và validation. Xác minh SHA file và hash pixel RGB sau EXIF transpose.

## 2. Ba đặc trưng

| Đặc trưng | Tiền xử lý và cách trích | Chiều |
|---|---|---:|
| LoG Projection | Resize giữ tỉ lệ cạnh dài 128, chuyển xám; Gaussian sigma=1, kernel7, border replicate; trị tuyệt đối Laplacian 4 láng giềng; P2 lọc vùng thật rồi đệm edge map bằng 0; nối tổng 128 hàng và 128 cột | 256 |
| HOG | RGB resize giữ tỉ lệ, pad replicate 128×128, chuyển xám; 9 hướng, cell8×8, block2×2, L2-Hys; 15×15×36 | 8100 |
| HSV Histogram | RGB resize/pad replicate 128×128; chuyển HSV; histogram chung 3D 8×8×8, H=[0,180), S/V=[0,256) | 512 |

Mọi descriptor được chuẩn hóa **L2 toàn vector của từng ảnh**; vector 0 giữ nguyên.
HOG vẫn có L2-Hys theo block trước bước L2 toàn vector. Không StandardScaler, VGG16, PCA giảm chiều
hoặc căn chỉnh RGB/PCA trong phần SVM. HSV được đánh giá độc lập, không ghép HOG.
L2 tính riêng từng ảnh, không học thống kê từ validation/test. Cache kiểm tra hash ảnh, source, thư viện và mảng.

## 3. SVM và lựa chọn C

`SVC(kernel="linear")`, C ∈ {0.0001,0.001,0.01,0.1,1,10,100}.
Chọn C riêng từng feature bằng Macro-F1 trung bình 5 fold; hòa điểm ưu tiên C nhỏ hơn.
Tổng 105 fit. Giữ cả ba biểu diễn đã xác định trước trong bảng test; khóa C vào
`results/selection_before_test.json`, refit trên đủ development, rồi đánh giá test.

| Đặc trưng | C | Macro-F1 selection CV ± SD | Accuracy test | Macro-F1 test | Đúng/test |
|---|---:|---:|---:|---:|---:|
| HOG | 10 | 0.8490 ± 0.0140 | 85.75% | 0.8600 | 1,715/2,000 |
| LoG Projection | 10 | 0.4875 ± 0.0309 | 49.55% | 0.4973 | 991/2,000 |
| HSV Histogram | 100 | 0.1117 ± 0.0150 | 14.00% | 0.1341 | 280/2,000 |

SD là độ lệch chuẩn giữa 5 fold, không phải CI95%. Điểm selection CV không phải ước lượng
độc lập sau khi chọn tham số. Nested CV tùy chọn được hỗ trợ nhưng chưa chạy trong kết quả này.

## 4. Đối chiếu có kiểm soát với KNN

LoG-SVM giữ biểu diễn của LoG-KNN xám: sigma=1, P2, 256-D, L2 và cùng manifest/folds.
KNN dùng k=9/distance, SVM dùng C=10; tham số được chọn riêng trên development.
KNN đúng 834 ảnh, SVM đúng 991 ảnh, tăng 157/2.000 = 7,85 điểm phần trăm Accuracy.
Macro-F1 tăng từ 0.4252413761 lên 0.4973145734.
Nguồn KNN: `results/knn_reference_test_summary.csv`, sao nguyên bytes từ kết quả đã có tại commit `663b1ec05c21357e1b46b3492de2b5b50c5c40fa`.

HOG-SVM và HSV-SVM dùng biểu diễn khác LoG-KNN, vì vậy chênh lệch giữa chúng phản ánh cả
biểu diễn và classifier. Trong các cấu hình đã thử, HOG tốt nhất, HSV độc lập cho điểm thấp.

## 5. Kiểm chứng và file dùng báo cáo

- Run `dc523f77d7763c25284b42afb447557867d828c8e6c58355b20b8ea2d87ac5d2` hoàn tất FULL, 105 kết quả fold và đủ 2.000 dự đoán mỗi mô hình.
- Metrics và confusion matrices được tính lại từ các CSV dự đoán, khớp bảng tổng hợp.
- Replay test không cache: sai khác vector tối đa 0, 0 dự đoán thay đổi ở cả ba mô hình.
- `results/figures/svm_features_cv.png`, `results/figures/svm_test.png`: biểu đồ chính.
- `results/figures/*_confusion.png`, `*_errors.png`: confusion và tối đa 12 lỗi đầu theo manifest.
- `results/environment.json` lưu phiên bản môi trường thật; `run_identity.json` ghi hash code và protocol.
- `results/artifact_hashes.json` xác minh các file kết quả trong gói rút gọn;
  `MANIFEST.sha256` xác minh toàn bộ gói.

Giới hạn: test từng được xem, 4 cặp audit chưa xác minh, kernel/lưới C hữu hạn.
C của HSV nằm ở biên 100. Không suy ra màu sắc luôn vô ích hoặc SVM luôn hơn KNN trên mọi biểu diễn.
