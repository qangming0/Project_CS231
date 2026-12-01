# SVM — phương pháp và kết quả audit v3

## 1. Bài toán và dữ liệu

Phân loại ảnh logo thuộc 40 hãng xe trong VLR-40. Chỉ sử dụng development để chọn biểu diễn và tham số.
4.000 ảnh nguồn được xác minh SHA-256/hash pixel; áp dụng đúng manifest audit v3 của nhóm:
**1.970 development, 2.000 official test, 30 ảnh bị loại khỏi development**.
5 fold validation lần lượt có 394, 392, 394, 396, 394 ảnh. Fold được phân tầng theo nhãn và tách theo group;
không có group chung giữa train và validation. Không tự chia lại 1.600/400.

## 2. Tiền xử lý và biểu diễn

Đọc RGB bằng Pillow, áp dụng EXIF transpose. Resize giữ tỉ lệ, padding replicate về 128×128;
VGG16 dùng 224×224 và preprocess_input tương ứng. Tiền xử lý ảnh không học thống kê từ tập test.

| Biểu diễn | Số chiều | Cách trích |
|---|---:|---|
| HSV | 512 | Histogram 8×8×8, chuẩn hóa L2 |
| Color moments | 9 | Mean, std, skewness trên ba kênh HSV |
| Dominant colors | 12 | K-means 3 màu BGR và tỉ lệ, seed 42 |
| Sobel | 256 | Độ lớn gradient, tổng theo hàng/cột, L2 |
| Prewitt | 256 | Gradient Prewitt, tổng theo hàng/cột, L2 |
| Canny | 256 | Gaussian sigma=1, kernel7; ngưỡng 100/200, aperture3, L2gradient=True; tổng hàng/cột, L2 |
| HOG | 8100 | 9 hướng, cell 8×8, block 2×2, L2-Hys |
| HOG+HSV | 8612 | Nối vector HOG và HSV |
| VGG16 | 512 | ImageNet, bỏ classification head, global average pooling, frozen, float32 |

VGG16 là bộ trích đặc trưng cố định; không fine-tune trong thực nghiệm này.
VGG16 đọc theo batch32, không nạp toàn bộ ảnh đã resize vào RAM cùng lúc.
Các cấu hình đặc trưng cố định; phần được chọn qua CV là **biểu diễn và C**, chưa có khảo sát PCA hoặc chọn từng chiều.

## 3. SVM và chọn tham số

Pipeline: `StandardScaler → SVC(kernel="linear", C)` sau khi trích vector cho mỗi ảnh.
Scaler nằm trong pipeline, fit chỉ trên train của từng fold rồi dùng để biến đổi validation.
Các giá trị C: **0.0001, 0.001, 0.01, 0.1, 1, 10, 100**.
Tổng cộng 9×7×5 = 315 lượt fit trên cùng fold chung.

Chọn cấu hình theo Macro-F1 trung bình của 5 fold, đồng hạng ưu tiên C nhỏ hơn rồi thứ tự biểu diễn cố định.
Chọn tối đa hai biểu diễn khác nhau trước test, ghi `selection_before_test.json` và gắn hash lựa chọn vào mọi dự đoán.
Fit lại hai cấu hình trên đủ 1.970 development rồi đánh giá 2.000 test.
Đã khảo sát linear kernel; chưa khảo sát RBF. Không kết luận linear là kernel tối ưu trên mọi lựa chọn có thể.

## 4. Khảo sát đặc trưng trên development

Mỗi hàng là C tốt nhất của biểu diễn theo selection CV. Cột std là độ lệch chuẩn mẫu giữa 5 fold,
đơn vị điểm phần trăm, không phải khoảng tin cậy 95%.

| Biểu diễn | C tốt nhất | Macro-F1 CV | Std |
|---|---:|---:|---:|
| vgg16 | 0.01 | 94.7736% | 1.7006 |
| hog | 0.001 | 85.2129% | 1.4598 |
| hog_hsv | 0.001 | 85.0296% | 2.0026 |
| sobel | 0.01 | 46.2948% | 3.4034 |
| prewitt | 0.01 | 46.0543% | 2.7479 |
| canny | 0.01 | 41.3317% | 1.5037 |
| dominant | 1 | 12.6958% | 1.5534 |
| hsv | 0.01 | 11.6019% | 2.2201 |
| moments | 100 | 9.7431% | 0.7857 |

VGG16 có Macro-F1 CV cao nhất trong các biểu diễn đã khảo sát.
HOG mạnh nhất trong nhóm thủ công; ghép HSV với HOG không cải thiện điểm trung bình trong lượt chạy này.
Màu sắc đơn thuần cho kết quả thấp hơn các biểu diễn HOG/VGG16. Đây là nhận xét từ thực nghiệm hiện tại,
không phải chứng minh nguyên nhân hoặc quy luật cho mọi tập dữ liệu.

## 5. Kết quả test của hai cấu hình đã chốt

| Mô hình | C | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Sai / 2000 |
|---|---:|---:|---:|---:|---:|---:|
| VGG16 + SVM | 0.01 | 95.3500% | 95.4222% | 95.3500% | 95.3454% | 93 |
| HOG + SVM | 0.001 | 85.9000% | 87.2155% | 85.9000% | 86.1868% | 282 |

Mỗi lớp test có 50 ảnh. Macro-Recall bằng Accuracy ở đây do test cân bằng theo lớp.
Nguồn số liệu: `svm_test_summary.csv`, `test_predictions_*.csv`, `per_class_*.csv` trong thư mục `results/`.

## 6. Phân tích lỗi

VGG16 + SVM: LandRover có F1 thấp nhất (84.5361%), tiếp theo Ford (85.1485%) và Volvo (86.5979%).
Các hướng nhầm nhiều nhất: Ford → LandRover 5 ảnh; LandRover → Ford 4; Suzuki → Renault 3; Nissan → Volvo 3.
HOG + SVM: Bentley → AstonMartin 8; Saab → Jaguar 7.
Hình triplet dùng khoảng cách trong không gian đặc trưng đã scale để tìm ảnh train đối chiếu;
ảnh gần nhất không phải bằng chứng giải thích nhân quả cho quyết định SVM.

## 7. Hiệu năng và kiểm chứng

Benchmark trên 200 ảnh test cố định (5 ảnh đầu mỗi lớp theo manifest), warmup1, đo3 lần, lấy median,
giới hạn một BLAS thread, không tính thời gian đọc cache đặc trưng.

| Mô hình | Decode | Tiền xử lý | Đặc trưng | SVM predict | Tổng median / 200 ảnh |
|---|---:|---:|---:|---:|---:|
| VGG16 + SVM | 0.3764 s | 0.1585 s | 1.2925 s | 0.0791 s | 1.9084 s |
| HOG + SVM | 0.3702 s | 0.1148 s | 1.1288 s | 1.9380 s | 3.5473 s |

Median của từng thành phần được tính riêng, nên không nhất thiết cộng đúng bằng median tổng.
VGG16 có GPU hỗ trợ; SVM chạy CPU. Chỉ so tốc độ với KNN/CNN khi cùng phần cứng và batch policy.
Môi trường trong `results/RUN_INFO.json` lưu loại thiết bị CPU/GPU nhưng không ghi chính xác model GPU, nên chưa đủ để khẳng định
benchmark giữa các phiên Kaggle khác nhau có phần cứng đồng nhất. Không gọi đây là đo cold disk.

Kiểm tra bản đầy đủ trước khi rút gọn: 373 tệp kết quả khớp hash; mã nguồn và protocol khớp bản đã giao; đủ 315 dòng CV;
metric tổng/từng lớp/confusion tính lại từ 2.000 dự đoán mỗi mô hình đều khớp.
Nhật ký Kaggle trích test độc lập lần nữa từ ảnh, không cache: sai khác đặc trưng tối đa 0 và 0 dự đoán khác biệt.
Kiểm tra lại tệp không thay thế việc huấn luyện độc lập toàn bộ VGG16/SVM.

## 8. Giới hạn cần ghi trong báo cáo

Lượt này dùng 5-fold selection CV; **nested CV chưa chạy**. Không coi điểm CV dùng chọn cấu hình là ước lượng độc lập sau lựa chọn.
Muốn đối chiếu nested CV của Edge-KNN, bật RUN_NESTED_CV=True trên cùng outer5/inner3.
Official test đã được xem trong lịch sử đồ án; audit v3 còn 4 cặp chưa kết luận.
Không có model joblib trong gói vì SAVE_MODELS=False.

## 9. Gợi ý trình tự slide

1. Dữ liệu và pipeline: audit v3, 1970/2000, hình quy trình.
2. Đặc trưng: chia màu sắc / biên-HOG / VGG16, ghi số chiều và cấu hình chính.
3. Tinh chỉnh: scaler trong fold, C grid, tiêu chí Macro-F1, khóa lựa chọn trước test.
4. So sánh 9 biểu diễn: dùng `figures/svm_features_cv.png`, ghi rõ selection CV ± std.
5. Kết quả cuối: bảng VGG16/HOG trên test, hình `1_vgg16_confusion.png` hoặc F1 từng lớp.
6. Phân tích lỗi và giới hạn: Ford/LandRover, ví dụ sai, nested CV chưa chạy.

Có thể dùng `figures/svm_C_cv.png` làm slide phụ cho ảnh hưởng của C.

Bản GitHub gọn giữ bảng tổng hợp 315 fold trong một CSV, không kèm 315 checkpoint riêng.
