# Nội dung slide Edge-KNN — Joint Grid Search

Cập nhật từ notebook đã chạy, 03/12/2026. Phần Edge-KNN riêng; không thay dàn ý SVM/CNN. Nguồn số liệu: `edge_knn_results/cs231_joint/`.

## 1. Pipeline và dữ liệu

Data Cleaning → Image Preprocessing → Edge Detection → Edge Projection → KNN → Model Selection → Evaluation.

VLR-40: 40 hãng, 1.970 development sau loại 30 ảnh đối ứng trùng/gần trùng; giữ đủ 2.000 official test. Grayscale, resize giữ tỉ lệ cạnh dài 128, replicate padding. Sobel/Laplacian/LoG/Canny → tổng hàng+cột 256 chiều → L2 → KNN Euclidean.

## 2. Vì sao thay cách chọn tuần tự?

Cách cũ chọn padding ở K=3/uniform rồi cố định cho các bước sau. Padding tốt ở điểm tham chiếu có thể không tốt ở một tổ hợp detector/σ/K/weights khác. Joint xét đủ 3 padding × 25 bộ detector/tham số × 12 K × 2 weights = **1.800 tổ hợp**. K=61,81 được đưa vào lưới cố định; cách cũ chỉ mở rộng khi tốt nhất tại 41. Không mặc định P2/LoG/K=9/distance.

## 3. Chọn và đánh giá không dùng test

Nested Group CV 5 outer × 3 inner: toàn bộ grid nằm trong inner, outer chỉ chấm điểm. Final Group CV 5 fold chọn cấu hình refit trên toàn development. Seed 42, cùng group/folds cho cả hai quy trình. Rank Macro-F1 → Accuracy → cấu hình; khóa trước test. Cache đặc trưng, tìm láng giềng một lần đến K=81/cấu hình/fold và dùng lại cho các K/weights.

## 4. Bảng Padding × Detector (Final CV)

| Padding | Sobel | Laplacian | LoG | Canny |
|---|---|---|---|---|
| P0 | 0.3763 | 0.3658 | 0.3977 | 0.2783 |
| P1 | 0.3935 | 0.3777 | 0.4255 | 0.3025 |
| P2 | 0.3935 | 0.3777 | 0.4211 | 0.3048 |

Mỗi ô đã tối ưu tham số detector/K/weights riêng; không phải điểm test. Hình đường cong: `edge_knn_results/cs231_joint/knn_cv_curves.png`; giữ padding/tham số finalist, thanh sai số là std năm fold.

## 5. Cấu hình tốt nhất từng detector

| Detector | Padding | Tham số | K | Weights | Final CV F1 |
|---|---|---|---|---|---|
| log | P1 | {'sigma': 0.8} | 9 | distance | 0.4255 |
| sobel | P1 | {} | 11 | distance | 0.3935 |
| laplacian | P1 | {} | 7 | distance | 0.3777 |
| canny | P2 | {'high': 150, 'low': 50, 'sigma': 1.0} | 7 | distance | 0.3048 |

Sobel và Laplacian cho cùng điểm ở P1/P2; P1 được chọn theo quy tắc phân giải hòa, không phải bằng chứng P1 tốt hơn P2 cho hai detector này.

Mô hình chính: **log, P1, params={'sigma': 0.8}, K=9, distance**, Grayscale, Euclidean. Đây là kết quả của grid, không phải cấu hình cài trước tìm kiếm.

## 6. So sánh quy trình trên cùng outer folds

| Quy trình | Outer Accuracy (mean ± std) | Outer Macro-F1 (mean ± std) |
|---|---|---|
| sequential | 0.4102 ± 0.0211 | 0.4185 ± 0.0223 |
| joint | 0.4086 ± 0.0198 | 0.4162 ± 0.0215 |

| Outer fold (0-based) | Δ Accuracy | Δ Macro-F1 |
|---|---|---|
| 0 | -0.0051 | -0.0086 |
| 1 | 0.0102 | 0.0055 |
| 2 | -0.0127 | -0.0174 |
| 3 | 0.0000 | 0.0000 |
| 4 | 0.0000 | 0.0091 |

Mean Δ Macro-F1 = **-0.0023**; dương ở **2/5 fold**. Joint có thể tăng điểm lựa chọn nhưng không bảo đảm outer/test tăng. Không dùng kết quả test để chọn giữa hai quy trình; không gọi std là khoảng tin cậy.

## 7. Test và thực nghiệm phụ

| Mô hình Joint | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Đúng / test |
|---|---|---|---|---|---|
| Grayscale (chính) | 0.4270 | 0.5078 | 0.4270 | 0.4352 | 854 / 2.000 |
| RGB + PCA (phụ) | 0.4475 | 0.5275 | 0.4475 | 0.4547 | 895 / 2.000 |

Refit toàn development sau khóa cấu hình. RGB/PCA là đối chứng phụ trên cùng final folds, giữ tham số finalist; gain ≥0.005, dương ≥4/5 fold và vượt main CV mới được chọn. PCA căn chỉnh góc từ điểm gradient vùng thật, không giảm chiều vector. Không gán outer estimate Grayscale cho mô hình RGB/PCA.

Ở finalist LoG, RGB riêng đạt Final CV F1 0,4385 nhưng chỉ tăng ở 3/5 fold; PCA riêng cũng chỉ tăng ở 3/5 fold. RGB+PCA đạt 0,4384, gain 0,0129 và dương 4/5 fold nên đáp ứng quy tắc ổn định để chọn làm đối chứng test. Không chỉ lấy cấu hình có mean lớn nhất mà bỏ qua tiêu chí đã khóa.

## 8. Kết luận và giới hạn

Joint loại bỏ bước khóa padding sớm. Đánh giá kết quả bằng outer CV và test đã khóa, không chỉ điểm Final CV. Edge Projection gọn/dễ giải thích nhưng mất bố cục hai chiều, còn nhạy nền/góc nhìn. Bốn cặp audit chưa xác minh và test đã từng được xem là giới hạn phải báo cáo. Không khẳng định ưu thế trên dữ liệu mới từ một tập test này.
