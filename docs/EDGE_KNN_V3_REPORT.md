# Edge-KNN — Joint Grid Search và đối chứng tuần tự

Cập nhật 03/12/2026. Notebook: `CS231_Edge_KNN_Baseline.ipynb`. Kết quả mới: `edge_knn_results/cs231_joint/`. Kết quả tuần tự và dữ liệu audit v3 trong `cs231_v3/` được giữ nguyên; không sửa phương pháp SVM/CNN hoặc notebook giải thích 30 ảnh.

## Thay đổi phương pháp lựa chọn

Bỏ khóa padding tại K=3/uniform. Lưới Joint xét đồng thời **P0/P1/P2 × detector × tham số detector × K × weights**. Grayscale, Edge Projection 256 chiều, L2 normalization và Euclidean giữ nguyên.

- Sobel/Laplacian: một bộ tham số mỗi detector; LoG: σ=0.5,0.8,1,1.5,2; Canny: σ=0.8,1,1.5 × 6 cặp ngưỡng (25,50), (50,100), (75,150), (100,200), (50,150), (100,300).
- K=1,3,5,7,9,11,15,21,31,41,61,81; weights uniform/distance. Tổng **75 cấu hình đặc trưng × 24 cấu hình KNN = 1.800 tổ hợp** trong mỗi lần chọn.
- K=61,81 trước đây chỉ thử khi tốt nhất tại 41; nay là một phần lưới cố định cho mọi cấu hình. Đối chứng tuần tự giữ nguyên quy tắc mở rộng cũ. Đây là so sánh hai quy trình với không gian ứng viên khả dụng như đã công bố, không khẳng định mọi chênh lệch chỉ do riêng padding.
- Xếp hạng theo Macro-F1 trung bình, rồi Accuracy và chuỗi cấu hình chuẩn hóa. Không mặc định padding, detector, σ/ngưỡng, K hoặc weights tốt nhất.

## Nested CV và chống leakage

Dùng **đúng manifest 1.970 development / 2.000 official test** và seed 42. Nested StratifiedGroupKFold **5 outer × 3 inner**, Final Group CV **5 fold**. Mỗi outer-train chạy trọn 1.800 tổ hợp trong inner CV; outer-validation không chọn tham số. Hai quy trình cùng inner/outer folds, mỗi ảnh có đúng một dự đoán OOF mỗi quy trình. Chỉ Final CV trên toàn development chọn cấu hình refit. Official test được dùng sau khi khóa protocol và cấu hình; không dùng so sánh test để chọn Joint/Sequential hay đổi mô hình.

Cache đặc trưng khóa bằng hash nguồn/manifest/source toán tử/cấu hình/phiên bản thư viện. Đặc trưng là phép biến đổi độc lập từng ảnh, nên tính vector toàn development rồi cắt outer-train không học từ outer-validation. Không cache đặc trưng test trước khi khóa cấu hình. Trong mỗi cấu hình/fold, chỉ gọi tìm 81 láng giềng một lần, dùng lại khoảng cách và chỉ số cho cả 12 K và 2 weights. Quy trình tuần tự được tái dựng từ cùng bảng điểm, giữ padding tham chiếu, thứ tự chọn tham số, quy tắc mở rộng và phân giải hòa của cách cũ; không tính lại khoảng cách cho đối chứng.

Có **36.000 dòng điểm fold**: 5 × 1.800 × 3 inner-fold + 1.800 × 5 final-fold. Bảng lưu trong `outer_*_selection/grid_folds.csv` và `final_selection/grid_folds.csv`; bảng summary và cấu hình chọn được lưu kèm để kiểm tra đầy đủ lưới.

## So sánh trên cùng outer folds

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

Δ là Joint−Sequential. Macro-F1 chênh lệch trung bình **-0.0023**, dương ở **2/5 fold**. Cần phân biệt điểm lựa chọn tốt hơn với khả năng khái quát: Joint duyệt nhiều ứng viên hơn nên điểm inner/final tối ưu không thấp hơn cách tuần tự, nhưng không bảo đảm outer/test tăng. Năm fold không đủ để khẳng định ưu thế tổng quát hay ý nghĩa thống kê. Mean ± std là mô tả năm outer fold, không phải khoảng tin cậy.

Cấu hình và toàn bộ dự đoán OOF của đối chứng tuần tự khớp kết quả v3; kiểm tra này chạy ngay trong notebook. Các outer/inner/final folds khớp dữ liệu chia đã lưu của v3.

## Kết quả Final CV

Mỗi ô là Macro-F1 tốt nhất sau khi tối ưu tham số detector, K và weights ở padding/detector tương ứng. Đây là điểm lựa chọn, không phải test score:

| Padding | Sobel | Laplacian | LoG | Canny |
|---|---|---|---|---|
| P0 | 0.3763 | 0.3658 | 0.3977 | 0.2783 |
| P1 | 0.3935 | 0.3777 | 0.4255 | 0.3025 |
| P2 | 0.3935 | 0.3777 | 0.4211 | 0.3048 |

| Detector | Padding | Tham số | K | Weights | Final CV F1 |
|---|---|---|---|---|---|
| log | P1 | {'sigma': 0.8} | 9 | distance | 0.4255 |
| sobel | P1 | {} | 11 | distance | 0.3935 |
| laplacian | P1 | {} | 7 | distance | 0.3777 |
| canny | P2 | {'high': 150, 'low': 50, 'sigma': 1.0} | 7 | distance | 0.3048 |

Sobel và Laplacian cho cùng điểm ở P1/P2; P1 được chọn theo quy tắc phân giải hòa, không phải bằng chứng P1 tốt hơn P2 cho hai detector này.

Cấu hình chính được chọn: **log, P1, params={'sigma': 0.8}, K=9, distance**, Grayscale. Đồ thị `knn_cv_curves.png` giữ padding và tham số của finalist từng detector, vẽ cả 12 K và hai weights với độ lệch chuẩn năm fold. Không lấy max qua nhiều tham số ở từng K để tạo một đường cong dễ gây hiểu nhầm.

## RGB/PCA và đánh giá cuối

RGB/PCA vẫn là thực nghiệm phụ trong hai cell. Giữ bốn finalist Grayscale, so sánh A=Gray/B=RGB/C=Gray+PCA/D=RGB+PCA trên cùng Final CV 5 fold; không giảm chiều đặc trưng. Chỉ chọn bổ sung nếu mean gain so với A tương ứng ≥0.005, dương ≥4/5 fold và vượt điểm CV mô hình chính. Đây là khảo sát development sau lựa chọn, không phải nested estimate độc lập. Tối đa hai cấu hình được khóa trước test; không dùng test để chọn lại.

| Mô hình Joint | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Đúng / test |
|---|---|---|---|---|---|
| Grayscale (chính) | 0.4270 | 0.5078 | 0.4270 | 0.4352 | 854 / 2.000 |
| RGB + PCA (phụ) | 0.4475 | 0.5275 | 0.4475 | 0.4547 | 895 / 2.000 |

Các file `main_selection.json`, `experiment_protocol.json`, `selection_before_test.json` khóa quyết định trước test. Các file predictions, metrics từng hãng và confusion matrix được tái tạo ở thư mục Joint, nhưng notebook chỉ trình bày bảng đánh giá cuối theo yêu cầu. Không ghi đè dự đoán v3 để ép so khớp hai phương pháp khác nhau. Lần chạy lại cùng phiên bản Joint phải khớp dự đoán Joint đã lưu.

Ở finalist LoG, RGB riêng đạt Final CV F1 0,4385 nhưng chỉ tăng ở 3/5 fold; PCA riêng cũng chỉ tăng ở 3/5 fold. RGB+PCA đạt 0,4384, gain 0,0129 và dương 4/5 fold nên đáp ứng quy tắc ổn định để chọn làm đối chứng test. Không chỉ lấy cấu hình có mean lớn nhất mà bỏ qua tiêu chí đã khóa.

## Notebook, kiểm chứng và slide

29 → 19 cell; 10 → 8 cell code; 143 → 93 dòng trong cell code (gồm chú thích/dòng trắng). Source mới `edge_joint.py` chứa phần tìm kiếm/đối chứng, dùng lại nguyên toán tử, đặc trưng, hàm chấm điểm và KNN gốc. `edge_v3_analysis.lock_test()` chỉ thêm đối số mô tả quy trình, giá trị mặc định giữ nguyên cách cũ. Notebook chỉ hiển thị bảng outer CV/chênh lệch, Padding × Detector, finalist, đường cong K/weights, đối chứng phụ gọn và bảng test. Đã bỏ output audit dài, hình tiền xử lý lặp, bootstrap và gallery lỗi khỏi notebook chính; notebook 30 ảnh vẫn riêng.

Bộ kiểm thử `tests/test_edge_v3.py` + `tests/test_edge_joint.py`: **8 passed**. Kiểm tra toán tử/projection, artifact bất biến, group folds/vote/metrics; lưới nhỏ so với sklearn trực tiếp; số lần tính láng giềng; phạm vi dữ liệu truyền vào inner selection; phân giải hòa xác định. Notebook chạy toàn bộ bằng kernel mới; kiểm tra thêm coverage lưới thật và kết quả tuần tự so với v3.

Nội dung slide Edge-KNN đã cập nhật trong `presentation/EDGE_KNN_SLIDES.md` với số liệu Joint và đối chứng trên. `presentation/SLIDES_OUTLINE.md` là dàn ý SVM cũ nên giữ nguyên. Không có tệp PPTX/PDF Edge-KNN trong workspace để sửa trực tiếp.

## Giới hạn và chạy lại

Test đã từng được xem ở các phiên bản trước; không mô tả là đánh giá mù hoàn toàn. Bốn cặp audit chưa xác minh vẫn là giới hạn. Edge Projection mất bố cục hai chiều, nhạy với nền/chi tiết mảnh/góc nhìn. RGB/PCA không bảo đảm cải thiện trên dữ liệu mới.

```bash
python -m pip install -r requirements-edge-knn.txt
# Chỉ đặt khi dataset nằm ngoài đường dẫn mặc định:
export VLR40_ROOT="/duong/dan/VLR-40"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_edge_notebook.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_edge_v3.py tests/test_edge_joint.py -q
```

Môi trường tái lập: Python 3.14.7, numpy 2.2.6, pandas 2.3.2, sklearn 1.6.1, OpenCV 5.0.0; xem `cs231_v3/requirements-tested.txt`. Có thể xóa `cs231_joint/feature_cache/` để tính lại ảnh, giữ audit/manifest/folds và các artifact khóa. Nếu đổi dữ liệu/lưới/quy trình, dùng phiên bản kết quả mới thay vì sửa artifact đã khóa.
