# Edge–KNN v3 — báo cáo hoàn thiện và kiểm chứng

Ngày 28/11/2026. Notebook `CS231_Edge_KNN_Baseline.ipynb` giữ đúng bài toán 40 hãng trên ảnh crop VLR-40 v3, 128×128, bốn detector, Edge Projection 256 chiều, L2 và KNN Euclidean. Không thêm biểu diễn hoặc classifier mới. RGB và alignment chỉ ở cuối phần thực nghiệm.

## Kết quả chính

- Dữ liệu sau audit: **3970 ảnh**, gồm 1970 phát triển và đủ 2.000 official test. Loại 1 exact duplicate và 29 near-duplicate train với test được xác nhận; không loại từ hash gần đơn thuần.
- Đã sàng lọc **7,998,000 cặp** bằng dHash≤5 hoặc pHash≤6, tìm 108 ứng viên. Hợp nhất lịch sử: 114 cặp có quyết định/lý do; đã xem 52 cặp mới và xem đầy đủ năm cặp phân vân của v2. Còn **4 cặp chưa đủ bằng chứng**, không báo audit đã hoàn toàn resolved.
- Kiểm chứng thuật toán: **78 PASS, 0 FAIL**. Unit test: **27 passed**, chạy với FutureWarning thành exception. Notebook thực thi tuần tự từ kernel trống, không allow_errors; kiểm tra code/output cuối ở `execution_check.json`.
- Nested Group CV 5×3: Accuracy **0.4102 ± 0.0211**, Macro-F1 **0.4185 ± 0.0223** (mean ± sample std giữa folds, không phải CI).

| model | accuracy | macro_precision | macro_recall | macro_f1 | correct | incorrect |
|---|---|---|---|---|---|---|
| main | 0.4170 | 0.5026 | 0.4170 | 0.4252 | 834 | 1166 |
| improved | 0.4435 | 0.5266 | 0.4435 | 0.4511 | 887 | 1113 |

Baseline chính: **Gray, P2, LoG σ=1.0 (kernel 7×7), Laplacian 4-neighbors, K=9, distance**. Cấu hình bổ sung: cùng tham số, **RGB maximum fusion + PCA vùng ảnh thật**. Hai cấu hình đã khóa trước test và fit toàn bộ phát triển.

## 1. Nguồn và đối chiếu môn học

Tìm thấy slide chính thức trong `/home/minhnq/School/CS231/PDF`. Đã trích văn bản các tài liệu, đọc phần liên quan ở T2/T3 (ảnh/màu), T4 (độ đo), T5 (KNN), T6 (cạnh/feature), T8 (cửa sổ lọc/padding), xem trực tiếp trang kernel/code và trang có quy ước cần kiểm tra. `course_sources.json` ghi tên, số trang, đường dẫn và SHA. Không tải tài liệu thay thế.

| component | document | slides | course_content | notebook_parameters | correspondence | change_or_limit |
|---|---|---|---|---|---|---|
| RGB/Gray | T2.Anhso.pdf | 59–63 | Ảnh mức xám 256 mức | cv2 RGB2GRAY uint8 | Khái niệm phù hợp; trọng số và làm tròn là OpenCV | Không gán công thức chuyển đổi cụ thể cho slide |
| Correlation/filtering | T8.Classification - CNN.pdf; T6.Dac trung Canh.pdf | 10–19; 39–40 | Cửa sổ kernel; ví dụ filter2D/convolve | filter2D CV_32F, replicate | Có khác quy ước lật kernel/dấu | Ghi y tăng xuống; convolution đảo dấu Sobel |
| Sobel | T6.Dac trung Canh.pdf | 34,39 | Gx,Gy 3×3; hypot; max scaling | kernel34, float signed, magnitude L2 | Magnitude tương đương sau L2 với scale dương | Không lượng tử/clipping uint8; hướng không làm feature |
| Laplacian | T6.Dac trung Canh.pdf | 38 | Đạo hàm bậc hai; 4-neighbors | response có dấu, abs để chiếu | Kernel trùng; abs là lựa chọn khai thác feature | Không gọi là zero-crossing; slide38 không bắt buộc zero-crossing |
| Gaussian/LoG | T6.Dac trung Canh.pdf | 27 | LoG được liệt kê, không cho sigma/kernel | sigma .5,.8,1,1.5,2; k=2ceil(3sigma)+1 | Tham số do nhóm thiết kế để kiểm chứng | Không gọi sigma1/kernel5 là yêu cầu người dùng |
| Canny | T6.Dac trung Canh.pdf | 2,27 | Optimal Edge Detection: Canny | Gaussian riêng, aperture3, L2, lưới ngưỡng | Slide không trình bày chi tiết năm bước/ngưỡng | Năm bước theo OpenCV; kiểm tra NMS/hysteresis có kiểm soát |
| Edge Projection | T6.Dac trung Canh.pdf | 43–45 | row_sum nối col_sum; ảnh256 | ảnh128,256chiều, L2 | Cùng cách chiếu, kích thước nhóm chọn | Giải thích mất cấu trúc cục bộ và ảnh hưởng xoay |
| KNN/Euclidean | T5.Classification_KNN_ Linear Classifier.pdf | 4,9–15 | K lân cận; uniform/distance; CV chọn K | Euclidean; K1..41 và nhánh61/81 | Cùng thuật toán; chọn trên CV phát triển | Giải thích zero distance và tie theo thứ tự nhãn sklearn |
| Resize/padding/L2 | T8.Classification - CNN.pdf; T6.Dac trung Canh.pdf | 18–19;45 | Padding và phép chiếu | 128 bảo toàn tỉ lệ; P0/P1/P2, L2 | Thiết kế nhóm, không phải toàn bộ slide quy định | Chọn policy chung chỉ trong inner/final CV |
| Nested Group CV | T5.Classification_KNN_ Linear Classifier.pdf | 15 | Dùng cross-validation chọn K | outer5/inner3 SGKF | Mở rộng protocol để kiểm soát lựa chọn/leakage | Không gán nested/group CV cho slide |
| Độ đo đánh giá | T4.Classification.pdf | 22–25,31,33–45,52,61–63 | Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1 điều hòa; macro trung bình theo lớp | Accuracy, Macro-P/R/F1 đủ40nhãn; zero_division0; CM hàng thật/cột dự đoán | Theo định nghĩa và ví dụ61–62; kiểm tra độc lập bằng sklearn | Ở lớp Dog, bảng63 đảo phân số P/R so với61–62; theo định nghĩa, không sao chép nhầm |

T6/39 dùng convolution, Ky khác dấu với kernel ở T6/34 và chuẩn hóa magnitude về 255. V3 định nghĩa correlation, y tăng xuống; dấu được test bằng bước sáng/ramp và so cv2.Sobel. Hệ số dương theo ảnh triệt tiêu sau projection + L2; clipping/lượng tử không tương đương nên giữ float. Ở lớp Dog của bảng tổng hợp T4/63, hai phân số Precision/Recall bị đảo so với ví dụ T4/61–62; v3 theo định nghĩa TP/(TP+FP), TP/(TP+FN), được so scikit-learn trong test.

## 2. Audit và thay đổi dữ liệu

`edge_v3_audit.py` quét độc lập file nguồn: giải mã EXIF→RGB, kích thước, file SHA, pixel SHA có kích thước, kiểm tra 40 lớp × 50 ảnh mỗi official split và xung đột nhãn theo exact hash. Không sửa ảnh/nhãn/test. `write_locked()` từ chối thay nội dung file đã khóa và dùng chế độ tạo file độc quyền.

Năm cặp phân vân v2:

| Cặp | Quyết định v3 | Bằng chứng / giới hạn |
|---|---|---|
| Peugeot test010 – train015 | uncertain | Hình sư tử giống nhưng mặt/nền/phản chiếu khác. ORB không phân biệt được thiết kế chung và cùng ảnh. Giữ ảnh. |
| Saab test088 – train077 | distinct | Huy hiệu in xanh so với mặt đen phản chiếu, chữ và vật liệu khác. Nhiều match ORB không đủ kết luận duplicate. |
| Saab test088 – train087 | distinct | Mặt in phẳng so với kim loại nổi, chữ nổi/vết mòn và nền khác. |
| LandRover train005 – train011 | near_duplicate, group | Vệt phản chiếu, bụi/chi tiết nền và quan hệ crop/phối cảnh tương ứng. 995 RANSAC inliers chỉ là bằng chứng hỗ trợ. Giữ cả hai, cùng group. |
| Saab train055 – train087 | distinct | Chữ trắng in và phản chiếu người khác huy hiệu nổi có vết mòn. |

Ảnh gốc đầy đủ của năm cặp: `audit_evidence/uncertain_0.png` … `uncertain_4.png`; ORB và residual: `audit_evidence/uncertain_orb.csv`. Mọi cặp có ảnh riêng theo đường dẫn `evidence` trong `audit.csv`. Kết luận của sáu cặp mới chạm test làm loại thêm sáu ảnh train so v2:

| relative_path | change |
|---|---|
| train/Chevrolet/Chevrolet (055).JPG | excluded |
| train/Jeep/Jeep (037).JPG | excluded |
| train/Kia/Kia (023).JPG | excluded |
| train/Lamborghini/Lamborghini (009).JPG | excluded |
| train/Nissan/Nissan (017).JPG | excluded |
| train/Peugeot/Peugeot (00).JPG | excluded |

Bốn cặp chưa xác minh được giữ:

| relative_a | relative_b | reason |
|---|---|---|
| test/Abarth/Abarth (092).jpg | train/Abarth/Abarth (091).jpg | Cùng đồ họa bọ cạp nhưng nền và màu khác; chưa xác minh nguồn hoặc ảnh được chỉnh màu. |
| test/Lamborghini/Lamborghini (024).JPG | test/Lamborghini/Lamborghini (030).JPG | Cùng kiểu khiên/bò, nền đỏ/xanh có thể thay; chưa đủ dấu riêng xác nhận biến thể cùng ảnh. |
| test/Peugeot/Peugeot (010).JPG | train/Peugeot/Peugeot (015).JPG | Hai bề mặt sư tử có phản chiếu/vết bề mặt khác nhau. ORB chỉ khớp một phần hình học chung; không đủ xác nhận cùng vùng ảnh. |
| test/Skoda/Skoda (050).JPG | train/Skoda/Skoda (071).JPG | Logo cùng hình và góc nhìn nhưng chưa đủ chi tiết riêng để xác nhận cùng vùng ảnh; giữ, ghi giới hạn. |

Không có cặp được xác nhận thuộc loại cùng nguồn nhưng khác logo instance trong tập ứng viên này. Đây vẫn là một loại quan hệ riêng trong chính sách, không bị gộp thành duplicate. Các quan hệ test–test gần trùng vẫn giữ đầy đủ 2.000 test, được gom nhóm khi bootstrap.

Coverage và khả năng bỏ sót:

| transform | sum | count | mean |
|---|---|---|---|
| brightness_0.7 | 40 | 40 | 1.0000 |
| crop_3percent | 25 | 40 | 0.6250 |
| jpeg_q45 | 40 | 40 | 1.0000 |
| resize | 40 | 40 | 1.0000 |
| rotate_3deg | 30 | 40 | 0.7500 |

Phép thử gồm một ảnh train/hãng × 5 biến thể, không đưa vào KNN. Crop 3% và xoay 3° chưa có recall 100%; audit không chứng minh mọi nguồn độc lập. Ngưỡng hash chỉ sàng lọc. pHash/ORB hoàn toàn ngoài classifier.

## 3. Preprocessing và protocol lựa chọn

Profiling phát triển lưu width/height, w/h, padding ratio, mean/std cường độ và variance Laplacian (chỉ báo sắc nét), bảng theo lớp. Không loại ảnh từ thống kê. Ngưỡng tertile phân nhóm lỗi test được tính từ phát triển và khóa trước test.

- P0: replicate pad rồi dò toàn ảnh. P1: P0 nhân valid mask; vẫn có ảnh hưởng convolution và hysteresis qua pad. P2: dò vùng thật trước rồi zero-pad edge map; vẫn sử dụng border replicate ở biên vùng thật.
- Policy chung được chọn trong inner CV theo trung bình đều bốn detector tại K=3/uniform. Các outer folds chọn P1 hoặc P2; final CV chọn P2. Không chọn bằng outer test.
- LoG σ=(0.5,0.8,1,1.5,2), kernel 2ceil(3σ)+1, miền hỗ trợ ±3σ. Canny σ=(0.8,1,1.5) × 6 cặp ngưỡng; aperture=3, L2, Gaussian riêng một lần. Gradient train được mô tả, không dùng thống kê outer validation để đổi lưới.
- Trong policy đã chọn: chọn params mỗi detector ở K3/uniform; tiếp theo K/weights; rồi xếp hạng detector bằng mean Macro-F1, Accuracy, thứ tự cấu hình. Đây là tìm kiếm theo bước, không đảm bảo tối ưu joint grid.
- K=(1,3,5,7,9,11,15,21,31,41); nếu best detector ở 41, thử nhánh định trước 61/81. Kiểm tra K≤train trong mỗi fold.
- Outer 5 / inner 3 SGKF, final group CV 5. `outer_folds.csv`, `inner_folds_0..4.csv`, `final_cv_folds.csv` khóa theo dữ liệu; group không giao nhau, đủ lớp, không có official test.
- Feature cache chứa manifest + image identities/order + source/feature version + preprocessing + detector/full params + màu + alignment/full params + thư viện. Có sidecar JSON, assert shape/finite/norm. Test đổi sigma/padding/màu/alignment/thứ tự/manifest tạo key khác. Đã đối chiếu thêm 400 tổ hợp detector/fold/K/weights trên dữ liệu thật (157,600 dự đoán) với KNeighborsClassifier.predict: 0 khác biệt; xem real_cv_vote_verification.csv.

Số dòng kết quả fold của các bước tìm kiếm được tính từ file thực tế: **2340**; chi tiết ở `experiment_inventory.csv`, không dùng con số cấu hình v2.

| outer_fold | configuration | accuracy | macro_precision | macro_recall | macro_f1 |
|---|---|---|---|---|---|
| 0 | {"alignment":false,"color_mode":"gray","detector":"log","k":9,"padding":"P1","params":{"sigma":0.8},"weights":"distance"} | 0.4442 | 0.5480 | 0.4451 | 0.4570 |
| 1 | {"alignment":false,"color_mode":"gray","detector":"log","k":11,"padding":"P2","params":{"sigma":0.8},"weights":"distance"} | 0.3980 | 0.5189 | 0.3957 | 0.4137 |
| 2 | {"alignment":false,"color_mode":"gray","detector":"log","k":9,"padding":"P2","params":{"sigma":0.8},"weights":"distance"} | 0.4061 | 0.5041 | 0.4079 | 0.4114 |
| 3 | {"alignment":false,"color_mode":"gray","detector":"log","k":5,"padding":"P1","params":{"sigma":0.8},"weights":"distance"} | 0.3889 | 0.4668 | 0.3908 | 0.3989 |
| 4 | {"alignment":false,"color_mode":"gray","detector":"log","k":9,"padding":"P2","params":{"sigma":0.8},"weights":"distance"} | 0.4137 | 0.5048 | 0.4158 | 0.4113 |

Nested scores đánh giá quy trình chọn Gray; final CV và supplement dùng để lựa chọn, không phải kết quả độc lập sau lựa chọn. OOF có đúng một dự đoán mỗi ảnh phát triển. Độ lệch chuẩn fold không được diễn giải là CI.

## 4. RGB và Alignment

Giữ bốn finalist detector của phần chính, không tune lại grid cho RGB/PCA. So A/B/C/D trên cùng K, weights, params, policy, folds. Maximum fusion có thể giữ cạnh màu nhưng bỏ kênh nguồn và giữ nhiễu mạnh.

| detector | condition | mean | std |
|---|---|---|---|
| canny | A | 0.2938 | 0.0198 |
| canny | B | 0.2922 | 0.0324 |
| canny | C | 0.3018 | 0.0085 |
| canny | D | 0.3061 | 0.0223 |
| laplacian | A | 0.3777 | 0.0175 |
| laplacian | B | 0.3857 | 0.0121 |
| laplacian | C | 0.3928 | 0.0205 |
| laplacian | D | 0.4037 | 0.0190 |
| log | A | 0.4211 | 0.0116 |
| log | B | 0.4329 | 0.0120 |
| log | C | 0.4258 | 0.0152 |
| log | D | 0.4384 | 0.0096 |
| sobel | A | 0.3935 | 0.0107 |
| sobel | B | 0.4151 | 0.0189 |
| sobel | C | 0.4000 | 0.0146 |
| sobel | D | 0.4169 | 0.0177 |

PCA chỉ dùng vùng ảnh thật trước padding; không dùng nhãn. Sửa nghiêng nhỏ về trục ngang hoặc dọc gần nhất, bỏ qua ảnh tròn/trục không rõ; kiểm tra dấu bằng ellipse ±12°. Canvas mở rộng và log scale, angle/status/reason. Không bảo đảm trục PCA là hướng logo; nền thật có thể chi phối, 180° không xác định và phép xoay có thể đổi scale.

Quy tắc chấp nhận cải tiến được khóa trước test: matched mean F1 gain≥0,005 và tăng ở ≥4/5 folds, đồng thời điểm CV vượt baseline chính. Supplement là kết quả thăm dò vì finalist được chọn bằng cùng tập phát triển; không gọi là outer đánh giá độc lập cho RGB/PCA. Cấu hình RGB+PCA của LoG đủ điều kiện trong protocol này.

## 5. Test và độ bất định

Tối đa hai cấu hình; `selection_before_test.json` khóa manifest/folds/protocol, params, màu/alignment, K/weights, feature và ngưỡng thuộc tính. Fit toàn bộ phát triển. Không dùng test để thay cấu hình, kể cả trong các lần chạy xác minh lại.

| comparison | metric | point | ci_low | ci_high | replicates | groups |
|---|---|---|---|---|---|---|
| main | accuracy | 0.4170 | 0.3959 | 0.4391 | 2000 | 1989 |
| main | macro_f1 | 0.4252 | 0.4012 | 0.4452 | 2000 | 1989 |
| improved | accuracy | 0.4435 | 0.4214 | 0.4653 | 2000 | 1989 |
| improved | macro_f1 | 0.4511 | 0.4270 | 0.4703 | 2000 | 1989 |
| improved-main paired | accuracy | 0.0265 | 0.0090 | 0.0425 | 2000 | 1989 |
| improved-main paired | macro_f1 | 0.0259 | 0.0073 | 0.0437 | 2000 | 1989 |

Bootstrap 2.000 lần paired theo 1.989 nhóm test có liên hệ đã ghi nhận, seed42, cùng resample cho hai cấu hình; CI percentile điều kiện trên tập test hiện tại. Macro-F1 luôn đủ 40 labels, zero division=0. Không bao hàm hết bất định từ lựa chọn mô hình hay nguồn còn chưa biết.

| both_correct | both_wrong | main_wrong_improved_correct | main_correct_improved_wrong |
|---|---|---|---|
| 706 | 985 | 181 | 128 |

Chênh Accuracy +2,65 điểm phần trăm; CI paired khoảng +0,90 đến +4,25 điểm. Chênh Macro-F1 khoảng +0,0259, CI khoảng +0,0073 đến +0,0437. Đây là bằng chứng chênh dương có điều kiện trên test đã quan sát của dự án, không phải xác nhận trên nguồn dữ liệu mới hay chứng minh lợi ích nhân quả của alignment riêng lẻ.

## 6. Phân tích lỗi và thời gian

Đã xem **120/1.113 ảnh sai** của cấu hình bổ sung, lấy mẫu ngẫu nhiên đơn không hoàn lại seed42. Mỗi ảnh có cùng xác suất chọn; không cần trọng số phân tầng. Ghi nhận xét trực tiếp từng ảnh trên contact sheet và ràng buộc path/fileSHA/prediction/selection SHA; không tạo nhãn nguyên nhân tự động để hoàn thành thống kê.

| tag | count | denominator | fraction_of_reviewed_errors |
|---|---|---|---|
| background_interference | 23 | 120 | 0.1917 |
| similar_logo_shape | 0 | 120 | 0.0000 |
| rotation | 21 | 120 | 0.1750 |
| perspective_distortion | 25 | 120 | 0.2083 |
| low_contrast | 11 | 120 | 0.0917 |
| blur | 17 | 120 | 0.1417 |
| reflection | 63 | 120 | 0.5250 |
| fine_details | 47 | 120 | 0.3917 |
| edge_projection_limitation | 0 | 120 | 0.0000 |
| unknown | 2 | 120 | 0.0167 |

Các nhóm có thể chồng lấp, mẫu số luôn 120 ảnh đã xem. Nhãn background_interference ghi nhận nền có cấu trúc nhìn thấy, không chứng minh nền gây sai. “similar_logo_shape” và “edge_projection_limitation” không được gán như quan sát chỉ từ ảnh gốc, nên số 0 không có nghĩa mô hình không chịu các hạn chế đó. Unknown là không có đặc điểm bất thường rõ; mọi giả thuyết nguyên nhân tách khỏi quan sát.

`main/improved_per_class.csv`: đủ 40 hãng, support/correct/incorrect/P/R/F1/error rate, nhãn nhầm nhất, số lượng/tỉ lệ trên support. Confusion matrix có count và chuẩn hóa theo nhãn thật. Ở cấu hình bổ sung, RollsRoyce có F1 cao nhất (0,7872; đúng 37/50), còn Lexus thấp nhất (0,1846; đúng 6/50), trong đó 12/50 Lexus bị dự đoán Saab. Jaguar có recall 20/50 nhưng F1 khoảng 0,1990 vì còn thu hút nhiều dự đoán sai từ hãng khác; đây là phân biệt precision/recall, không chỉ đếm số đúng. Các hình logo có vòng/oval hoặc đầu báo có thể gần nhau sau phép chiếu, nhưng cần xem từng query/láng giềng để đánh giá giả thuyết hình dạng. `*_attribute_errors.csv` dùng tất cả ảnh trong mỗi nhóm làm mẫu số, ghi số lớp có mặt; không báo Macro-F1 40 lớp cho nhóm thiếu lớp.

`knn_case_*.png`, `neighbors_*.csv`, `votes_*.csv` hiển thị query, edge, projection và đầy đủ K láng giềng/khoảng cách/trọng số/tổng phiếu, assert nhãn thắng đúng dự đoán. Các logo khác hãng gần vector chỉ là minh họa thực tế; ví dụ hai đường chéo 2×2 có cùng row/col sums là chứng minh chính xác mất thông tin của projection.

Timing median trên cùng 200 ảnh, 1 thread, một warm-up rồi ba repeats; decode/preprocess/feature/predict tách riêng, tái tính feature không đọc cache. Có thể còn OS file cache; không gọi là cold-disk benchmark. Dự đoán từ đường benchmark được đối chiếu với đường feature chính.

| model | repeat | images | threads | decode_s | preprocess_s | feature_s | prediction_s |
|---|---|---|---|---|---|---|---|
| main | 1.0000 | 200.0000 | 1.0000 | 0.0889 | 0.0504 | 0.0117 | 0.0052 |
| improved | 1.0000 | 200.0000 | 1.0000 | 0.0899 | 0.1434 | 0.0232 | 0.0052 |

## 7. Tái lập, bảo toàn project và thay đổi code

- Tái chạy độc lập: **PASS**, quét lại 4.000 ảnh, audit/fold/check khớp, tái tính feature từ ảnh gốc (bỏ qua feature files), hai cấu hình mỗi cấu hình 2.000 dự đoán, **0 mismatch**. `reproducibility_report.json` và `reproducibility_runs/` lưu chi tiết.
- Kiểm tra notebook: mọi code cell chạy tuần tự, không allow_errors; output cũ bị xóa trước chạy, không bỏ qua cell lỗi. Các ảnh và bảng trong notebook sinh từ code hoặc artifact đúng định danh.
- Sửa `edge_audit.py` bằng DataFrame ownership rõ ràng/.assign/.loc; `write_locked` không ghi đè. `validate_manifest` kiểm tra null group/pixel, alias nhất quán và exact pixel qua splits.
- Sửa các phép ghi cột trong `crops.py`, `prepare.py`, `vlr40.py` để loại warning khi chạy bộ test đầy đủ; không đổi chính sách cũ của SVM/CNN. V3 dùng audit riêng, không chạy prepare cũ để ghi đè v3.
- Main environment ban đầu thiếu pytest và scikit-image cho bộ test toàn repo; đã cài dependencies và chạy đủ tests. OpenCV hiện tại là 5.0.0; requirements-edge-knn đã cho phép <6, ghi versions thật trong provenance. Không đổi Copy-on-Write hoặc suppress warning.
- Cảnh báo startup `IPKernelApp` về TCP transport thuộc môi trường kernel, không phải warning DataFrame/thuật toán; được giữ trong log. Không có warning tính đúng đắn còn lại trong notebook hoặc bộ test.
- Không sửa/di chuyển/xóa ảnh gốc. CNN notebook và configs cũ kiểm tra SHA không đổi. Không sửa checkpoint hoặc điểm SVM/CNN cũ. Kết quả v2 và notebook cũ bảo toàn.
- Manifest v3 `development/test` và SGKF folds cố ý không tráo vào pipeline holdout cũ. Muốn so sánh SVM/CNN trên v3 cần nghiên cứu riêng dùng cùng folds và chạy lại; chưa có điểm SVM/CNN v3.

```bash
python -m pip install -r requirements-edge-knn.txt
# Bộ test toàn repo còn dùng dependencies trong pyproject.toml:
python -m pip install -e '.[dev]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -W error::FutureWarning
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_edge_notebook.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/check_edge_v3_reproducibility.py
```

Phiên bản Python/NumPy/pandas/Pillow/OpenCV/scikit-learn/SciPy/threadpoolctl/Jupyter, source hashes, seed, Git commit/status và artifact hashes: `provenance_*.json` và snapshot bất biến của từng lần gọi trong `provenance_history/` (file tên ổn định chỉ trỏ lần mới nhất). Nguồn ban đầu và trạng thái Git: `source_before.json`, `git_status_before.txt`. `source_changes.csv` giải thích file thay đổi. Dữ liệu cần có ở vị trí mặc định hoặc `VLR40_ROOT`. Slide nguồn nằm ngoài repo; hashes trong artifact cho đối chiếu tại máy hiện tại. Không nhúng/tải slide thay thế.

## 8. Danh mục bàn giao

| Nội dung | File trong `edge_knn_results/cs231_v3/` trừ khi ghi khác |
|---|---|
| Notebook | `../../CS231_Edge_KNN_Baseline.ipynb` |
| Đối chiếu slide | `slide_correspondence.csv`, `course_sources.json` |
| Audit | `audit.csv`, `audit_summary.json`, `audit_coverage.json`, `audit_transform_probes.csv`, `audit_evidence/` |
| Quyết định người xem | `../../configs/vlr40_edge_audit_v3.csv`, `audit_decisions_input.csv` |
| Dữ liệu/folds | `raw_metadata.csv`, `split_manifest.csv`, `manifest_changes_v2.csv`, `outer_folds.csv`, `inner_folds_*.csv`, `final_cv_folds.csv` |
| Kiểm chứng | `algorithm_verification.csv`, `pytest.log`, `canny_controlled_checks.png` |
| Preprocessing/profiling | `development_profile.csv`, `*_profile_by_class.csv`, `padding_edge_diagnostics.csv`, `padding_comparison.png`, `final_selection/padding_*.csv` |
| Sigma/threshold/KNN | `gaussian_kernels.csv`, `train_gradient_distribution.csv`, `detector_parameter_summary.csv`, `knn_cv_all.csv`, `final_selection/*_folds.csv` và plots |
| Nested CV | `nested_outer_results.csv`, `nested_summary.csv`, `nested_oof_predictions.csv`, `outer_*_selection/` |
| RGB/PCA | `supplementary_folds.csv`, `supplementary_matched_deltas.csv`, `supplementary_candidates.json`, `alignment_development.csv` |
| Khóa và test | `experiment_protocol.json`, `main_selection.json`, `selection_before_test.json`, `test_summary.csv`, `*_test_predictions.csv` |
| Báo cáo/lỗi | `*_per_class.csv`, `*_classification_report.csv`, `*_confusion_*.csv/png`, `*_attribute_errors.csv`, `error_analysis.csv`, `error_tag_summary.csv`, `error_evidence/`, `knn_case_*`, `neighbors_*`, `votes_*` |
| Độ bất định/timing | `bootstrap_intervals.csv`, `paired_outcomes.json`, `timing_medians.csv`, `*_timing_repeats.csv` |
| Tái lập/log | `notebook_execution.log`, `research_execution.log`, `test_execution.log`, `reproducibility_execution.log`, `reproducibility_report.json`, `execution_check.json`, `provenance_*.json` |

## 9. Tự đánh giá theo tám tiêu chí

Không chấm điểm 10/10; đánh giá bằng bằng chứng và giới hạn:

| Tiêu chí | Hoàn thành / kiểm tra PASS | Chưa PASS hoặc giới hạn | Đề xuất có căn cứ |
|---|---|---|---|
| Bám môn học | Kernel T6/34,38, feature43–45, KNN T5, độ đo T4; bảng11 thành phần | Gaussian/Canny params và nested CV là thiết kế nhóm, không có chi tiết đầy đủ trong slide | Giữ phân biệt slide/API/thiết kế, không thêm mô hình |
| Thiết kế khoa học | Nested SGKF5×3; inner selection; finalCV; lock trước test; matched supplements | Search theo bước không tối ưu joint; supplement có selection bias phát triển | Nếu cần xác nhận cải tiến, protocol mới trên nguồn độc lập |
| Cleaning/leakage | Quét4.000, screening7.998.000pairs;114decisions; group folds; không xóa uncertain | Còn4cặp, probe crop/xoay bỏ sót; thiếu metadata nguồn | Chỉ cập nhật quyết định khi có ảnh nguồn/đặc điểm độc nhất |
| Preprocessing | Profiling, P0/P1/P2 chọn trong inner; mask/biên/scale PCA lưu | P2 vẫn có border; PCA có thể theo nền | Không thêm tự động xử lý phức tạp nếu chưa có ablation |
| Thuật toán đúng | 78 checks và27 unit tests; independent scores/votes/cache; warnings thành lỗi | NMS toy dùng gradient kiểm soát, không tự triển khai Canny toàn bộ | Giữ OpenCV chuẩn, kiểm chứng khi đổi phiên bản |
| Phân tích kết quả | Fold mean/std/OOF,40hãng, thuộc tính đủ mẫu số,120ảnh review,KNN votes,paired group bootstrap | Nhận xét contact-sheet không phải nhãn nguyên nhân; test đã quan sát | Không suy nhân quả hay tổng quát hóa sang nguồn mới |
| Đơn giản/trình bày | Notebook20mục, hàm tái sử dụng, không class/framework mới | Audit/CV/analysis dài, cần module để notebook đọc được | Trình bày core pipeline trước, artifact chi tiết dùng khi hỏi |
| Tái lập | Fresh kernel; source/versions/locks; replay audit/folds/uncachedfeatures/pred0mismatch | Cần dữ liệu cục bộ, slide ngoài repo; chưa chứng minh bitwise qua mọi OS/version | Dùng versions ghi nhận, kiểm tra lại khi chuyển môi trường |

Không có kiểm tra bắt buộc về thuật toán/fold/dự đoán nào còn FAIL. Các giới hạn audit/nguồn và tính độc lập đánh giá được giữ nguyên, không đổi thành tuyên bố đã giải quyết.
