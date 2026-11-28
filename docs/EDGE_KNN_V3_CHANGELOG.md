# Changelog v2 → v3

- Bảo toàn notebook v2, manifest và kết quả cũ; v3 ghi vào `edge_knn_results/cs231_v3/`.
- Đối chiếu slide chính thức T2–T6 và phần lọc/padding T8; giải thích correlation/convolution, dấu gradient và scaling trước L2.
- Quét lại dữ liệu gốc; thêm pHash và probe biến thể train; xem 52 cặp mới và năm cặp phân vân. Không dùng pHash/ORB làm feature KNN.
- Sau audit giữ 3.970 ảnh, gồm 1.970 phát triển và đủ 2.000 test; còn bốn cặp chưa đủ bằng chứng. Mọi quyết định có hash/lý do/ảnh.
- Thay holdout v2 bằng Nested StratifiedGroupKFold 5×3 và final group CV 5; lưu cả outer/inner/final fold assignment.
- So sánh P0/P1/P2, chọn chính sách chung chỉ trong inner/final CV. Profile thuộc tính phát triển và khóa ngưỡng phân nhóm lỗi.
- Khảo sát LoG sigma, Canny sigma/ngưỡng và KNN K đến 41, có nhánh 61/81 định trước nếu chạm biên. Cache ghi đầy đủ định danh/cấu hình và thứ tự ảnh.
- Thêm 78 kiểm chứng thuật toán, kiểm tra cache/vote/metrics và đối chiếu dự đoán CV trên dữ liệu thật với scikit-learn.
- Giữ RGB/PCA là thí nghiệm cuối, không tune lại toàn bộ grid; PCA chỉ dùng vùng ảnh thật, lưu góc/trạng thái/scale.
- Khóa tối đa hai cấu hình trước test. Bổ sung bảng 40 hãng, confusion count/normalized, thuộc tính lỗi với mẫu số đúng, 120 ảnh sai được xem, đủ K láng giềng và tổng phiếu.
- Thêm paired cluster bootstrap và benchmark không đọc feature cache, tách decode/preprocess/feature/predict.
- Sửa DataFrame ownership/.loc/.assign trong audit và các điểm cảnh báo của pipeline cũ; không tắt Copy-on-Write, không suppress warning.
- Không đổi notebook/checkpoint/kết quả SVM/CNN; unit tests kiểm tra pipeline cũ vẫn đạt. Manifest CV v3 không tráo vào config holdout cũ.
- Tái chạy độc lập audit/folds/checks và feature/dự đoán khóa từ ảnh gốc: không khác biệt dự đoán. Chi tiết, giới hạn và tám tiêu chí tại `EDGE_KNN_V3_REPORT.md`.
