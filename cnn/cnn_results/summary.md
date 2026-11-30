# Kết quả CS231 – CNN

Dữ liệu và fold của Edge-KNN v3 (khớp bản v3 đã khóa trước test): 1970 ảnh phát triển, 2000 ảnh test, 5 fold StratifiedGroupKFold; manifest SHA-256 `348c720e13c1`, fold SHA-256 `2450677b9519`.

**Cấu hình được chọn bằng 5-fold CV: ResNet18 (pretrained) · RGB** (Macro-F1 CV = 0.9863 ± 0.0086).

| Mô hình | Vai trò | Macro-F1 CV (cùng fold) | Test Accuracy | Test Macro-F1 | Đúng / Tổng |
|---|---|---:|---:|---:|---:|
| ResNet18 (pretrained) · RGB | CNN được chọn | 0.9863 ± 0.0086 | 0.9895 | 0.9895 | 1979/2000 |
| SimpleCNN (train từ đầu) · Xám | CNN tham khảo | 0.9499 ± 0.0107 | 0.9625 | 0.9626 | 1925/2000 |
| Edge-KNN v3 chính · Xám | baseline chính | 0.4211 ± 0.0116 | 0.4170 | 0.4252 | 834/2000 |
| Edge-KNN v3 bổ sung · RGB + căn chỉnh | baseline bổ sung | — | 0.4435 | 0.4511 | 887/2000 |

- So với Edge-KNN v3 chính · Xám trên test: Macro-F1 0.4252 → 0.9895 (+0.5643, khoảng tin cậy 95% bootstrap theo cụm [+0.5446, +0.5882]); số ảnh đúng 834 → 1979 / 2000.
- So với Edge-KNN v3 bổ sung · RGB + căn chỉnh trên test: Macro-F1 0.4511 → 0.9895 (+0.5384, khoảng tin cậy 95% bootstrap theo cụm [+0.5194, +0.5626]); số ảnh đúng 887 → 1979 / 2000.
- Accuracy test của ResNet18 (pretrained) · RGB: 0.9895 (khoảng tin cậy 95% [0.9849, 0.9935]).
- Trên cùng 5 fold, ResNet18 (pretrained) · RGB cao hơn Edge-KNN v3 chính ở 5/5 fold, chênh Macro-F1 trung bình +0.5652.
- Pretrained so với train từ đầu (cấu hình tốt nhất mỗi loại, Macro-F1 CV): 0.9499 → 0.9863 (+0.0364).
- SimpleCNN (train từ đầu): dùng RGB thay ảnh xám làm Macro-F1 CV thay đổi -0.0206.
- ResNet18 (pretrained): dùng RGB thay ảnh xám làm Macro-F1 CV thay đổi +0.0029.
- So với cấu hình CNN xếp thứ hai (ResNet18 (pretrained) · Xám), cấu hình được chọn cao hơn ở 4/5 fold, trung bình +0.0029; chênh lệch nhỏ hơn độ dao động giữa các fold, nên hai cấu hình gần như tương đương.
- Trọng số pretrained của ResNet18: `gluon_v1b`; độ chính xác số khi train: bf16 (autocast, CPU); thiết bị: cpu.
- Các hãng khó nhất với mô hình được chọn (F1 test thấp nhất): Honda (0.96), Suzuki (0.96), Subaru (0.97).
- Cặp nhầm nhiều nhất: Honda bị đoán thành Suzuki (2 ảnh).
