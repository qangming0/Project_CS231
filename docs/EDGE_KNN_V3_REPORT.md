# Edge–KNN trong đồ án CS231

Notebook chính: `CS231_Edge_KNN_Baseline.ipynb`, gồm khảo sát/audit dữ liệu, tiền xử lý, bốn detector, Edge Projection, KNN/model selection, RGB/Alignment, đánh giá và phân tích lỗi.

## Dữ liệu và phương pháp

[VLR-40 v3](https://doi.org/10.17632/dr233ns3g6.3) có 4.000 ảnh crop logo thuộc 40 hãng. Sau audit còn 1.970 ảnh development; giữ đủ 2.000 official test. Không sửa ảnh nguồn hoặc nhãn. Manifest, group ID, quyết định audit và folds được giữ nguyên. Những cặp chưa xác minh được ghi nhận là giới hạn, không tự động loại ảnh.

Resize giữ tỉ lệ về cạnh dài 128 (area khi giảm, linear khi tăng), padding replicate. So sánh P0 (giữ cạnh padding), P1 (xóa cạnh ngoài vùng thật sau lọc), P2 (lọc vùng thật rồi đặt vào bản đồ 128×128). Sobel dùng magnitude L2; Laplacian dùng kernel 4 láng giềng; LoG là Gaussian rồi trị tuyệt đối Laplacian; Canny dùng Gaussian riêng, aperture=3, L2gradient=True. Edge Projection nối 128 tổng hàng và 128 tổng cột, chuẩn hóa L2; vector 0 giữ nguyên.

Chọn trên development theo thứ tự: padding chung ở K=3 uniform → tham số detector → K/weights từng detector → xếp hạng detector. Tiêu chí là Macro-F1, sau đó Accuracy và thứ tự cấu hình để phân giải hòa. Nested StratifiedGroupKFold: outer 5, inner 3; final CV 5 fold. Seed 42. Lưới K: 1,3,5,7,9,11,15,21,31,41; thử thêm 61,81 nếu tốt nhất tại 41. Chi tiết lưới detector và quy tắc đã khóa nằm trong `experiment_protocol.json`.

Ablation giữ tham số đã chọn, so sánh A=Gray, B=RGB, C=Gray+Alignment, D=RGB+Alignment trên cùng folds. RGB lấy maximum bản đồ cạnh từng kênh. Alignment dùng PCA trên vùng thật, chỉ xoay góc nhỏ ổn định và theo dõi validity mask. Chọn bổ sung nếu gain F1 trung bình ≥0.005, dương ở ≥4/5 fold và vượt điểm baseline CV. Không chọn lại theo test.

## Cấu hình và kết quả

Cả hai mô hình dùng **LoG σ=1, P2, K=9, distance**, khoảng cách Euclidean; refit trên toàn bộ development.

| Mô hình | Accuracy | Macro-F1 | Đúng / test |
|---|---:|---:|---:|
| Grayscale | 0.4170 | 0.4252413761 | 834 / 2.000 |
| RGB + Alignment | 0.4435 | 0.4511353062 | 887 / 2.000 |

Edge Projection mất bố cục hai chiều, có thể nhầm logo gần hình dạng và nhạy với nền/chi tiết mảnh. Phân tích lỗi dùng mẫu ngẫu nhiên tối đa 120 ảnh sai, seed 42, có quan sát thủ công và hình láng giềng. Bootstrap 2.000 lần theo nhóm phụ thuộc test mô tả độ bất định. Test đã từng được xem trong các phiên bản trước; các cặp audit chưa xác minh và lựa chọn bổ sung trên development vẫn là giới hạn cần báo cáo.

## Chạy lại

Từ thư mục gốc, dùng Python ≥3.10 và môi trường đã cài dependencies:

```bash
python -m pip install -r requirements-edge-knn.txt
# Có thể dùng requirements-tested.txt trong thư mục kết quả để khớp môi trường gốc.
export VLR40_ROOT="/đường/dẫn/bất/kỳ/VLR-40"  # Thư mục chứa train/ và test/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_edge_notebook.py
```

Script chạy toàn bộ notebook trong kernel mới và lưu output. Notebook tự tính lại audit, folds, model selection và dự đoán; dừng nếu artifact đã khóa khác nội dung hoặc dự đoán chính thức thay đổi. Cache đặc trưng chỉ giúp tránh tính lại ảnh trong quá trình CV; có thể xóa `feature_cache/` trước khi chạy để tính lại toàn bộ.

`VLR40_ROOT` xác định vị trí ảnh; không cần cấu trúc thư mục của tác giả hoặc symlink. `scan_originals()` chỉ tạo metadata định danh, còn `runtime_paths()` ghép `VLR40_ROOT / relative_path` trong bộ nhớ để đọc ảnh. Không ghi đường dẫn runtime vào manifest.

Các CSV lịch sử (`screen_raw.csv`, `raw_metadata.csv`, `split_manifest.csv` và manifest v2) được giữ nguyên từng byte, kể cả cột `path` cũ. Khi tái lập, `verify_locked_table()` đối chiếu toàn bộ hàng/cột ngoài `path`: relative_path, SHA file/pixel, nhãn, kích thước, hash cảm nhận, nhóm và split. Không bỏ qua thay đổi dữ liệu hoặc quyết định audit. Manifest chính thức vẫn có SHA-256 `348c720e13c1ae63c565105053fc413db019a094d5d726dec0b4b443397bc8dd`; folds và cấu hình khóa trước test vẫn kiểm tra bằng nội dung gốc.

Các kiểm tra tối thiểu về toán tử, projection, group folds, bỏ phiếu KNN và metrics nằm trong `tests/test_edge_v3.py` (`python -m pytest tests/test_edge_v3.py`, cần pytest). Các kiểm tra dữ liệu và so sánh dự đoán chạy ngay trong notebook.

## Những tệp cần giữ

Trong `edge_knn_results/cs231_v3/`:

- `raw_metadata.csv`, `screen_*.csv`, `audit*.csv/json`, `new_candidates_to_review.csv`: dữ liệu nguồn, audit và quyết định; `audit_transform_probes.csv` giữ kết quả đo giới hạn công cụ sàng lọc trước đây.
- `audit_evidence/`: giữ ảnh exact duplicate AlfaRomeo, near-duplicate LandRover (test/train và train/train), cả bốn cặp uncertain, hai đối chiếu Saab dễ nhầm; giữ năm ảnh `uncertain_*.png` và `uncertain_orb.csv` của lần xem thủ công trước. Lý do, người xem và SHA của mọi cặp vẫn có trong `audit.csv` và config v3.
- `split_manifest.csv`, `*_folds*.csv`, `manifest_changes_v2.csv`: ảnh được giữ, group ID và phân chia cố định.
- `experiment_protocol.json`, `main_selection.json`, `selection_before_test.json`, `final_selection/`, `outer_*_selection/`, `nested_*`, `supplementary_*`, các bảng/đồ thị CV: quy trình và bằng chứng lựa chọn tham số.
- `main_*`, `improved_*`, `test_summary.csv`, `bootstrap_intervals.csv`, `paired_outcomes.json`: predictions, metrics, confusion matrix và phân tích kết quả.
- `configs/edge_error_observations_v3.csv`: toàn bộ 120 quan sát thủ công, tag và giả thuyết. Giữ `error_tag_summary.csv`, contact sheet đầu tiên, hai hình KNN #0/#100 và các bảng láng giềng/phiếu bầu. Các hình tiền xử lý/detector/alignment, confusion matrix chuẩn hóa và bảng profile phục vụ báo cáo.
- `environment_versions.json`, `requirements-tested.txt`: môi trường lần thực nghiệm gốc. Protocol gốc có mục timing; phần trình bày hiện tại bỏ benchmark lặp và không tái tạo timing.

Ba tệp `cs231_v2/audit.csv`, `split_manifest.csv`, `split_manifest.meta.json` giữ làm đầu vào lịch sử cho audit v3. Các kết quả ở thư mục `edge_knn_results/` gốc, modules/tests dùng chung và cấu hình official được giữ vì CNN/SVM còn tham chiếu. Quyết định audit và quan sát lỗi v3 nằm trong `configs/`.

Source Edge-KNN còn ba module: `edge_v3_audit.py` cho audit/manifest, `edge_v3.py` cho đặc trưng và CV, `edge_v3_analysis.py` cho ablation và đánh giá. Đã bỏ pipeline audit v2, module kiểm chứng tổng hợp, script replay riêng, bản sao source, lịch sử provenance, execution log, self-assessment và báo cáo trùng lặp.

## Hình tái tạo và phụ thuộc còn lại

Notebook không tạo toàn bộ ảnh audit trong mỗi lần chạy. Khi cần xem một cặp, dùng ngay hàm hiện có trong notebook:

```python
render_evidence(audit[audit.relation.eq("uncertain")], DATA_ROOT, OUT)
# Hoặc render_evidence(audit, DATA_ROOT, OUT) để dựng đủ mọi cặp.
```

Các PNG theo mã cặp chỉ ghép lại hai ảnh gốc kèm nhãn/quan hệ; contact sheet audit cũ không có chú giải riêng ngoài metadata đã lưu nên không giữ bản trùng. `.gitignore` bỏ qua ảnh audit sinh thêm, các trang lỗi sau trang đầu, hình KNN ngoài #0/#100 và confusion matrix dạng counts. `error_gallery()` và `nearest_neighbor_analysis()` vẫn dựng đầy đủ ảnh khi chạy notebook; mọi ảnh đều dùng dataset root hiện tại. Quyết định và ghi chú đánh giá thủ công không bị xóa.

Bỏ các bản tổng hợp trùng: `knn_cv_all.csv` được ghép từ bốn bảng `final_selection/*_knn_folds.csv`; `detector_parameter_summary.csv` và `supplementary_matched_deltas.csv` tính trực tiếp từ các bảng folds; `error_analysis.csv` trùng config quan sát lỗi; `error_analysis_sample.csv` là mẫu chưa gắn ghi chú, có thể dựng lại từ predictions và seed. Notebook hiển thị các tổng hợp cần thiết mà không yêu cầu các CSV này.

Rà soát dependency không tìm thấy module/script/config/test Edge-KNN legacy độc lập còn lại để xóa: ba module v3 và runner hiện dùng trực tiếp; các module và tests khác phục vụ pipeline chung/SVM, CNN đọc manifest, final folds, cấu hình khóa, predictions, bảng LoG và nested summary. Giữ nguyên các thành phần đó và ba artifact v2.
