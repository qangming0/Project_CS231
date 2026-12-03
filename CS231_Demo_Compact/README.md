# Car Logo Lab · CS231

Tải **CS231_Demo_Compact.zip** trong GitHub Releases, giải nén và mở terminal trong thư mục **CS231_Demo_Compact**. Chạy bằng Python 3.11 hoặc 3.12:

```sh
python demo.py
```

Lần đầu có thể cần Internet để cài thư viện vào `.demo-venv`. Trình duyệt mở ứng dụng cục bộ. Nếu trình duyệt chưa mở, nhấp địa chỉ localhost trong terminal. Nhấn Ctrl+C trong terminal để dừng.

Bản ZIP gồm dữ liệu mẫu, mô hình Edge-KNN và ba SVM (LoG, HOG, HSV) theo phần SVM mới trên nhánh main, cache và kết quả đã lưu. CNN dùng dự đoán đã lưu cho ảnh có kết quả tương ứng. Giao diện báo khi thiếu checkpoint để chạy CNN trên ảnh mới.

Nguồn ảnh VLR-40: Vinh Truong Hoang, [Mendeley Data v3](https://data.mendeley.com/datasets/dr233ns3g6/3), CC BY 4.0. Nguồn ảnh Web 100 nằm trong `data/web100/manifest.csv`.

## Đọc và sửa code khi vấn đáp

Trong `CS231_Demo.ipynb`, phần thuật toán có **3 cell**, tương ứng ba tiêu đề:

1. **Edge + KNN:** sửa `EDGE_PARAMS`; các khối giải thích cạnh, căn chỉnh, projection/L2 và bỏ phiếu KNN.
2. **SVM:** sửa `SVM_SELECTED_C` để đổi C mặc định trên giao diện; các hàm LoG/HOG/HSV chứa tham số trích đặc trưng. `SVM_PARAMS` là mặc định khi thử trực tiếp bằng notebook.
3. **CNN:** kiến trúc, tiền xử lý, checkpoint, softmax và Grad-CAM. Tham số train sửa trong `cnn/CS231_CNN.ipynb` ở repo, không phải trong frontend.

Các cell khác chỉ chuẩn bị dữ liệu, cache, đánh giá và kết nối giao diện. Công thức toán và ý nghĩa tham số được chú thích ngay trên từng khối trong cell phương pháp.

Sau khi sửa notebook: **Ctrl+S → Rerun Streamlit → Chạy so sánh**. Frontend đọc cell có tag `backend`; không cần chạy notebook trước. Khởi động lại demo nếu ô nhập còn giữ giá trị cũ. Thay đổi tham số khảo sát không tự cập nhật model live hoặc bảng official. Thay extractor cần chuẩn bị model mới; thay tham số train CNN cần train lại và cập nhật checkpoint/registry.

Slide Edge-KNN local `presentation/EDGE_KNN_SLIDES.md` mô tả joint search với cấu hình khác baseline demo v1.1. Chú thích notebook phân biệt hai cấu hình; không thay số liệu slide bằng điểm của một fold demo.

## Chạy bản code từ Git

```sh
cd CS231_Demo_Compact
python demo.py
```

Nếu chưa có `data/`, launcher tự tải đúng bộ dữ liệu/model của release v1.1 (~200 MB), kiểm tra SHA-256 rồi bổ sung các file còn thiếu. Code notebook/frontend đang sửa không bị ghi đè. Sau lần chuẩn bị đầu, demo dùng dữ liệu local. Lỗi tải có hướng dẫn giải nén ZIP thủ công. Hai checkpoint CNN gốc chưa có trong release: official test có dự đoán CNN đã lưu; ảnh web/tải mới báo thiếu checkpoint.

## Kiểm tra lại

Từ thư mục gốc repo, sau khi đã có dữ liệu:

```sh
python -m pytest tests/test_demo_compact.py -q
python scripts/check_demo_backend.py --output CS231_Demo_Compact/data/backend_checks.json
```

Kiểm tra trình duyệt cần cài thêm Playwright/Chromium, rồi chạy frontend ở terminal khác:

```sh
python -m streamlit run CS231_Demo_Compact/frontend.py --server.port 8513
python scripts/test_demo_browser.py --output CS231_Demo_Compact/data/browser_checks
```

Script trình duyệt mặc định chạy 5 ảnh dataset rồi 25 ảnh Web 100. Thêm `--fresh-manifest` trỏ tới JSON gồm `label`, `path`, `source_url`, `image_url` để chạy các ảnh web mới. Dữ liệu, ảnh chụp, cache và model không đưa vào Git; báo cáo tổng hợp nằm ở `docs/DEMO_TEST_REPORT_2026-12-03.txt`.
