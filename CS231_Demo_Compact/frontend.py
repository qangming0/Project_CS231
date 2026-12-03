"""Giao diện duy nhất: mọi thuật toán được đọc từ các cell backend của notebook.
Chạy tại thư mục này: streamlit run frontend.py --server.port 8502
"""
from pathlib import Path
from html import escape
import hashlib
import json
import streamlit as st

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / 'CS231_Demo.ipynb'
st.set_page_config(page_title='CS231 · Car Logo Lab', layout='wide')

@st.cache_resource
def backend(source):
    # Không chạy cell thí nghiệm khi mở UI; chỉ nạp import/hàm được gắn tag backend.
    namespace = {'DEMO_ROOT': ROOT, '__name__': 'compact_backend'}
    for cell in json.loads(source)['cells']:
        if cell['cell_type'] == 'code' and 'backend' in cell.get('metadata', {}).get('tags', []):
            exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), namespace)
    return namespace

source = NOTEBOOK.read_text()
revision = hashlib.sha256(source.encode()).hexdigest()[:10]
b = backend(source)
np, pd, plt = b['np'], b['pd'], b['plt']
st.markdown('<style>' + (ROOT / 'interface.css').read_text() + '</style>', unsafe_allow_html=True)
st.markdown('<header class="labhead"><strong>Car Logo Lab</strong><span>CS231 / Thị giác máy tính</span></header>', unsafe_allow_html=True)
page = st.segmented_control('Không gian làm việc', ['So sánh', 'Đặc trưng', 'Thay tham số', 'Kết quả & lỗi'],
                default='So sánh', label_visibility='collapsed', key='workspace') or 'So sánh'

def selected_image():
    """Một lựa chọn ảnh dùng chung giữa các trang; upload không lưu vĩnh viễn."""
    origin = st.radio('Nguồn ảnh', ['Official test', 'Web 100', 'Tải ảnh lên'], horizontal=True, key='source')
    if origin == 'Tải ảnh lên':
        upload = st.file_uploader('Ảnh JPEG / PNG', type=['jpg', 'jpeg', 'png'],
                                  help='Chọn ảnh đã cắt quanh một logo. Demo phân loại 40 hãng, chưa phát hiện vị trí logo hoặc từ chối hãng lạ.')
        if upload is None:
            st.info('Chọn một ảnh để tiếp tục.'); st.stop()
        return b['open_image'](upload.getvalue()), upload.name, None
    table = b['test'] if origin == 'Official test' else pd.read_csv(ROOT/'data/web100/manifest.csv')
    left, right = st.columns([1, 2])
    label = left.selectbox('Hãng thật', sorted(table.label.unique()), key='image_label_'+origin)
    rows = table[table.label.eq(label)]
    # Manifest web dùng cột relative_path hoặc local_path; đường dẫn được giữ trong data/web100.
    path_column = next(c for c in ('relative_path', 'filename', 'local_path', 'path') if c in rows.columns)
    path = right.selectbox('Ảnh', rows[path_column].tolist(), format_func=lambda value: Path(value).name, key='image_path_'+origin)
    base = b['IMAGE_ROOT'] if origin == 'Official test' else ROOT/'data/web100'
    return b['open_image'](base/path), path, label


def comparison():
    st.title('Khảo sát tham số')
    st.write('So sánh trên development validation; kết quả official test giữ riêng ở trang Kết quả & lỗi.')
    defaults = b['PARAMS']
    method = st.radio('Phương pháp', ['edge', 'svm'], format_func=lambda x: 'Edge + KNN' if x == 'edge' else 'SVM', horizontal=True)
    svm_names = {'log': 'LoG projection', 'hog': 'HOG', 'hsv': 'HSV histogram'}
    if method == 'svm':
        feature = st.selectbox('Đặc trưng SVM', list(svm_names), index=list(svm_names).index(defaults['svm_feature']),
                               format_func=svm_names.get)
    with st.form('parameters_'+revision):
        a, c, d = st.columns(3)
        params = dict(defaults)
        params['fold'] = a.selectbox('Fold validation', list(range(5)), index=int(defaults['fold']))
        if method == 'edge':
            params['k'] = c.number_input('K · số láng giềng', min_value=1, max_value=100, value=int(defaults['k']))
            params['sigma'] = d.number_input('σ · độ làm mượt', min_value=.1, max_value=10., value=float(defaults['sigma']), step=.1)
            params['weights'] = a.selectbox('Trọng số KNN', ['distance', 'uniform'], index=['distance', 'uniform'].index(defaults['weights']))
            params['detector'] = c.selectbox('Bộ dò cạnh', ['log', 'sobel', 'laplacian', 'canny'], index=['log', 'sobel', 'laplacian', 'canny'].index(defaults['detector']))
            params['color_mode'] = d.selectbox('Kênh màu', ['rgb', 'gray'], index=['rgb', 'gray'].index(defaults['color_mode']))
            params['alignment'] = a.checkbox('Căn chỉnh logo', value=defaults['alignment'])
        else:
            params['svm_feature'] = feature
            params['C'] = c.number_input('C · mức phạt SVM', min_value=.000001, max_value=1000.,
                                         value=float(b['SVM_SELECTED_C'][feature]), format='%.6f', step=1.,
                                         key='C_'+feature)
        run = st.form_submit_button('Chạy so sánh', type='primary')
    st.caption('K dùng lại vector đặc trưng; σ cần trích lại vector. C dùng lại vector LoG/HOG/HSV rồi fit lại SVM; '
               'baseline SVM dùng C đã chọn bằng CV (LoG 10, HOG 10, HSV 100). '
               'Thời gian trích đặc trưng có cache không dùng để kết luận thuật toán nhanh hơn.')
    if run:
        baseline = dict(b['BASELINE'], fold=params['fold'])
        if method == 'svm':
            baseline.update(svm_feature=feature, C=b['SVM_SELECTED_C'][feature])
        with st.spinner('Fit và đánh giá trên cùng tập validation…'):
            first = b['evaluate_parameters'](method, baseline)
            second = b['evaluate_parameters'](method, params)
        st.session_state.setdefault('trials', {})[method] = (first, second)
    if method not in st.session_state.get('trials', {}):
        st.info('Gợi ý: giữ mọi thứ mặc định, đổi K từ 9 thành 3 rồi chạy so sánh.' if method == 'edge'
                else 'Gợi ý: chọn HOG, đổi C từ 10 thành 0.1 rồi chạy so sánh.'); return
    first, second = st.session_state.trials[method]
    st.caption(f"Lần chạy đã lưu: {second['summary']['method']} · fold {second['summary']['fold']} · {second['summary']['train_images']} train / {second['summary']['validation_images']} validation")
    changed = {k: f"{first['parameters'][k]} → {v}" for k, v in second['parameters'].items() if v != first['parameters'][k]}
    st.write('Thay đổi:', changed or 'Cùng cấu hình baseline')
    a, c = st.columns(2)
    for col, metric in [(a, 'accuracy'), (c, 'macro_f1')]:
        value = second['summary'][metric]
        col.metric(metric, f'{value:.2%}', f"{100*(value-first['summary'][metric]):+.2f} điểm %")
    table = pd.DataFrame([first['summary'], second['summary']], index=['Baseline', 'Đã đổi'])
    st.dataframe(table, width='stretch')
    st.caption('feature_seconds: đọc cache hoặc trích toàn bộ development; fit_seconds: fit trên train; predict_seconds: dự đoán validation. Không gồm thời gian tải model.')
    errors = pd.DataFrame({'ảnh': second['paths'], 'nhãn thật': second['truth'], 'baseline': first['predicted'], 'đã đổi': second['predicted']})
    st.write(f"Số ảnh thay đổi dự đoán: {(errors.baseline != errors['đã đổi']).sum()}")
    st.dataframe(errors[errors.baseline != errors['đã đổi']], width='stretch')
    st.download_button('Tải kết quả lần chạy CSV', errors.to_csv(index=False), 'parameter_predictions.csv', 'text/csv')


@st.cache_data(show_spinner=False)
def sample_predictions(origin):
    if origin == 'Official test':
        return b['recorded_results']()[1].set_index('relative_path')
    return pd.read_csv(ROOT / 'data/web100/predictions.csv').pivot(
        index='filename', columns='model', values='predicted')

def classify():
    st.title('So sánh dự đoán')
    controls, preview = st.columns([1.4, 1], gap='large')
    with controls:
        selected = st.pills('Phương pháp', list(b['NAMES']), selection_mode='multi',
            default=['edge_rgb', 'hog_svm', 'resnet'], format_func=b['NAMES'].get, key='selected_methods')
        image, name, truth = selected_image()
    with preview:
        view = st.segmented_control('Quan sát ảnh', ['Ảnh gốc', 'LoG', 'HOG'], default='Ảnh gốc', label_visibility='collapsed')
        shown = image
        if view in ('LoG', 'HOG'):
            views = b['feature_views'](image)
            values = views['maps']['log'] if view == 'LoG' else views['hog_image']
            shown = (values - values.min()) / max(float(values.max()-values.min()), 1e-12)
        st.image(shown, width=230)
        st.caption(f'{Path(name).name}  ·  {image.width} × {image.height} px')
    if not selected:
        st.info('Chọn ít nhất một phương pháp để so sánh.')
        return
    # Ảnh ít thông tin vẫn có thể được mô hình gán nhãn; nói rõ giới hạn này.
    pixels = np.asarray(image.resize((64, 64)), dtype=float)
    if pixels.std(axis=(0, 1)).max() < 2:
        st.warning('Ảnh gần như đồng màu, không đủ nét logo để diễn giải dự đoán. Mô hình vẫn có thể gán một trong 40 nhãn.')
    if min(image.size) < 16:
        st.warning('Ảnh quá nhỏ để giữ đủ chi tiết logo. Hãy thử ảnh có độ phân giải cao hơn.')
    origin = st.session_state.source
    recorded = sample_predictions(origin) if truth is not None else None
    st.subheader('Kết quả phân loại')
    image_key = (revision, image.size, hashlib.sha256(image.tobytes()).digest())
    if st.session_state.get('current_image_key') != image_key:
        st.session_state.current_image_key = image_key
        st.session_state.current_predictions = {}
    live = {}
    for key in selected:
        # Một model thiếu thư viện/checkpoint không làm mất kết quả model khác.
        result = None
        failure = None
        try:
            available, reason = b['model_status'](key)
            if available:
                with st.spinner(f"Đang tính {b['NAMES'][key]}…"):
                    if key not in st.session_state.current_predictions:
                        st.session_state.current_predictions[key] = b['predict_live'](key, image)
                    result = st.session_state.current_predictions[key]
        except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
            failure = f'{type(error).__name__}: {error}'
            reason = f'Không chạy được model: {failure}'
        if result is not None:
            live[key] = result
            label = result['predicted']
            provenance = f"Trực tiếp · {result['seconds'] * 1000:.1f} ms"
        elif recorded is not None and name in recorded.index and key in recorded and pd.notna(recorded.at[name,key]):
            label = str(recorded.at[name,key])
            provenance = 'Dự đoán đã lưu'
            if failure:
                provenance += f' · live không khả dụng ({failure})'
        else:
            label = 'Chưa có dự đoán'
            provenance = reason
        agreement = ('Đúng' if truth == label else 'Sai') if truth and label != 'Chưa có dự đoán' else '—'
        st.markdown(f'<div class="resultline"><span>{escape(b["NAMES"][key])}</span>'
                    f'<strong>{escape(label)}</strong><small>{escape(provenance)}</small>'
                    f'<span class="agreement">{agreement}</span></div>', unsafe_allow_html=True)
    if live:
        with st.expander('Điểm số và bằng chứng dự đoán'):
            key = st.selectbox('Xem chi tiết', list(live), format_func=b['NAMES'].get)
            result = live[key]
            st.caption(result['kind'])
            st.bar_chart(result['scores'].set_index('label'), horizontal=True)
            neighbors = result['neighbors']
            if neighbors is not None:
                cols = st.columns(3)
                for i, row in enumerate(neighbors.itertuples()):
                    cols[i % 3].image(b['open_image'](b['IMAGE_ROOT']/row.relative_path),
                        caption=f'{row.label} · d={row.distance:.4f} · w={row.weight:.2f}', width=140)
                st.dataframe(neighbors, width='stretch')
            if key in ('simple','resnet'):
                if st.button('Tính Grad-CAM', key='gradcam_'+key):
                    try:
                        with st.spinner('Tính gradient cho Grad-CAM…'):
                            explanation = b['gradcam'](key, image)
                        st.image(explanation['overlay'], caption=f"Grad-CAM · {explanation['target']}", width=400)
                    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
                        st.warning(f'Không tạo được Grad-CAM: {error}')
    with st.expander('Xem đặc trưng của ảnh này'):
        render_features(image)

def features():
    st.title('Từ ảnh đến vector đặc trưng')
    image, _, _ = selected_image()
    render_features(image)

def render_features(image):
    with st.spinner('Trích đặc trưng…'):
        views = b['feature_views'](image)
    cols = st.columns(4)
    for col, key in zip(cols, ['original', 'resized', 'padded', 'aligned']):
        col.image(views[key], caption={'original':'Ảnh gốc','resized':'Resize','padded':'Padding','aligned':'Căn chỉnh PCA'}[key], width=220)
    st.caption('Resize cạnh dài 128 → căn chỉnh PCA nếu góc nhỏ và ổn định → padding replicate. Các cạnh bên dưới tính trên vùng ảnh thật, không lấy viền padding.')
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, (key, value) in zip(axes, views['maps'].items()):
        ax.imshow(value, cmap='gray'); ax.set_title(key); ax.axis('off')
    st.pyplot(fig); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3))
    axes[0].plot(views['projection']); axes[0].set_title('Projection cạnh · 256 chiều · L2 norm')
    axes[1].imshow(views['hog_image'], cmap='gray'); axes[1].set_title(f"HOG · {len(views['hog_vector'])} chiều"); axes[1].axis('off')
    axes[2].bar(range(len(views['hsv_vector'])), views['hsv_vector'], width=1.0)
    axes[2].set_title(f"HSV 8×8×8 · {len(views['hsv_vector'])} chiều · L2 norm")
    st.pyplot(fig); plt.close(fig)
    st.caption('Hiển thị dùng cấu hình baseline trong notebook; hình cạnh được chuẩn hóa độ sáng chỉ để xem. '
               'HOG và HSV là đúng vector đưa vào SVM.')


def results():
    st.title('Kết quả thực nghiệm')
    metrics, predictions = b['recorded_results']()
    st.write(f'Official test · 2.000 ảnh · kết quả frozen của {len(metrics)} phương pháp')
    st.dataframe(metrics.set_index('model')[['accuracy','macro_precision','macro_recall','macro_f1','correct']].style.format({k:'{:.2%}' for k in ['accuracy','macro_precision','macro_recall','macro_f1']}), width='stretch')
    key = st.selectbox('Xem dự đoán và confusion matrix', list(b['NAMES']), format_func=b['NAMES'].get)
    st.caption('Kết quả CNN là kết quả đã lưu. Khả năng chạy live được kiểm tra riêng theo checkpoint local.')
    truth_col = next(c for c in ('label', 'truth', 'y_true') if c in predictions.columns)
    cm = b['confusion_matrix'](predictions[truth_col], predictions[key], labels=b['CLASSES'])
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(cm, cmap='Blues'); ax.set_xticks(range(40), b['CLASSES'], rotation=90, fontsize=7)
    ax.set_yticks(range(40), b['CLASSES'], fontsize=7); ax.set_xlabel('Dự đoán'); ax.set_ylabel('Nhãn thật')
    st.pyplot(fig); plt.close(fig)
    errors = predictions[predictions[truth_col] != predictions[key]]
    st.write(f'{len(errors)} ảnh dự đoán sai')
    st.dataframe(errors, width='stretch')
    with st.expander('Web 100 · kiểm tra ngoài miền dữ liệu'):
        st.caption('100 ảnh tìm trên mạng, chưa crop. Không dùng bộ này để chọn K, σ hoặc C.')
        st.dataframe(pd.read_csv(ROOT/'data/web100/summary.csv'), width='stretch')
        st.image(str(ROOT/'data/web100/contact_sheet.jpg'), caption='100 ảnh web đã kiểm tra')
    with st.expander('Thí nghiệm bổ sung đã lưu'):
        st.dataframe(pd.read_csv(ROOT/'data/results/ablation.csv'), width='stretch')

try:
    {'Thay tham số': comparison, 'So sánh': classify, 'Đặc trưng': features, 'Kết quả & lỗi': results}[page]()
except (ValueError, OSError) as error:
    st.error(f'Không thể xử lý dữ liệu. {error}')
