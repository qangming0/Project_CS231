"""Giao diện duy nhất: mọi thuật toán được đọc từ các cell backend của notebook.
Chạy tại thư mục này: streamlit run frontend.py --server.port 8502
"""
from pathlib import Path
from html import escape
import hashlib
import io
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

source = NOTEBOOK.read_text(encoding='utf-8')
revision = hashlib.sha256(source.encode()).hexdigest()[:10]
b = backend(source)
np, pd, plt = b['np'], b['pd'], b['plt']
st.markdown('<style>' + (ROOT / 'interface.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)
st.markdown('<header class="labhead"><strong>Car Logo Lab</strong><span>CS231 / Thị giác máy tính</span></header>', unsafe_allow_html=True)
page = st.segmented_control('Không gian làm việc', ['So sánh', 'Đặc trưng', 'Thay tham số', 'Kết quả & lỗi'],
                default='So sánh', label_visibility='collapsed', key='workspace') or 'So sánh'

DEFAULT_METHODS = ['edge_rgb', 'hog_svm', 'resnet']
EDGE_METHODS = ('edge_gray', 'edge_rgb')
CNN_METHODS = ('simple', 'resnet')


def method_picker(scope):
    if 'methods' not in st.session_state:
        st.session_state.methods = list(DEFAULT_METHODS)
    chosen = st.pills('Phương pháp', list(b['NAMES']), selection_mode='multi', default=st.session_state.methods,
                      format_func=b['NAMES'].get, key='methods_'+scope)
    st.session_state.methods = [key for key in b['NAMES'] if key in chosen]
    if not st.session_state.methods:
        st.info('Chọn ít nhất một phương pháp.'); st.stop()
    return st.session_state.methods


def selected_image():
    """Một lựa chọn ảnh dùng chung giữa các trang; upload không lưu vĩnh viễn."""
    source_col, pick_col = st.columns([1, 2], gap='medium', vertical_alignment='bottom')
    origin = source_col.radio('Nguồn ảnh', ['Official test', 'Web 100', 'Tải ảnh lên'], horizontal=True, key='source')
    with pick_col:
        if origin == 'Tải ảnh lên':
            upload = st.file_uploader('Ảnh JPEG / PNG', type=['jpg', 'jpeg', 'png', 'webp'], label_visibility='collapsed')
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
    image, name, truth = selected_image()
    selected = method_picker('classify')
    origin = st.session_state.source
    recorded = sample_predictions(origin) if truth is not None else None
    image_key = (revision, image.size, hashlib.sha256(image.tobytes()).digest())
    if st.session_state.get('current_image_key') != image_key:
        st.session_state.current_image_key = image_key
        st.session_state.current_predictions = {}
    preview, board = st.columns([1, 2.6], gap='large')
    with preview:
        offered = ['Ảnh gốc'] + (['LoG'] if any(k in selected for k in (*EDGE_METHODS, 'log_svm')) else []) \
            + (['HOG'] if 'hog_svm' in selected else [])
        view = 'Ảnh gốc'
        if len(offered) > 1:
            view = st.segmented_control('Quan sát ảnh', offered, default='Ảnh gốc', label_visibility='collapsed',
                                        key='view_'+'_'.join(offered)) or 'Ảnh gốc'
        shown = image
        if view in ('LoG', 'HOG'):
            views = b['feature_views'](image)
            values = views['maps']['log'] if view == 'LoG' else views['hog_image']
            shown = (values - values.min()) / max(float(values.max()-values.min()), 1e-12)
        st.image(shown, width=220)
        st.caption(f'{Path(name).name} · {image.width} × {image.height} px')
    live = {}
    with board:
        st.markdown('<div class="resultline head"><span>Phương pháp</span><span>Dự đoán</span>'
                    '<span>Nguồn</span><span class="agreement">Kết quả</span></div>', unsafe_allow_html=True)
        for key in selected:
            available, reason = b['model_status'](key)
            if available:
                with st.spinner(f"Đang tính {b['NAMES'][key]}…"):
                    if key not in st.session_state.current_predictions:
                        st.session_state.current_predictions[key] = b['predict_live'](key, image)
                    result = st.session_state.current_predictions[key]
                live[key] = result
                label = result['predicted']
                provenance = f"Trực tiếp · {result['seconds'] * 1000:.1f} ms"
            elif recorded is not None and name in recorded.index and key in recorded and pd.notna(recorded.at[name,key]):
                label = str(recorded.at[name,key])
                provenance = 'Dự đoán đã lưu'
            else:
                label = 'Chưa có dự đoán'
                provenance = reason
            agreement = ('Đúng' if truth == label else 'Sai') if truth and label != 'Chưa có dự đoán' else '—'
            tone = {'Đúng': ' ok', 'Sai': ' bad'}.get(agreement, '')
            st.markdown(f'<div class="resultline"><span>{escape(b["NAMES"][key])}</span>'
                        f'<strong>{escape(label)}</strong><small>{escape(provenance)}</small>'
                        f'<span class="agreement{tone}">{agreement}</span></div>', unsafe_allow_html=True)
    if live:
        with st.expander('Điểm số và bằng chứng dự đoán'):
            key = st.selectbox('Xem chi tiết', list(live), format_func=b['NAMES'].get, key='detail_'+'_'.join(live))
            result = live[key]
            st.caption(result['kind'])
            st.bar_chart(result['scores'].set_index('label'), horizontal=True, height=220)
            neighbors = result['neighbors']
            if neighbors is not None:
                cols = st.columns(6)
                for i, row in enumerate(neighbors.itertuples()):
                    cols[i % 6].image(b['open_image'](b['IMAGE_ROOT']/row.relative_path),
                        caption=f'{row.label} · d={row.distance:.4f} · w={row.weight:.2f}', width=120)
                st.dataframe(neighbors, width='stretch')
            if key in CNN_METHODS:
                explanation = b['gradcam'](key,image)
                st.image(explanation['overlay'],caption=f"Grad-CAM · {explanation['target']}",width=320)
    with st.expander('Xem đặc trưng của ảnh này'):
        render_features(image, selected)

def features():
    st.title('Từ ảnh đến vector đặc trưng')
    image, _, _ = selected_image()
    render_features(image, method_picker('features'))

def render_features(image, selected):
    edge = [k for k in selected if k in EDGE_METHODS]
    svm = [k for k in selected if k in b['SVM_MODELS']]
    if any(k in CNN_METHODS for k in selected):
        st.caption('CNN tự học đặc trưng từ ảnh 128×128, không có vector đặc trưng thủ công; '
                   'Grad-CAM nằm trong phần "Điểm số và bằng chứng dự đoán" của trang So sánh.')
    if not edge and not svm:
        return
    with st.spinner('Trích đặc trưng…'):
        views = b['feature_views'](image)
    if edge:
        cols = st.columns(4)
        for col, key in zip(cols, ['original', 'resized', 'padded', 'aligned']):
            col.image(views[key], caption={'original':'Ảnh gốc','resized':'Resize','padded':'Padding','aligned':'Căn chỉnh PCA'}[key], width=150)
        cols = st.columns(4)
        for col, (key, value) in zip(cols, views['maps'].items()):
            shown = (value - value.min()) / max(float(value.max() - value.min()), 1e-12)
            col.image(shown, caption=f'Cạnh · {key}', width=150, clamp=True)
        st.caption('Edge-KNN: resize cạnh dài 128 → padding replicate → căn chỉnh PCA nếu góc nhỏ và ổn định; '
                   'cạnh tính trên vùng ảnh thật, không lấy viền padding. Hiển thị theo cấu hình baseline, độ sáng chuẩn hóa chỉ để xem.')
    panels = (['projection'] if edge else []) + [k for k in ('log_svm', 'hog_svm', 'hsv_svm') if k in svm]
    for col, panel in zip(st.columns(4), panels):
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        if panel == 'projection':
            ax.plot(views['projection'], linewidth=1); title = 'Edge-KNN · projection 256 chiều'
        elif panel == 'log_svm':
            vector = b['svm_vector'](image, 'log')
            ax.plot(vector, linewidth=1); title = f'LoG + SVM · {len(vector)} chiều'
        elif panel == 'hog_svm':
            ax.imshow(views['hog_image'], cmap='gray'); ax.axis('off'); title = f"HOG + SVM · {len(views['hog_vector'])} chiều"
        else:
            ax.bar(range(len(views['hsv_vector'])), views['hsv_vector'], width=1.0); title = f"HSV + SVM · {len(views['hsv_vector'])} chiều"
        ax.set_title(title, fontsize=9); ax.tick_params(labelsize=7)
        fig.tight_layout()
        buffer = io.BytesIO(); fig.savefig(buffer, format='png', dpi=160); plt.close(fig)
        col.image(buffer.getvalue(), width='stretch')
    if svm:
        st.caption('Vector của SVM là đúng vector đưa vào mô hình (đã chuẩn hóa L2).')


def results():
    st.title('Kết quả thực nghiệm')
    selected = method_picker('results')
    metrics, predictions = b['recorded_results']()
    chosen = metrics.set_index('key').loc[selected]
    rates = ['accuracy','macro_precision','macro_recall','macro_f1']
    st.caption(f'Official test · 2.000 ảnh · kết quả frozen của {len(chosen)}/{len(metrics)} phương pháp')
    st.dataframe(chosen.set_index('model')[rates + ['correct']].style.format({k:'{:.2%}' for k in rates}), width='stretch')
    truth_col = next(c for c in ('label', 'truth', 'y_true') if c in predictions.columns)
    left, right = st.columns([1.25, 1], gap='large')
    with left:
        key = st.selectbox('Confusion matrix và ảnh sai của', selected, format_func=b['NAMES'].get, key='cm_'+'_'.join(selected))
        cm = b['confusion_matrix'](predictions[truth_col], predictions[key], labels=b['CLASSES'])
        fig, ax = plt.subplots(figsize=(7.5, 6.3))
        ax.imshow(cm, cmap='Blues'); ax.set_xticks(range(40), b['CLASSES'], rotation=90, fontsize=6)
        ax.set_yticks(range(40), b['CLASSES'], fontsize=6); ax.set_xlabel('Dự đoán', fontsize=8); ax.set_ylabel('Nhãn thật', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)
        if key in CNN_METHODS:
            st.caption('Kết quả CNN là kết quả đã lưu. Khả năng chạy live được kiểm tra riêng theo checkpoint local.')
    with right:
        errors = predictions[predictions[truth_col] != predictions[key]]
        st.markdown(f'**{len(errors)} ảnh dự đoán sai** · {b["NAMES"][key]}')
        shown = errors[['relative_path', truth_col, *selected]].rename(columns={**b['NAMES'], 'relative_path': 'Ảnh', truth_col: 'Nhãn thật'})
        shown['Ảnh'] = shown['Ảnh'].map(lambda value: Path(value).name)
        st.dataframe(shown, width='stretch', height=560, hide_index=True)
    with st.expander('Web 100 · kiểm tra ngoài miền dữ liệu'):
        st.caption('100 ảnh tìm trên mạng, chưa crop. Không dùng bộ này để chọn K, σ hoặc C.')
        web = pd.read_csv(ROOT/'data/web100/summary.csv')
        st.dataframe(web[web.model.isin(selected)], width='stretch', hide_index=True)
        st.image(str(ROOT/'data/web100/contact_sheet.jpg'), caption='100 ảnh web đã kiểm tra')
    if any(k in EDGE_METHODS for k in selected):
        with st.expander('Thí nghiệm bổ sung của Edge-KNN'):
            st.dataframe(pd.read_csv(ROOT/'data/results/ablation.csv'), width='stretch')

try:
    {'Thay tham số': comparison, 'So sánh': classify, 'Đặc trưng': features, 'Kết quả & lỗi': results}[page]()
except (ValueError, OSError) as error:
    st.error(f'Không thể xử lý dữ liệu. {error}')
