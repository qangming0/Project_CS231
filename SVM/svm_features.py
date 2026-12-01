"""SVM descriptors. Fixed ImageNet VGG16 is evaluated one image batch at a time."""
from pathlib import Path
import hashlib
import importlib.metadata
import json

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

FEATURE_NAMES = ['hsv', 'moments', 'dominant', 'sobel', 'prewitt', 'canny', 'hog', 'hog_hsv', 'vgg16']
DIMENSIONS = dict(hsv=512, moments=9, dominant=12, sobel=256, prewitt=256,
                  canny=256, hog=8100, hog_hsv=8612, vgg16=512)
PREPROCESS = {'resize': 'keep_aspect', 'padding': 'replicate', 'size': 128,
              'decoder': 'Pillow_RGB_EXIF_transpose', 'version': 'svm-v3.0'}
PARAMETERS = {
    'hsv': {'bins': [8, 8, 8], 'normalization': 'L2'},
    'moments': {'channels': 'HSV', 'statistics': ['mean', 'std', 'skewness'], 'epsilon': 1e-6},
    'dominant': {'k': 3, 'seed': 42, 'attempts': 10, 'max_iter': 10, 'epsilon': 1.0},
    'sobel': {'ksize': 3, 'projection': 'row_col', 'normalization': 'L2'},
    'prewitt': {'kernel': [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], 'normalization': 'L2'},
    'canny': {'sigma': 1.0, 'gaussian_ksize': 7, 'low': 100, 'high': 200,
              'aperture': 3, 'L2gradient': True, 'normalization': 'L2'},
    'hog': {'orientations': 9, 'pixels_per_cell': [8, 8], 'cells_per_block': [2, 2], 'block_norm': 'L2-Hys'},
    'hog_hsv': {'concatenate': ['hog', 'hsv']},
    'vgg16': {'weights': 'imagenet', 'include_top': False, 'pooling': 'avg',
              'size': 224, 'preprocess': 'keras_vgg16_caffe', 'dtype': 'float32'},
}


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def versions():
    result = {}
    for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'scikit-image', 'Pillow', 'threadpoolctl', 'tensorflow', 'keras']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not-installed'
    result['opencv'] = cv2.__version__
    return result


def decode_rgb(path):
    with Image.open(path) as opened:
        return np.array(ImageOps.exif_transpose(opened).convert('RGB'), copy=True)


def prepare_rgb(image, size):
    h, w = image.shape[:2]
    scale = size / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top, left = (size - height) // 2, (size - width) // 2
    return cv2.copyMakeBorder(resized, top, size-height-top, left, size-width-left, cv2.BORDER_REPLICATE)


def rowcol(edge):
    value = np.concatenate([edge.sum(axis=1), edge.sum(axis=0)])
    return value / (np.linalg.norm(value) + 1e-12)


def descriptor(rgb, name):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if name == 'hsv':
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hist, hist).ravel()
    if name == 'moments':
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
        mean, std = hsv.mean((0, 1)), hsv.std((0, 1))
        return np.concatenate([mean, std, (((hsv-mean)/(std+1e-6))**3).mean((0, 1))])
    if name == 'dominant':
        cv2.setRNGSeed(42)
        pixels = np.float32(bgr.reshape(-1, 3))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixels, 3, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        ratio = np.bincount(labels.ravel(), minlength=3) / labels.size
        order = np.argsort(-ratio)
        return np.concatenate([(centers[order]/255.0).ravel(), ratio[order]])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if name == 'sobel':
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return rowcol(np.sqrt(gx**2 + gy**2))
    if name == 'prewitt':
        kernel = np.asarray(PARAMETERS[name]['kernel'], dtype=np.float64)
        gx, gy = cv2.filter2D(gray.astype(float), -1, kernel), cv2.filter2D(gray.astype(float), -1, kernel.T)
        return rowcol(np.sqrt(gx**2 + gy**2))
    if name == 'canny':
        # Explicit Gaussian smoothing, once. This descriptor differs from the legacy Canny.
        smooth = cv2.GaussianBlur(gray, (7, 7), 1.0)
        return rowcol(cv2.Canny(smooth, 100, 200, apertureSize=3, L2gradient=True).astype(float))
    if name == 'hog':
        return hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
    if name == 'hog_hsv':
        return np.concatenate([descriptor(rgb, 'hog'), descriptor(rgb, 'hsv')])
    raise ValueError(f'Unknown scalar descriptor: {name}')


def iter_batches(frame, data_root, batch_size):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    for start in range(0, len(frame), batch_size):
        yield frame.iloc[start:start+batch_size]


class FeatureEngine:
    def __init__(self, data_root, cache_dir, manifest_sha256, batch_size=32):
        self.data_root, self.cache_dir = Path(data_root), Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_sha256, self.batch_size = manifest_sha256, batch_size
        self._vgg = None
        self._vgg_info = None

    def _load_vgg(self):
        if self._vgg is None:
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise RuntimeError('VGG16 needs TensorFlow. Use the Kaggle GPU notebook; no silent feature skipping.') from exc
            for gpu in tf.config.list_physical_devices('GPU'):
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError:
                    pass
            tf.keras.mixed_precision.set_global_policy('float32')
            tf.keras.utils.set_random_seed(42)
            model = tf.keras.applications.VGG16(weights='imagenet', include_top=False, pooling='avg')
            model.trainable = False
            digest = hashlib.sha256()
            for weight in model.weights:
                value = weight.numpy()
                digest.update(str(value.shape).encode())
                digest.update(value.tobytes())
            self._vgg = (model, tf.keras.applications.vgg16.preprocess_input)
            self._vgg_info = {'tensorflow': tf.__version__, 'weights_sha256': digest.hexdigest(),
                              'compute_dtype': str(model.compute_dtype),
                              'devices': [d.device_type for d in tf.config.list_logical_devices()]}
        return self._vgg

    def identity(self, frame, name):
        if name not in FEATURE_NAMES:
            raise ValueError(name)
        if name == 'vgg16':
            self._load_vgg()
        return {'schema': 'svm-v3-feature-cache-1', 'manifest_sha256': self.manifest_sha256,
                'feature': name, 'parameters': PARAMETERS[name],
                'preprocessing': {**PREPROCESS, 'size': 224 if name == 'vgg16' else 128},
                'feature_batch_size': self.batch_size if name == 'vgg16' else None,
                'source_sha256': sha_file(__file__), 'versions': versions(),
                'weights': self._vgg_info if name == 'vgg16' else None,
                'ordered_images': frame[['relative_path', 'label', 'sha256', 'pixel_sha256']].values.tolist()}

    def vectors(self, ready, name):
        if name == 'vgg16':
            model, preprocess = self._load_vgg()
            # At most batch_size RGB images enter this array, never the full dataset.
            return np.asarray(model(preprocess(np.asarray(ready, dtype=np.float32)), training=False), dtype=np.float32)
        return np.asarray([descriptor(image, name) for image in ready], dtype=np.float32)

    def extract(self, frame, name, progress=True):
        result = np.empty((len(frame), DIMENSIONS[name]), dtype=np.float32)
        size = 224 if name == 'vgg16' else 128
        offset = 0
        for batch in iter_batches(frame, self.data_root, self.batch_size):
            ready = [prepare_rgb(decode_rgb(self.data_root / r.relative_path), size) for r in batch.itertuples()]
            value = self.vectors(ready, name)
            if value.shape != (len(batch), DIMENSIONS[name]) or not np.isfinite(value).all():
                raise ValueError(f'Invalid feature batch: {name} {value.shape}')
            result[offset:offset+len(batch)] = value
            offset += len(batch)
            if progress and (offset == len(frame) or offset % (self.batch_size * 10) == 0):
                print(f'  {name}: {offset}/{len(frame)} images', flush=True)
        return result

    def get(self, frame, name, force=False):
        identity = self.identity(frame, name)
        key = hashlib.sha256(json_bytes(identity)).hexdigest()
        array_path, meta_path = self.cache_dir/f'{key}.npy', self.cache_dir/f'{key}.json'
        if not force and array_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                value = np.load(array_path, allow_pickle=False)
                if (meta['identity'] == identity and meta['array_sha256'] == sha_file(array_path)
                        and value.shape == (len(frame), DIMENSIONS[name]) and value.dtype == np.float32
                        and np.isfinite(value).all()):
                    print(f'Validated cache: {name}, {len(frame)} images', flush=True)
                    return value, key
            except (ValueError, KeyError, OSError, json.JSONDecodeError):
                pass
            print(f'Invalid cache for {name}; extracting verified images again.', flush=True)
        value = self.extract(frame, name)
        temporary = array_path.with_suffix('.npy.tmp')
        with temporary.open('wb') as handle:
            np.save(handle, value, allow_pickle=False)
        temporary.replace(array_path)
        meta_path.write_text(json.dumps({'identity': identity, 'array_sha256': sha_file(array_path)},
                                       ensure_ascii=False, indent=2), encoding='utf-8')
        return value, key
