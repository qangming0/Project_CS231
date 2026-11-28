import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from car_logo.cache import cached_features
from car_logo.features import ImageFeatures


def test_cache_matches_extraction_and_invalidates(tmp_path):
    image = tmp_path / 'image.png'
    Image.new('RGB', (32, 32), 'red').save(image)
    rows = pd.DataFrame([{'path': str(image), 'sha256': hashlib.sha256(image.read_bytes()).hexdigest()}])
    extractor = ImageFeatures(kind='rgb', image_size=32).fit(rows.path)
    first = cached_features(extractor, rows, tmp_path / 'cache')
    np.testing.assert_allclose(first, extractor.transform(rows.path.to_numpy()))
    second = cached_features(extractor, rows, tmp_path / 'cache')
    assert isinstance(second, np.memmap)
    assert len(list((tmp_path / 'cache').glob('*.npy'))) == 1
    Image.new('RGB', (32, 32), 'blue').save(image)
    third = cached_features(extractor, rows, tmp_path / 'cache')
    assert not np.array_equal(first, third)
    assert len(list((tmp_path / 'cache').glob('*.npy'))) == 2
