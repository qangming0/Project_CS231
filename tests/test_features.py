import numpy as np
from PIL import Image
from car_logo.features import ImageFeatures, read_rgb


def test_resize_preserves_shape():
    img = Image.new("RGB", (80, 40), "red")
    assert read_rgb(img, 96).shape == (96, 96, 3)


def test_rgb_histogram_dimensionality():
    img = Image.new("RGB", (64, 64), "blue")
    f = ImageFeatures(kind="rgb", image_size=64, rgb_bins=32)
    x = f.fit_transform([img])
    assert x.shape == (1, 96)
    np.testing.assert_allclose(x.sum(), 3.0)


def test_all_features():
    img = Image.new("RGB", (64, 64), "green")
    for kind in ["hsv", "hog", "color_hog"]:
        x = ImageFeatures(kind=kind, image_size=64).fit_transform([img])
        assert x.shape[0] == 1
        assert np.isfinite(x).all()


def test_constant_color_moments_and_concatenation():
    img = Image.new('RGB', (64, 64), (255, 0, 0))
    moments = ImageFeatures(kind='moments', image_size=64).fit_transform([img])[0]
    np.testing.assert_allclose(moments, [1, 0, 0, 0, 0, 0, 0, 0, 0], atol=1e-6)
    parts = [ImageFeatures(kind=k, image_size=64).fit_transform([img])[0]
             for k in ('rgb', 'hsv', 'hog', 'moments')]
    combined = ImageFeatures(kind='all', image_size=64).fit_transform([img])[0]
    np.testing.assert_allclose(combined, np.concatenate(parts))
    assert combined.dtype == np.float32


def test_grayscale_rgba_and_invalid_kind():
    import pytest
    for mode in ('L', 'RGBA'):
        arr = read_rgb(Image.new(mode, (20, 40)), 64)
        assert arr.shape == (64, 64, 3)
        assert 0 <= arr.min() <= arr.max() <= 1
    with pytest.raises(ValueError, match='Unknown feature'):
        ImageFeatures(kind='typo').transform([Image.new('RGB', (64, 64))])
    with pytest.raises(ValueError, match='empty'):
        ImageFeatures().transform([])


def test_transparent_pixels_use_white_background():
    rgba = Image.new('RGBA', (64, 64), (0, 0, 0, 0))
    np.testing.assert_array_equal(read_rgb(rgba, 64), np.ones((64, 64, 3), dtype=np.float32))


def test_hog_dimension_and_histogram_normalization():
    img = Image.new('RGB', (96, 96), 'blue')
    vector = ImageFeatures(kind='hog').fit_transform([img])
    assert vector.shape == (1, 11 * 11 * 2 * 2 * 9)
    hsv = ImageFeatures(kind='hsv').fit_transform([img])[0].reshape(3, 8)
    np.testing.assert_allclose(hsv.sum(axis=1), np.ones(3))
