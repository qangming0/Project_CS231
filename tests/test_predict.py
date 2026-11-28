import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from car_logo.features import ImageFeatures
from car_logo.predict import predict_image


def test_binary_svm_top_k_uses_signed_margin():
    images = [Image.new('RGB', (32, 32), c) for c in ('red', 'blue', 'red', 'blue')]
    extractor = ImageFeatures(kind='rgb', image_size=32).fit(images)
    model = make_pipeline(StandardScaler(), LinearSVC(random_state=42))
    model.fit(extractor.transform(images), ['red', 'blue', 'red', 'blue'])
    result = predict_image({'extractor': extractor, 'model': model}, images[0], top_k=2)
    assert result['prediction'] == 'red'
    assert result['top'][0]['brand'] == 'red'
    assert result['score_type'] == 'decision score (not probability)'
    np.testing.assert_allclose(result['top'][0]['score'], -result['top'][1]['score'])


def test_display_alias_does_not_change_model_label():
    images = [Image.new('RGB', (32, 32), c) for c in ('red', 'blue', 'red', 'blue')]
    extractor = ImageFeatures(kind='rgb', image_size=32).fit(images)
    model = make_pipeline(StandardScaler(), LinearSVC(random_state=42))
    model.fit(extractor.transform(images), ['Huyndai', 'BMW', 'Huyndai', 'BMW'])
    result = predict_image({'extractor': extractor, 'model': model}, images[0])
    assert result['prediction'] == 'Huyndai'
    assert result['display_prediction'] == 'Hyundai'
    assert result['top'][0]['brand'] == 'Huyndai'
    assert result['inference_ms'] > 0
