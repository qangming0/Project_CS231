import hashlib
import pandas as pd
import pytest
from PIL import Image
from car_logo.crops import build, template


def test_reviewed_crops_preserve_lineage_and_source(tmp_path):
    image = tmp_path / 'source.png'
    Image.new('RGB', (40, 20), 'red').save(image)
    original_bytes = image.read_bytes()
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame([{'path': str(image), 'label': 'brand', 'split': 'val',
                   'sha256': hashlib.sha256(original_bytes).hexdigest()}]).to_csv(manifest, index=False)
    annotations = tmp_path / 'annotations.csv'
    template(manifest, annotations)
    with pytest.raises(FileExistsError):
        template(manifest, annotations)
    with pytest.raises(ValueError, match='No human'):
        build(manifest, annotations, tmp_path / 'empty')
    df = pd.read_csv(annotations, keep_default_na=False)
    for key, value in {'left': 1, 'top': 2, 'right': 15, 'bottom': 14,
                       'reviewer': 'test reviewer', 'label_verified': 'yes', 'logo_only': 'yes'}.items():
        df[key] = value
    df.to_csv(annotations, index=False)
    result = build(manifest, annotations, tmp_path / 'crops')
    assert result.split.tolist() == ['val']
    assert Image.open(result.iloc[0].path).size == (14, 12)
    assert image.read_bytes() == original_bytes
    lineage = pd.read_csv(tmp_path / 'crops/lineage.csv')
    assert lineage.source_sha256.tolist() == [hashlib.sha256(original_bytes).hexdigest()]
    assert not (tmp_path / 'empty').exists()


def test_invalid_coordinates_do_not_create_output(tmp_path):
    image = tmp_path / 'source.png'
    Image.new('RGB', (10, 10)).save(image)
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame([{'path': str(image), 'label': 'a', 'split': 'train',
                   'sha256': hashlib.sha256(image.read_bytes()).hexdigest()}]).to_csv(manifest, index=False)
    annotations = tmp_path / 'annotations.csv'
    pd.DataFrame([{'path': str(image), 'left': 0, 'top': 0, 'right': 11, 'bottom': 5,
                   'reviewer': 'r', 'label_verified': 'yes', 'logo_only': 'yes', 'notes': ''}]).to_csv(annotations, index=False)
    with pytest.raises(ValueError, match='outside'):
        build(manifest, annotations, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
