"""Content/config/version keyed float32 feature cache, one row at a time."""
from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
import importlib.metadata
import numpy as np
from .features import ImageFeatures


def cached_features(extractor, rows, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {
        'extractor': extractor.get_params(),
        'implementation': hashlib.sha256(inspect.getsource(__import__('car_logo.features', fromlist=[''])).encode()).hexdigest(),
        'versions': {k: importlib.metadata.version(k) for k in ('numpy', 'Pillow', 'scikit-image')},
        'rows': [(r.path, r.sha256, Path(r.path).stat().st_size, Path(r.path).stat().st_mtime_ns)
                 for r in rows.itertuples(index=False)]}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = folder / f'{digest}.npy'
    if not path.exists():
        if rows.empty:
            raise ValueError('No rows to cache')
        first = extractor._extract(rows.iloc[0].path)
        temporary = path.with_suffix('.partial.npy')
        matrix = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32,
                                          shape=(len(rows), len(first)))
        matrix[0] = first
        for i, source in enumerate(rows.path.iloc[1:], 1):
            matrix[i] = extractor._extract(source)
            if i % 500 == 0:
                print(f'Features {extractor.kind}: {i}/{len(rows)}', flush=True)
        matrix.flush()
        del matrix
        temporary.rename(path)
    result = np.load(path, mmap_mode='r')
    if result.shape[0] != len(rows) or result.dtype != np.float32:
        raise ValueError(f'Invalid cached array: {path}')
    return result
