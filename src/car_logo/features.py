from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin


def read_rgb(source: str | Path | Image.Image, size: int) -> np.ndarray:
    """Convert to RGB, pad to a square (preserve aspect ratio) and resize."""
    if isinstance(source, Image.Image):
        im = source.copy()
    else:
        with Image.open(source) as opened:
            im = opened.copy()
    im = ImageOps.exif_transpose(im)
    if im.mode in {"RGBA", "LA"} or "transparency" in im.info:
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        im = im.convert("RGB")
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size-im.width)//2, (size-im.height)//2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


class ImageFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, kind="hog", image_size=96, rgb_bins=32, hsv_bins=(8, 8, 8),
                 hog_orientations=9, hog_pixels_per_cell=(8, 8), hog_cells_per_block=(2, 2)):
        self.kind = kind
        self.image_size = image_size
        self.rgb_bins = rgb_bins
        self.hsv_bins = hsv_bins
        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block

    def fit(self, X, y=None):
        if self.kind not in {"rgb", "hsv", "hog", "color_hog", "moments", "all"}:
            raise ValueError(f"Unknown feature kind: {self.kind}")
        return self

    def _extract(self, source) -> np.ndarray:
        if self.kind not in {"rgb", "hsv", "hog", "color_hog", "moments", "all"}:
            raise ValueError(f"Unknown feature kind: {self.kind}")
        img = read_rgb(source, self.image_size)
        parts = []
        if self.kind in {"rgb", "all"}:
            for channel in range(3):
                h, _ = np.histogram(img[:, :, channel], bins=self.rgb_bins, range=(0, 1))
                parts.append(h.astype(np.float32) / img.shape[0]**2)
        if self.kind in {"hsv", "color_hog", "all"}:
            hsv = rgb2hsv(img)
            for channel, bins in enumerate(self.hsv_bins):
                h, _ = np.histogram(hsv[:, :, channel], bins=bins, range=(0, 1))
                parts.append(h.astype(np.float32) / img.shape[0]**2)
        if self.kind in {"hog", "color_hog", "all"}:
            parts.append(hog(rgb2gray(img), orientations=self.hog_orientations,
                             pixels_per_cell=tuple(self.hog_pixels_per_cell),
                             cells_per_block=tuple(self.hog_cells_per_block),
                             block_norm="L2-Hys", feature_vector=True).astype(np.float32))
        if self.kind in {"moments", "all"}:
            pixels = img.reshape(-1, 3)
            mean = pixels.mean(axis=0)
            centered = pixels - mean
            # Signed cube root of third central moment; stable for constant colors.
            parts.extend([mean, pixels.std(axis=0), np.cbrt((centered ** 3).mean(axis=0))])
        return np.concatenate(parts).astype(np.float32, copy=False)

    def transform(self, X):
        # Allocate once, avoiding a second full-size stack in memory.
        iterator = iter(X)
        try:
            first = self._extract(next(iterator))
        except StopIteration:
            raise ValueError("Cannot extract an empty image collection")
        result = np.empty((len(X), len(first)), dtype=np.float32)
        result[0] = first
        for index, source in enumerate(iterator, 1):
            result[index] = self._extract(source)
        return result
