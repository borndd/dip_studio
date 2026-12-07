"""
Intensity (point) transformations:  s = T(r)
Every output pixel depends only on the same input pixel.
"""
import numpy as np
from .core import per_channel, rgb_to_gray, to_uint8, is_color


def grayscale(img):
    """Y = 0.299 R + 0.587 G + 0.114 B."""
    return rgb_to_gray(img)


def negative(img):
    """s = (L - 1) - r   ->  in [0, 1]:  s = 1 - r."""
    return 1.0 - img


def log_transform(img, c=1.0):
    """s = c * log(1 + r), scaled so that r = 1 gives s = 1.
    Expands dark values, compresses bright ones (e.g. Fourier spectra)."""
    s = c * np.log1p(img * 255) / np.log(256)
    return np.clip(s, 0, 1)


def gamma_transform(img, gamma=0.5, c=1.0):
    """Power-law:  s = c * r^gamma.
    gamma < 1 brightens dark areas, gamma > 1 darkens."""
    return np.clip(c * np.power(img, gamma), 0, 1)


def _stretch(ch, low_pct, high_pct):
    lo = np.percentile(ch, low_pct)
    hi = np.percentile(ch, high_pct)
    if hi - lo < 1e-9:
        return ch.copy()
    return np.clip((ch - lo) / (hi - lo), 0, 1)


def contrast_stretch(img, low_pct=1.0, high_pct=99.0):
    """Piecewise-linear stretch: the level at low_pct % becomes 0,
    the level at high_pct % becomes 1, linear in between."""
    return per_channel(_stretch, img, low_pct, high_pct)


def brightness_contrast(img, brightness=0.0, contrast=1.0):
    """s = contrast * (r - 0.5) + 0.5 + brightness."""
    return np.clip(contrast * (img - 0.5) + 0.5 + brightness, 0, 1)


def _slice(ch, a, b, mode):
    inside = (ch >= a) & (ch <= b)
    if mode == "highlight (keep others)":
        out = ch.copy()
        out[inside] = 1.0
        return out
    return np.where(inside, 1.0, 0.0)


def intensity_slicing(img, low=0.4, high=0.7, mode="binary"):
    """Highlights the band of levels [low, high]."""
    return per_channel(_slice, rgb_to_gray(img) if is_color(img) else img, low, high, mode)


def bit_plane(img, bit=7):
    """Shows bit plane number `bit` (7 = most significant) of the 8-bit image."""
    g = to_uint8(rgb_to_gray(img))
    return ((g >> bit) & 1).astype(np.float64)
