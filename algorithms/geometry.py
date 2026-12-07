"""
Geometric transformations with inverse mapping:
for every OUTPUT pixel we compute where it comes from in the INPUT and
interpolate there (so no holes appear in the output).
"""
import numpy as np


def _sample(img, ys, xs, method):
    """Reads the input at real-valued positions (ys, xs)."""
    H, W = img.shape[:2]
    if method == "nearest":
        yi = np.clip(np.round(ys).astype(int), 0, H - 1)
        xi = np.clip(np.round(xs).astype(int), 0, W - 1)
        return img[yi, xi]
    # bilinear: weighted mix of the 4 nearest pixels
    y0 = np.clip(np.floor(ys).astype(int), 0, H - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x1 = np.clip(x0 + 1, 0, W - 1)
    wy = np.clip(ys - y0, 0, 1)
    wx = np.clip(xs - x0, 0, 1)
    if img.ndim == 3:
        wy, wx = wy[..., None], wx[..., None]
    top = (1 - wx) * img[y0, x0] + wx * img[y0, x1]
    bottom = (1 - wx) * img[y1, x0] + wx * img[y1, x1]
    return (1 - wy) * top + wy * bottom


def resize(img, scale=50.0, method="bilinear"):
    """Scale in percent. Output pixel (i, j) comes from input (i / s, j / s)."""
    s = float(scale) / 100
    H, W = img.shape[:2]
    h2, w2 = max(1, int(round(H * s))), max(1, int(round(W * s)))
    ys = (np.arange(h2) + 0.5) / s - 0.5
    xs = (np.arange(w2) + 0.5) / s - 0.5
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    return _sample(img, Y, X, method)


def rotate(img, angle=15.0, method="bilinear"):
    """Rotation about the centre: input = R(-angle) * (output - centre) + centre.
    Pixels that come from outside the image become black."""
    H, W = img.shape[:2]
    a = np.deg2rad(angle)
    cy, cx = (H - 1) / 2, (W - 1) / 2
    Y, X = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    yr = (Y - cy) * np.cos(a) - (X - cx) * np.sin(a) + cy
    xr = (Y - cy) * np.sin(a) + (X - cx) * np.cos(a) + cx
    out = _sample(img, yr, xr, method)
    outside = (yr < 0) | (yr > H - 1) | (xr < 0) | (xr > W - 1)
    out[outside] = 0
    return out


def flip_horizontal(img):
    return img[:, ::-1].copy()


def flip_vertical(img):
    return img[::-1].copy()


def rotate_90(img, direction="clockwise"):
    if direction == "clockwise":
        return np.ascontiguousarray(np.rot90(img, -1))
    return np.ascontiguousarray(np.rot90(img, 1))


def crop(img, left=10.0, top=10.0, right=10.0, bottom=10.0):
    """Cuts the given percentages from each side."""
    H, W = img.shape[:2]
    x0, x1 = int(W * left / 100), W - int(W * right / 100)
    y0, y1 = int(H * top / 100), H - int(H * bottom / 100)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("Crop is too large - nothing would be left.")
    return img[y0:y1, x0:x1].copy()
