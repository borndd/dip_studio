"""
Image segmentation by thresholding and region growing.
Output: binary image (white = object / foreground).
"""
import numpy as np
from .core import rgb_to_gray, histogram, box_mean, to_uint8


def global_threshold(img, T=0.5, invert=False):
    """g(x,y) = 1 if f(x,y) > T else 0."""
    out = (rgb_to_gray(img) > T).astype(float)
    return 1 - out if invert else out


def iterative_threshold(img, delta=0.001, invert=False):
    """Basic global thresholding (Gonzalez 10.3.2):
    1) T = mean of the image, 2) split into G1 (> T) and G2 (<= T),
    3) T = (m1 + m2) / 2, repeat until T changes less than delta."""
    f = rgb_to_gray(img)
    T = f.mean()
    for _ in range(100):
        g1, g2 = f[f > T], f[f <= T]
        m1 = g1.mean() if g1.size else T
        m2 = g2.mean() if g2.size else T
        T_new = (m1 + m2) / 2
        if abs(T_new - T) < delta:
            T = T_new
            break
        T = T_new
    out = (f > T).astype(float)
    return 1 - out if invert else out


def otsu_level(gray):
    """Otsu: choose k that maximises the between-class variance
    sigma_B^2(k) = (m_G * P1(k) - m(k))^2 / (P1(k) * (1 - P1(k)))."""
    p = histogram(gray)
    p = p / p.sum()
    levels = np.arange(256)
    P1 = np.cumsum(p)                 # probability of class 1 (levels <= k)
    m = np.cumsum(levels * p)         # cumulative mean up to k
    mG = m[-1]                        # global mean
    denom = P1 * (1 - P1)
    sigma_b = np.where(denom > 0, (mG * P1 - m) ** 2 / np.where(denom > 0, denom, 1), 0)
    best = np.flatnonzero(sigma_b == sigma_b.max())
    return best.mean()                # if several k are best, take their average


def otsu_threshold(img, invert=False):
    """Otsu's optimal global threshold (fully automatic)."""
    g = rgb_to_gray(img)
    k = otsu_level(g)
    out = (to_uint8(g) > k).astype(float)
    return 1 - out if invert else out


def adaptive_threshold(img, size=31, C=0.03, invert=False):
    """Local threshold: T(x,y) = mean of the size x size window - C.
    Works when the lighting is uneven (e.g. a photo of a page)."""
    f = rgb_to_gray(img)
    T = box_mean(f, int(size) | 1) - C
    out = (f > T).astype(float)
    return 1 - out if invert else out


def region_growing(img, seed_x=50.0, seed_y=50.0, tolerance=0.1):
    """Starts from one seed pixel (position in % of width/height) and adds
    8-connected neighbours whose intensity differs from the seed by at most
    `tolerance`. Repeats until no new pixel can be added."""
    f = rgb_to_gray(img)
    H, W = f.shape
    sy = int(np.clip(seed_y / 100 * (H - 1), 0, H - 1))
    sx = int(np.clip(seed_x / 100 * (W - 1), 0, W - 1))
    allowed = np.abs(f - f[sy, sx]) <= tolerance   # pixels similar to the seed
    region = np.zeros((H, W), bool)
    region[sy, sx] = True
    while True:
        p = np.pad(region, 1)
        grown = np.zeros_like(region)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        new = grown & allowed
        if (new == region).all():
            break
        region = new
    return region.astype(float)
