"""
Histogram processing (lectures 4.1 and 4.2):
global equalization, local equalization, adaptive (tile) equalization,
CLAHE and histogram matching (specification).
"""
import numpy as np
from .core import (histogram, to_uint8, to_float, on_luminance, rgb_to_gray,
                   is_color, pad)

L = 256  # number of grey levels


# ----------------------------------------------------- global equalization
def equalization_lut(levels_uint8):
    """T(r_k) = round((L - 1) * cdf(r_k)),  cdf(r_k) = sum_{j<=k} p(r_j)."""
    h = np.bincount(levels_uint8.ravel(), minlength=L).astype(np.float64)
    p = h / h.sum()                 # probability of every level
    cdf = np.cumsum(p)              # cumulative distribution function
    return np.round((L - 1) * cdf).astype(np.uint8)


def _equalize_gray(gray):
    g = to_uint8(gray)
    lut = equalization_lut(g)
    return to_float(lut[g])         # replace every level r by T(r)


def histogram_equalization(img):
    """Global histogram equalization. For colour: only brightness Y is
    equalized, so the colours do not change."""
    return on_luminance(_equalize_gray, img)


# ---------------------------------------- local (sliding window) equalization
def _local_equalize_gray(gray, size):
    """For every pixel: T(r) = (L - 1) * cdf of ITS OWN size x size window, at r.
    cdf_window(r) = (number of window pixels <= r) / (size * size)."""
    g = to_uint8(gray).astype(np.int16)
    p = size // 2
    padded = pad(g, p)
    H, W = g.shape
    count = np.zeros((H, W), dtype=np.int32)
    for s in range(size):                # loop over window offsets,
        for t in range(size):            # compare whole shifted image at once
            count += padded[s:s + H, t:t + W] <= g
    return count / (size * size)


def local_histogram_equalization(img, size=15):
    return on_luminance(_local_equalize_gray, img, int(size) | 1)


# -------------------------------------------------- tile equalization + CLAHE
def _tile_luts(g, tiles_y, tiles_x, clip_limit):
    """Cuts the image into tiles and builds one mapping (LUT) per tile.
    clip_limit <= 0 means no clipping (plain adaptive equalization)."""
    H, W = g.shape
    th = int(np.ceil(H / tiles_y))
    tw = int(np.ceil(W / tiles_x))
    padded = np.pad(g, ((0, th * tiles_y - H), (0, tw * tiles_x - W)), mode="reflect")
    luts = np.zeros((tiles_y, tiles_x, L), dtype=np.float64)
    n = th * tw
    for i in range(tiles_y):
        for j in range(tiles_x):
            tile = padded[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            h = np.bincount(tile.ravel(), minlength=L).astype(np.float64)
            if clip_limit > 0:
                # Step 2 of CLAHE: clip the histogram, share the excess equally
                limit = max(1.0, clip_limit * n / L)
                excess = np.sum(np.maximum(h - limit, 0))
                h = np.minimum(h, limit) + excess / L
            cdf = np.cumsum(h) / n
            luts[i, j] = np.clip((L - 1) * cdf, 0, L - 1)
    return luts, th, tw


def _tiles_gray(gray, tiles, clip_limit, blend):
    g = to_uint8(gray)
    H, W = g.shape
    luts, th, tw = _tile_luts(g, tiles, tiles, clip_limit)
    if not blend:
        # every pixel uses only the mapping of its own tile -> visible seams
        ti = np.minimum(np.arange(H) // th, tiles - 1)
        tj = np.minimum(np.arange(W) // tw, tiles - 1)
        out = luts[ti[:, None], tj[None, :], g]
        return out / (L - 1)
    # Step 3 of CLAHE: bilinear interpolation between the 4 nearest tile centres
    fy = np.clip((np.arange(H) + 0.5) / th - 0.5, 0, tiles - 1)
    fx = np.clip((np.arange(W) + 0.5) / tw - 0.5, 0, tiles - 1)
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    y1 = np.minimum(y0 + 1, tiles - 1)
    x1 = np.minimum(x0 + 1, tiles - 1)
    wy = (fy - y0)[:, None]
    wx = (fx - x0)[None, :]
    Y0, Y1 = y0[:, None], y1[:, None]
    X0, X1 = x0[None, :], x1[None, :]
    top = (1 - wx) * luts[Y0, X0, g] + wx * luts[Y0, X1, g]
    bottom = (1 - wx) * luts[Y1, X0, g] + wx * luts[Y1, X1, g]
    out = (1 - wy) * top + wy * bottom
    return out / (L - 1)


def adaptive_equalization(img, tiles=8):
    """Each tile is equalized on its own (no clip, no blending).
    Brings out local detail but shows seams and amplifies noise."""
    return on_luminance(_tiles_gray, img, int(tiles), 0, False)


def clahe(img, clip_limit=2.0, tiles=8):
    """CLAHE: 1) tiles, 2) clip each tile histogram, 3) blend mappings."""
    return on_luminance(_tiles_gray, img, int(tiles), float(clip_limit), True)


# -------------------------------------------------------- histogram matching
def matching_lut(src_uint8, ref_uint8):
    """1) T1 = equalization of the input,  2) T2 = equalization of the reference,
    3) for every input level r: s = T1(r), find z with T2(z) closest to s
       (if several are equally close, take the smallest z)  ->  r is mapped to z."""
    T1 = equalization_lut(src_uint8).astype(int)
    T2 = equalization_lut(ref_uint8).astype(int)
    lut = np.zeros(L, dtype=np.uint8)
    for r in range(L):
        diff = np.abs(T2 - T1[r])
        lut[r] = np.argmin(diff)     # argmin returns the FIRST (smallest) z
    return lut


def _match_gray(src, ref):
    s = to_uint8(src)
    return to_float(matching_lut(s, to_uint8(ref))[s])


def histogram_matching(img, reference=None):
    """Makes the histogram of the image look like the histogram of the
    reference image. Colour + colour reference: each of R, G, B is matched
    to the same channel of the reference (this changes the colours, e.g.
    autumn -> green)."""
    if reference is None:
        raise ValueError("Choose a reference image first.")
    if is_color(img) and is_color(reference):
        return np.stack([_match_gray(img[..., c], reference[..., c]) for c in range(3)], -1)
    ref_gray = rgb_to_gray(reference)
    return on_luminance(_match_gray, img, ref_gray)
