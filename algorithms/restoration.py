"""
Image restoration filters (Lab Week 7): mean filters, order-statistic
filters and adaptive filters. Each one looks at S_xy, the m x n window
around pixel (x, y), and replaces g(x, y) by one number computed from it.
"""
import numpy as np
from .core import per_channel, window_reduce, box_mean, EPS


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


# ---------------------------------------------------------------- mean filters
def _arith(g, size):
    return window_reduce(g, size, lambda w: w.mean(axis=2))


def _geom(g, size):
    # (product of the mn values)^(1/mn) = exp(mean(log values))
    return np.clip(window_reduce(g, size, lambda w: np.exp(np.log(w + EPS).mean(axis=2))), 0, 1)


def _harm(g, size):
    mn = size * size
    return np.clip(window_reduce(g, size, lambda w: mn / (1.0 / (w + EPS)).sum(axis=2)), 0, 1)


def _contra(g, size, Q):
    def f(w):
        w = w.astype(np.float64) + EPS
        return (w ** (Q + 1)).sum(axis=2) / (w ** Q).sum(axis=2)
    return np.clip(window_reduce(g, size, f), 0, 1)


def arithmetic_mean(img, size=3):
    """f(x,y) = 1/(mn) * sum of g over S_xy. Good for Gaussian/uniform noise; blurs edges."""
    return per_channel(_arith, img, _odd(size))


def geometric_mean(img, size=3):
    """f(x,y) = (prod of g over S_xy)^(1/mn). Loses less detail; a single 0 (pepper) spreads."""
    return per_channel(_geom, img, _odd(size))


def harmonic_mean(img, size=3):
    """f(x,y) = mn / sum(1/g). Removes salt, fails on pepper."""
    return per_channel(_harm, img, _odd(size))


def contraharmonic_mean(img, size=3, Q=1.5):
    """f(x,y) = sum g^(Q+1) / sum g^Q.  Q > 0 removes pepper, Q < 0 removes salt.
    Q = 0 -> arithmetic mean, Q = -1 -> harmonic mean."""
    return per_channel(_contra, img, _odd(size), float(Q))


# ----------------------------------------------------- order-statistic filters
def median_filter(img, size=3):
    """f(x,y) = median of S_xy. Best for salt-and-pepper (impulse) noise."""
    return per_channel(lambda g, s: window_reduce(g, s, lambda w: np.median(w, axis=2)),
                       img, _odd(size))


def max_filter(img, size=3):
    """f(x,y) = max of S_xy. Removes pepper, finds bright points."""
    return per_channel(lambda g, s: window_reduce(g, s, lambda w: w.max(axis=2)), img, _odd(size))


def min_filter(img, size=3):
    """f(x,y) = min of S_xy. Removes salt, finds dark points."""
    return per_channel(lambda g, s: window_reduce(g, s, lambda w: w.min(axis=2)), img, _odd(size))


def midpoint_filter(img, size=3):
    """f(x,y) = (max + min) / 2. Good for Gaussian and uniform noise."""
    return per_channel(
        lambda g, s: window_reduce(g, s, lambda w: (w.max(axis=2) + w.min(axis=2)) / 2),
        img, _odd(size))


def alpha_trimmed_mean(img, size=3, d=2):
    """Sort S_xy, drop the d/2 lowest and d/2 highest values, average the
    remaining mn - d. d = 0 -> arithmetic mean, d = mn - 1 -> median.
    Good for mixed noise (Gaussian + salt-and-pepper)."""
    size = _odd(size)
    k = int(d) // 2
    k = min(k, (size * size - 1) // 2)

    def f(w):
        w = np.sort(w, axis=2)
        return w[:, :, k:size * size - k].mean(axis=2)
    return per_channel(lambda g: window_reduce(g, size, f), img)


# ------------------------------------------------------------ adaptive filters
def _adaptive_local(g, size, noise_var):
    m_L = box_mean(g, size)                       # local mean
    var_L = np.maximum(box_mean(g * g, size) - m_L ** 2, 0)  # local variance
    if noise_var <= 0:                            # unknown: estimate it as the
        noise_var = float(np.mean(var_L))         # average local variance
    ratio = np.minimum(noise_var / (var_L + EPS), 1.0)  # ratio may not exceed 1
    return np.clip(g - ratio * (g - m_L), 0, 1)


def adaptive_local_noise(img, size=7, noise_var=0.0):
    """f(x,y) = g(x,y) - (sigma_eta^2 / sigma_L^2) * (g(x,y) - m_L)
    - flat area (sigma_L ~ sigma_eta): output ~ local mean (smooth)
    - edge (sigma_L >> sigma_eta): output ~ g (edge is kept).
    noise_var = 0 means: estimate the noise variance automatically."""
    return per_channel(_adaptive_local, img, _odd(size), float(noise_var))


def _adaptive_median(g, s_max):
    H, W = g.shape
    out = np.zeros_like(g)
    done = np.zeros((H, W), dtype=bool)
    zmed_last = g
    for size in range(3, s_max + 1, 2):
        zmin = window_reduce(g, size, lambda w: w.min(axis=2))
        zmax = window_reduce(g, size, lambda w: w.max(axis=2))
        zmed = window_reduce(g, size, lambda w: np.median(w, axis=2))
        zmed_last = zmed
        # Stage A: is the median itself an impulse?
        stage_a = (zmed > zmin) & (zmed < zmax)
        # Stage B: is the pixel an impulse? if not keep it, else use the median
        keep = (g > zmin) & (g < zmax)
        result = np.where(keep, g, zmed)
        newly = stage_a & ~done
        out[newly] = result[newly]
        done |= stage_a
        if done.all():
            break
    out[~done] = zmed_last[~done]                 # window reached S_max: output z_med
    return out


def adaptive_median(img, s_max=7):
    """Adaptive median filter: grows the window (3, 5, ... S_max) until the
    median is not an impulse; then keeps the pixel if it is not an impulse,
    otherwise replaces it by the median. Removes dense impulse noise while
    keeping detail better than a big median filter."""
    return per_channel(_adaptive_median, img, max(3, _odd(s_max)))
