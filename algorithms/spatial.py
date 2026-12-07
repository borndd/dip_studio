"""
Spatial filtering: smoothing (low-pass) and sharpening (high-pass)
with hand-written convolution (core.convolve).
"""
import numpy as np
from .core import per_channel, convolve, gaussian_kernel, gaussian_blur_gray


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


def box_filter(img, size=5):
    """Average filter: kernel of size x size ones divided by size^2."""
    size = _odd(size)
    k = np.ones((size, size)) / (size * size)
    return per_channel(convolve, img, k)


def gaussian_filter(img, sigma=2.0):
    """Weights w(s,t) = exp(-(s^2 + t^2) / (2 sigma^2)), normalised.
    Smoother than the box filter, no 'boxy' artefacts. Kernel radius = 3 sigma."""
    return per_channel(gaussian_blur_gray, img, float(sigma))


LAPLACIANS = {
    "4-neighbour": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
    "8-neighbour": np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], float),
}


def laplacian_sharpen(img, kernel="4-neighbour", c=1.0):
    """g = f - c * laplacian(f)   (centre of the kernel is negative, so we subtract).
    The Laplacian (second derivative) is large at edges, adding it back sharpens."""
    k = LAPLACIANS[kernel]
    return np.clip(per_channel(lambda f: f - c * convolve(f, k), img), 0, 1)


def unsharp_mask(img, sigma=2.0, k=1.0):
    """1) blur, 2) mask = f - blurred, 3) g = f + k * mask.
    k = 1: unsharp masking, k > 1: high-boost filtering."""
    def f(ch):
        blurred = gaussian_blur_gray(ch, sigma)
        return ch + k * (ch - blurred)
    return np.clip(per_channel(f, img), 0, 1)


def custom_kernel(img, k11=0, k12=-1, k13=0, k21=-1, k22=5, k23=-1, k31=0, k32=-1, k33=0,
                  normalize=False):
    """Convolve with any 3 x 3 kernel you type in (default = sharpen)."""
    k = np.array([[k11, k12, k13], [k21, k22, k23], [k31, k32, k33]], float)
    if normalize and abs(k.sum()) > 1e-9:
        k = k / k.sum()
    return np.clip(per_channel(convolve, img, k), 0, 1)
