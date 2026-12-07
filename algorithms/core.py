"""
Basic helper operations used by every algorithm.

All images inside the program are NumPy float arrays with values in [0, 1]:
  - grayscale image: shape (H, W)
  - colour image:    shape (H, W, 3) in RGB order

Libraries are used only for support work (loading, saving, array math).
The image-processing algorithms themselves are written by hand.
"""
import numpy as np

EPS = 1e-6  # small number so that 1/0 and log(0) stay finite


# ---------------------------------------------------------------- conversion
def to_uint8(img):
    """[0, 1] float  ->  0..255 integers (for histograms and saving)."""
    return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)


def to_float(img):
    """0..255 integers  ->  [0, 1] float."""
    return img.astype(np.float64) / 255.0


def is_color(img):
    return img.ndim == 3


def rgb_to_gray(img):
    """Luminance: Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601)."""
    if not is_color(img):
        return img
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def rgb_to_ycbcr(img):
    """Splits colour into brightness Y and two colour channels Cb, Cr."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    r = y + 1.403 * (cr - 0.5)
    b = y + 1.773 * (cb - 0.5)
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.clip(np.stack([r, g, b], axis=-1), 0, 1)


# ------------------------------------------------------ how colour is handled
def per_channel(func, img, *args, **kwargs):
    """Runs a grayscale algorithm on R, G and B separately."""
    if not is_color(img):
        return func(img, *args, **kwargs)
    return np.stack([func(img[..., c], *args, **kwargs) for c in range(3)], axis=-1)


def on_luminance(func, img, *args, **kwargs):
    """Runs a grayscale algorithm on brightness Y only, keeps the colours.
    Used for histogram operations: equalizing R, G, B separately changes colours."""
    if not is_color(img):
        return func(img, *args, **kwargs)
    y, cb, cr = rgb_to_ycbcr(img)
    return ycbcr_to_rgb(func(y, *args, **kwargs), cb, cr)


# ------------------------------------------------------------ neighbourhoods
def pad(img, p, mode="symmetric"):
    """Adds a border of p pixels (mirrored by default) so that border
    pixels also get full windows."""
    return np.pad(img, p, mode=mode)


def windows(img, size):
    """All size x size neighbourhoods S_xy, one per pixel.
    Result shape: (H, W, size*size). windows(img, 3)[x, y] = the 9 values around (x, y)."""
    p = size // 2
    padded = pad(img, p)
    w = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return w.reshape(img.shape[0], img.shape[1], size * size)


def window_reduce(img, size, fn, max_elements=12_000_000):
    """Same idea as windows(), but processes the image in strips of rows so
    that big windows on big images do not run out of memory.
    fn receives an array (rows, W, size*size) and returns (rows, W)."""
    p = size // 2
    padded = pad(img, p).astype(np.float32)
    H, W = img.shape
    rows = max(1, max_elements // (W * size * size))
    out = np.empty((H, W), dtype=np.float64)
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        block = padded[r0:r1 + 2 * p]
        w = np.lib.stride_tricks.sliding_window_view(block, (size, size))
        out[r0:r1] = fn(w.reshape(r1 - r0, W, size * size))
    return out


def convolve(img, kernel):
    """2-D correlation/convolution written by hand.
    g(x, y) = sum_s sum_t w(s, t) * f(x + s, y + t)
    The kernel is flipped first, so this is true convolution
    (for symmetric kernels there is no difference).
    Instead of looping over every pixel, we loop over the kernel cells
    and add a shifted copy of the whole image times the weight - same result, much faster."""
    k = np.flipud(np.fliplr(np.asarray(kernel, dtype=np.float64)))
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="symmetric")
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float64)
    for s in range(kh):
        for t in range(kw):
            if k[s, t] != 0:
                out += k[s, t] * padded[s:s + H, t:t + W]
    return out


def gaussian_kernel_1d(sigma, radius=None):
    if radius is None:
        radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def gaussian_kernel(size, sigma):
    """2-D Gaussian kernel  w(s,t) = exp(-(s^2+t^2) / (2 sigma^2)), normalised to sum 1."""
    r = size // 2
    x = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(x, x)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur_gray(img, sigma):
    """Gaussian blur done as two 1-D passes (separable kernel) - same as the
    2-D kernel but much faster for large sigma."""
    g = gaussian_kernel_1d(sigma)
    tmp = convolve(img, g[np.newaxis, :])
    return convolve(tmp, g[:, np.newaxis])


def box_mean(img, size):
    """Mean of every size x size window using an integral image (summed-area table)."""
    p = size // 2
    padded = np.pad(img, ((p + 1, p), (p + 1, p)), mode="edge")
    S = padded.cumsum(0).cumsum(1)
    H, W = img.shape
    total = (S[size:size + H, size:size + W] - S[0:H, size:size + W]
             - S[size:size + H, 0:W] + S[0:H, 0:W])
    return total / (size * size)


# ----------------------------------------------------------------- histogram
def histogram(gray, levels=256):
    """h(r_k) = number of pixels with level r_k  (counted by hand with bincount)."""
    return np.bincount(to_uint8(gray).ravel(), minlength=levels).astype(np.float64)


# ------------------------------------------------------------------- quality
def psnr(clean, result):
    """PSNR = 10 log10(1 / MSE) in dB for images in [0, 1]. Higher is better."""
    mse = np.mean((clean - result) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(1.0 / mse)
