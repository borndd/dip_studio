"""
Edge detection. All detectors work on the grayscale image and return a
grayscale edge map in [0, 1].
"""
import numpy as np
from .core import rgb_to_gray, convolve, gaussian_blur_gray, gaussian_kernel

ROBERTS_X = np.array([[-1, 0], [0, 1]], float)
ROBERTS_Y = np.array([[0, -1], [1, 0]], float)
PREWITT_X = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], float)
SOBEL_X = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float)


def _normalize(m):
    mx = m.max()
    return m / mx if mx > 0 else m


def _gradient(f, kx, ky):
    gx = convolve(f, kx)
    gy = convolve(f, ky)
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2)        # M(x,y) = sqrt(gx^2 + gy^2)


def _finish(mag, threshold):
    mag = _normalize(mag)
    if threshold > 0:
        return (mag >= threshold).astype(float)
    return mag


def roberts(img, threshold=0.0):
    """2 x 2 diagonal differences: gx = z9 - z5, gy = z8 - z6."""
    f = rgb_to_gray(img)
    return _finish(_gradient(f, ROBERTS_X, ROBERTS_Y)[2], threshold)


def prewitt(img, threshold=0.0):
    """3 x 3 first-derivative masks with equal weights."""
    f = rgb_to_gray(img)
    return _finish(_gradient(f, PREWITT_X, PREWITT_X.T)[2], threshold)


def sobel(img, threshold=0.0, direction="magnitude"):
    """3 x 3 first-derivative masks with weight 2 in the middle (also smooths)."""
    f = rgb_to_gray(img)
    gx, gy, mag = _gradient(f, SOBEL_X, SOBEL_X.T)
    if direction == "horizontal edges (gx)":
        mag = np.abs(gx)
    elif direction == "vertical edges (gy)":
        mag = np.abs(gy)
    return _finish(mag, threshold)


def laplacian_edges(img, kernel="8-neighbour"):
    """Second derivative |laplacian(f)|. Very sensitive to noise, double edges."""
    from .spatial import LAPLACIANS
    f = rgb_to_gray(img)
    return _normalize(np.abs(convolve(f, LAPLACIANS[kernel])))


def marr_hildreth(img, sigma=2.0, threshold=0.04):
    """LoG edge detector: 1) Gaussian blur, 2) Laplacian,
    3) zero crossings where the sign changes and the jump > threshold * max."""
    from .spatial import LAPLACIANS
    f = rgb_to_gray(img)
    log = convolve(gaussian_blur_gray(f, sigma), LAPLACIANS["8-neighbour"])
    t = threshold * np.abs(log).max()
    z = np.zeros_like(log, dtype=bool)
    p = np.pad(log, 1, mode="edge")
    c = p[1:-1, 1:-1]
    for a, b in [((0, 1), (2, 1)), ((1, 0), (1, 2)), ((0, 0), (2, 2)), ((0, 2), (2, 0))]:
        n1 = p[a[0]:a[0] + c.shape[0], a[1]:a[1] + c.shape[1]]
        n2 = p[b[0]:b[0] + c.shape[0], b[1]:b[1] + c.shape[1]]
        z |= (np.sign(n1) != np.sign(n2)) & (np.abs(n1 - n2) > t)
    return z.astype(float)


def canny(img, sigma=1.4, low=0.05, high=0.15):
    """Canny edge detector:
    1) smooth with a Gaussian, 2) Sobel gradient magnitude and angle,
    3) non-maximum suppression (thin edges to 1 pixel),
    4) double threshold: strong >= high, weak between low and high,
    5) hysteresis: keep weak pixels only if connected to a strong pixel."""
    f = gaussian_blur_gray(rgb_to_gray(img), sigma)
    gx, gy, mag = _gradient(f, SOBEL_X, SOBEL_X.T)
    mag = _normalize(mag)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180

    # 3) non-maximum suppression: compare with the 2 neighbours along the gradient
    H, W = mag.shape
    p = np.pad(mag, 1)
    c = p[1:-1, 1:-1]
    def nb(dy, dx):
        return p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    d0 = (angle < 22.5) | (angle >= 157.5)       # gradient along rows  -> compare up/down
    d45 = (angle >= 22.5) & (angle < 67.5)
    d90 = (angle >= 67.5) & (angle < 112.5)      # gradient along columns -> left/right
    d135 = (angle >= 112.5) & (angle < 157.5)
    keep = np.zeros_like(mag, dtype=bool)
    keep |= d0 & (c >= nb(-1, 0)) & (c >= nb(1, 0))
    keep |= d90 & (c >= nb(0, -1)) & (c >= nb(0, 1))
    keep |= d45 & (c >= nb(-1, -1)) & (c >= nb(1, 1))
    keep |= d135 & (c >= nb(-1, 1)) & (c >= nb(1, -1))
    thin = np.where(keep, mag, 0)

    # 4) double threshold
    strong = thin >= high
    weak = (thin >= low) & ~strong

    # 5) hysteresis: grow strong edges into connected weak pixels
    edges = strong.copy()
    while True:
        pe = np.pad(edges, 1)
        grown = np.zeros_like(edges)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= pe[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        new = edges | (weak & grown)
        if (new == edges).all():
            break
        edges = new
    return edges.astype(float)
