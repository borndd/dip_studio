"""
★ The five ADDITIONAL algorithms (not covered in the module):

 1. Bilateral filter            - edge-preserving smoothing
 2. Kuwahara filter             - edge-preserving "oil painting" smoothing
 3. K-means colour segmentation - clustering pixels by colour
 4. Seam carving                - content-aware resizing (like Photoshop's Content-Aware Scale)
 5. Multi-Scale Retinex (MSR)   - correction of uneven / dark lighting

Each one is written by hand with NumPy.
"""
import numpy as np
from .core import rgb_to_gray, is_color, rgb_to_ycbcr, EPS


# ============================================================ 1. BILATERAL
def bilateral_filter(img, radius=4, sigma_space=3.0, sigma_range=0.1):
    """Weighted average where every neighbour q of pixel p gets the weight
        w(p,q) = G_space(|p - q|) * G_range(|I(p) - I(q)|)
        G_space = exp(-d^2 / 2 sigma_s^2)   (near pixels count more)
        G_range = exp(-c^2 / 2 sigma_r^2)   (pixels of SIMILAR colour count more)
    Across an edge the colour difference is big -> weight ~ 0 -> the edge stays sharp.
    For colour images the colour difference uses all three channels."""
    r = int(radius)
    f = img if is_color(img) else img[..., None]
    H, W, C = f.shape
    p = np.pad(f, ((r, r), (r, r), (0, 0)), mode="symmetric")
    num = np.zeros_like(f)
    den = np.zeros((H, W, 1))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            g_space = np.exp(-(dy * dy + dx * dx) / (2 * sigma_space ** 2))
            q = p[r + dy:r + dy + H, r + dx:r + dx + W]          # shifted image = neighbour q
            diff2 = ((q - f) ** 2).sum(axis=2, keepdims=True)  # colour distance^2
            w = g_space * np.exp(-diff2 / (2 * sigma_range ** 2))
            num += w * q
            den += w
    out = num / den
    return out if is_color(img) else out[..., 0]


# ============================================================= 2. KUWAHARA
def _rect_means(S, k, oy, ox, H, W):
    """Mean of every k x k rectangle whose top-left corner is at (i+oy, j+ox),
    read from the integral image S in O(1) per pixel."""
    i0, j0 = oy, ox
    A = S[i0 + k:i0 + k + H, j0 + k:j0 + k + W]
    B = S[i0:i0 + H, j0 + k:j0 + k + W]
    Cc = S[i0 + k:i0 + k + H, j0:j0 + W]
    D = S[i0:i0 + H, j0:j0 + W]
    return (A - B - Cc + D) / (k * k)


def _integral(x):
    S = x.cumsum(0).cumsum(1)
    return np.pad(S, ((1, 0), (1, 0)))


def kuwahara_filter(img, radius=4):
    """The window around each pixel is split into 4 overlapping quadrants
    (top-left, top-right, bottom-left, bottom-right), each (r+1) x (r+1).
    The pixel gets the MEAN of the quadrant with the SMALLEST VARIANCE
    (the most uniform one). Near an edge, the uniform quadrant lies on one
    side of the edge, so the edge is not blurred. Looks like an oil painting."""
    r = int(radius)
    k = r + 1
    gray = rgb_to_gray(img)
    H, W = gray.shape
    pg = np.pad(gray, r, mode="symmetric")
    S1, S2 = _integral(pg), _integral(pg * pg)
    offsets = [(0, 0), (0, r), (r, 0), (r, r)]
    variances = []
    for oy, ox in offsets:
        m = _rect_means(S1, k, oy, ox, H, W)
        m2 = _rect_means(S2, k, oy, ox, H, W)
        variances.append(m2 - m * m)              # var = E[x^2] - E[x]^2
    best = np.argmin(np.stack(variances), axis=0)  # which quadrant is most uniform
    channels = [img[..., c] for c in range(3)] if is_color(img) else [img]
    out = []
    for ch in channels:
        pc = np.pad(ch, r, mode="symmetric")
        Sc = _integral(pc)
        means = np.stack([_rect_means(Sc, k, oy, ox, H, W) for oy, ox in offsets])
        out.append(np.take_along_axis(means, best[None], axis=0)[0])
    return np.stack(out, -1) if is_color(img) else out[0]


# =========================================================== 3. K-MEANS
def kmeans_segmentation(img, k=4, iterations=15, seed=1):
    """Groups pixels into k clusters by colour (Lloyd's algorithm):
    1) choose k starting centres (k-means++: far-apart pixels),
    2) assign every pixel to its nearest centre (Euclidean distance in RGB),
    3) move every centre to the mean of its pixels,
    4) repeat 2-3. Every pixel is then painted with its centre's colour."""
    k = int(k)
    f = img if is_color(img) else img[..., None]
    H, W, C = f.shape
    X = f.reshape(-1, C)
    rng = np.random.default_rng(int(seed))
    sample = X[rng.choice(len(X), size=min(len(X), 20000), replace=False)]
    # k-means++ initialisation
    centres = [sample[rng.integers(len(sample))]]
    for _ in range(1, k):
        d2 = np.min([((sample - c) ** 2).sum(1) for c in centres], axis=0)
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        centres.append(sample[rng.choice(len(sample), p=probs)])
    centres = np.array(centres)
    for _ in range(int(iterations)):
        d = ((sample[:, None, :] - centres[None]) ** 2).sum(2)   # distance to each centre
        labels = d.argmin(1)
        new = np.array([sample[labels == j].mean(0) if np.any(labels == j) else centres[j]
                        for j in range(k)])
        if np.allclose(new, centres, atol=1e-5):
            break
        centres = new
    # assign ALL pixels (in chunks to save memory)
    out = np.empty_like(X)
    for s in range(0, len(X), 200000):
        chunk = X[s:s + 200000]
        lab = ((chunk[:, None, :] - centres[None]) ** 2).sum(2).argmin(1)
        out[s:s + 200000] = centres[lab]
    out = out.reshape(H, W, C)
    return out if is_color(img) else out[..., 0]


# ========================================================= 4. SEAM CARVING
def _energy(gray):
    """e(I) = |dI/dx| + |dI/dy|  (gradient magnitude, L1 form).
    Central differences inside the image, one-sided differences at the border
    (so the border columns do not get a fake zero energy)."""
    gy, gx = np.gradient(gray)
    return np.abs(gx) + np.abs(gy)


def _find_seam(e):
    """Dynamic programming:  M(i,j) = e(i,j) + min(M(i-1,j-1), M(i-1,j), M(i-1,j+1)).
    The minimum of the last row is the end of the cheapest vertical seam;
    we walk back up to find the whole path (one pixel per row)."""
    H, W = e.shape
    M = e.copy()
    back = np.zeros((H, W), dtype=np.int64)
    for i in range(1, H):
        prev = M[i - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        right = np.concatenate((prev[1:], [np.inf]))
        choices = np.stack([left, prev, right])          # 3 possible parents
        best = choices.argmin(0)                         # 0 = left, 1 = up, 2 = right
        M[i] += choices[best, np.arange(W)]
        back[i] = np.arange(W) + best - 1
    seam = np.zeros(H, dtype=np.int64)
    seam[-1] = int(np.argmin(M[-1]))
    for i in range(H - 1, 0, -1):
        seam[i - 1] = back[i, seam[i]]
    return seam


def _remove_seam(a, seam):
    H, W = a.shape[:2]
    mask = np.ones((H, W), dtype=bool)
    mask[np.arange(H), seam] = False
    if a.ndim == 3:
        return a[mask].reshape(H, W - 1, a.shape[2])
    return a[mask].reshape(H, W - 1)


def seam_carving(img, percent=20.0, direction="width", mode="resize"):
    """Content-aware resizing: instead of squeezing the whole picture, it
    repeatedly removes the connected path of pixels (seam) with the LOWEST
    energy - pixels in flat, unimportant areas. Important objects (high
    gradient) keep their shape. mode = 'show seams' paints the removed seams red."""
    work = img if direction == "width" else np.swapaxes(img, 0, 1)
    W = work.shape[1]
    n = int(round(W * float(percent) / 100))
    n = max(1, min(n, W - 2))
    cur = work.copy()
    idx = np.tile(np.arange(W), (work.shape[0], 1))     # original column of each pixel
    removed = np.zeros(work.shape[:2], dtype=bool)
    for _ in range(n):
        seam = _find_seam(_energy(rgb_to_gray(cur)))
        rows = np.arange(cur.shape[0])
        removed[rows, idx[rows, seam]] = True
        cur = _remove_seam(cur, seam)
        idx = _remove_seam(idx, seam)
    if mode == "show seams":
        out = work.copy()
        if out.ndim == 2:
            out = np.stack([out] * 3, -1)
        out[removed] = [1.0, 0.0, 0.0]
        cur = out
    return cur if direction == "width" else np.swapaxes(cur, 0, 1).copy()


# ============================================================ 5. RETINEX
def _fft_gaussian_blur(f, sigma):
    """Large Gaussian blur through the frequency domain (fast for big sigma):
    the DFT of a Gaussian of width sigma is exp(-2 pi^2 sigma^2 (fu^2 + fv^2))."""
    M, N = f.shape
    fp = np.pad(f, ((0, M), (0, N)), mode="symmetric")
    P, Q = fp.shape
    fu = np.fft.fftfreq(P)[:, None]
    fv = np.fft.fftfreq(Q)[None, :]
    Hf = np.exp(-2 * (np.pi ** 2) * sigma ** 2 * (fu ** 2 + fv ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(fp) * Hf))[:M, :N]


def multiscale_retinex(img, sigma1=15.0, sigma2=80.0, sigma3=250.0, low_pct=1.0, high_pct=99.0):
    """Retinex theory: image I = reflectance R (the objects) x illumination L (the light).
    The illumination changes slowly, so a big Gaussian blur estimates it:
        r_s(x,y) = log I(x,y) - log (G_sigma * I)(x,y)
    MSR = average of r_s for three scales (small: detail, big: colour/tone).
    The result is stretched to [0, 1]. For colour images it works on brightness Y
    and scales R, G, B by the same factor, so the colours stay natural."""
    y = rgb_to_ycbcr(img)[0] if is_color(img) else img
    I = y * 255 + 1.0
    R = np.zeros_like(I)
    sigmas = [s for s in (sigma1, sigma2, sigma3) if s > 0]
    for s in sigmas:
        R += np.log(I) - np.log(np.maximum(_fft_gaussian_blur(I, s), 1e-3))
    R /= len(sigmas)
    lo, hi = np.percentile(R, low_pct), np.percentile(R, high_pct)
    y_new = np.clip((R - lo) / (hi - lo + EPS), 0, 1)
    if not is_color(img):
        return y_new
    gain = y_new / (y + EPS)
    return np.clip(img * gain[..., None], 0, 1)
