"""
Frequency-domain processing:  G(u,v) = H(u,v) * F(u,v)
Steps (Gonzalez):
 1. pad the image to P x Q = 2M x 2N (avoids wrap-around error)
 2. F = DFT of the padded image, shifted so that frequency (0,0) is in the centre
 3. build the filter H(u,v) from the distance D(u,v) to the centre
 4. G = H * F, inverse DFT, take the real part, crop back to M x N
np.fft is used only to compute the DFT (a basic mathematical operation);
the filters H(u,v) are built by hand.
"""
import numpy as np
from .core import per_channel, rgb_to_gray


def _distance(P, Q):
    u = np.arange(P) - P / 2
    v = np.arange(Q) - Q / 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)          # D(u, v)


def make_filter(shape, kind, pass_type, d0, order=2):
    D = _distance(*shape)
    d0 = max(float(d0), 1e-3)
    if kind == "ideal":
        H = (D <= d0).astype(float)                     # 1 inside the circle, 0 outside
    elif kind == "butterworth":
        H = 1.0 / (1.0 + (D / d0) ** (2 * order))       # 1 / (1 + (D/D0)^2n)
    else:  # gaussian
        H = np.exp(-(D ** 2) / (2 * d0 ** 2))           # e^(-D^2 / 2 D0^2)
    if pass_type == "highpass":
        H = 1.0 - H                                     # H_HP = 1 - H_LP
    return H


def _filter_gray(f, kind, pass_type, d0, order):
    M, N = f.shape
    # 1. pad to 2M x 2N (mirror padding gives cleaner borders than zeros)
    fp = np.pad(f, ((0, M), (0, N)), mode="symmetric")
    # 2. centred spectrum
    F = np.fft.fftshift(np.fft.fft2(fp))
    # 3. filter
    H = make_filter(fp.shape, kind, pass_type, d0, order)
    # 4. multiply, back to space, crop
    g = np.real(np.fft.ifft2(np.fft.ifftshift(H * F)))[:M, :N]
    if pass_type == "highpass":
        # a high-pass result is centred on 0: shift it so it can be seen
        g = g + 0.5
    return np.clip(g, 0, 1)


def lowpass_filter(img, kind="gaussian", d0=40.0, order=2):
    """Keeps low frequencies (smooth areas) -> blur. Ideal filter shows ringing."""
    return per_channel(_filter_gray, img, kind, "lowpass", d0, int(order))


def highpass_filter(img, kind="gaussian", d0=20.0, order=2):
    """Keeps high frequencies (edges, fine detail). Result shown around grey 0.5."""
    return per_channel(_filter_gray, img, kind, "highpass", d0, int(order))


def high_frequency_emphasis(img, d0=30.0, k1=0.5, k2=1.5):
    """H_hfe = k1 + k2 * H_HP (Gaussian). Sharpens while keeping the low frequencies."""
    def f(ch):
        M, N = ch.shape
        fp = np.pad(ch, ((0, M), (0, N)), mode="symmetric")
        F = np.fft.fftshift(np.fft.fft2(fp))
        H = k1 + k2 * make_filter(fp.shape, "gaussian", "highpass", d0)
        return np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(H * F)))[:M, :N], 0, 1)
    return per_channel(f, img)


def spectrum(img):
    """Shows log(1 + |F(u,v)|), centred, scaled to [0, 1].
    Centre = low frequencies, far from centre = high frequencies."""
    f = rgb_to_gray(img)
    F = np.fft.fftshift(np.fft.fft2(f))
    mag = np.log1p(np.abs(F))
    return mag / mag.max()
