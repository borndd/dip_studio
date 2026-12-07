"""
Noise models (Lab Week 7, Step 2):  g(x, y) = f(x, y) + eta(x, y)
Images are in [0, 1]; the result is clipped back to [0, 1].
"""
import numpy as np


def _rng(seed):
    return np.random.default_rng(None if seed < 0 else int(seed))


def gaussian_noise(img, mean=0.0, var=0.01, seed=1):
    """p(z) = 1/(sqrt(2 pi) sigma) * exp(-(z - mean)^2 / (2 sigma^2))."""
    noise = _rng(seed).normal(mean, np.sqrt(var), img.shape)
    return np.clip(img + noise, 0, 1)


def uniform_noise(img, a=-0.2, b=0.2, seed=1):
    """p(z) = 1/(b - a) for a <= z <= b."""
    return np.clip(img + _rng(seed).uniform(a, b, img.shape), 0, 1)


def salt_pepper_noise(img, salt=0.05, pepper=0.05, seed=1):
    """A fraction `salt` of pixels becomes white (1), `pepper` becomes black (0).
    In a colour image the same pixels are hit in all three channels."""
    shape = img.shape[:2]
    r = _rng(seed).random(shape)        # one random number per pixel
    out = img.copy()
    out[r < salt] = 1.0
    out[r > 1 - pepper] = 0.0
    return out


def rayleigh_noise(img, scale=0.1, seed=1):
    """Rayleigh density; NumPy's scale s gives mean s*sqrt(pi/2). Skewed to the right."""
    return np.clip(img + _rng(seed).rayleigh(scale, img.shape), 0, 1)


def erlang_noise(img, b=2, scale=0.05, seed=1):
    """Erlang (gamma) density with shape b (integer) and scale 1/a. Mean = b*scale."""
    return np.clip(img + _rng(seed).gamma(int(b), scale, img.shape), 0, 1)


def exponential_noise(img, scale=0.1, seed=1):
    """Exponential density p(z) = a e^(-a z), scale = 1/a = mean."""
    return np.clip(img + _rng(seed).exponential(scale, img.shape), 0, 1)
