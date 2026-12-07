"""
Morphological processing with a structuring element (SE) B.
Binary images (0/1): erosion keeps a pixel only if B fits inside the
object; dilation turns a pixel on if B touches the object.
Grayscale morphology uses the same definitions with min / max:
  erosion  (f ⊖ b)(x,y) = min over B of f(x+s, y+t)
  dilation (f ⊕ b)(x,y) = max over B of f(x+s, y+t)
"""
import numpy as np
from .core import per_channel, rgb_to_gray


def structuring_element(shape, size):
    size = int(size) | 1
    r = size // 2
    if shape == "square":
        return np.ones((size, size), bool)
    if shape == "cross":
        se = np.zeros((size, size), bool)
        se[r, :] = True
        se[:, r] = True
        return se
    y, x = np.ogrid[-r:r + 1, -r:r + 1]          # disk
    return x * x + y * y <= r * r


def _shifted(f, se, reducer, fill):
    r = se.shape[0] // 2
    H, W = f.shape
    p = np.pad(f, r, mode="constant", constant_values=fill)
    out = None
    for s in range(se.shape[0]):
        for t in range(se.shape[1]):
            if se[s, t]:
                part = p[s:s + H, t:t + W]
                out = part.copy() if out is None else reducer(out, part)
    return out


def erode_gray(f, se):
    return _shifted(f, se, np.minimum, 1.0)      # outside the image counts as white


def dilate_gray(f, se):
    return _shifted(f, se[::-1, ::-1], np.maximum, 0.0)  # reflected SE


def _prepare(img, binarize, threshold):
    if binarize:
        return (rgb_to_gray(img) >= threshold).astype(float)
    return img


def _apply(img, binarize, threshold, fn):
    f = _prepare(img, binarize, threshold)
    return np.clip(per_channel(fn, f), 0, 1)


def erosion(img, shape="square", size=3, binarize=True, threshold=0.5):
    """Shrinks white objects, removes small white noise, widens gaps."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold, lambda f: erode_gray(f, se))


def dilation(img, shape="square", size=3, binarize=True, threshold=0.5):
    """Grows white objects, fills small holes and gaps."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold, lambda f: dilate_gray(f, se))


def opening(img, shape="square", size=5, binarize=True, threshold=0.5):
    """A ∘ B = (A ⊖ B) ⊕ B. Removes small objects/thin bridges, keeps shape."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold, lambda f: dilate_gray(erode_gray(f, se), se))


def closing(img, shape="square", size=5, binarize=True, threshold=0.5):
    """A • B = (A ⊕ B) ⊖ B. Fills small holes and gaps, keeps shape."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold, lambda f: erode_gray(dilate_gray(f, se), se))


def morph_gradient(img, shape="square", size=3, binarize=False, threshold=0.5):
    """(f ⊕ b) - (f ⊖ b): bright where intensity changes -> outlines."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold, lambda f: dilate_gray(f, se) - erode_gray(f, se))


def top_hat(img, shape="disk", size=15, binarize=False, threshold=0.5):
    """f - (f ∘ b): keeps small bright details, removes uneven background."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold,
                  lambda f: f - dilate_gray(erode_gray(f, se), se))


def black_hat(img, shape="disk", size=15, binarize=False, threshold=0.5):
    """(f • b) - f: keeps small dark details."""
    se = structuring_element(shape, size)
    return _apply(img, binarize, threshold,
                  lambda f: erode_gray(dilate_gray(f, se), se) - f)


def boundary_extraction(img, shape="square", size=3, threshold=0.5):
    """β(A) = A - (A ⊖ B): one-pixel outline of every white object."""
    se = structuring_element(shape, size)
    return _apply(img, True, threshold, lambda f: f - erode_gray(f, se))
