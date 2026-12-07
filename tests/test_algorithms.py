"""
Checks:
 1. every algorithm in the registry runs on a grayscale and a colour image,
    returns finite values in [0, 1];
 2. a few algorithms give the same result as OpenCV (if OpenCV is installed);
 3. the worked examples of the lectures.
Run from the project folder:   python tests/test_algorithms.py
"""
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from algorithms.registry import ALGORITHMS                      # noqa: E402
from algorithms import histogram, restoration, noise, core      # noqa: E402


def load(name):
    im = Image.open(os.path.join(ROOT, "static", "samples", name))
    if im.mode == "L":
        return np.asarray(im, dtype=np.float64) / 255
    return np.asarray(im.convert("RGB"), dtype=np.float64) / 255


def test_all_run():
    gray, colour, ref = load("camera.png"), load("coffee.png"), load("chelsea.png")
    failures = 0
    for a in ALGORITHMS:
        params = {p["name"]: p["default"] for p in a["params"] if p["type"] != "image"}
        if any(p["type"] == "image" for p in a["params"]):
            params["reference"] = ref
        for label, img in (("gray", gray), ("colour", colour)):
            t = time.perf_counter()
            try:
                out = np.asarray(a["fn"](img, **params))
                ok = np.isfinite(out).all() and out.min() >= -1e-6 and out.max() <= 1 + 1e-6
            except Exception as e:  # noqa: BLE001
                ok, out = False, e
            ms = (time.perf_counter() - t) * 1000
            if not ok:
                failures += 1
                print(f"  FAIL {a['id']} on {label}: {out if isinstance(out, Exception) else 'values out of range'}")
            elif ms > 3000:
                print(f"  slow {a['id']} on {label}: {ms:.0f} ms")
    print(f"[1] {len(ALGORITHMS)} algorithms x 2 images: {failures} failures")
    return failures == 0


def test_lecture_examples():
    # Lecture 4.2 / Histogram Matching deck: input histogram of an 8-level image
    p = np.array([.19, .25, .21, .16, .08, .06, .03, .02])
    T1 = np.round(7 * np.cumsum(p)).astype(int)
    ok = list(T1) == [1, 3, 5, 6, 6, 7, 7, 7]
    # Lab Week 7, Example 3: the 9 values of one window
    g = np.array([55, 54, 255, 56, 54, 58, 52, 53, 56], float)
    checks = {
        "arithmetic": (g.mean(), 77.0),
        "geometric": (np.prod(g) ** (1 / 9), 64.9),
        "harmonic": (9 / np.sum(1 / g), 59.9),
        "contraharmonic Q=+1.5": (np.sum(g ** 2.5) / np.sum(g ** 1.5), 166.3),
        "contraharmonic Q=-1.5": (np.sum(g ** -0.5) / np.sum(g ** -1.5), 57.1),
        "median": (np.median(g), 55.0),
    }
    for name, (got, want) in checks.items():
        if abs(round(got, 1) - want) > 0.05:
            ok = False
            print(f"  FAIL lab example {name}: {got:.1f} != {want}")
    print(f"[2] lecture/lab worked examples: {'OK' if ok else 'FAILED'}")
    return ok


def test_against_opencv():
    try:
        import cv2
    except ImportError:
        print("[3] OpenCV not installed - comparison skipped (pip install opencv-python)")
        return True
    moon, cam = load("moon.png"), load("camera.png")
    u8 = lambda a: (a * 255).round().astype(np.uint8)  # noqa: E731
    eq = np.abs(histogram.histogram_equalization(moon) * 255 - cv2.equalizeHist(u8(moon))).mean()
    cl = np.abs(histogram.clahe(moon, 2.0, 8) * 255
                - cv2.createCLAHE(2.0, (8, 8)).apply(u8(moon))).mean()
    md = np.abs(restoration.median_filter(cam, 3) * 255 - cv2.medianBlur(u8(cam), 3)).mean()
    print(f"[3] mean difference from OpenCV in grey levels: equalization {eq:.2f}, "
          f"CLAHE {cl:.2f}, median {md:.2f}")
    sp = noise.salt_pepper_noise(cam, 0.25, 0.25, 1)
    print(f"    dense salt & pepper: noisy {core.psnr(cam, sp):.1f} dB, median 3x3 "
          f"{core.psnr(cam, restoration.median_filter(sp, 3)):.1f} dB, adaptive median "
          f"{core.psnr(cam, restoration.adaptive_median(sp, 7)):.1f} dB")
    return eq < 1 and cl < 2 and md < 0.01


if __name__ == "__main__":
    results = [test_all_run(), test_lecture_examples(), test_against_opencv()]
    print("ALL TESTS PASSED" if all(results) else "SOME TESTS FAILED")
    sys.exit(0 if all(results) else 1)
