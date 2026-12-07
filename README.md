# DIP Studio — Image Processing Application

Final project for the Digital Image Processing module.
A Photoshop-like application: open an image, apply image processing algorithms
organised in menus, compare the original and the result, undo/redo, save.

* **69 algorithms** in 10 categories, all written by hand in Python + NumPy
* **5 additional algorithms** (not from the module), marked with **★** everywhere in the app
* Interface: web page in the browser; processing: Python server (Flask)

---

## Как запустить / How to run

1. Install Python 3.10 or newer (python.org). On Windows tick **"Add Python to PATH"**.
2. Open a terminal in this folder and install the libraries (once):

   ```
   pip install -r requirements.txt
   ```
3. Start the application:

   ```
   python app.py
   ```
   The browser opens **http://127.0.0.1:5000** by itself (if not, open it by hand).
   On Windows you can just double-click **run.bat** instead of steps 2–3.
4. Stop: press `Ctrl + C` in the terminal.

---

## How to use

| Part of the window | What it does |
|---|---|
| **Menu bar** (File, Edit, View, Adjust … Geometry, ★ Extra) | Every algorithm is in the menu of its category. **★ Extra** lists the 5 additional algorithms. |
| **Left panel** | The same algorithms as a searchable tree. |
| **Centre** | The image. Modes: *Result*, *Original*, *Side by side*, *Split* (drag the line). Hold **Space** to see the original. |
| **Properties** (right) | Explanation + formula of the selected algorithm, its parameters, **Preview** / **Apply** / **Reset**. Fast algorithms update live while you move a slider. |
| **Histogram** (right) | Histogram of the result (RGB + brightness), the original as a dashed orange line, mean / std / min / max. |
| **History** (right) | Every applied step; click a step to go back to it. Undo `Ctrl+Z`, Redo `Ctrl+Y`. |
| **Status bar** | Time of the last operation, **PSNR vs original**, image size, zoom. |

File → Open (`Ctrl+O`) or drag a file onto the window. File → Save as PNG (`Ctrl+S`) / JPG.
Sample images are in `static/samples/` (File → Open sample).

---

## Project structure

```
dip_studio/
├── app.py                  Flask server: receives image + algorithm + parameters, returns the result
├── requirements.txt
├── run.bat                 Windows: install + start with a double-click
├── algorithms/             ALL image processing code (NumPy)
│   ├── core.py             helpers: conversions, padding, windows S_xy, convolution, Gaussian, PSNR
│   ├── intensity.py        negative, log, gamma, contrast stretching, slicing, bit planes
│   ├── histogram.py        equalization, local equalization, adaptive (tiles), CLAHE, matching
│   ├── noise.py            Gaussian, uniform, salt & pepper, Rayleigh, Erlang, exponential
│   ├── restoration.py      mean filters, order-statistic filters, adaptive filters
│   ├── spatial.py          box, Gaussian, Laplacian, unsharp mask, custom kernel
│   ├── frequency.py        spectrum, ideal / Butterworth / Gaussian low- and high-pass, HFE
│   ├── edges.py            Roberts, Prewitt, Sobel, Laplacian, Marr-Hildreth, Canny
│   ├── morphology.py       erosion, dilation, opening, closing, gradient, top/black-hat, boundary
│   ├── segmentation.py     global, iterative, Otsu, adaptive threshold, region growing
│   ├── geometry.py         resize, rotate, flip, crop (inverse mapping + interpolation)
│   ├── extra.py            ★ the 5 additional algorithms
│   └── registry.py         list of algorithms: menu, parameters, explanation text
├── static/                 interface (HTML/CSS/JS) and sample images
├── docs/ALGORITHMS.md      explanation of every algorithm (for the report and the defence)
└── tests/test_algorithms.py  checks every algorithm runs and compares some with OpenCV
```

## Rules of the project and how they are met

* **Algorithms implemented by us** — every algorithm is written with NumPy array
  operations (sums, sorting, cumulative sums, comparisons). Libraries are used only for
  support work: Pillow loads/saves files, `np.pad` pads, `np.fft.fft2` computes the DFT.
  CLAHE, Canny, Otsu, histogram matching etc. are **not** taken from OpenCV.
  OpenCV is used only in `tests/` to check our results.
* **Organised in categories** — 10 menus + the ★ Extra menu; no loose buttons.
* **Parameters** — every parameter has a slider / field / list in *Properties*.
* **Feedback** — preview badge, busy indicator, operation time, PSNR, histogram, error messages.

## The 5 additional algorithms ★

| # | Algorithm | Menu | Why it was chosen |
|---|---|---|---|
| 1 | Bilateral filter | Filters | Removes noise but keeps edges — the mean/Gaussian filters of the module blur edges. |
| 2 | Kuwahara filter | Filters | Another edge-preserving idea (choose the most uniform quadrant); gives Photoshop's "oil paint" effect. |
| 3 | K-means colour segmentation | Segmentation | The module's thresholding works on one grey level; k-means segments by **colour** into k regions. |
| 4 | Seam carving | Geometry | Content-aware resize (Photoshop *Content-Aware Scale*); uses dynamic programming on the gradient energy. |
| 5 | Multi-Scale Retinex | Adjust | Fixes uneven lighting/shadows, which histogram equalization cannot separate from the objects. |

Details: `docs/ALGORITHMS.md`.

## Tests

```
python tests/test_algorithms.py
```
Runs every algorithm on a grey and a colour image and compares equalization, median,
CLAHE with OpenCV (needs `pip install opencv-python`, only for the tests).

Sample images: from the scikit-image data set (`static/samples/`).
