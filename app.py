"""
DIP Studio - web server.

Run:   python app.py      then open  http://127.0.0.1:5000

The browser (static/) is only the interface: it shows images and sends
"apply algorithm X with these parameters to this image" to the server.
All image processing is done here in Python by the functions in algorithms/.
"""
import base64
import io
import os
import time
import traceback
import webbrowser
from threading import Timer

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from algorithms.registry import BY_ID, public_list

BASE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(BASE, "static")
app = Flask(__name__, static_folder=STATIC, static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024


# ------------------------------------------------------------ image <-> data URL
def decode_image(data_url):
    """'data:image/png;base64,....'  ->  float array in [0, 1].
    Grayscale stays 2-D (H, W); colour becomes (H, W, 3)."""
    raw = base64.b64decode(data_url.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    if im.mode in ("L", "I", "I;16", "F", "1"):
        arr = np.asarray(im.convert("L"), dtype=np.float64) / 255.0
        return arr
    arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    # a colour file whose three channels are equal is really grayscale
    if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]):
        return arr[..., 0]
    return arr


def encode_image(arr):
    arr = np.clip(np.nan_to_num(arr), 0, 1)
    u8 = np.round(arr * 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="L" if u8.ndim == 2 else "RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def clean_params(algo, given):
    """Converts the values sent by the browser to the right types and limits."""
    out = {}
    for p in algo["params"]:
        name, kind = p["name"], p["type"]
        v = given.get(name, p["default"])
        if kind == "image":
            continue
        if kind == "int":
            v = int(round(float(v)))
            v = max(p["min"], min(p["max"], v))
        elif kind == "float":
            v = float(v)
            v = max(p["min"], min(p["max"], v))
        elif kind == "bool":
            v = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "on")
        elif kind == "choice":
            v = v if v in p["options"] else p["default"]
        out[name] = v
    return out


# ------------------------------------------------------------------- routes
@app.route("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.route("/api/algorithms")
def algorithms():
    return jsonify(public_list())


@app.route("/api/samples")
def samples():
    folder = os.path.join(STATIC, "samples")
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
    return jsonify(files)


@app.route("/api/apply", methods=["POST"])
def apply():
    data = request.get_json(force=True)
    algo = BY_ID.get(data.get("algorithm"))
    if algo is None:
        return jsonify(error="Unknown algorithm"), 400
    try:
        img = decode_image(data["image"])
        params = clean_params(algo, data.get("params", {}))
        if any(p["type"] == "image" for p in algo["params"]):
            ref = data.get("reference")
            params["reference"] = decode_image(ref) if ref else None
        t0 = time.perf_counter()
        result = algo["fn"](img, **params)
        ms = (time.perf_counter() - t0) * 1000
        result = np.asarray(result, dtype=np.float64)
        return jsonify(image=encode_image(result), ms=round(ms, 1),
                       width=int(result.shape[1]), height=int(result.shape[0]),
                       channels=1 if result.ndim == 2 else 3)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:  # show the real error in the interface
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    print(f"DIP Studio is running:  {url}   (press Ctrl+C to stop)")
    if not os.environ.get("NO_BROWSER"):
        Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
