"""
app.py - Aplikasi Web Apel (Flask): kematangan dari citra RGB, serta kematangan & kemanisan
dari citra multispektral 9 panel.
Jalankan: python app.py  ->  http://127.0.0.1:5000
"""
import io
import json
import os
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

import common as U
import config as C

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = str(C.MODEL_DIR)  # satu folder untuk semua model
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "dataset_cropped"), exist_ok=True)

RGB_MODEL_PATH = os.path.join(MODELS_DIR, "model_rgb.keras")
RGB_INFO_PATH = os.path.join(MODELS_DIR, "model_info.json")
TASKS = ("ripeness", "sweetness")

IMG_SIZE = 224
CLASS_NAMES = ["Mentah (Immature)", "Setengah Matang (Semi-Mature)", "Matang (Mature)"]
CLASS_KEYS = ["mentah", "setengah_matang", "matang"]
RGB_EXT = {".jpg", ".jpeg", ".png"}
MULTI_EXT = {".png", ".jpg", ".jpeg"}

RECOMMENDATIONS = {
    0: "Apel masih mentah. Biarkan di pohon atau simpan di suhu ruang beberapa hari hingga warna "
       "dan aroma berkembang. Belum disarankan untuk panen massal atau distribusi jarak jauh.",
    1: "Apel setengah matang. Waktu panen yang baik untuk distribusi jarak jauh. Simpan di tempat "
       "sejuk (0-4 C) dengan kelembapan tinggi agar pematangan berlangsung perlahan.",
    2: "Apel matang. Segera panen, pasarkan, atau konsumsi. Untuk penyimpanan, gunakan pendingin "
       "dan hindari berdekatan dengan buah lain karena gas etilen dapat mempercepat pembusukan.",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = C.MAX_UPLOAD_MB * 1024 * 1024

_cache = {}


# ----------------------------- Pemuatan model -----------------------------
def _load_keras(path):
    import tensorflow as tf  # impor lambat agar halaman web cepat terbuka
    return tf.keras.models.load_model(path, compile=False)


def get_rgb_model():
    if "rgb" not in _cache:
        if not os.path.isfile(RGB_MODEL_PATH):
            return None, None
        info = {"architecture": "unknown", "input_scale": "0-1"}
        if os.path.isfile(RGB_INFO_PATH):
            with open(RGB_INFO_PATH, "r", encoding="utf-8") as f:
                info.update(json.load(f))
        _cache["rgb"] = (_load_keras(RGB_MODEL_PATH), info)
    return _cache["rgb"]


def _multi_paths(task):
    return C.MODEL_DIR / f"{task}.keras", C.MODEL_DIR / f"{task}_meta.json"


def get_multi_model(task):
    if task not in _cache:
        model_path, meta_path = _multi_paths(task)
        if not (model_path.is_file() and meta_path.is_file()):
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        _cache[task] = (_load_keras(model_path), meta)
    return _cache[task]


# ----------------------------- Praproses -----------------------------
def preprocess_rgb(file_bytes, info):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32)
    scale_255 = info.get("architecture") == "EfficientNetB0" or info.get("input_scale") == "0-255"
    if not scale_255:
        arr = arr / 255.0
    return arr[None, ...]


def decode_multispectral(file_bytes):
    """Citra gabungan 9 panel -> array BGR, dengan validasi ukuran."""
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("Berkas bukan citra berwarna yang valid.")
    h, w = img.shape[:2]
    if h < C.MIN_PANEL or w // C.N_PANELS < C.MIN_PANEL:
        raise ValueError("Unggah citra gabungan dataset (%d panel berdampingan horizontal)." % C.N_PANELS)
    return img[:, :, :3]


def run_task(model, meta, img):
    p = meta["preprocessing"]
    x = U.preprocess_uint8(img, p["mode"], p["size"], tuple(p["roi"]), p["dark_sub"], p["denoise"])
    x = U.standardize(x, np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32))
    probs = np.asarray(model(x[None], training=False))[0]
    names = meta["class_names"]
    k = int(probs.argmax())
    return {
        "label": names[k],
        "confidence": round(float(probs[k]) * 100, 2),
        "probabilities": [{"label": n, "value": round(float(v) * 100, 2)} for n, v in zip(names, probs)],
    }


def predict_multispectral(file_bytes):
    loaded = {t: get_multi_model(t) for t in TASKS}
    if not any(loaded.values()):
        return jsonify(error="Model multispektral belum tersedia. Jalankan 'python train.py' "
                             "dengan opsi --final (lihat README.md)."), 503
    try:
        img = decode_multispectral(file_bytes)
        t0 = time.perf_counter()
        results = {t: run_task(*m, img) if m else None for t, m in loaded.items()}
        elapsed = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return jsonify(error="Gagal memproses citra: %s" % exc), 422
    return jsonify(mode="multispektral", inference_ms=round(elapsed, 2), **results)


# ----------------------------- Rute -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Ukuran berkas melebihi %d MB." % C.MAX_UPLOAD_MB), 413


@app.route("/health")
def health():
    return jsonify(
        model_rgb=os.path.isfile(RGB_MODEL_PATH),
        **{"model_" + t: all(p.is_file() for p in _multi_paths(t)) for t in TASKS},
    )


@app.route("/predict", methods=["POST"])
def predict():
    mode = request.form.get("mode", "rgb").strip().lower()
    if mode not in ("rgb", "multispektral"):
        return jsonify(error="Parameter 'mode' harus 'rgb' atau 'multispektral'."), 400
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Berkas citra tidak ditemukan pada permintaan."), 400

    ext = os.path.splitext(file.filename.lower())[1]
    allowed = RGB_EXT if mode == "rgb" else MULTI_EXT
    if ext not in allowed:
        return jsonify(error="Format %s tidak didukung untuk mode %s. Gunakan: %s"
                       % (ext or "(tanpa ekstensi)", mode, ", ".join(sorted(allowed)))), 400

    file_bytes = file.read()
    if mode == "multispektral":
        return predict_multispectral(file_bytes)

    try:
        model, info = get_rgb_model()
        if model is None:
            return jsonify(error="Model belum tersedia. Jalankan 'python 02_train_models.py' "
                                 "terlebih dahulu untuk menghasilkan model/model_rgb.keras."), 503
        x = preprocess_rgb(file_bytes, info)
        t0 = time.perf_counter()
        probs = model.predict(x, verbose=0)[0]
        elapsed = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return jsonify(error="Gagal memproses citra: %s" % exc), 422

    probs = np.asarray(probs, dtype=np.float64)
    idx = int(np.argmax(probs))
    return jsonify(
        mode=mode,
        class_id=idx,
        class_key=CLASS_KEYS[idx],
        label=CLASS_NAMES[idx],
        confidence=round(float(probs[idx]) * 100, 2),
        probabilities=[
            {"key": CLASS_KEYS[i], "label": CLASS_NAMES[i], "value": round(float(probs[i]) * 100, 2)}
            for i in range(3)
        ],
        inference_ms=round(elapsed, 2),
        recommendation=RECOMMENDATIONS[idx],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
