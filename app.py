
"""
app.py - Aplikasi Web Apel (Flask)
Prediksi kematangan RGB dan kematangan serta kemanisan multispektral.
"""

import io
import json
import os
import time
import logging
import traceback

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

import common as U
import config as C


# =========================================================
# KONFIGURASI LOGGING
# =========================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =========================================================
# KONFIGURASI DIREKTORI
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = str(C.MODEL_DIR)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "dataset_cropped"), exist_ok=True)


# =========================================================
# KONFIGURASI MODEL
# =========================================================

RGB_MODEL_PATH = os.path.join(MODELS_DIR, "model_rgb.keras")
RGB_INFO_PATH = os.path.join(MODELS_DIR, "model_info.json")

TASKS = ("ripeness", "sweetness")

IMG_SIZE = 224

CLASS_NAMES = [
    "Mentah (Immature)",
    "Setengah Matang (Semi-Mature)",
    "Matang (Mature)"
]

CLASS_KEYS = [
    "mentah",
    "setengah_matang",
    "matang"
]

RGB_EXT = {".jpg", ".jpeg", ".png"}
MULTI_EXT = {".png", ".jpg", ".jpeg"}


# =========================================================
# REKOMENDASI
# =========================================================

RECOMMENDATIONS = {
    0: (
        "Apel masih mentah. Biarkan di pohon atau simpan di suhu "
        "ruang beberapa hari hingga warna dan aroma berkembang."
    ),
    1: (
        "Apel setengah matang. Waktu panen yang baik untuk "
        "distribusi jarak jauh. Simpan di tempat sejuk."
    ),
    2: (
        "Apel matang. Segera panen, pasarkan, atau konsumsi. "
        "Untuk penyimpanan, gunakan pendingin."
    ),
}


# =========================================================
# INISIALISASI FLASK
# =========================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = C.MAX_UPLOAD_MB * 1024 * 1024

_cache = {}


# =========================================================
# KONFIGURASI TENSORFLOW
# =========================================================

def configure_tensorflow():
    """
    Menggunakan CPU agar aplikasi tidak bergantung pada GPU.
    """

    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
        logger.info("TensorFlow dikonfigurasi menggunakan CPU.")

    except RuntimeError as exc:
        logger.warning(
            "Konfigurasi perangkat TensorFlow tidak dapat diubah: %s",
            exc
        )

    return tf


# =========================================================
# PEMUATAN MODEL
# =========================================================

def _load_keras(path):

    if not os.path.isfile(path):
        raise FileNotFoundError(
            "File model tidak ditemukan: " + path
        )

    logger.info("Memuat model: %s", path)

    tf = configure_tensorflow()

    model = tf.keras.models.load_model(
        path,
        compile=False
    )

    logger.info("Model berhasil dimuat: %s", path)

    return model


def get_rgb_model():

    if "rgb" not in _cache:

        if not os.path.isfile(RGB_MODEL_PATH):
            logger.error(
                "Model RGB tidak ditemukan: %s",
                RGB_MODEL_PATH
            )
            return None, None

        info = {
            "architecture": "unknown",
            "input_scale": "0-1"
        }

        if os.path.isfile(RGB_INFO_PATH):

            with open(
                RGB_INFO_PATH,
                "r",
                encoding="utf-8"
            ) as f:

                info.update(json.load(f))

        model = _load_keras(RGB_MODEL_PATH)

        _cache["rgb"] = (model, info)

    return _cache["rgb"]


def _multi_paths(task):

    return (
        C.MODEL_DIR / f"{task}.keras",
        C.MODEL_DIR / f"{task}_meta.json"
    )


def get_multi_model(task):

    if task not in _cache:

        model_path, meta_path = _multi_paths(task)

        if not model_path.is_file() or not meta_path.is_file():
            return None

        with open(
            meta_path,
            "r",
            encoding="utf-8"
        ) as f:

            meta = json.load(f)

        model = _load_keras(str(model_path))

        _cache[task] = (model, meta)

    return _cache[task]


# =========================================================
# PRA-PEMROSESAN RGB
# =========================================================

def preprocess_rgb(file_bytes, info):

    try:

        img = Image.open(
            io.BytesIO(file_bytes)
        ).convert("RGB")

        img = img.resize((IMG_SIZE, IMG_SIZE))

        arr = np.asarray(
            img,
            dtype=np.float32
        )

        scale_255 = (
            info.get("architecture") == "EfficientNetB0"
            or info.get("input_scale") == "0-255"
        )

        if not scale_255:
            arr = arr / 255.0

        return arr[None, ...]

    except Exception as exc:

        raise ValueError(
            "Gagal membaca atau memproses gambar RGB: %s" % exc
        )


# =========================================================
# DECODE MULTISPEKTRAL
# =========================================================

def decode_multispectral(file_bytes):

    img = cv2.imdecode(
        np.frombuffer(file_bytes, np.uint8),
        cv2.IMREAD_UNCHANGED
    )

    if (
        img is None
        or img.ndim != 3
        or img.shape[2] not in (3, 4)
    ):

        raise ValueError(
            "Berkas bukan citra berwarna yang valid."
        )

    h, w = img.shape[:2]

    if (
        h < C.MIN_PANEL
        or w // C.N_PANELS < C.MIN_PANEL
    ):

        raise ValueError(
            "Unggah citra gabungan dataset dengan %d panel berdampingan horizontal."
            % C.N_PANELS
        )

    return img[:, :, :3]


# =========================================================
# PREDIKSI MULTISPEKTRAL
# =========================================================

def run_task(model, meta, img):

    p = meta["preprocessing"]

    x = U.preprocess_uint8(
        img,
        p["mode"],
        p["size"],
        tuple(p["roi"]),
        p["dark_sub"],
        p["denoise"]
    )

    x = U.standardize(
        x,
        np.array(meta["mean"], np.float32),
        np.array(meta["std"], np.float32)
    )

    probs = np.asarray(
        model(x[None], training=False)
    )[0]

    names = meta["class_names"]

    k = int(probs.argmax())

    return {
        "label": names[k],
        "confidence": round(float(probs[k]) * 100, 2),

        "probabilities": [
            {
                "label": n,
                "value": round(float(v) * 100, 2)
            }
            for n, v in zip(names, probs)
        ]
    }


def predict_multispectral(file_bytes):

    try:

        loaded = {
            t: get_multi_model(t)
            for t in TASKS
        }

        if not any(loaded.values()):

            return jsonify(
                error=(
                    "Model multispektral belum tersedia. "
                    "Periksa file model dan metadata."
                )
            ), 503

        img = decode_multispectral(file_bytes)

        t0 = time.perf_counter()

        results = {
            t: run_task(*m, img) if m else None
            for t, m in loaded.items()
        }

        elapsed = (
            time.perf_counter() - t0
        ) * 1000.0

        return jsonify(
            mode="multispektral",
            inference_ms=round(elapsed, 2),
            **results
        )

    except Exception as exc:

        logger.exception(
            "Kesalahan prediksi multispektral"
        )

        return jsonify(
            error="Gagal memproses citra multispektral: %s" % exc
        ), 422


# =========================================================
# HALAMAN UTAMA
# =========================================================

@app.route("/")
def index():

    return render_template("index.html")


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify(

        status="ok",

        model_rgb=os.path.isfile(RGB_MODEL_PATH),

        **{
            "model_" + t: all(
                p.is_file()
                for p in _multi_paths(t)
            )
            for t in TASKS
        }

    )


# =========================================================
# ERROR HANDLER
# =========================================================

@app.errorhandler(413)
def too_large(error):

    return jsonify(
        error="Ukuran berkas melebihi %d MB." % C.MAX_UPLOAD_MB
    ), 413


@app.errorhandler(500)
def internal_error(error):

    logger.exception(
        "Internal Server Error"
    )

    return jsonify(
        error="Terjadi kesalahan internal pada server. Periksa log Abasthan."
    ), 500


@app.errorhandler(Exception)
def handle_unexpected_error(error):

    logger.exception(
        "Kesalahan aplikasi Flask"
    )

    return jsonify(
        error="Kesalahan server: %s" % str(error)
    ), 500


# =========================================================
# ROUTE PREDIKSI
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    mode = request.form.get(
        "mode",
        "rgb"
    ).strip().lower()

    # Validasi mode

    if mode not in ("rgb", "multispektral"):

        return jsonify(
            error="Parameter mode harus rgb atau multispektral."
        ), 400

    # Validasi file

    file = request.files.get("image")

    if file is None or file.filename == "":

        return jsonify(
            error="Berkas citra tidak ditemukan."
        ), 400

    ext = os.path.splitext(
        file.filename.lower()
    )[1]

    allowed = (
        RGB_EXT
        if mode == "rgb"
        else MULTI_EXT
    )

    if ext not in allowed:

        return jsonify(
            error=(
                "Format %s tidak didukung untuk mode %s."
                % (ext or "(tanpa ekstensi)", mode)
            )
        ), 400

    file_bytes = file.read()

    if not file_bytes:

        return jsonify(
            error="File gambar kosong."
        ), 400

    # =====================================================
    # MODE MULTISPEKTRAL
    # =====================================================

    if mode == "multispektral":

        return predict_multispectral(file_bytes)

    # =====================================================
    # MODE RGB
    # =====================================================

    try:

        logger.info(
            "Memulai prediksi RGB."
        )

        # Muat model RGB

        model, info = get_rgb_model()

        if model is None:

            return jsonify(
                error=(
                    "Model RGB belum tersedia. "
                    "Pastikan model/model_rgb.keras sudah diunduh."
                )
            ), 503

        # Pra-pemrosesan gambar

        x = preprocess_rgb(
            file_bytes,
            info
        )

        logger.info(
            "Gambar RGB berhasil diproses. Bentuk input: %s",
            x.shape
        )

        # Prediksi

        t0 = time.perf_counter()

        probs = model.predict(
            x,
            verbose=0
        )[0]

        elapsed = (
            time.perf_counter() - t0
        ) * 1000.0

        probs = np.asarray(
            probs,
            dtype=np.float64
        )

        if len(probs) != 3:

            raise ValueError(
                "Model RGB harus menghasilkan 3 kelas, "
                "tetapi menghasilkan %d kelas." % len(probs)
            )

        if not np.all(np.isfinite(probs)):

            raise ValueError(
                "Hasil prediksi mengandung nilai tidak valid."
            )

        idx = int(
            np.argmax(probs)
        )

        logger.info(
            "Prediksi RGB berhasil: %s",
            CLASS_NAMES[idx]
        )

        return jsonify(

            mode="rgb",

            class_id=idx,

            class_key=CLASS_KEYS[idx],

            label=CLASS_NAMES[idx],

            confidence=round(
                float(probs[idx]) * 100,
                2
            ),

            probabilities=[

                {
                    "key": CLASS_KEYS[i],

                    "label": CLASS_NAMES[i],

                    "value": round(
                        float(probs[i]) * 100,
                        2
                    )
                }

                for i in range(3)
            ],

            inference_ms=round(
                elapsed,
                2
            ),

            recommendation=RECOMMENDATIONS[idx]

        )

    except Exception as exc:

        logger.exception(
            "GAGAL PADA PREDIKSI RGB"
        )

        return jsonify(
            error="Gagal memproses citra RGB: %s" % str(exc)
        ), 422


# =========================================================
# MENJALANKAN APLIKASI
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
