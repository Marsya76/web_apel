"""
02_train_models.py
Melatih dan membandingkan 4 model CNN pada dataset_cropped:
CNN_Baseline, MobileNetV2, ResNet50, EfficientNetB0.

Konvensi skala masukan model yang disimpan:
  - EfficientNetB0 : piksel [0, 255]
  - model lain     : piksel [0, 1]  (penyesuaian preprocessing ImageNet dilakukan di dalam model)
"""
import json
import os
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, callbacks, optimizers

# ----------------------------- Konfigurasi -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset_cropped")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "model")
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42
CLASS_FOLDERS = ["0_mentah", "1_setengah_matang", "2_matang"]
CLASS_LABELS = ["Mentah", "Setengah Matang", "Matang"]
NUM_CLASSES = 3

EPOCHS_BASELINE = 40
EPOCHS_HEAD = 10        # tahap 1: hanya kepala klasifikasi
EPOCHS_FINETUNE = 20    # tahap 2: fine-tuning 30 layer terakhir
FINE_TUNE_LAYERS = 30
INFERENCE_SAMPLES = 50

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

# ----------------------------- Data -----------------------------
def make_ds(split, scale_255, shuffle, batch_size=BATCH_SIZE):
    ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, split),
        labels="inferred",
        label_mode="int",
        class_names=CLASS_FOLDERS,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=SEED,
    )
    if not scale_255:
        ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def get_labels(ds):
    return np.concatenate([y.numpy() for _, y in ds])


def augmentation():
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentasi",
    )


# ----------------------------- Arsitektur -----------------------------
def build_baseline():
    inputs = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augmentation()(inputs)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inputs, outputs, name="CNN_Baseline"), None


def build_transfer(name):
    inputs = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augmentation()(inputs)
    if name == "MobileNetV2":
        base_cls = tf.keras.applications.MobileNetV2
        x = layers.Rescaling(2.0, offset=-1.0)(x)           # [0,1] -> [-1,1]
    elif name == "ResNet50":
        base_cls = tf.keras.applications.ResNet50
        x = layers.Rescaling(255.0, offset=-115.0)(x)       # [0,1] -> [0,255] dikurangi rata-rata ImageNet (aproksimasi)
    elif name == "EfficientNetB0":
        base_cls = tf.keras.applications.EfficientNetB0     # input [0,255], rescaling internal Keras
    else:
        raise ValueError(name)
    base = base_cls(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return models.Model(inputs, outputs, name=name), base


def unfreeze_last_layers(base, n):
    base.trainable = True
    for layer in base.layers[:-n]:
        layer.trainable = False
    for layer in base.layers[-n:]:
        # BatchNorm tetap dibekukan agar statistik ImageNet stabil saat fine-tuning
        layer.trainable = not isinstance(layer, layers.BatchNormalization)


def compile_model(model, lr):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def make_callbacks(patience):
    return [
        callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=max(2, patience // 2), min_lr=1e-7),
    ]


def merge_history(histories):
    merged = {k: [] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    for h in histories:
        for k in merged:
            merged[k].extend(h.history.get(k, []))
    return merged


# ----------------------------- Evaluasi -----------------------------
def plot_curves(hist, name):
    epochs = range(1, len(hist["accuracy"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(epochs, hist["accuracy"], label="Train")
    ax[0].plot(epochs, hist["val_accuracy"], label="Validasi")
    ax[0].set_title(f"Accuracy - {name}")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(epochs, hist["loss"], label="Train")
    ax[1].plot(epochs, hist["val_loss"], label="Validasi")
    ax[1].set_title(f"Loss - {name}")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"curve_{name}.png"), dpi=150)
    plt.close(fig)


def plot_cm(cm, name):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_LABELS,
                yticklabels=CLASS_LABELS, cbar=False, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"cm_{name}.png"), dpi=150)
    plt.close(fig)


def measure_inference_ms(model, scale_255):
    ds = make_ds("test", scale_255, shuffle=False, batch_size=1).unbatch().take(INFERENCE_SAMPLES)
    imgs = [x.numpy() for x, _ in ds]
    if not imgs:
        return float("nan")
    for x in imgs[:3]:  # pemanasan
        model(x[None, ...], training=False)
    start = time.perf_counter()
    for x in imgs:
        model(x[None, ...], training=False)
    return (time.perf_counter() - start) / len(imgs) * 1000.0


def evaluate(model, name, hist, scale_255):
    test_ds = make_ds("test", scale_255, shuffle=False)
    y_true = get_labels(test_ds)
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)

    acc = accuracy_score(y_true, y_pred) * 100
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    print(f"\n=== Laporan klasifikasi {name} (test) ===")
    print(classification_report(y_true, y_pred, labels=[0, 1, 2],
                                target_names=CLASS_LABELS, zero_division=0))
    plot_curves(hist, name)
    plot_cm(cm, name)
    return {
        "Model": name,
        "Accuracy (%)": round(acc, 2),
        "Macro Precision (%)": round(p * 100, 2),
        "Macro Recall (%)": round(r * 100, 2),
        "Macro F1-Score (%)": round(f1 * 100, 2),
        "Jumlah Parameter": int(model.count_params()),
        "Waktu Inferensi (ms/citra)": round(measure_inference_ms(model, scale_255), 2),
    }


# ----------------------------- Utama -----------------------------
def main():
    for split in ("train", "val", "test"):
        if not os.path.isdir(os.path.join(DATA_DIR, split)):
            raise SystemExit(f"Folder {split} tidak ada di dataset_cropped. Jalankan 01_crop_dataset.py dulu.")

    probe = make_ds("train", False, shuffle=False)
    y_train = get_labels(probe)
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Class weight:", class_weight)

    rows = []
    best = {"f1": -1.0, "name": None, "path": None, "scale": None}

    for name in ["CNN_Baseline", "MobileNetV2", "ResNet50", "EfficientNetB0"]:
        print("\n" + "#" * 70 + f"\n# Melatih {name}\n" + "#" * 70)
        try:
            scale_255 = name == "EfficientNetB0"
            train_ds = make_ds("train", scale_255, shuffle=True)
            val_ds = make_ds("val", scale_255, shuffle=False)

            if name == "CNN_Baseline":
                model, base = build_baseline()
                compile_model(model, 1e-3)
                h = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_BASELINE,
                              class_weight=class_weight, callbacks=make_callbacks(8), verbose=2)
                hist = merge_history([h])
            else:
                model, base = build_transfer(name)
                compile_model(model, 1e-3)
                h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
                               class_weight=class_weight, callbacks=make_callbacks(4), verbose=2)
                unfreeze_last_layers(base, FINE_TUNE_LAYERS)
                compile_model(model, 1e-5)
                h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE,
                               class_weight=class_weight, callbacks=make_callbacks(5), verbose=2)
                hist = merge_history([h1, h2])

            row = evaluate(model, name, hist, scale_255)
            rows.append(row)
            print(row)

            tmp_path = os.path.join(MODELS_DIR, f"_tmp_{name}.keras")
            model.save(tmp_path)
            if row["Macro F1-Score (%)"] > best["f1"]:
                if best["path"] and os.path.exists(best["path"]):
                    os.remove(best["path"])
                best.update(f1=row["Macro F1-Score (%)"], name=name, path=tmp_path, scale=scale_255)
            else:
                os.remove(tmp_path)
        except Exception as exc:  # satu model gagal tidak menghentikan yang lain
            print(f"[GAGAL] {name}: {exc}")
        finally:
            tf.keras.backend.clear_session()

    if not rows:
        raise SystemExit("Tidak ada model yang berhasil dilatih.")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "hasil_komparasi_model.csv"), index=False, encoding="utf-8-sig")
    print("\n" + df.to_string(index=False))

    final_path = os.path.join(MODELS_DIR, "model_rgb.keras")
    shutil.move(best["path"], final_path)
    info = {
        "architecture": best["name"],
        "input_scale": "0-255" if best["scale"] else "0-1",
        "img_size": IMG_SIZE,
        "class_names": ["Mentah", "Setengah Matang", "Matang"],
        "macro_f1": best["f1"],
    }
    with open(os.path.join(MODELS_DIR, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"\nModel terbaik: {best['name']} (Macro F1 {best['f1']}%) -> {final_path}")


if __name__ == "__main__":
    main()
