"""Pelatihan + evaluasi.
  Validasi silang berkelompok 4 lipatan (per apel):
      python train.py --task ripeness  --arch custom --mode B
      python train.py --task sweetness --arch custom --mode B --class_weight
  Model akhir untuk aplikasi web (3 apel latih + 1 apel validasi per jenis):
      python train.py --task ripeness  --arch custom --mode B --final
"""
import argparse, json, math
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C, common as U, models as M

# ------------------------------------------------------------------ data pipeline
def augment(x, mode, H, W, Cn):
    """Augmentasi hanya untuk data latih. Transformasi geometri mengenai SEMUA kanal sekaligus
    (satu parameter untuk kedelapan panel). Tanpa rona/kecerahan/acak kanal/mixup (Tabel 2.18)."""
    if mode != "A":   # mode A = citra gabungan: geometri akan mengacak urutan panel -> hanya derau
        x = tf.image.rot90(x, tf.random.uniform([], 0, 4, tf.int32))
        x = tf.image.random_flip_left_right(x); x = tf.image.random_flip_up_down(x)
        s = tf.random.uniform([], 0.9, 1.1)
        x = tf.image.resize(x, [tf.cast(H * s, tf.int32), tf.cast(W * s, tf.int32)])
        x = tf.image.resize_with_crop_or_pad(x, H, W)
        p = max(1, int(0.05 * H))
        x = tf.image.random_crop(tf.pad(x, [[p, p], [p, p], [0, 0]]), [H, W, Cn])
    x = x + tf.random.normal([H, W, Cn], stddev=0.01)
    return tf.clip_by_value(x, 0.0, 1.0)

def make_ds(X, y, mean, std, batch, train, mode):
    H, W, Cn = X.shape[1:]
    sig = (tf.TensorSpec((H, W, Cn), tf.uint8), tf.TensorSpec((), tf.int32))
    ds = tf.data.Dataset.from_generator(lambda: ((X[i], y[i]) for i in range(len(X))), output_signature=sig)
    if train:
        ds = ds.shuffle(min(len(X), 2048), reshuffle_each_iteration=True)
    def prep(x, t):
        x = tf.cast(x, tf.float32) / 255.0
        if train:
            x = augment(x, mode, H, W, Cn)
        return (x - mean) / std, t
    ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    ds = ds.apply(tf.data.experimental.assert_cardinality(math.ceil(len(X) / batch)))   # jumlah langkah diketahui
    return ds.prefetch(tf.data.AUTOTUNE)

def take(X, idx):
    return np.ascontiguousarray(X[np.sort(idx)]), np.sort(idx)

# ------------------------------------------------------------------ satu kali pelatihan
def fit_one(args, Xtr, ytr, Xva, yva, n_classes, mean, std):
    keras.utils.set_random_seed(args.seed)
    model = M.build_model(args.arch, Xtr.shape[1:], n_classes, dropout=args.dropout, l2=args.l2,
                          pretrained=args.pretrained)
    lr = args.lr or (1e-4 if args.pretrained else 1e-3)
    model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    cw = None
    if args.class_weight:
        cls = np.unique(ytr)
        cw = dict(zip(cls.tolist(), compute_class_weight("balanced", classes=cls, y=ytr).tolist()))
    hist = model.fit(make_ds(Xtr, ytr, mean, std, args.batch, True, args.mode),
                     validation_data=make_ds(Xva, yva, mean, std, args.batch, False, args.mode),
                     epochs=args.epochs, class_weight=cw, verbose=2, shuffle=False,
                     callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=args.patience,
                                                              restore_best_weights=True)])
    return model, pd.DataFrame(hist.history)

def predict(model, X, y, mean, std, args):
    return model.predict(make_ds(X, y, mean, std, args.batch, False, args.mode), verbose=0)

# ------------------------------------------------------------------ metrik & plot
def metrics(y_true, y_pred, labels=None):
    labels = np.unique(y_true) if labels is None else labels
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y_true, y_pred), macro_precision=p, macro_recall=r, macro_f1=f1,
                weighted_f1=f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

def plot_curves(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(hist["loss"], label="latih"); ax[0].plot(hist["val_loss"], label="validasi"); ax[0].set_title("Loss")
    ax[1].plot(hist["accuracy"], label="latih"); ax[1].plot(hist["val_accuracy"], label="validasi"); ax[1].set_title("Akurasi")
    for a in ax: a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

def plot_cm(cm, names, path, title):
    fig, ax = plt.subplots(figsize=(1.4 * len(names) + 2, 1.2 * len(names) + 1.5))
    ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names); ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["ripeness", "sweetness"], required=True)
    ap.add_argument("--arch", choices=["custom", "mobilenetv2", "resnet18"], default="custom")
    ap.add_argument("--mode", choices=["A", "B", "B_GRAY"], default="B")
    ap.add_argument("--size", type=int, default=C.IMG_SIZE)
    ap.add_argument("--pretrained", action="store_true", help="fine-tuning bobot ImageNet (hanya mobilenetv2)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--train_apples_per_type", type=int, default=2, choices=[1, 2], help="kurva belajar: 5 vs 10 apel")
    ap.add_argument("--merge_13_15", action="store_true", help="sensitivitas kemanisan: gabung kelas 13 & 15")
    ap.add_argument("--random_split_baseline", action="store_true", help="split acak per citra (BOCOR, hanya pembanding)")
    ap.add_argument("--final", action="store_true", help="latih model akhir & simpan ke model/ untuk aplikasi web")
    ap.add_argument("--force_cache", action="store_true")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    meta, X = U.load_dataset(args.task, args.mode, args.size, args.force_cache)
    y, names = U.assign_labels(meta, args.task, args.merge_13_15)
    K = len(names)
    print(f"{args.task}: {len(meta)} citra, kelas={names}, bentuk X={X.shape}, "
          f"sebaran={dict(zip(names, np.bincount(y, minlength=K).tolist()))}")
    pre = dict(mode=args.mode, size=args.size, roi=list(C.ROI), dark_sub=C.USE_DARK_SUBTRACTION,
               denoise=C.DENOISE, n_panels=C.N_PANELS, black_panel=C.BLACK_PANEL)

    # ---------------- model akhir untuk aplikasi web
    if args.final:
        sp = U.make_final_split(meta)
        Xtr, itr = take(X, sp["train"]); Xva, iva = take(X, sp["val"])
        mean, std = U.compute_stats(Xtr, np.arange(len(Xtr)))
        model, hist = fit_one(args, Xtr, y[itr], Xva, y[iva], K, mean, std)
        C.MODEL_DIR.mkdir(exist_ok=True)
        model.save(C.MODEL_DIR / f"{args.task}.keras")
        json.dump(dict(task=args.task, arch=args.arch, class_names=names, mean=mean.tolist(), std=std.tolist(),
                       preprocessing=pre, apples=sp["apples"]),
                  open(C.MODEL_DIR / f"{args.task}_meta.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"Model akhir disimpan: {C.MODEL_DIR / (args.task + '.keras')}")
        return

    tag = f"{args.task}_{args.arch}_{args.mode}{'_pre' if args.pretrained else ''}" \
          f"{'_m1315' if args.merge_13_15 else ''}_a{args.train_apples_per_type}"
    out = C.RUNS_DIR / tag; out.mkdir(parents=True, exist_ok=True)

    # ---------------- pembanding: split acak per citra (menunjukkan penggelembungan skor akibat kebocoran)
    if args.random_split_baseline:
        idx = np.arange(len(meta))
        itr, ite = train_test_split(idx, test_size=0.25, stratify=y, random_state=args.seed)
        itr, iva = train_test_split(itr, test_size=0.2, stratify=y[itr], random_state=args.seed)
        Xtr, itr = take(X, itr); Xva, iva = take(X, iva); Xte, ite = take(X, ite)
        mean, std = U.compute_stats(Xtr, np.arange(len(Xtr)))
        model, _ = fit_one(args, Xtr, y[itr], Xva, y[iva], K, mean, std)
        yp = predict(model, Xte, y[ite], mean, std, args).argmax(1)
        res = metrics(y[ite], yp)
        json.dump(dict(WARNING="split acak per citra = KEBOCORAN; BUKAN kinerja model", **res),
                  open(out / "random_split_baseline.json", "w", encoding="utf-8"), indent=2)
        print("BASELINE BOCOR (jangan dilaporkan sebagai kinerja):", res)
        return

    # ---------------- validasi silang berkelompok per apel
    fold_rows, all_true, all_pred = [], [], []
    for f in args.folds:
        sp = U.make_fold(meta, f, args.train_apples_per_type)
        print(f"\n=== Lipatan {f} === latih={sp['apples']['train']} val={sp['apples']['val']} uji={sp['apples']['test']}")
        Xtr, itr = take(X, sp["train"]); Xva, iva = take(X, sp["val"]); Xte, ite = take(X, sp["test"])
        mean, std = U.compute_stats(Xtr, np.arange(len(Xtr)))          # statistik hanya dari data latih
        model, hist = fit_one(args, Xtr, y[itr], Xva, y[iva], K, mean, std)
        fd = out / f"fold{f}"; fd.mkdir(exist_ok=True)
        hist.to_csv(fd / "history.csv", index=False); plot_curves(hist, fd / "curves.png")
        yp = predict(model, Xte, y[ite], mean, std, args).argmax(1)
        res = metrics(y[ite], yp)
        absent = [names[k] for k in range(K) if k not in set(y[ite].tolist())]
        fold_rows.append(dict(fold=f, n_test=len(ite), classes_absent_in_test=absent, **res))
        print(f"Lipatan {f}: acc={res['accuracy']:.4f} macro-F1={res['macro_f1']:.4f} (kelas tak hadir di uji: {absent})")
        json.dump(sp["apples"], open(fd / "apples.json", "w", encoding="utf-8"), indent=2)
        all_true.append(y[ite]); all_pred.append(yp)

    yt, yp = np.concatenate(all_true), np.concatenate(all_pred)
    folds = pd.DataFrame(fold_rows); folds.to_csv(out / "per_fold.csv", index=False)
    cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    summary = {c: dict(mean=float(folds[c].mean()), std=float(folds[c].std(ddof=1)) if len(folds) > 1 else 0.0) for c in cols}
    pooled = metrics(yt, yp, labels=np.arange(K))
    cm = confusion_matrix(yt, yp, labels=np.arange(K))
    report = classification_report(yt, yp, labels=np.arange(K), target_names=names, zero_division=0, output_dict=True)
    json.dump(dict(args=vars(args), per_fold_mean_std=summary, pooled=pooled, pooled_report=report,
                   confusion_matrix=cm.tolist(),
                   catatan="std antar-lipatan = petunjuk kestabilan, BUKAN selang kepercayaan (Bates et al., 2024)"),
              open(out / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
    plot_cm(cm, names, out / "confusion_matrix_pooled.png", f"{tag} (prediksi gabungan semua lipatan)")
    print("\n=== RINGKASAN ===")
    for c in cols:
        print(f"{c:18s} {summary[c]['mean']:.4f} ± {summary[c]['std']:.4f}")
    print("\nPrediksi gabungan semua lipatan:\n", classification_report(yt, yp, labels=np.arange(K), target_names=names, zero_division=0))
    print("Confusion matrix:\n", cm, f"\nHasil tersimpan di {out}")

if __name__ == "__main__":
    main()