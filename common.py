"""Praproses, pelabelan, pembagian per-apel, dan normalisasi.
Fungsi preprocess_uint8() dipakai IDENTIK oleh pelatihan dan aplikasi web."""
import re, json
from pathlib import Path
import numpy as np, pandas as pd, cv2
import config as C

# ------------------------------------------------------------------ praproses citra
def n_channels(mode):
    return {"A": 3, "B": 24, "B_GRAY": 8}[mode]

def split_panels(img):
    h, w = img.shape[:2]
    pw = w // C.N_PANELS
    return [img[:, i * pw:(i + 1) * pw] for i in range(C.N_PANELS)]

def _crop_square(p, roi):
    h, w = p.shape[:2]
    cx, cy, half = roi
    side = int(round(2 * half * min(h, w)))
    side = max(8, min(side, min(h, w)))
    x0 = min(max(int(round(cx * w - side / 2)), 0), w - side)
    y0 = min(max(int(round(cy * h - side / 2)), 0), h - side)
    return p[y0:y0 + side, x0:x0 + side]

def preprocess_uint8(img_bgr, mode, size=None, roi=None, dark_sub=None, denoise=None):
    """BGR (hasil cv2) -> array uint8. Mode A: (H,W,3). Mode B: (S,S,24). Mode B_GRAY: (S,S,8)."""
    size = size or C.IMG_SIZE
    roi = roi or C.ROI
    dark_sub = C.USE_DARK_SUBTRACTION if dark_sub is None else dark_sub
    denoise = C.DENOISE if denoise is None else denoise
    if mode == "A":   # citra gabungan utuh, tanpa ROI (apel berada di posisi berbeda tiap panel)
        out = cv2.resize(img_bgr, (C.A_SIZE[1], C.A_SIZE[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    panels = split_panels(img_bgr)
    dark = panels[C.BLACK_PANEL].astype(np.int16)
    chans = []
    for i, p in enumerate(panels):
        if i == C.BLACK_PANEL:
            continue
        if dark_sub:
            p = np.clip(p.astype(np.int16) - dark, 0, 255).astype(np.uint8)
        q = cv2.resize(_crop_square(p, roi), (size, size), interpolation=cv2.INTER_LINEAR)
        if denoise == "gaussian":
            q = cv2.GaussianBlur(q, (3, 3), 0)
        elif denoise == "median":
            q = cv2.medianBlur(q, 3)
        chans.append(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)[..., None] if mode == "B_GRAY"
                     else cv2.cvtColor(q, cv2.COLOR_BGR2RGB))
    return np.concatenate(chans, axis=-1)

def standardize(x_uint8, mean, std):
    return ((x_uint8.astype(np.float32) / 255.0) - mean) / std

def compute_stats(X, idx, chunk=256):
    """Rerata & simpangan baku per kanal, HANYA dari data latih."""
    idx = np.sort(np.asarray(idx))
    s = s2 = 0.0
    n = 0
    for i in range(0, len(idx), chunk):
        b = X[idx[i:i + chunk]].astype(np.float64) / 255.0
        s = s + b.sum((0, 1, 2)); s2 = s2 + (b ** 2).sum((0, 1, 2)); n += b.shape[0] * b.shape[1] * b.shape[2]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-7
    return mean.astype(np.float32), std.astype(np.float32)

# ------------------------------------------------------------------ metadata dataset
def find_task_dir(task):
    key = {"ripeness": "ripe", "sweetness": "sweet"}[task]
    cands = [d for d in Path(C.DATA_DIR).rglob("*") if d.is_dir() and key in d.name.lower()]
    if not cands:
        raise FileNotFoundError(f"Folder tugas '{task}' tidak ditemukan di {C.DATA_DIR}. "
                                f"Ekstrak zip Mendeley ke sana lalu jalankan inspect_dataset.py.")
    root = sorted(cands, key=lambda d: len(d.parts))[0]
    while True:   # buka folder pembungkus ganda (mis. "Sweetness Grading/Sweetness Grading/")
        kids = list(root.iterdir())
        dirs = [k for k in kids if k.is_dir()]
        if len(dirs) == 1 and len(dirs) == len(kids):
            root = dirs[0]
        else:
            return root

def parse_apple(rel_path):
    """Kembalikan (kode_jenis, nomor_apel) atau None.
    Sweetness: kode di nama berkas. Ripeness: jenis di nama folder, nomor di folder/berkas 'appleN'."""
    s = rel_path.lower().replace("\\", "/")
    m = re.search(C.APPLE_REGEX, Path(s).stem)
    if m:
        return m.group("type"), int(m.group("num"))
    parts = [" ".join(p.split()) for p in s.split("/")]
    code = next((C.TYPE_FOLDERS[p] for p in parts if p in C.TYPE_FOLDERS), None)
    if code:
        for p in reversed(parts):
            mm = re.search(r"apple\s*(\d+)", p)
            if mm:
                return code, int(mm.group(1))
    return None

def _num(text):
    m = re.search(r"\d+(?:[.,]\d+)?", text)
    return float(m.group().replace(",", ".")) if m else None

def build_meta(task):
    root = find_task_dir(task)
    rows, bad = [], []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in C.IMG_EXT:
            continue
        rel = p.relative_to(root)
        parsed = parse_apple(str(rel))
        if parsed is None:
            bad.append(str(rel)); continue
        if parsed[0] in C.EXCLUDE_TYPES.get(task, []):
            continue
        folder = rel.parts[0]
        rows.append(dict(path=str(rel), folder=folder, apple_type=parsed[0], apple_num=parsed[1],
                         group=f"{parsed[0]}{parsed[1]}", value=_num(folder), task=task))
    if bad:
        raise ValueError(f"{len(bad)} berkas tidak cocok APPLE_REGEX, contoh: {bad[:3]}. "
                         f"Sesuaikan config.APPLE_REGEX (lihat keluaran inspect_dataset.py).")
    meta = pd.DataFrame(rows)
    if meta.empty:
        raise ValueError(f"Tidak ada citra di {root}")
    if meta["value"].isna().any():
        raise ValueError("Ada nama folder kelas tanpa angka (hari / °Brix); periksa struktur folder.")
    return root, meta

def assign_labels(meta, task, merge_13_15=False):
    if task == "ripeness":
        lo, hi = C.RIPE_DAY_BOUNDS
        y = np.where(meta["value"] <= lo, 0, np.where(meta["value"] <= hi, 1, 2)).astype(np.int32)
        return y, list(C.RIPE_CLASSES)
    def to_cls(v):
        if v in C.SWEET_OVERRIDE:
            return C.SWEET_OVERRIDE[v]
        return min(C.SWEET_CLASSES, key=lambda c: (abs(c - v), -c))
    cls = meta["value"].map(to_cls)
    if merge_13_15:   # analisis sensitivitas (subbab 2.1.16)
        cls = cls.replace({15: 13})
        names = [f"{c} °Brix" for c in C.SWEET_CLASSES if c != 15]
        names[-1] = "13-15 °Brix"
        order = [c for c in C.SWEET_CLASSES if c != 15]
    else:
        names = [f"{c} °Brix" for c in C.SWEET_CLASSES]
        order = list(C.SWEET_CLASSES)
    return cls.map({c: i for i, c in enumerate(order)}).to_numpy(np.int32), names

def load_dataset(task, mode, size=None, force=False):
    """Cache uint8 hasil praproses (sekali jalan) -> (meta, X memmap)."""
    size = size or C.IMG_SIZE
    C.CACHE_DIR.mkdir(exist_ok=True)
    tag = f"{task}_{mode}_{size if mode != 'A' else 'full'}"
    npy, csv = C.CACHE_DIR / f"{tag}.npy", C.CACHE_DIR / f"{tag}_meta.csv"
    if npy.exists() and csv.exists() and not force:
        return pd.read_csv(csv), np.load(npy, mmap_mode="r")
    root, meta = build_meta(task)
    first = preprocess_uint8(cv2.imread(str(root / meta.path[0])), mode, size)
    X = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(meta),) + first.shape)
    integrity = []
    for i, rel in enumerate(meta.path):
        img = cv2.imread(str(root / rel), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Gagal membaca {rel}")
        if img.shape[1] % C.N_PANELS != 0:
            integrity.append((rel, img.shape[1]))
        X[i] = preprocess_uint8(img, mode, size)
        if i % 500 == 0:
            print(f"  praproses {i}/{len(meta)}", flush=True)
    X.flush()
    meta.to_csv(csv, index=False)
    if integrity:
        pd.DataFrame(integrity, columns=["path", "width"]).to_csv(C.CACHE_DIR / f"{tag}_integrity.csv", index=False)
        print(f"PERINGATAN: {len(integrity)} citra lebarnya tidak habis dibagi {C.N_PANELS} (lihat *_integrity.csv)")
    return meta, np.load(npy, mmap_mode="r")

# ------------------------------------------------------------------ pembagian per apel
def apples_by_type(meta):
    out = {t: sorted(int(v) for v in g["apple_num"].unique()) for t, g in meta.groupby("apple_type")}
    bad = {t: v for t, v in out.items() if len(v) != 4}
    task = meta["task"].iloc[0] if "task" in meta.columns else None
    expected = set(C.TYPE_FOLDERS.values()) - set(C.EXCLUDE_TYPES.get(task, []))   # jenis yang dibuang hanya berlaku untuk tugasnya
    if set(out) != expected or bad:
        raise ValueError(f"Harus ada 4 apel untuk tiap jenis {sorted(expected)}. Terbaca: {out}. "
                         f"Periksa config.APPLE_REGEX / TYPE_FOLDERS / EXCLUDE_TYPES.")
    return out

def make_fold(meta, fold, train_apples_per_type=2):
    """Lipatan luar ke-`fold` (0..3): uji 1 apel/jenis, validasi 1 apel/jenis, latih 2 apel/jenis (Tabel 2.20)."""
    ab = apples_by_type(meta)
    te, va, tr = [], [], []
    for t, nums in ab.items():
        te.append(f"{t}{nums[fold % 4]}"); va.append(f"{t}{nums[(fold + 1) % 4]}")
        tr += [f"{t}{nums[(fold + 2) % 4]}", f"{t}{nums[(fold + 3) % 4]}"][:train_apples_per_type]
    return _to_idx(meta, tr, va, te)

def make_final_split(meta):
    """Model akhir untuk aplikasi: 3 apel/jenis latih, 1 apel/jenis validasi (early stopping)."""
    ab = apples_by_type(meta)
    tr = [f"{t}{n}" for t, nums in ab.items() for n in nums[:3]]
    va = [f"{t}{nums[3]}" for t, nums in ab.items()]
    return _to_idx(meta, tr, va, [])

def _to_idx(meta, tr, va, te):
    s_tr, s_va, s_te = set(tr), set(va), set(te)
    assert not (s_tr & s_va or s_tr & s_te or s_va & s_te), "KEBOCORAN: ada apel di lebih dari satu himpunan!"
    g = meta["group"]
    return dict(train=np.where(g.isin(s_tr))[0], val=np.where(g.isin(s_va))[0], test=np.where(g.isin(s_te))[0],
                apples=dict(train=sorted(s_tr), val=sorted(s_va), test=sorted(s_te)))