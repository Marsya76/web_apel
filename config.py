"""Konfigurasi terpusat. Dipakai bersama oleh pelatihan DAN aplikasi web
(supaya tidak terjadi training-serving skew, lihat Tabel 2.40 laporan)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("APPLE_DATA_DIR", BASE_DIR / "data" / "apple_dataset"))  # hasil ekstrak zip Mendeley
CACHE_DIR = Path(os.environ.get("APPLE_CACHE_DIR", BASE_DIR / "cache"))
RUNS_DIR = Path(os.environ.get("APPLE_RUNS_DIR", BASE_DIR / "runs"))
MODEL_DIR = Path(os.environ.get("APPLE_MODEL_DIR", BASE_DIR / "model"))
SEED = 42

# ---------- Struktur citra gabungan (9 panel berdampingan secara horizontal) ----------
N_PANELS = 9          # 1 panel gelap + 8 panel warna LED
BLACK_PANEL = 0       # VERIFIKASI dengan inspect_dataset.py (panel yang paling gelap)
IMG_SIZE = 128        # sisi tiap panel setelah crop ROI (mode B / B_GRAY)
A_SIZE = (128, 576)   # (tinggi, lebar) citra gabungan utuh untuk mode A (pembanding AppleNet)

# ROI persegi per panel, dinyatakan relatif terhadap ukuran panel:
# (pusat_x, pusat_y, setengah_sisi). Kotak SAMA untuk kedelapan panel.
# WAJIB disetel dengan inspect_dataset.py agar apel (posisi tegak/terbalik/mendatar) utuh.
ROI = (0.5, 0.5, 0.40)
USE_DARK_SUBTRACTION = False   # koreksi latar: panel warna - panel gelap (diuji sebagai ablasi)
DENOISE = None                 # None | "gaussian" | "median" (kernel 3x3, diuji sebagai ablasi)

# ---------- Label ----------
RIPE_CLASSES = ["belum matang", "matang", "terlalu matang"]
RIPE_DAY_BOUNDS = (4, 10)      # hari 1-4 | 5-10 | 11+  (Tabel 2.3)
SWEET_CLASSES = [10, 12, 13, 15]
# Aturan penempatan nilai antara (12,1 / 12,5 / 12,8 / 13,8) TIDAK dijelaskan penulis dataset.
# Default: kelas terdekat, selisih sama -> kelas lebih tinggi (12,5 -> 13). VERIFIKASI / ubah di sini:
SWEET_OVERRIDE = {}            # contoh: {12.5: 12}

# Kode jenis apel (Tabel 2.1) + nomor apel. Sesuaikan dengan pola nama berkas yang sebenarnya.
# Sweetness: jenis ada di NAMA BERKAS -> apple{nomor}_{urutan}_{kode}.jpg
APPLE_REGEX = r"apple\s*(?P<num>\d+)_\d+_(?P<type>rdnz|rdu|rg|w|k)(?![a-z])"
# Ripeness: jenis ada di NAMA FOLDER -> day N/<jenis>/APPLE n/appleN_k.jpg
TYPE_FOLDERS = {"kinnaur": "k", "red delicious new zealand": "rdnz", "red delicious usa": "rdu",
                "royal gala": "rg", "washington": "w"}
# Jenis yang dibuang per tugas (kode jenis). Washington dibuang dari kemanisan karena apel nomor 3 tidak ada di dataset.
EXCLUDE_TYPES = {"sweetness": ["w"]}
IMG_EXT = {".jpg", ".jpeg", ".png"}

# ---------- Aplikasi web ----------
MAX_UPLOAD_MB = 10
MIN_PANEL = 32                 # sisi minimum panel agar citra dianggap valid