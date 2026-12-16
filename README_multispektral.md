# Prediksi Kematangan & Kemanisan Apel — Citra Multispektral + CNN

Kode pendamping Capstone *"Pengembangan Aplikasi Web Prediksi Tingkat Kematangan dan Kemanisan Buah Apel dari Citra
Multispektral Menggunakan CNN"*. Dataset: Gaikwad & Kothari (2025), Mendeley Data, DOI 10.17632/y5h6v8w6ms.2 (CC BY 4.0).

## Struktur
| Berkas | Fungsi | Subbab laporan |
|---|---|---|
| `config.py` | semua parameter (ROI, ukuran, label, path) | 2.1.14, 2.1.3 |
| `common.py` | praproses 9 panel, label, **split per apel**, normalisasi (statistik data latih) | 2.1.14–2.1.16 |
| `models.py` | CNN custom (32-64-128), MobileNetV2, ResNet-18; adaptasi kanal 3/8/24 | 2.1.19, 2.1.22 |
| `inspect_dataset.py` | cek struktur folder, parsing apel, panel gelap, pratinjau ROI | 2.1.13 |
| `train.py` | validasi silang berkelompok 4 lipatan, metrik, model akhir | 2.1.20–2.1.24 |
| `app.py`, `templates/`, `static/` | web Flask + REST (`/`, `/api/predictions`, `/api/health`) | 2.1.25–2.1.27 |

## Langkah
```bash
pip install -r requirements.txtpip install -r requirements.txt
# 1. Unduh zip dari https://data.mendeley.com/datasets/y5h6v8w6ms/2 , ekstrak ke data/apple_dataset/
#    (atau: export APPLE_DATA_DIR=/path/ke/dataset)
python inspect_dataset.py          # WAJIB: cek parsing apel, BLACK_PANEL, lalu setel config.ROI dari cache/preview/*.jpg

# 2. Evaluasi (CV 4 lipatan, tiap apel jadi data uji tepat sekali)
python train.py --task ripeness  --arch custom --mode B
python train.py --task sweetness --arch custom --mode B --class_weight
#    pembanding / ablasi:
python train.py --task ripeness --arch mobilenetv2 --mode B --pretrained    # fine-tuning (butuh internet)
python train.py --task ripeness --arch resnet18    --mode B
python train.py --task ripeness --arch custom      --mode A                 # pembanding AppleNet (citra gabungan)
python train.py --task ripeness --arch custom --mode B --random_split_baseline   # SKOR BOCOR, hanya untuk menunjukkan selisih
python train.py --task sweetness --arch custom --mode B --merge_13_15       # sensitivitas kelas 15 °Brix
python train.py --task ripeness --arch custom --mode B --train_apples_per_type 1  # kurva belajar (5 vs 10 apel)

# 3. Model akhir untuk web, lalu jalankan
python train.py --task ripeness  --arch custom --mode B --final
python train.py --task sweetness --arch custom --mode B --final --class_weight
python app.py                      # http://127.0.0.1:5000
```
Hasil: `runs/<nama_eksperimen>/` (`summary.json`, `per_fold.csv`, `confusion_matrix_pooled.png`, `fold*/curves.png`).
Di Google Colab, jalankan lewat `!python train.py ...` dan simpan `runs/` serta `model/` ke Drive.

## Yang HARUS diverifikasi (saya tidak dapat mengunduh dataset dari lingkungan ini)
Kode diuji dengan dataset **sintetis** berstruktur sama (pipeline, split, model, endpoint, kode status). Belum diuji pada berkas asli, jadi:
1. **Pola nama berkas** → `config.APPLE_REGEX`. `train.py` akan berhenti dengan pesan jelas bila hasil parsing bukan "5 jenis × 4 apel".
2. **Panel gelap** (`BLACK_PANEL`) dan **ROI** → lihat keluaran & pratinjau `inspect_dataset.py`.
3. **Kelas kemanisan**: laporan menyebut 4 kelas (Mendeley) vs 8 folder (artikel data). Nilai antara dipetakan ke kelas terdekat
   (12,5 → 13 karena seri naik); ubah lewat `config.SWEET_OVERRIDE` bila ada aturan resmi.
4. **Jumlah citra per apel-hari**: jika `X` terlalu besar untuk RAM, kecilkan `--size 96`.
5. Kelas 15 °Brix hanya dimiliki 1 apel → tidak ada di data uji pada 3 dari 4 lipatan. Metrik per lipatan dihitung hanya pada kelas yang hadir
   (ditandai di `per_fold.csv`); gunakan **prediksi gabungan** (`confusion_matrix_pooled.png`) untuk laporan per kelas.
6. ResNet-18 dilatih dari awal (keras.applications tidak punya bobot ResNet-18); fine-tuning pralatih tersedia untuk MobileNetV2.

## Konsistensi pelatihan–penyajian (Tabel 2.40)
`app.py` memakai `common.preprocess_uint8()` yang sama dengan pelatihan; mode, ukuran, ROI, rerata/simpangan baku, dan urutan kelas dibaca dari
`model/<tugas>_meta.json`. Augmentasi tidak aktif saat inferensi. Aplikasi hanya menerima citra **gabungan 9 panel** berformat dataset.
