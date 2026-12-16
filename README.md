# Web Apel: Kematangan & Kemanisan
---
title: Web Apel
emoji: 🍎
sdk: docker
app_port: 7860
---
## Menjalankan
    pip install -r requirements.txt
    python app.py        # buka http://127.0.0.1:5000

## File model (taruh di folder model/)
| Tab | File | Dibuat dengan |
|---|---|---|
| Citra RGB | model_rgb.keras, model_info.json | python 02_train_models.py |
| Multispektral (kematangan) | ripeness.keras, ripeness_meta.json | python train.py --task ripeness --arch custom --mode B --final |
| Multispektral (kemanisan) | sweetness.keras, sweetness_meta.json | python train.py --task sweetness --arch custom --mode B --final --class_weight |

Catatan:
- 02_train_models.py butuh folder dataset_cropped/ (train, val, test). Skrip 01_crop_dataset.py tidak ada di berkas yang diterima.
- Pelatihan multispektral butuh dataset di data/apple_dataset/. Detail: README_multispektral.md.
