
import os
import urllib.request

os.makedirs("model", exist_ok=True)

files = [
    "model_rgb.keras",
    "ripeness.keras",
    "sweetness.keras",
]

base_url = (
    "https://media.githubusercontent.com/media/"
    "Marsya76/web_apel/main/model/"
)

for filename in files:
    url = base_url + filename
    destination = os.path.join("model", filename)

    print(f"Mengunduh {filename}...")

    urllib.request.urlretrieve(url, destination)

    print(f"Berhasil: {filename} ({os.path.getsize(destination)} bytes)")
