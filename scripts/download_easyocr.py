import os
import urllib.request
import zipfile
from pathlib import Path

model_dir = Path.home() / ".EasyOCR" / "model"
model_dir.mkdir(parents=True, exist_ok=True)

models = {
    "craft_mlt_25k.pth": "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip",
    "english_g2.pth": "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip",
}

for model_name, url in models.items():
    target = model_dir / model_name
    if target.exists() and target.stat().st_size > 1000:
        print(f"{model_name} already exists.")
        continue
    zip_path = model_dir / f"{model_name}.zip"
    print(f"Downloading {model_name} from {url}...")
    urllib.request.urlretrieve(url, zip_path)
    print(f"Extracting {model_name}.zip...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(model_dir)
    if zip_path.exists():
        zip_path.unlink()
    print(f"Done: {target} ({target.stat().st_size:,} bytes)")

print("All EasyOCR models downloaded and extracted successfully!")
