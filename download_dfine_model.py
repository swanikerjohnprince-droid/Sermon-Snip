"""Download the D-FINE nano ONNX model for Sermon-Snip client-side reframing.

Downloads the D-FINE nano object detection model (~15 MB, Apache-2.0) from
Hugging Face and caches it where Sermon-Snip expects it:

    C:\Users\John Swaniker\SermonSnip\models\dfine-nano.onnx

Run with:  python download_dfine_model.py
"""

from pathlib import Path
from urllib.request import Request, urlopen

# Where Sermon-Snip looks for the model (models.py: MODELS_DIR / DFINE_MODEL_NAME)
HANDOFF_DIR = Path.home() / "SermonSnip"
MODELS_DIR = HANDOFF_DIR / "models"
MODEL_PATH = MODELS_DIR / "dfine-nano.onnx"

# D-FINE nano COCO ONNX model (Apache-2.0, ~15 MB)
MODEL_URL = ("https://huggingface.co/onnx-community/dfine-nano-coco-ONNX"
             "/resolve/main/onnx/model.onnx")

CHUNK = 1 << 16  # 64 KiB


def download():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.is_file():
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        print(f"Model already exists: {MODEL_PATH} ({size_mb:.1f} MB)")
        return

    print(f"Downloading D-FINE nano model to: {MODEL_PATH}")
    print(f"Source: {MODEL_URL}")

    req = Request(MODEL_URL, headers={"User-Agent": "Sermon-Snip/1.0"})
    with urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        downloaded = 0
        with open(MODEL_PATH, "wb") as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\r  {downloaded / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB "
                          f"({pct:.1f}%)", end="", flush=True)

    if total > 0:
        print()  # newline after progress

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Done: {MODEL_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    download()
