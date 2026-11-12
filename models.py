"""Download and cache ONNX models for client-side reframing.

Downloads the D-FINE nano object detection model (onnx-community/dfine-nano-coco-ONNX,
~15 MB, Apache-2.0) from Hugging Face and caches it locally so the browser can
fetch it through the Sermon-Snip web server. Runs in a background thread so the
UI never blocks.
"""
import threading
from pathlib import Path
from urllib.request import Request, urlopen

from tools import HANDOFF_DIR

# D-FINE nano COCO ONNX model (Apache-2.0, ~15 MB)
DFINE_MODEL_URL = ("https://huggingface.co/onnx-community/dfine-nano-coco-ONNX"
                   "/resolve/main/onnx/model.onnx")

MODELS_DIR = Path(HANDOFF_DIR) / "models"
DFINE_MODEL_NAME = "dfine-nano.onnx"

_download_status = {"status": "idle", "progress": 0.0, "message": "",
                    "error": None, "path": None}


def dfine_model_path():
    """Return the local path to the cached D-FINE nano model, or None."""
    p = MODELS_DIR / DFINE_MODEL_NAME
    return p if p.is_file() else None


def download_status():
    """Return a copy of the current download status dict."""
    return dict(_download_status)


def ensure_dfine_model(force=False):
    """Ensure the D-FINE nano model is cached locally.

    If force is True or the model is missing, starts a background download and
    returns the (not-yet-complete) local path.  Call download_status() to
    track progress.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / DFINE_MODEL_NAME

    if model_path.is_file() and not force:
        _download_status.update({"status": "ready", "progress": 1.0,
                                 "message": "Model ready", "path": str(model_path),
                                 "error": None})
        return model_path

    _download_status.update({"status": "downloading", "progress": 0.0,
                             "message": "Downloading D-FINE nano model (~15 MB)…",
                             "error": None, "path": str(model_path)})

    def _download():
        try:
            req = Request(DFINE_MODEL_URL, headers={"User-Agent": "Sermon-Snip/1.0"})
            with urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length", 0) or 0)
                downloaded = 0
                with open(model_path, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded / total
                            _download_status["progress"] = pct
                            _download_status["message"] = (
                                f"Downloading D-FINE nano model… "
                                f"{downloaded / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB")
            _download_status.update({"status": "ready", "progress": 1.0,
                                     "message": "Model ready", "path": str(model_path),
                                     "error": None})
        except Exception as exc:  # never let the downloader thread die silently
            _download_status.update({"status": "error", "progress": 0.0,
                                     "message": f"Model download failed: {exc}",
                                     "error": str(exc), "path": str(model_path)})

    threading.Thread(target=_download, daemon=True, name="dfine-download").start()
    return model_path
