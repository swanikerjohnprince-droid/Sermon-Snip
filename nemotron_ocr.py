"""Nemotron OCR v2 via NVIDIA NIM — extract text from video frames.

Sends sampled frames to NVIDIA's Nemotron OCR v2 NIM (image-ocr) and returns
the recognised text. This replaces the heuristic edge-density detection with
real OCR when an NVIDIA API key is configured.

Privacy: this sends sampled video frames (as PNG images) to NVIDIA's NIM API.
The feature is off unless you add a key.

Docs: https://build.nvidia.com/nvidia/nemotron-ocr-v2
      https://docs.nvidia.com/nim/ingestion/image-ocr/latest/getting-started.html
"""
import base64
import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from tools import Cancelled, NO_WINDOW, ToolError

FFMPEG = subprocess.list2cmdline  # not used directly; kept for clarity
_ENDPOINT = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v2"
DEFAULT_MODEL = "nemotron-ocr-v2"


class NemotronOCRError(RuntimeError):
    pass


def get_key(config=None):
    return (os.environ.get("NVIDIA_API_KEY") or (config or {}).get("nvidia_key") or "").strip()


def _call(body, key="", timeout=120):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(_ENDPOINT, data=data, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Accept": "application/json",
                                          "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        if exc.code in (400, 403) and ("api key" in detail.lower() or "unauthorized" in detail.lower()):
            raise NemotronOCRError("Nemotron OCR rejected the API key. Check it in NVIDIA NIM.") from exc
        if exc.code == 429:
            raise NemotronOCRError("Nemotron OCR rate limit reached. Wait a minute or switch to a paid key.") from exc
        raise NemotronOCRError(f"Nemotron OCR error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NemotronOCRError(f"Could not reach Nemotron OCR: {exc}") from exc


def test_key(key, model=DEFAULT_MODEL):
    """Check that the key works by calling OCR on a tiny 1x1 PNG. Returns model name."""
    if not key:
        raise NemotronOCRError("Enter an NVIDIA API key first.")
    # Minimal valid PNG (1x1 black pixel).
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    body = {"input": [{"type": "image_url", "url": f"data:image/png;base64,{png_b64}"}]}
    _call(body, key, timeout=30)
    return model


def ocr_image(image_path, key, model=DEFAULT_MODEL):
    """Run OCR on a single image file. Returns the recognised text string."""
    if not key:
        raise NemotronOCRError("No NVIDIA API key set for OCR.")
    path = Path(image_path)
    if not path.is_file():
        raise NemotronOCRError(f"Image not found: {image_path}")
    data = path.read_bytes()
    if len(data) > 5_000_000:
        raise NemotronOCRError("Image too large for OCR (max ~5 MB).")
    b64 = base64.b64encode(data).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    body = {"input": [{"type": "image_url", "url": f"data:{mime};base64,{b64}"}]}
    data_resp = _call(body, key)
    txts = data_resp.get("ocr_txts") or []
    confs = data_resp.get("ocr_confs") or []
    lines = []
    for i, t in enumerate(txts):
        conf = confs[i] if i < len(confs) else None
        lines.append(f"{t}" + (f"  ({conf:.0%})" if conf is not None else ""))
    return "\n".join(lines)


def extract_frame(video_path, timestamp, out_path, cancel=None):
    """Extract a single frame from a video at ``timestamp`` seconds as PNG."""
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{timestamp:.3f}", "-i", str(video_path),
           "-frames:v", "1", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    if proc.returncode != 0 or not out_path.is_file():
        raise ToolError(f"FFmpeg frame extraction failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return out_path
