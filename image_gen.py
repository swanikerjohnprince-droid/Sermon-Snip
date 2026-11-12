"""NVIDIA NIM image generation for scripture graphic backgrounds.

Generates background images via NVIDIA's NIM API (OpenAI-compatible image
generation endpoint). Used by render_vertical_graphic() to create a custom
background image instead of a solid colour or blurred source frame.

Models available on NVIDIA NIM (text-to-image):
  - stabilityai/stable-diffusion-3_5-large  (high quality, slower)
  - black-forest-labs/flux.1-dev            (high quality, slower)
  - black-forest-labs/flux.1-schnell        (fast, good quality)
  - black-forest-labs/flux-3-image-klein    (fast)
  - qwen-image                              (20B parameter)
  - baidu/ernie-image                       (8B parameter)

Docs: https://docs.nvidia.com/nim/visual-genai/latest/api/openai-image-generation.html
      https://build.nvidia.com/models?filters=usecase:usecase_text_to_image

Privacy: sends text prompts to NVIDIA's NIM API. Off unless a key is configured.
"""
import base64
import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

_ENDPOINT = "https://api.nvidia.com/v1/images/generations"
DEFAULT_MODEL = "stabilityai/stable-diffusion-3_5-large"
DEFAULT_SIZE = "1080x1920"


class ImageGenError(RuntimeError):
    pass


def get_key(config=None):
    """Read the NVIDIA API key from env or config."""
    return (os.environ.get("NVIDIA_API_KEY") or (config or {}).get("nvidia_key") or "").strip()


def _call(body, key="", timeout=180):
    """POST to NVIDIA NIM image generation; return parsed JSON or raise ImageGenError."""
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
            raise ImageGenError("NVIDIA image generation rejected the API key. Check it in NVIDIA NIM.") from exc
        if exc.code == 429:
            raise ImageGenError("NVIDIA image generation rate limit reached. Wait a minute or switch to a paid key.") from exc
        raise ImageGenError(f"NVIDIA image generation error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ImageGenError(f"Could not reach NVIDIA image generation: {exc}") from exc


def test_key(key, model=DEFAULT_MODEL):
    """Check that the key works by requesting a tiny image. Returns model name."""
    if not key:
        raise ImageGenError("Enter an NVIDIA API key first.")
    body = {"model": model, "prompt": "test", "n": 1, "size": "256x256", "response_format": "b64_json"}
    _call(body, key, timeout=60)
    return model


def list_models(key):
    """Return known NVIDIA NIM text-to-image model names."""
    return [
        "stabilityai/stable-diffusion-3_5-large",
        "black-forest-labs/flux.1-dev",
        "black-forest-labs/flux.1-schnell",
        "black-forest-labs/flux-3-image-klein",
        "qwen-image",
        "baidu/ernie-image",
    ]


def generate_image(prompt, key, model=DEFAULT_MODEL, size=DEFAULT_SIZE,
                   out_path=None, cancel=None):
    """Generate an image from a text prompt and save it as PNG.

    Returns the Path to the saved image.
    """
    if cancel is not None and cancel.is_set():
        from tools import Cancelled
        raise Cancelled()
    if not key:
        raise ImageGenError("No NVIDIA API key set for image generation.")
    body = {
        "model": model,
        "prompt": prompt,
        "n": 1,
        "size": size,
        "response_format": "b64_json",
    }
    data_resp = _call(body, key)
    items = data_resp.get("data") or []
    if not items:
        raise ImageGenError("NVIDIA image generation returned no image data.")
    b64 = items[0].get("b64_json")
    if not b64:
        url = items[0].get("url")
        if url:
            img_bytes = urllib.request.urlopen(url, timeout=60).read()
        else:
            raise ImageGenError("NVIDIA image generation returned no image.")
    else:
        img_bytes = base64.b64decode(b64)

    if out_path is None:
        out_path = Path(tempfile.gettempdir()) / f"scripture_bg_{abs(hash(prompt)) % (10 ** 8)}.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_bytes)
    return out_path
