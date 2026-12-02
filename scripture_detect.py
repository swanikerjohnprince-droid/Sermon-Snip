"""Scripture / on-screen text detection for Sermon-Snip.

Samples video frames locally with FFmpeg, detects when text-like content
appears on screen, groups adjacent frames into scripture sections, and returns
section records with timestamps.  No OpenCV, PIL, or heavy ML dependencies are
required -- only FFmpeg and NumPy.

Text detection is heuristic (edge-density + temporal stability), so detected
sections are flagged ``needs_review`` until the user verifies the wording.
When an NVIDIA API key is configured, Nemotron-3-Nano-Omni is used to extract the
actual verse text from each section, filling in the ``text`` and ``reference``
fields per the NVIDIA Scripture Detection Guide.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import threading
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from tools import Cancelled, NO_WINDOW, ToolError
from reframe import find_font_file, _drawtext_escape

# --- Nemotron-3-Nano-Omni (scripture OCR) --------------------------------------

_OCR_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
_OCR_VLM_ENDPOINT = "https://ai.api.nvidia.com/v1/vlm/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
_OCR_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


class NemotronOCRError(RuntimeError):
    permanent = False  # True for key / rate-limit errors that a retry cannot fix


def ocr_get_key(config=None):
    """Read the NVIDIA API key from env or config."""
    return (os.environ.get("NVIDIA_API_KEY") or (config or {}).get("nvidia_key") or "").strip()


def ocr_call(body, key="", timeout=120, endpoint=None):
    """POST to Nemotron-3-Nano-Omni chat completions; return parsed JSON or raise NemotronOCRError."""
    import urllib.error
    import urllib.request
    endpoint = endpoint or _OCR_ENDPOINT
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(endpoint, data=data, method="POST",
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
            err = NemotronOCRError("Nemotron-3-Nano-Omni rejected the API key. Check it in NVIDIA NIM.")
            err.permanent = True
            raise err from exc
        if exc.code == 429:
            err = NemotronOCRError("Nemotron-3-Nano-Omni rate limit reached. Wait a minute or switch to a paid key.")
            err.permanent = True
            raise err from exc
        raise NemotronOCRError(f"Nemotron-3-Nano-Omni error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NemotronOCRError(f"Could not reach Nemotron-3-Nano-Omni: {exc}") from exc


def ocr_test_key(key, model=_OCR_MODEL):
    """Check that the key works by calling the model on a tiny 1x1 PNG. Returns model name."""
    if not key:
        raise NemotronOCRError("Enter an NVIDIA API key first.")
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What do you see in this image? Reply with a single word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}
                ]
            }
        ],
        "max_tokens": 10,
    }
    try:
        ocr_call(body, key, timeout=30)
    except NemotronOCRError:
        ocr_call(body, key, timeout=30, endpoint=_OCR_VLM_ENDPOINT)
    return model


def ocr_image(image_path, key, model=_OCR_MODEL, timeout=45):
    """Run OCR on a single image file via Nemotron-3-Nano-Omni. Returns the recognised text string."""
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
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ("You read scripture slides from sermon videos. Extract the scripture shown in this image. "
                                              "Reply with ONLY a JSON object (no markdown fences, no explanation): "
                                              "{\"verse\": \"the verse text exactly as shown on the slide\", "
                                              "\"reference\": \"the Bible reference shown, e.g. \\\"John 3:16\\\", or \\\"\\\" if none\"}. "
                                              "Do not include the reference inside the verse text. "
                                              "If there is no scripture text visible, reply with exactly NO TEXT.")},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                ]
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.2,
    }
    try:
        data_resp = ocr_call(body, key, timeout=timeout)
    except NemotronOCRError as exc:
        if getattr(exc, "permanent", False):
            raise  # bad key / rate limit: retrying the other endpoint just doubles the wait
        # Fall back to the VLM-specific endpoint if the chat completions endpoint doesn't host this model.
        data_resp = ocr_call(body, key, timeout=timeout, endpoint=_OCR_VLM_ENDPOINT)
    try:
        text = data_resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise NemotronOCRError(f"Nemotron-3-Nano-Omni returned no usable text: {data_resp}") from exc
    if text.strip() == "NO TEXT":
        return ""
    return text.strip()


def _strip_ref(verse, ref):
    """Remove a reference span (plus adjacent separators) from verse text, so
    the reference is not duplicated inside the verse on the overlay graphic."""
    if not ref or ref not in verse:
        return verse.strip()
    out = re.sub(r"\s*[-–—:]?\s*" + re.escape(ref) + r"\s*[-–—:]?\s*", " ", verse, count=1)
    return out.strip()


def parse_verse_response(raw):
    """Split a raw OCR model reply into (verse, reference).

    The prompt asks for strict JSON, but replies are parsed leniently: code
    fences are stripped and the first {...} block is parsed with known key
    aliases.  If that fails, fall back to a heuristic split that pulls a
    reference-like span out of the free text.
    """
    raw = (raw or "").strip()
    if not raw or raw.upper() == "NO TEXT":
        return "", ""
    s = raw
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
        except ValueError:
            d = None
        if isinstance(d, dict):
            verse = str(d.get("verse") or d.get("text") or "").strip()
            ref = str(d.get("reference") or d.get("ref") or "").strip()
            if verse or ref:
                return _strip_ref(verse, ref), ref
    ref = _guess_reference(raw)
    verse = _strip_ref(raw, ref)
    # drop a leftover JSON fragment from a malformed reply
    verse = re.sub(r"^\s*\{.*?\}\s*", "", verse, flags=re.DOTALL).strip()
    return verse, ref


def ocr_extract_frame(video_path, timestamp, out_path, cancel=None, width=None):
    """Extract a single frame from a video at ``timestamp`` seconds as PNG.

    ``width`` downscales the frame (height auto), which keeps OCR uploads small
    and fast without hurting text recognition.
    """
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{timestamp:.3f}", "-i", str(video_path)]
    if width:
        cmd += ["-vf", f"scale={int(width)}:-2"]
    cmd += ["-frames:v", "1", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
    if proc.returncode != 0 or not out_path.is_file():
        raise ToolError(f"FFmpeg frame extraction failed: {proc.stderr.decode('utf-8', 'replace')[-300:]}")
    return out_path


def ocr_enrich_sections(video_path, sections, key, work_dir=None, cancel=None, progress=None,
                        max_workers=4, timeout=45):
    """Enrich detected sections with OCR-extracted text via Nemotron-3-Nano-Omni.

    For each section, samples a frame at its middle timestamp, runs OCR, and
    sets ``text`` to the recognised text and ``reference`` to the best
    reference-like line (e.g. "John 3:16").  Sections are processed in
    parallel (a few API calls at a time) with a bounded per-call timeout, so a
    video with many slides does not wait on one call at a time.  Sections that
    fail OCR keep their empty text and ``needs_review=True``.
    """
    if not sections or not key:
        return sections
    work = Path(work_dir) if work_dir else None
    tmp_dir = None
    if work is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="scripture_ocr_"))
        work = tmp_dir

    def enrich(i, sec):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        mid = (sec["start_seconds"] + sec["end_seconds"]) / 2.0
        frame = work / f"ocr_{i}_{sec['start_seconds']:.1f}_{sec['end_seconds']:.1f}.png"
        try:
            ocr_extract_frame(video_path, mid, frame, cancel=cancel, width=1280)
            raw = ocr_image(frame, key, timeout=timeout)
            verse, ref = parse_verse_response(raw)
            if verse or ref:
                sec["text"] = verse
                sec["reference"] = ref or _guess_reference(verse)
                sec["needs_review"] = False
                sec["confidence"] = round(min(1.0, sec.get("confidence", 0.5) + 0.3), 2)
        except Cancelled:
            raise
        except NemotronOCRError as exc:
            sec["ocr_error"] = str(exc)
        except Exception as exc:
            sec["ocr_error"] = str(exc)
        finally:
            frame.unlink(missing_ok=True)
        return sec

    try:
        workers = max(1, min(max_workers, len(sections)))
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(enrich, i, sec) for i, sec in enumerate(sections)]
            for fut in as_completed(futures):
                fut.result()  # re-raises Cancelled
                done += 1
                if progress is not None:
                    progress(done)
        return sections
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _guess_reference(text):
    """Heuristically pull a scripture reference from OCR text."""
    m = re.search(r'\b([1-3]?\s?(?:John|Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|1\s?Samuel|2\s?Samuel|1\s?Kings|2\s?Kings|1\s?Chronicles|2\s?Chronicles|Ezra|Nehemiah|Esther|Job|Psalm|Psalms|Proverbs|Ecclesiastes|Song\s+of\s+Solomon|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi|Matthew|Mark|Luke|Acts|Romans|1\s?Corinthians|2\s?Corinthians|Galatians|Ephesians|Philippians|Colossians|1\s?Thessalonians|2\s?Thessalonians|1\s?Timothy|2\s?Timothy|Titus|Philemon|Hebrews|James|1\s?Peter|2\s?Peter|1\s?John|2\s?John|3\s?John|Jude|Revelation)\s+\d+[:]\d+(?:\s*[-–]\s*\d+)?)\b', text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: any "Book chapter:verse" pattern.
    m2 = re.search(r'\b([A-Z][a-zA-Z]+\s+\d+:\d+(?:\s*[-–]\s*\d+)?)\b', text)
    if m2:
        return m2.group(1).strip()
    return ""



FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

# --- sampling --------------------------------------------------------------

_SAMPLE_FPS = 1.5          # frames per second to sample for discovery
_SAMPLE_W = 320            # analysis width (downscaled for speed)
_SAMPLE_H = 180            # analysis height


def probe_duration(path):
    """Return video duration in seconds, or 0.0 if unreadable."""
    try:
        proc = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True, creationflags=NO_WINDOW)
        return float(proc.stdout.strip() or 0.0)
    except Exception:
        return 0.0


def probe_fps(path):
    """Return the video's average frame rate, or 30.0 if it can't be read."""
    try:
        proc = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True, creationflags=NO_WINDOW)
        val = proc.stdout.strip() or "30/1"
        if "/" in val:
            num, den = val.split("/", 1)
            den = float(den) if den else 1.0
            return float(num) / den if den else 30.0
        return float(val) or 30.0
    except Exception:
        return 30.0


def sample_frames_gray(video_path, fps=_SAMPLE_FPS, width=_SAMPLE_W, height=_SAMPLE_H,
                       cancel=None, progress=None, start=0.0, duration=None):
    """Decode video to grayscale frames at ``fps`` fps via FFmpeg rawvideo.

    Yields (timestamp_seconds, gray_numpy_array) tuples; timestamps are absolute
    in the source video (``start`` is added).  When ``start``/``duration`` are
    given, only that window is decoded — scanning a short moment no longer
    decodes the whole file.  Frames are produced on demand.
    """
    video_path = str(video_path)
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error"]
    if start and start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", video_path]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", f"fps={fps},scale={width}:{height},format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=NO_WINDOW)
    frame_size = width * height
    index = 0
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            index += 1
            gray = np.frombuffer(raw, dtype=np.uint8).reshape(height, width)
            yield start + (index - 1) / fps, gray
            if progress is not None and index % 25 == 0:
                progress(index)
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


# --- frame analysis ---------------------------------------------------------


def _text_score(gray):
    """Heuristic text-likeness score for a grayscale frame.

    Combines:
      * edge density (text strokes create high-frequency edges)
      * horizontal line density (lines of text create many horizontal edges)
      * contrast (text is usually high contrast against background)

    Returns a float in [0, 1]; higher = more text-like.
    """
    h, w = gray.shape
    if h < 8 or w < 8:
        return 0.0

    # Edge magnitude via horizontal/vertical differences (int16 so uint8 diffs don't wrap).
    g = gray.astype(np.int16)
    gx = np.abs(np.diff(g, axis=1))  # (h, w-1)
    gy = np.abs(np.diff(g, axis=0))  # (h-1, w)
    # Crop to a common shape so the two can be added element-wise.
    hh = min(gx.shape[0], gy.shape[0])
    ww = min(gx.shape[1], gy.shape[1])
    edges = (gx[:hh, :ww] + gy[:hh, :ww]) / 2.0
    edge_density = float((edges > 25).mean())  # fraction of pixels that are edges

    # Horizontal structure: rows with many strong transitions (lines of text).
    row_transitions = (gx > 30).sum(axis=1)
    line_rows = float((row_transitions > w * 0.15).mean())

    # Contrast: text regions usually span a decent range.
    contrast = float((int(gray.max()) - int(gray.min())) / 255.0)

    score = 0.5 * edge_density + 0.35 * line_rows + 0.15 * contrast
    return min(1.0, score)


# --- detection pipeline -----------------------------------------------------


def detect_scripture_sections(video_path, work_dir=None, sample_fps=_SAMPLE_FPS,
                              text_threshold=0.18, min_section=1.5,
                              gap_merge=1.0, boundary_threshold=6.0,
                              ocr_key=None, cancel=None, progress=None,
                              start=0.0, end=None):
    """Detect scripture / text sections in a video.

    Parameters
    ----------
    video_path : str | Path
        Source video file.
    work_dir : str | Path | None
        Unused (kept for API compatibility); frames are streamed, not saved.
    sample_fps : float
        Frames per second to sample.
    text_threshold : float
        Text-likeness score above which a frame is considered a text frame.
    min_section : float
        Minimum section duration in seconds (shorter sections are dropped).
    gap_merge : float
        Gaps smaller than this (seconds) between text frames are merged.
    boundary_threshold : float
        Mean-abs-diff above which a frame is a scene boundary (cut, not text).
    ocr_key : str | None
        NVIDIA API key for Nemotron-3-Nano-Omni.  When set, each detected section is
        enriched with recognised verse text.
    start, end : float | None
        Only scan this window (seconds, in the video's own timeline).  Reported
        timestamps stay absolute within the video.  Scanning a short window is
        much faster than decoding the whole file.
    cancel : threading.Event | None
        Cancellation event.
    progress : callable | None
        Called with frames-processed count.

    Returns
    -------
    list[dict]
        Section records like::

            {"type": "scripture_slide", "text": "", "reference": "",
             "start_seconds": 18.0, "end_seconds": 26.0,
             "duration": 8.0, "needs_review": True, "confidence": 0.75, "frames": 9}

    ``text`` and ``reference`` are empty unless ``ocr_key`` is set (Nemotron-3-Nano-Omni).  ``needs_review`` is True for heuristic detection and False once OCR
    has verified the wording.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    duration = probe_duration(video_path)
    if duration <= 0:
        raise RuntimeError(f"Could not determine duration of {video_path}")

    analyzed = []  # list of {"t", "score", "diff"}
    prev_gray = None
    count = 0
    for t, gray in sample_frames_gray(video_path, fps=sample_fps,
                                      width=_SAMPLE_W, height=_SAMPLE_H,
                                      cancel=cancel, progress=lambda c: progress(c) if progress else None,
                                      start=start, duration=(end - start) if end else None):
        score = _text_score(gray)
        diff = 0.0 if prev_gray is None else float(np.abs(np.subtract(gray, prev_gray, dtype=np.int16)).mean())
        analyzed.append({"t": t, "score": score, "diff": diff})
        prev_gray = gray
        count += 1

    if not analyzed:
        return []

    # Classify frames: text-like AND stable (not a scene boundary/cut).
    text_flags = []
    for a in analyzed:
        is_boundary = a["diff"] > boundary_threshold
        is_text = a["score"] >= text_threshold and not is_boundary
        text_flags.append({"t": a["t"], "score": a["score"], "is_text": is_text,
                           "is_boundary": is_boundary, "diff": a["diff"]})

    # Group consecutive text frames into sections.
    sections = []
    current = None
    for tf in text_flags:
        if tf["is_text"]:
            if current is None:
                current = {"start": tf["t"], "end": tf["t"],
                           "scores": [tf["score"]], "frames": 1}
            else:
                current["end"] = tf["t"]
                current["scores"].append(tf["score"])
                current["frames"] += 1
        else:
            if current is not None:
                sections.append(current)
                current = None
    if current is not None:
        sections.append(current)

    # Merge sections separated by small gaps.
    merged = []
    for sec in sections:
        if merged and (sec["start"] - merged[-1]["end"]) <= gap_merge:
            merged[-1]["end"] = sec["end"]
            merged[-1]["scores"].extend(sec["scores"])
            merged[-1]["frames"] += sec["frames"]
        else:
            merged.append(dict(sec))

    # Build section records, dropping short sections.  Sections that touch a
    # scan-window edge are kept even when short: the window may start/end
    # mid-slide (e.g. a clip whose first seconds are already showing the
    # slide), and refinement below extends them back to the true slide edges.
    first_t = analyzed[0]["t"]
    last_t = analyzed[-1]["t"]
    edge_eps = 1.0 / sample_fps
    records = []
    for sec in merged:
        dur = sec["end"] - sec["start"]
        at_edge = sec["start"] <= first_t + edge_eps or sec["end"] >= last_t - edge_eps
        if dur < min_section and not at_edge:
            continue
        avg_score = sum(sec["scores"]) / len(sec["scores"]) if sec["scores"] else 0.0
        confidence = min(1.0, avg_score / max(text_threshold, 1e-6))
        records.append({
            "type": "scripture_slide",
            "text": "",
            "reference": "",
            "start_seconds": round(sec["start"], 3),
            "end_seconds": round(sec["end"], 3),
            "duration": round(dur, 3),
            "needs_review": True,
            "confidence": round(confidence, 2),
            "frames": sec["frames"],
        })

    # Sharpen the coarse discovery edges to frame accuracy so the overlay
    # graphics switch exactly on the frame the slide appears/disappears.
    # (Still source-absolute here; clip-relative conversion happens later.)
    try:
        records = refine_section_boundaries(video_path, records, cancel=cancel,
                                            text_threshold=text_threshold,
                                            boundary_threshold=boundary_threshold)
    except Cancelled:
        raise
    except Exception:
        pass  # refinement is best-effort; keep the coarse boundaries

    # Drop short sections only now, measured on the refined (frame-accurate)
    # edges — a coarse run can look short when the scan window starts mid-slide.
    records = [r for r in records if float(r["end_seconds"]) - float(r["start_seconds"]) >= min_section]

    # Enrich with Nemotron-3-Nano-Omni when a key is configured.
    if ocr_key and records:
        try:
            records = ocr_enrich_sections(video_path, records, ocr_key,
                                          work_dir=work_dir,
                                          cancel=cancel, progress=progress)
        except NemotronOCRError as exc:
            # OCR is optional — heuristic sections still usable.
            for r in records:
                r.setdefault("ocr_error", str(exc))

    return records


def refine_section_boundaries(video_path, records, cancel=None, pad=1.5,
                              text_threshold=0.18, boundary_threshold=6.0,
                              width=_SAMPLE_W, height=_SAMPLE_H):
    """Sharpen coarse section edges to frame accuracy.

    Discovery samples at a low fps, so each edge is only known to within
    1/sample_fps.  For every section edge this rescans a small window around
    the coarse edge at the video's own frame rate and moves the edge to the
    first (start) / last (end) frame that is still text-like and not a scene
    cut, so overlay graphics switch on exactly the frame the slide
    appears/disappears.  Coarse values are kept when no text frame is found
    in a window, and refined sections never overlap or collapse.
    """
    if not records:
        return records
    fps = min(60.0, max(24.0, probe_fps(video_path)))
    frame_dur = 1.0 / fps
    video_path = str(video_path)

    def _scan_text_times(lo, hi):
        lo = max(0.0, lo)
        if hi <= lo:
            return []
        # Start decoding a couple of frames early so the first in-window frame
        # has a real previous frame to diff against — otherwise it would pass
        # the diff test with diff=0 and could stick the edge too far out.
        # (The coarse edge can sit up to ~1/sample_fps + 1/sample_fps past the
        # true edge, because the first text frame after a cut is itself
        # diff-excluded in the coarse pass — hence pad >= ~1.34s.)
        scan_lo = max(0.0, lo - 2 * frame_dur)
        ts = []
        prev_gray = None
        for t, gray in sample_frames_gray(video_path, fps=fps, width=width,
                                          height=height, cancel=cancel,
                                          start=scan_lo, duration=hi - scan_lo):
            score = _text_score(gray)
            diff = 0.0 if prev_gray is None else float(
                np.abs(np.subtract(gray, prev_gray, dtype=np.int16)).mean())
            if lo <= t <= hi and score >= text_threshold and diff <= boundary_threshold:
                ts.append(t)
            prev_gray = gray
        return ts

    recs = [dict(r) for r in records]
    # Pass 1: refine starts left-to-right, clamped after the previous end.
    prev_end = 0.0
    for r in recs:
        s0 = float(r.get("start_seconds", 0.0))
        ts = _scan_text_times(s0 - pad, s0 + pad)
        new_s0 = min(ts) if ts else s0
        new_s0 = max(new_s0, prev_end + frame_dur)
        r["start_seconds"] = round(new_s0, 3)
        prev_end = float(r.get("end_seconds", s0))
    # Pass 2: refine ends left-to-right, clamped before the next start.
    for i, r in enumerate(recs):
        s0 = float(r["start_seconds"])
        s1 = float(r.get("end_seconds", s0))
        ts = _scan_text_times(s1 - pad, s1 + pad)
        new_s1 = max(ts) if ts else s1
        nxt = float(recs[i + 1]["start_seconds"]) if i + 1 < len(recs) else None
        if nxt is not None:
            new_s1 = min(new_s1, nxt - frame_dur)
        new_s1 = max(new_s1, s0 + frame_dur)   # never collapse to nothing
        r["end_seconds"] = round(new_s1, 3)
        r["duration"] = round(new_s1 - s0, 3)
    return recs


# --- vertical graphic generation -------------------------------------------


def render_vertical_graphic(text, reference, out_path, width=1080, height=1920,
                            duration=5.0, bg_image=None, bg_source=None, bg_start=0.0,
                            crf=18, nvenc=False, out_fps=12,
                            progress=None, cancel=None):
    """Render a 1080x1920 vertical MP4 graphic with scripture text.

    The background is a preset image (bg_image) scaled to fill the frame,
    or a blurred frame from bg_source, or a solid dark gradient. No AI
    image generation is used. Scripture text is rendered with Boldonse
    (header/reference, bright yellow, always above the verse text) and Poppins
    (body/text), per the font guideline.  The stack is auto-fitted -- wrapped
    to the frame width and scaled until a measured render fits -- so the text
    always stays inside the frame, the title+verse stack is vertically
    centered in the frame, and no border box is drawn around it.

    Parameters
    ----------
    text : str
        The scripture verse text (body text).
    reference : str
        The scripture reference (header text, e.g. "John 3:16").
    out_path : str | Path
        Output MP4 path.
    width, height : int
        Output resolution (default 1080x1920).
    duration : float
        Graphic duration in seconds.
    bg_image : str | Path | None
        Path to a preset background image file. Scaled to fill the frame.
    bg_source : str | Path | None
        Optional source video to sample a blurred background frame from.
    bg_start : float
        Timestamp within bg_source to sample the background from.
    crf, ffmpeg_preset : FFmpeg encoding options.
    nvenc : bool
        When True, use NVIDIA NVENC (h264_nvenc) hardware encoding instead of libx264.
    out_fps : int
        Output frame rate.  The graphic is static, so a low rate (default 12)
        renders much faster than the default 30 and looks identical when overlaid.
    progress, cancel : optional progress / cancellation hooks.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)

    # Locate fonts.
    boldonse = find_font_file("Boldonse") or find_font_file("Poppins")
    poppins = find_font_file("Poppins") or boldonse
    if not boldonse or not poppins:
        raise ToolError("No Boldonse or Poppins font file found for graphic rendering.")

    if not text.strip() and not reference.strip():
        raise ToolError("No text or reference to render in graphic.")

    # Copy fonts beside output so drawtext can reference by name (unique per
    # output file, since several graphics may render in parallel in one folder).
    work = out_path.parent
    stem = out_path.stem
    b_dest = work / f"{stem}_{boldonse.name}"
    p_dest = work / f"{stem}_{poppins.name}"
    if not b_dest.exists():
        shutil.copyfile(boldonse, b_dest)
    if not p_dest.exists() and poppins != boldonse:
        shutil.copyfile(poppins, p_dest)

    raw_text = text.strip()
    raw_ref = reference.strip()

    # ---- Auto-fit layout ---------------------------------------------------
    # The text stack is wrapped to the frame width and the font sizes are
    # scaled until a measured render of the ink fits both the width and the
    # height budget, so the text can never leave the frame.  No box/border
    # is drawn around the text; a soft drop shadow keeps it readable over
    # bright backgrounds.
    side_margin = max(24, int(width * 0.06))
    body_max_w = width - 2 * side_margin
    margin_top = int(height * 0.08)
    margin_bottom = int(height * 0.06)
    avail_h = height - margin_top - margin_bottom

    # Rough average glyph width (em fraction) per font, used only to pick
    # line breaks; the measurement loop below guarantees the real fit.
    em_ref = 0.85    # Boldonse is a wide display face
    em_body = 0.62   # Poppins

    def _est_w(s, fs, em):
        return len(s) * em * fs

    def _wrap(s, fs, em, max_w):
        words = s.split()
        if not words:
            return []
        lines, cur = [], words[0]
        for w in words[1:]:
            trial = f"{cur} {w}"
            if _est_w(trial, fs, em) <= max_w:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return lines

    def _dt(font_name, line, fs, color, y):
        return (f"drawtext=fontfile={font_name}:text='{_drawtext_escape(line)}':"
                f"fontsize={fs}:fontcolor={color}:x=(w-text_w)/2:y={y:.1f}:"
                f"shadowcolor=black@0.7:shadowx=2:shadowy=3")

    def _measure_ink(parts, tag):
        """Render the text stack once on a black frame-sized canvas at its real
        final positions; return the ink bbox (x, y, w, h) or None.

        Measured from raw grayscale pixels (no log parsing), on the same canvas
        size as the real render, so the fit check matches what gets drawn.
        """
        proc = subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-hide_banner",
             "-f", "lavfi", "-i", f"color=c=black:size={width}x{height}",
             "-frames:v", "1", "-vf", ",".join(parts),
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True, creationflags=NO_WINDOW, cwd=str(work))
        buf = proc.stdout
        if len(buf) < width * height:
            return None
        g = np.frombuffer(buf[: width * height], dtype=np.uint8).reshape(height, width)
        ys, xs = np.nonzero(g > 24)
        if len(xs) == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)

    # Start from the largest readable sizes and binary-search one scale factor
    # so the text uses as much of the frame as actually fits -- a shrink-only
    # loop would leave long verses smaller than they could be.  Each candidate
    # is measured on a frame-sized canvas at its real final position, so the
    # fit check matches the drawn output.
    ref_fs0 = min(120, max(34, height // 16))
    body_fs0 = max(26, height // 18)

    def _layout_at(s, attempt):
        rfs = max(24, int(ref_fs0 * s))
        bfs = max(18, int(body_fs0 * s))
        rl = _wrap(raw_ref, rfs, em_ref, body_max_w) if raw_ref else []
        bl = _wrap(raw_text, bfs, em_body, body_max_w) if raw_text else []
        lh_r, lh_b = int(rfs * 1.3), int(bfs * 1.3)
        # Title (reference) always ABOVE the scripture text, and the whole
        # stack (title + gap + body) is vertically centered within the frame
        # margins, clamped to the top margin when it fills the available height.
        stack_h = len(rl) * lh_r + (int(rfs * 0.6) if (rl and bl) else 0) + len(bl) * lh_b
        cursor = margin_top + max(0, (avail_h - stack_h) // 2)
        parts = []
        for l in rl:
            parts.append(_dt(b_dest.name, l, rfs, "#FFD700", cursor))
            cursor += lh_r
        if rl and bl:
            cursor += int(rfs * 0.6)   # clear gap between title and verse text
        for l in bl:
            parts.append(_dt(p_dest.name, l, bfs, "#FFFFFF", cursor))
            cursor += lh_b
        ink = _measure_ink(parts, f"{stem}p{attempt}") if parts else None
        return parts, ink

    def _fits(ink):
        if not ink:
            return False
        x, y, w, h = ink
        slack = 4   # headroom for video-encoding edge bleed
        return (x >= side_margin - slack and x + w <= width - side_margin + slack
                and y >= margin_top - slack and y + h <= height - margin_bottom + slack)

    best = None
    lo, hi = 0.15, 1.0
    for attempt in range(8):
        mid = (lo + hi) / 2
        parts, ink = _layout_at(mid, attempt)
        if _fits(ink):
            best = parts
            lo = mid
        elif ink is None:
            break
        else:
            hi = mid
    if best is None:
        best = _layout_at(lo, 99)[0]
    else:
        parts, ink = _layout_at(1.0, 98)   # short verses fit at full size
        if _fits(ink):
            best = parts
    filt = ",".join(best)

    # Background: prepare ONE full-size frame up front (the preset image scaled
    # to fill, or a blurred frame sampled from bg_source), so the per-frame
    # filter only has to draw the text — scaling/blurring 1080x1920 on every
    # output frame is what made these renders slow.
    bg_input = None
    bg_prep = work / f"bg_{stem}.png"
    if bg_image and Path(bg_image).is_file():
        subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(Path(bg_image).resolve()),
                        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
                        "-frames:v", "1", str(bg_prep)], capture_output=True, creationflags=NO_WINDOW)
        if bg_prep.is_file():
            bg_input = str(bg_prep.resolve())
    elif bg_source and Path(bg_source).is_file():
        cmd_bg = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                  "-ss", f"{bg_start:.3f}", "-i", str(bg_source),
                  "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},boxblur=40:14",
                  "-frames:v", "1", str(bg_prep)]
        subprocess.run(cmd_bg, capture_output=True, creationflags=NO_WINDOW)
        if bg_prep.is_file():
            bg_input = str(bg_prep.resolve())

    cmd = [FFMPEG, "-y", "-v", "error", "-hide_banner"]
    if bg_input:
        cmd += ["-loop", "1", "-i", bg_input]
    else:
        cmd += ["-f", "lavfi", "-i", f"color=c=0x0a0a0f:size={width}x{height}"]
    if nvenc:
        cmd += ["-t", f"{duration:.3f}",
                "-vf", filt, "-r", str(out_fps),
                "-c:v", "h264_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "22", "-b:v", "0",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out_path.resolve())]
    else:
        cmd += ["-t", f"{duration:.3f}",
                "-vf", filt, "-r", str(out_fps),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf),
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out_path.resolve())]

    err_tail = []

    def collect_stderr(proc, sink):
        try:
            for raw in proc.stderr:
                sink.append(raw.decode("utf-8", "replace").rstrip() if isinstance(raw, bytes) else raw.rstrip())
        except OSError:
            pass

    proc = None
    try:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, cwd=str(work),
                                creationflags=NO_WINDOW)
        err_thread = threading.Thread(target=collect_stderr, args=(proc, err_tail),
                                      daemon=True)
        err_thread.start()
        proc.wait()
        err_thread.join(timeout=30)
    finally:
        if proc is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if proc.returncode not in (None, 0):
        raise ToolError("Vertical graphic failed (exit %s):\n%s" % (
            proc.returncode, "\n".join(err_tail[-12:])))
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ToolError("Vertical graphic produced no output.")
    if progress is not None:
        progress(1.0)
    return out_path
