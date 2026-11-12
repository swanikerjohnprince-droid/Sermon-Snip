"""9:16 reframing: subject-tracked via an external reframer CLI (verthor / ss-reframe),
the built-in FFmpeg motion tracker, or client-side ONNX tracking data.

The built-in tracker (used when no external command is configured) decodes the
clip, follows the on-screen motion with an exponentially-smoothed centroid, and
pans a 9:16 window across the source while copying the original audio. It needs
only FFmpeg and NumPy -- no verthor, no CUDA, no PyTorch -- so smart reframing
works even when verthor is missing or broken.

Client-side tracking (from the browser's D-FINE nano ONNX detector) supplies
per-frame crop centres; this module encodes them into a 9:16 MP4 with the same
FFmpeg pipeline, keeping the original audio.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from tools import Cancelled, NO_WINDOW, ToolError, run_cancelable

PRESETS = ["talking_head", "sports", "pets", "cars", "movie"]

# Per-preset tracking: (EMA alpha, deadzone in low-res pixels).
# Lower alpha = stickier frame (talking head, movie); higher = follows motion (sports).
# alpha controls responsiveness per frame; deadzone ignores small jitter.
_TRACKING = {
    "talking_head": (0.30, 4.0),
    "sports":       (0.50, 2.0),
    "pets":         (0.35, 3.0),
    "cars":         (0.40, 2.5),
    "movie":        (0.15, 7.0),
}

_LORES_W = 320          # tracking analysis width (normal)
_LORES_W_FAST = 160     # tracking analysis width (--fast)
_LORES_H = 180          # tracking analysis height (16:9 analysis canvas)
_MOTION_DIFF = 25       # gray-frame diff threshold that counts as motion

_PROGRESS = re.compile(r"Processed\s+(\d+)\s*/\s*(\d+)")

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


# ---------------------------------------------------------------- probing

def _fps(rate):
    """Parse an ffmpeg 'n/d' frame-rate string to a float."""
    try:
        n, d = str(rate).split("/")
        n, d = float(n), float(d)
        return n / d if d else 0.0
    except Exception:
        return 0.0


def probe(src):
    """Return {width, height, fps, nb_frames, duration} for the first video stream."""
    cmd = [FFPROBE, "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
           "-show_entries", "format=duration", "-of", "json", str(src)]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace",
                                  creationflags=NO_WINDOW)
    data = json.loads(out)
    stream = data.get("streams", [{}])[0] or {}
    fmt = data.get("format", {}) or {}
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    fps = _fps(stream.get("r_frame_rate") or "0/0") or 30.0
    nb = stream.get("nb_frames")
    nb_frames = int(nb) if isinstance(nb, str) and nb.isdigit() else None
    duration = float(fmt.get("duration") or 0.0)
    return {"width": width, "height": height, "fps": fps,
            "nb_frames": nb_frames, "duration": duration}


# ---------------------------------------------------------------- built-in tracker

def _track(src, iw, start, duration, lores_w, alpha, deadzone, cancel, progress):
    """Decode a low-res gray-scale pass and return a per-frame crop-x centre list.

    Each centre is a full-resolution x coordinate for the 9:16 window. The EMA
    is causal (centre[t] only depends on frames up to t) so this can run in a
    single forward pass.

    Tracking is subject-aware rather than pure motion: motion pixels near the
    frame centre count more (a preacher is usually the central, sustained
    subject), and when motion dies down the crop window gently steers back to
    centre instead of drifting to the edge after a gesture. Both reduce jitter.
    """
    cmd = [FFMPEG, "-v", "error", "-hide_banner",
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
           "-i", str(src),
           "-vf", f"scale={lores_w}:{_LORES_H},format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=NO_WINDOW)
    frame_size = lores_w * _LORES_H
    prev = None
    center = None
    centres = []
    index = 0
    # centre-seeking strength per frame: gently pull back to frame centre when
    # the subject is still, preventing drift after gestures.
    center_pull = 0.02
    # centre-weighting kernel: motion near the frame centre counts most.
    yy, xx = np.mgrid[0:_LORES_H, 0:lores_w].astype(np.float64)
    cx0, cy0 = lores_w / 2.0, _LORES_H / 2.0
    w_kernel = np.exp(-(((xx - cx0) / (lores_w * 0.30)) ** 2 +
                        ((yy - cy0) / (_LORES_H * 0.30)) ** 2))
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            index += 1
            gray = np.frombuffer(raw, dtype=np.uint8).reshape(_LORES_H, lores_w)
            if prev is None:
                cx = lores_w / 2.0
                motion_conf = 0.0
            else:
                diff = np.abs(gray.astype(np.int16) - prev.astype(np.int16))
                motion = diff > _MOTION_DIFF
                if motion.any():
                    ys, xs = np.nonzero(motion)
                    w = diff[motion].astype(np.float64)
                    # weight by intensity *and* proximity to centre (subject bias)
                    w = w * w_kernel[ys, xs]
                    total = w.sum()
                    cx = float((xs * w).sum() / total) if total > 0 else lores_w / 2.0
                    # confidence: share of frame moving meaningfully
                    motion_conf = min(1.0, motion.mean() * 6.0)
                else:
                    cx = centres[-1] * lores_w / iw if centres else lores_w / 2.0
                    motion_conf = 0.0
            cx_full = cx / lores_w * iw
            if center is None:
                center = cx_full
            else:
                # weak motion steers the target back to frame centre
                target = cx_full * motion_conf + (iw / 2.0) * (1.0 - motion_conf)
                if abs(target - center) > deadzone:
                    center = alpha * target + (1.0 - alpha) * center
                else:
                    # gentle centre-seeking even inside the deadzone
                    center += (iw / 2.0 - center) * center_pull
            centres.append(center)
            prev = gray
            if progress is not None and index % 25 == 0:
                progress(min(1.0, index / max(1, index)))
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    return centres


def _reframe_builtin(src, start, end, out_path, preset, fast, encoder, crf,
                     progress, cancel, ffmpeg_preset):
    """Encode the 9:16 motion-tracked clip with original audio copied over."""
    src = Path(src)
    if not shutil.which("ffmpeg"):
        raise ToolError("FFmpeg is not available, so the built-in reframer cannot run.")
    info = probe(src)
    iw, ih = info["width"], info["height"]
    if iw <= 0 or ih <= 0:
        raise ToolError("FFmpeg could not probe the video stream of %s" % src)
    fps = info["fps"]
    duration = end - start
    nb_frames = info["nb_frames"]
    if nb_frames is None:
        nb_frames = max(1, int(round(duration * fps)))

    alpha, deadzone_lores = _TRACKING.get(preset, _TRACKING["talking_head"])
    if fast:
        deadzone_lores *= 0.5
    # scale deadzone from low-res canvas to full resolution
    deadzone = deadzone_lores * (iw / _LORES_W)
    lores_w = _LORES_W_FAST if fast else _LORES_W

    centres = _track(src, iw, start, duration, lores_w, alpha, deadzone, cancel,
                     lambda f: progress(f * 0.5) if progress else None)

    # ---- 9:16 crop window (full height where the source is 16:9 or wider) ----
    cw = min(iw, int(round(ih * 9 / 16)))
    cw -= cw % 2
    ch = cw * 16 // 9
    ch -= ch % 2
    if ch > ih:
        ch = ih - (ih % 2)
        cw = ch * 9 // 16
        cw -= cw % 2
    cw = min(cw, iw - (iw % 2))
    y0 = (ih - ch) // 2
    max_x = iw - cw

    # Client-visible tracking data for the overlay (9:16 crop window + centre per frame).
    fps_f = float(fps) or 1.0
    cy = y0 + ch // 2
    tracking_data = {
        "frames": [{"t": round(i / fps_f, 3), "cx": round(float(c), 2), "cy": round(float(cy), 2)}
                   for i, c in enumerate(centres)],
        "iw": iw, "ih": ih, "cw": cw, "ch": ch,
    }

    total = len(centres) or nb_frames
    x264_preset = ffmpeg_preset or ("ultrafast" if fast else "veryfast")

    enc_cmd = [FFMPEG, "-y", "-v", "error", "-hide_banner",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cw}x{ch}",
               "-r", str(fps), "-i", "pipe:0",
               "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src)]
    if encoder in ("libx264", "libx265"):
        enc_cmd += ["-c:v", encoder, "-preset", x264_preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
    else:
        enc_cmd += ["-c:v", encoder]
    enc_cmd += ["-c:a", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest",
                "-movflags", "+faststart", str(out_path)]

    err_tail = []

    def collect_stderr(proc, sink):
        try:
            for raw in proc.stderr:
                sink.append(raw.decode("utf-8", "replace").rstrip() if isinstance(raw, bytes) else raw.rstrip())
        except OSError:
            pass

    dec_proc = None
    enc_proc = None
    try:
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                                    stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        err_thread = threading.Thread(target=collect_stderr, args=(enc_proc, err_tail),
                                      daemon=True)
        err_thread.start()

        dec_cmd = [FFMPEG, "-v", "error", "-hide_banner",
                   "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                   "-i", str(src),
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        full_size = iw * ih * 3
        index = 0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                raw = dec_proc.stdout.read(full_size)
                if len(raw) < full_size:
                    break
                index += 1
                cx = centres[min(index - 1, len(centres) - 1)] if centres else iw / 2.0
                x0 = int(cx - cw / 2)
                x0 = max(0, min(x0, max_x))
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(ih, iw, 3)
                crop = frame[y0:y0 + ch, x0:x0 + cw, :]
                try:
                    enc_proc.stdin.write(crop.tobytes())
                except (BrokenPipeError, OSError):
                    break  # encoder died (e.g. cancelled)
                if progress is not None and index % 25 == 0:
                    progress(0.5 + 0.5 * min(1.0, index / max(1, total)))
        finally:
            try:
                dec_proc.stdout.close()
            except OSError:
                pass
            try:
                dec_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                dec_proc.kill()
            try:
                enc_proc.stdin.close()
            except OSError:
                pass
        err_thread.join(timeout=30)
        try:
            enc_proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            enc_proc.kill()
            enc_proc.wait()
    except Cancelled:
        for p in (dec_proc, enc_proc):
            if p is not None and p.poll() is None:
                p.kill()
        raise
    finally:
        for p in (dec_proc, enc_proc):
            if p is not None and p.stdout is not None:
                try:
                    p.stdout.close()
                except OSError:
                    pass

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if enc_proc.returncode not in (None, 0):
        # audio copy can fail on unusual codecs; retry re-encoding AAC once
        retry_cmd = list(enc_cmd)
        for i, tok in enumerate(retry_cmd):
            if tok == "-c:a":
                retry_cmd[i + 1] = "aac"
            if tok == "-shortest":
                retry_cmd[i + 1:i + 2] = ["-b:a", "192k"]
        retry = subprocess.run(retry_cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        if retry.returncode != 0:
            tail = "\n".join(err_tail[-8:] + retry.stderr.strip().splitlines()[-4:])
            raise ToolError("FFmpeg reframing failed:\n%s" % tail)
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ToolError("Built-in reframer produced no output.")
    if progress is not None:
        progress(1.0)
    return out_path, tracking_data


def _reframe_blur_fit(src, start, end, out_path, crf=14, ffmpeg_preset="veryfast",
                      progress=None, cancel=None):
    """Render a 9:16 clip that keeps the full source frame centred, filling the
    remaining area with a blurred upscale of the source. Nothing is cropped out,
    so this is a safe fallback when subject-tracked cropping would cut the
    subject out of frame. Needs only FFmpeg -- no verthor, no GPU."""
    info = probe(src)
    iw, ih = info["width"], info["height"]
    fps = info["fps"]
    if iw <= 0 or ih <= 0:
        raise ToolError("FFmpeg could not probe the video stream of %s" % src)
    th = ih
    tw = int(round(ih * 9 / 16))
    tw -= tw % 2
    if tw <= 0:
        tw = 16
    x264_preset = ffmpeg_preset or "veryfast"
    filt = (
        f"[0:v]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},boxblur=50:10[bg];"
        f"[0:v]scale={tw}:-2[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2:format=auto"
    )
    enc_cmd = [FFMPEG, "-y", "-v", "error", "-hide_banner",
               "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
               "-i", str(src),
               "-filter_complex", filt,
               "-c:v", encoder, "-preset", x264_preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
               "-c:a", "copy",
               "-movflags", "+faststart", str(out_path)]
    err_tail = []

    def collect_stderr(proc, sink):
        try:
            for raw in proc.stderr:
                sink.append(raw.decode("utf-8", "replace").rstrip() if isinstance(raw, bytes) else raw.rstrip())
        except OSError:
            pass

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    proc = None
    try:
        proc = subprocess.Popen(enc_cmd, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        err_thread = threading.Thread(target=collect_stderr, args=(proc, err_tail), daemon=True)
        err_thread.start()
        proc.wait()
        err_thread.join(timeout=30)
    finally:
        if proc is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
    if proc.returncode not in (None, 0):
        raise ToolError("blur fit failed (exit %s):\n%s" % (proc.returncode, "\n".join(err_tail[-12:])))
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ToolError("blur fit produced no output.")
    if progress is not None:
        progress(1.0)
    return out_path


# ---------------------------------------------------------------- client-tracking reframe

def reframe_with_tracking(src, start, end, out_path, tracking, crf=14,
                          ffmpeg_preset="veryfast", progress=None, cancel=None):
    """Encode src[start:end] as a 9:16 MP4 using client-supplied per-frame crop
    centres. *tracking* is a dict with {frames: [{t, cx, cy}], iw, ih, cw, ch}
    where t is seconds into the clip and cx/cy are full-resolution crop centres.

    The encoding pipeline mirrors _reframe_builtin: the source is decoded to
    rawvideo, each frame is cropped at the interpolated centre in numpy, and the
    cropped frames are piped to FFmpeg with the original audio copied over.
    """
    src = Path(src)
    if not shutil.which("ffmpeg"):
        raise ToolError("FFmpeg is not available, so reframing cannot run.")
    info = probe(src)
    iw, ih = info["width"], info["height"]
    if iw <= 0 or ih <= 0:
        raise ToolError("FFmpeg could not probe the video stream of %s" % src)
    fps = info["fps"]
    duration = end - start

    frames = tracking.get("frames") or []
    if not frames:
        raise ToolError("No tracking frames provided for client-side reframing.")

    # Use tracking-provided crop dimensions, fall back to computed ones.
    cw = int(tracking.get("cw") or min(iw, int(round(ih * 9 / 16))))
    cw -= cw % 2
    ch = int(tracking.get("ch") or (cw * 16 // 9))
    ch -= ch % 2
    if ch > ih:
        ch = ih - (ih % 2)
        cw = ch * 9 // 16
        cw -= cw % 2
    cw = min(cw, iw - (iw % 2))
    y0 = (ih - ch) // 2
    max_x = iw - cw

    # Sort tracking frames by time for interpolation.
    frames_sorted = sorted(frames, key=lambda f: f["t"])

    def _centre_at(t):
        """Interpolate the crop centre x at clip-relative time t (seconds)."""
        if not frames_sorted:
            return iw / 2.0
        if t <= frames_sorted[0]["t"]:
            return frames_sorted[0]["cx"]
        if t >= frames_sorted[-1]["t"]:
            return frames_sorted[-1]["cx"]
        # binary search for the segment
        lo, hi = 0, len(frames_sorted) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if frames_sorted[mid]["t"] <= t:
                lo = mid
            else:
                hi = mid
        f0, f1 = frames_sorted[lo], frames_sorted[hi]
        span = f1["t"] - f0["t"]
        if span <= 0:
            return f0["cx"]
        frac = (t - f0["t"]) / span
        return f0["cx"] + (f1["cx"] - f0["cx"]) * frac

    total = max(1, int(round(duration * fps)))
    x264_preset = ffmpeg_preset or "veryfast"

    enc_cmd = [FFMPEG, "-y", "-v", "error", "-hide_banner",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cw}x{ch}",
               "-r", str(fps), "-i", "pipe:0",
               "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
               "-c:v", encoder, "-preset", x264_preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest",
               "-movflags", "+faststart", str(out_path)]

    err_tail = []

    def collect_stderr(proc, sink):
        try:
            for raw in proc.stderr:
                sink.append(raw.decode("utf-8", "replace").rstrip() if isinstance(raw, bytes) else raw.rstrip())
        except OSError:
            pass

    dec_proc = None
    enc_proc = None
    try:
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                                    stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        err_thread = threading.Thread(target=collect_stderr, args=(enc_proc, err_tail),
                                      daemon=True)
        err_thread.start()

        dec_cmd = [FFMPEG, "-v", "error", "-hide_banner",
                   "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                   "-i", str(src),
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        full_size = iw * ih * 3
        index = 0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                raw = dec_proc.stdout.read(full_size)
                if len(raw) < full_size:
                    break
                index += 1
                t_clip = (index - 1) / max(1, fps)
                cx = _centre_at(t_clip)
                x0 = int(cx - cw / 2)
                x0 = max(0, min(x0, max_x))
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(ih, iw, 3)
                crop = frame[y0:y0 + ch, x0:x0 + cw, :]
                try:
                    enc_proc.stdin.write(crop.tobytes())
                except (BrokenPipeError, OSError):
                    break
                if progress is not None and index % 25 == 0:
                    progress(0.5 + 0.5 * min(1.0, index / max(1, total)))
        finally:
            try:
                dec_proc.stdout.close()
            except OSError:
                pass
            try:
                dec_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                dec_proc.kill()
            try:
                enc_proc.stdin.close()
            except OSError:
                pass
        err_thread.join(timeout=30)
        try:
            enc_proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            enc_proc.kill()
            enc_proc.wait()
    except Cancelled:
        for p in (dec_proc, enc_proc):
            if p is not None and p.poll() is None:
                p.kill()
        raise
    finally:
        for p in (dec_proc, enc_proc):
            if p is not None and p.stdout is not None:
                try:
                    p.stdout.close()
                except OSError:
                    pass

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if enc_proc.returncode not in (None, 0):
        retry_cmd = list(enc_cmd)
        for i, tok in enumerate(retry_cmd):
            if tok == "-c:a":
                retry_cmd[i + 1] = "aac"
            if tok == "-shortest":
                retry_cmd[i + 1:i + 2] = ["-b:a", "192k"]
        retry = subprocess.run(retry_cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        if retry.returncode != 0:
            tail = "\n".join(err_tail[-8:] + retry.stderr.strip().splitlines()[-4:])
            raise ToolError("FFmpeg tracking reframing failed:\n%s" % tail)
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ToolError("Tracking reframer produced no output.")
    if progress is not None:
        progress(1.0)
    return out_path


# ---------------------------------------------------------------- font helpers

_BOLDONSE_CANDIDATES = ["Boldonse-Regular", "Boldonse", "boldonse"]
_POPPINS_CANDIDATES = ["Poppins-Bold", "Poppins-ExtraBold", "Poppins"]


def _font_dirs():
    """Directories to search for font files: bundled fonts first, then system font dirs."""
    bundled = Path(__file__).resolve().parent / "fonts"
    dirs = [bundled] if bundled.is_dir() else []
    if sys.platform == "win32":
        dirs += [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
                 Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Microsoft" / "Windows" / "Fonts"]
    elif sys.platform == "darwin":
        dirs += [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    else:
        dirs += [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts"]
    return [d for d in dirs if d.is_dir()]


def find_font_file(name):
    """Find a TTF/OTF font file by family name. Returns Path or None."""
    candidates = _BOLDONSE_CANDIDATES if name.lower() == "boldonse" else _POPPINS_CANDIDATES
    for root in _font_dirs():
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() not in (".ttf", ".otf"):
                continue
            stem = path.stem.lower()
            for cand in candidates:
                if stem == cand.lower() or cand.lower() in stem:
                    return path
    return None


# ---------------------------------------------------------------- text overlay

def _drawtext_escape(text):
    """Escape text for safe use inside a FFmpeg drawtext filter string."""
    return text.replace("\\", "\\\\").replace("'", "\\'").replace("%", "\\%").replace(":", "\\:")


def render_text_overlay(src, text, vertical, out_path, crf=18,
                        ffmpeg_preset="veryfast", encoder="libx264",
                        progress=None, cancel=None, segments=None):
    """Render *src* with *text* burned in via FFmpeg drawtext.

    Uses Boldonse for the main scripture text (large display face) with Poppins
    as fallback. When *vertical* is True, characters are stacked top-to-bottom.
    Audio is copied untouched.

    When *segments* (list of {start, end} time ranges) is provided, the text
    overlay is auto-timed to appear only during those detected scripture
    sections using FFmpeg drawtext's enable filter.
    """
    src = Path(src)
    if not shutil.which("ffmpeg"):
        raise ToolError("FFmpeg is not available, so text overlay cannot run.")
    if not text.strip():
        raise ToolError("No text to overlay.")

    work = src.parent

    # Locate (and copy beside the output) the font file so drawtext can
    # reference it by name only (avoids Windows drive-letter escaping issues).
    font_path = find_font_file("Boldonse") or find_font_file("Poppins")
    if not font_path:
        raise ToolError("No Boldonse or Poppins font file found for text overlay.")
    font_dest = work / font_path.name
    if not font_dest.exists():
        shutil.copyfile(font_path, font_dest)

    safe = _drawtext_escape(text.strip())
    if vertical:
        # Stack characters vertically for top-to-bottom reading.
        safe = "\n".join(list(safe))

    filt = (f"drawtext=fontfile={font_dest.name}:text='{safe}':"
            f"fontsize=70:fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2:"
            f"box=1:boxcolor=black@0.6")

    # Auto-time the overlay to detected scripture sections, if provided.
    if segments:
        enable_expr = "+".join(
            f"between(t,{float(s['start']):.3f},{float(s['end']):.3f})"
            for s in segments if s.get("start") is not None and s.get("end") is not None
        )
        if enable_expr:
            filt += f":enable='{enable_expr}'"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)

    cmd = [FFMPEG, "-y", "-v", "error", "-hide_banner",
           "-i", str(src.name),
           "-vf", filt,
           "-c:a", "copy",
           "-c:v", encoder, "-preset", ffmpeg_preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out_path.resolve())]

    err_tail = []

    def collect_stderr(proc, sink):
        try:
            for raw in proc.stderr:
                sink.append(raw.decode("utf-8", "replace").rstrip() if isinstance(raw, bytes) else raw.rstrip())
        except OSError:
            pass

    if cancel is not None and cancel.is_set():
        raise Cancelled()
    proc = None
    try:
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, cwd=str(work), creationflags=NO_WINDOW)
        err_thread = threading.Thread(target=collect_stderr, args=(proc, err_tail), daemon=True)
        err_thread.start()
        proc.wait()
        err_thread.join(timeout=30)
    finally:
        if proc is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
    if proc.returncode not in (None, 0):
        raise ToolError("Text overlay failed (exit %s):\n%s" % (proc.returncode, "\n".join(err_tail[-12:])))
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ToolError("Text overlay produced no output.")
    if progress is not None:
        progress(1.0)
    return out_path


# ---------------------------------------------------------------- entry point

def reframe_clip(cmd, src, start, end, out_path, preset="talking_head", fast=False,
                 encoder="libx264", crf=18, progress=None, cancel=None, device=None,
                 ffmpeg_preset=None):
    """Render src[start:end] as a 9:16 MP4 with the original audio kept.

    If *cmd* (an external reframer CLI such as verthor) is given it is invoked
    directly (verthor flag-compatible). Otherwise Sermon-Snip's built-in
    motion-tracked FFmpeg reframer is used -- the verthor alternative that needs
    no CUDA or PyTorch.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)

    if cmd:
        cmd = list(cmd) + [str(src), str(out_path), "--preset", preset,
                           "--start", f"{start:.3f}", "--duration", f"{end - start:.3f}",
                           "--video-encoder", encoder, "--crf", str(crf)]
        if fast:
            cmd.append("--fast")
        if device == "cuda":
            cmd += ["--device", "0"]
        elif device == "cpu":
            cmd += ["--device", "cpu"]
        if ffmpeg_preset:
            cmd += ["--preset-ffmpeg", ffmpeg_preset]

        def on_line(line):
            m = _PROGRESS.search(line)
            if m and progress:
                done, total = int(m.group(1)), max(1, int(m.group(2)))
                progress(min(1.0, done / total))

        code, tail = run_cancelable(cmd, cancel=cancel, on_line=on_line)
        if code != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            raise ToolError("reframer failed (exit %s):\n%s" % (code, "\n".join(tail[-12:])))
        return out_path

    return _reframe_builtin(src, start, end, out_path, preset, fast, encoder, crf,
                            progress, cancel, ffmpeg_preset)
