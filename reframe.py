"""9:16 reframing: subject-tracked via an external reframer CLI (verthor / ss-reframe),
the built-in D-FINE subject tracker, or client-side ONNX tracking data.

The built-in reframer (used when no external command is configured) runs a
server-side subject pipeline:

  1. decode the clip once at low res and find cuts (ffmpeg scene-score pre-pass
     plus in-pass thumbnail diffs),
  2. run the D-FINE nano ONNX person detector on a cadence (COCO "person"
     preferred, any confident detection as fallback),
  3. lock onto the main subject and follow it across cuts -- gated
     nearest-to-prediction matching with a grace window, re-acquiring the
     largest person when the subject is lost,
  4. smooth the crop plan (centre x/y + crop width) with a deadband, a One Euro
     filter and critically damped springs with velocity/acceleration clamps
     (cuts get a speed boost, so following the subject into a new shot is a
     fast glide instead of a jump),
  5. pan/zoom a 9:16 window along that plan while piping crops to FFmpeg with
     the original audio copied over. When the subject stands near the frame
     edge the crop narrows (adaptive zoom, capped) so it can still be centred.

It needs only FFmpeg, NumPy and onnxruntime -- no verthor, no CUDA, no PyTorch.
When the D-FINE model/runtime is missing it falls back to the older motion
tracker, so smart reframing works either way.

Client-side tracking (from the browser's D-FINE detector) supplies per-frame
crop centres plus scene changes; this module re-smooths them with the same
filter chain and encodes them into a 9:16 MP4 with the original audio.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from tools import Cancelled, HANDOFF_DIR, NO_WINDOW, ToolError, run_cancelable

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

# Per-preset tuning for the D-FINE subject tracker (see _analyse_subject).
#   detect_fps   how often D-FINE person detection runs during the analysis pass
#   detect_in    D-FINE input size (square, letterboxed); smaller = faster
#   beta         One Euro filter: how much smoothing drops when the subject moves fast
#   min_cutoff   One Euro base cutoff (Hz); lower = smoother / stickier
#   db_ratio     deadband as a fraction of crop width: smaller moves are ignored
#   vmax_ratio   max pan speed as a fraction of source width per second
#   max_zoom     adaptive zoom cap: the crop may narrow to cw/max_zoom so a
#                subject standing near the frame edge can still be centred
_SUBJECT_TRACKING = {
    "talking_head": dict(detect_fps=8.0, detect_in=640, beta=0.020, min_cutoff=1.0, db_ratio=0.030, vmax_ratio=0.55, settle=0.35, max_zoom=1.5),
    "sports":       dict(detect_fps=8.0, detect_in=640, beta=0.100, min_cutoff=1.2, db_ratio=0.020, vmax_ratio=1.20, settle=0.30),
    "pets":         dict(detect_fps=7.0, detect_in=640, beta=0.070, min_cutoff=1.1, db_ratio=0.030, vmax_ratio=0.90, settle=0.35),
    "cars":         dict(detect_fps=7.0, detect_in=640, beta=0.080, min_cutoff=1.1, db_ratio=0.030, vmax_ratio=1.00, settle=0.35),
    "movie":        dict(detect_fps=4.0, detect_in=640, beta=0.015, min_cutoff=0.9, db_ratio=0.060, vmax_ratio=0.40, settle=0.70),
}
_DETECT_MIN_SCORE = 0.25   # minimum softmax score to accept a detection at all
_ACQUIRE_MIN_SCORE = 0.30  # (re-)acquiring a new subject requires at least this score
_LOCK_KEEP_SCORE = 0.55    # a gated match needs at least this score to keep the lock
                           # (blocks hopping onto low-confidence lookalikes in a crowd)
_PERSON_CLASS = 0          # COCO person class
_REACQUIRE_S = 1.0         # how long a locked subject may stay unseen before re-acquiring
_CUT_SCENE = 0.30          # ffmpeg scene score that counts as a cut (pre-pass)
_CUT_THUMB_DIFF = 12.0     # mean abs diff of ~16x16 gray thumbnails that counts as a cut (in-pass)
_CUT_MIN_GAP = 0.40        # minimum seconds between two cuts
_ANALYSIS_W = 640          # decode width of the analysis pass
_ANALYSIS_FPS = 15.0       # decode frame rate of the analysis pass (detection + cut thumbnails)
_ANALYSIS_FPS_FAST = 10.0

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


# ---------------------------------------------------------------- D-FINE subject tracking

_dfine_lock = threading.Lock()
_dfine_state = {"sess": None, "error": None}


def _dfine_model_path():
    p = Path(HANDOFF_DIR) / "models" / "dfine-nano.onnx"
    return p if p.is_file() else None


def _dfine_session():
    """Lazy-load the cached D-FINE nano ONNX detector (one session per process).

    Returns the onnxruntime InferenceSession, or None when the model file or the
    onnxruntime package is missing (the motion tracker is the fallback then).
    """
    with _dfine_lock:
        if _dfine_state["sess"] is not None or _dfine_state["error"]:
            return _dfine_state["sess"]
        path = _dfine_model_path()
        if path is None:
            _dfine_state["error"] = "dfine-nano.onnx not downloaded"
            return None
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, os.cpu_count() or 4)
            so.log_severity_level = 3
            _dfine_state["sess"] = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        except Exception as exc:  # any failure just falls back to motion tracking
            _dfine_state["error"] = str(exc)
        return _dfine_state["sess"]


def _dfine_detect(sess, rgb, fw, fh, in_size):
    """Run D-FINE on an fw x fh RGB uint8 frame (letterboxed to in_size x in_size).

    Returns detections in the frame's own coordinate space:
    [{cx, cy, w, h, score, label}], score = softmax probability over COCO classes.
    Model I/O (verified against onnx-community/dfine-nano-coco-ONNX):
    input "pixel_values" [1,3,H,W] float RGB 0..1; outputs "logits" [1,N,80] (raw
    logits) and "pred_boxes" [1,N,4] (normalized cx, cy, w, h).
    """
    s = min(in_size / fw, in_size / fh)
    sw, sh = max(1, int(fw * s)), max(1, int(fh * s))
    ys = np.arange(sh) * fh // sh
    xs = np.arange(sw) * fw // sw
    small = rgb[np.ix_(ys, xs)]
    canvas = np.zeros((in_size, in_size, 3), dtype=np.uint8)
    ox, oy = (in_size - sw) // 2, (in_size - sh) // 2
    canvas[oy:oy + sh, ox:ox + sw] = small
    inp = np.ascontiguousarray(np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None])
    names = [o.name for o in sess.get_outputs()]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})
    logits = next(a for n, a in zip(names, out) if "logits" in n)[0]
    boxes = next(a for n, a in zip(names, out) if "box" in n)[0]
    l = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(l)
    probs = e / e.sum(axis=1, keepdims=True)
    labels = probs.argmax(axis=1)
    scores = probs.max(axis=1)
    dets = []
    for i in range(probs.shape[0]):
        sc = float(scores[i])
        if sc < _DETECT_MIN_SCORE:
            continue
        cx, cy, w, h = (float(v) for v in boxes[i])
        dets.append({"cx": (cx * in_size - ox) / sw * fw,
                     "cy": (cy * in_size - oy) / sh * fh,
                     "w": w * in_size / sw * fw,
                     "h": h * in_size / sh * fh,
                     "score": sc, "label": int(labels[i])})
    return dets


def _find_cuts(src, start, duration):
    """ffmpeg scene-score pre-pass over [start, start+duration].

    Returns clip-relative cut times (input seeking resets timestamps to 0, so the
    showinfo pts_time values are already relative to *start*), deduplicated.
    """
    vf = f"scale=320:-2,select='gt(scene,{_CUT_SCENE})',showinfo"
    cmd = [FFMPEG, "-v", "info", "-hide_banner",
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
           "-vf", vf, "-an", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False, creationflags=NO_WINDOW)
    except FileNotFoundError:
        return []
    times = []
    for line in proc.stderr.splitlines():
        if "pts_time:" in line:
            m = re.search(r"pts_time:\s*([0-9.]+)", line)
            if m:
                t = float(m.group(1))
                if not times or t - times[-1] > 0.15:
                    times.append(round(t, 3))
    return times


class _OneEuro:
    """1D One Euro filter (Casiez et al., CHI 2012).

    Low-pass whose cutoff rises with input speed: slow jitter is filtered out,
    fast intentional motion passes through with little lag -- exactly what a pan
    path needs to look smooth without feeling sluggish.
    """

    def __init__(self, freq, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.freq = float(freq) or 30.0
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt=None):
        dt = dt or (1.0 / self.freq)
        if self.x_prev is None:
            self.x_prev = float(x)
            return self.x_prev
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx_prev += a_d * (dx - self.dx_prev)
        cutoff = self.min_cutoff + self.beta * abs(self.dx_prev)
        a = self._alpha(cutoff, dt)
        self.x_prev += a * (x - self.x_prev)
        return self.x_prev


def _interp_path(points, n, fps):
    """Resample sparse (t, v0, v1, ...) points to n tuples on the i/fps grid (linear)."""
    if not points:
        return [None] * n
    pts = sorted(points, key=lambda p: p[0])
    j = 0
    out = [None] * n
    for i in range(n):
        t = i / fps
        while j < len(pts) - 2 and pts[j + 1][0] <= t:
            j += 1
        p0 = pts[j]
        p1 = pts[j + 1] if j + 1 < len(pts) else pts[j]
        t0, t1 = p0[0], p1[0]
        if t1 <= t0 or t <= t0:
            out[i] = tuple(p0[1:])
        elif t >= t1:
            out[i] = tuple(p1[1:])
        else:
            f = (t - t0) / (t1 - t0)
            out[i] = tuple(a + (b - a) * f for a, b in zip(p0[1:], p1[1:]))
    return out


def _even(v):
    v = int(round(v))
    return v - (v % 2)


def _target_cw(cx, iw, cw_base, max_zoom):
    """Crop width that lets a subject at *cx* sit exactly in the crop centre.

    The full 9:16 width is kept whenever panning alone can centre the subject;
    near the frame edges the crop narrows (a smooth zoom-in, capped at
    *max_zoom*) so an off-centre speaker can still be centred -- the same
    adaptive-zoom behaviour as CapCut-style auto-reframe.
    """
    d = min(cx, iw - cx)
    cw_t = min(float(cw_base), 2.0 * d)
    cw_min = cw_base / max(1.05, float(max_zoom))
    return max(cw_min, cw_t)


def _smooth_plan(raw, fps, iw, ih, cw_base, cuts, tune):
    """Smooth per-frame (cx, cy, cw) crop plans into a camera-operator-like move.

    Per frame: deadband on the raw targets -> One Euro filter on each axis (kills
    detector jitter) -> critically damped spring toward the target, plus a short
    velocity feedforward on x/y so the subject stays centred while moving. The
    crop width z gets its own slower spring, so adaptive zoom glides instead of
    jumping. A critically damped spring eases in AND out of every move by itself
    (natural ease-in/ease-out, zero overshoot). Acceleration and velocity are
    hard-clamped as a safety net, and every range clamp happens inside the loop
    on the *current* crop size, so neither the frame edge nor a zoom change can
    ever create a visible jump.
    """
    n = len(raw)
    if n == 0:
        return []
    dt = 1.0 / max(1e-3, fps)
    db = tune["db_ratio"] * cw_base
    db_z = 0.02 * cw_base
    vmax = tune["vmax_ratio"] * iw
    amax = 3.0 * iw                       # pan acceleration cap, px/s^2
    zmax = 0.8 * cw_base                  # zoom speed/accel caps, px/s and px/s^2
    settle = float(tune.get("settle", 0.5))
    w0 = 3.0 / max(0.05, settle)          # spring natural frequency (~3 time constants to settle)
    lookahead = 0.30                      # s of target-velocity feedforward
    max_zoom = float(tune.get("max_zoom", 1.5))
    cw_min = cw_base / max(1.05, max_zoom)
    cuts = sorted(cuts or [])
    fx = _OneEuro(fps, min_cutoff=tune["min_cutoff"], beta=tune["beta"])
    fy = _OneEuro(fps, min_cutoff=tune["min_cutoff"], beta=tune["beta"])
    fz = _OneEuro(fps, min_cutoff=0.4, beta=0.010)
    r0 = raw[0]
    if len(r0) < 3:
        r0 = (r0[0], ih / 2.0, float(cw_base))
    cw0 = _even(min(cw_base, max(cw_min, r0[2] or cw_base)))
    ch0 = min(_even(ih), _even(cw0 * 16 / 9))
    x = min(max(float(r0[0]), cw0 / 2.0), iw - cw0 / 2.0)
    y = min(max(float(r0[1]), ch0 / 2.0), ih - ch0 / 2.0)
    z = float(cw0)
    vx = vy = vz = 0.0
    out = [{"cx": x, "cy": y, "cw": cw0, "ch": ch0}]
    prev_raw = (float(r0[0]), float(r0[1]), float(r0[2] or cw_base))
    prev_t = (fx(prev_raw[0], dt), fy(prev_raw[1], dt), fz(prev_raw[2], dt))
    for i in range(1, n):
        t = i * dt
        r = raw[i]
        if len(r) < 3:
            r = (r[0], ih / 2.0, float(cw_base))
        rcx, rcy, rcw = float(r[0]), float(r[1]), float(r[2] or cw_base)
        if abs(rcx - prev_raw[0]) <= db:
            rcx = prev_raw[0]              # deadband: ignore target micro-jitter
        if abs(rcy - prev_raw[1]) <= db:
            rcy = prev_raw[1]
        if abs(rcw - prev_raw[2]) <= db_z:
            rcw = prev_raw[2]
        prev_raw = (rcx, rcy, rcw)
        tx, ty, tz = fx(rcx, dt), fy(rcy, dt), fz(rcw, dt)
        vtx = min(max((tx - prev_t[0]) / dt, -vmax), vmax)   # filtered target velocity
        vty = min(max((ty - prev_t[1]) / dt, -vmax), vmax)
        prev_t = (tx, ty, tz)
        boost = 1.6 if any(abs(t - c) <= 0.8 for c in cuts) else 1.0  # livelier right after a cut
        w = w0 * boost
        wz = w0 * 0.7 * boost
        cw_now = out[-1]["cw"]
        ch_now = out[-1]["ch"]
        pred_x = min(max(tx + vtx * lookahead, cw_now / 2.0), iw - cw_now / 2.0)
        pred_y = min(max(ty + vty * 0.10, ch_now / 2.0), ih - ch_now / 2.0)
        ax = -w * w * (x - pred_x) - 2.0 * w * vx
        ay = -w * w * (y - pred_y) - 2.0 * w * vy
        az = -wz * wz * (z - tz) - 2.0 * wz * vz
        if abs(ax) > amax:
            ax = math.copysign(amax, ax)
        if abs(ay) > amax:
            ay = math.copysign(amax, ay)
        if abs(az) > zmax:
            az = math.copysign(zmax, az)
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        if abs(vx) > vmax:
            vx = math.copysign(vmax, vx)
        if abs(vy) > vmax:
            vy = math.copysign(vmax, vy)
        if abs(vz) > zmax:
            vz = math.copysign(zmax, vz)
        x += vx * dt
        y += vy * dt
        z += vz * dt
        z = min(float(cw_base), max(cw_min, z))
        cw_f = _even(z)
        ch_f = min(_even(ih), _even(cw_f * 16 / 9))
        if x <= cw_f / 2.0:
            x, vx = cw_f / 2.0, max(vx, 0.0)      # stop at the edge, don't push through it
        elif x >= iw - cw_f / 2.0:
            x, vx = iw - cw_f / 2.0, min(vx, 0.0)
        if y <= ch_f / 2.0:
            y, vy = ch_f / 2.0, max(vy, 0.0)
        elif y >= ih - ch_f / 2.0:
            y, vy = ih - ch_f / 2.0, min(vy, 0.0)
        out.append({"cx": x, "cy": y, "cw": cw_f, "ch": ch_f})
    return out


def _smooth_path(raw, fps, iw, cw, cuts, tune):
    """Back-compat wrapper: smooth only the crop-centre x (see _smooth_plan)."""
    ih = int(round(cw * 16 / 9))
    plan = _smooth_plan([(v,) for v in raw], fps, iw, ih, cw, cuts, tune)
    return [p["cx"] for p in plan]


def _scale_axis(img, axis, n_out):
    """Bilinear 1-D resize along *axis* of an HxWx3 array (returns float32)."""
    n_in = img.shape[axis]
    if n_in == n_out:
        return img.astype(np.float32, copy=False)
    pos = (np.arange(n_out, dtype=np.float32) + 0.5) * (n_in / float(n_out)) - 0.5
    pos = np.clip(pos, 0.0, n_in - 1.0)
    i0 = pos.astype(np.int32)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w = (pos - i0).astype(np.float32)
    a = img.astype(np.float32, copy=False)
    if axis == 1:
        return a[:, i0, :] * (1.0 - w)[None, :, None] + a[:, i1, :] * w[None, :, None]
    return a[i0, :, :] * (1.0 - w)[:, None, None] + a[i1, :, :] * w[:, None, None]


def _resize_bilinear(img, ow, oh):
    """Resize an HxWx3 uint8 image to (oh, ow) with bilinear interpolation."""
    return np.ascontiguousarray(_scale_axis(_scale_axis(img, 1, ow), 0, oh).astype(np.uint8))


def _crop_frame(frame, p, iw, ih, base_cw, base_ch):
    """Crop *frame* at plan entry *p*; zoomed crops are rescaled to the base size
    so the FFmpeg pipe always receives base_cw x base_ch frames."""
    cw_f, ch_f = int(p["cw"]), int(p["ch"])
    x0 = int(round(p["cx"] - cw_f / 2.0))
    x0 = max(0, min(x0, iw - cw_f))
    y0 = int(round(p["cy"] - ch_f / 2.0))
    y0 = max(0, min(y0, ih - ch_f))
    crop = frame[y0:y0 + ch_f, x0:x0 + cw_f, :]
    if cw_f == base_cw and ch_f == base_ch:
        return np.ascontiguousarray(crop)
    return _resize_bilinear(crop, base_cw, base_ch)


def _nms(dets, iou=0.5):
    """Non-maximum suppression: drop duplicate boxes for the same person."""
    keep = []
    for d in sorted(dets, key=lambda d: d["score"], reverse=True):
        x1, y1 = d["cx"] - d["w"] / 2.0, d["cy"] - d["h"] / 2.0
        x2, y2 = d["cx"] + d["w"] / 2.0, d["cy"] + d["h"] / 2.0
        dup = False
        for k in keep:
            kx1, ky1 = k["cx"] - k["w"] / 2.0, k["cy"] - k["h"] / 2.0
            kx2, ky2 = k["cx"] + k["w"] / 2.0, k["cy"] + k["h"] / 2.0
            inter = max(0.0, min(x2, kx2) - max(x1, kx1)) * max(0.0, min(y2, ky2) - max(y1, ky1))
            union = d["w"] * d["h"] + k["w"] * k["h"] - inter
            if union > 0.0 and inter / union > iou:
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep


def _analyse_subject(src, start, duration, iw, ih, fps, cw, preset, fast, cancel, progress):
    """Analysis pass of the built-in subject reframer.

    Decodes the clip once at low res, finds cuts (ffmpeg scene pre-pass + in-pass
    thumbnail diffs), runs D-FINE person detection on a cadence, locks onto the
    main subject and follows it across cuts (gated nearest-match that only
    keeps confident matches, with a grace window; re-acquire as the largest
    person when lost), then smooths the crop plan (centre x/y + width). Returns
    (plan, meta) with plan = per-frame {"cx", "cy", "cw", "ch"} in full-res px,
    or None when the D-FINE model/runtime is unavailable.
    """
    sess = _dfine_session()
    if sess is None:
        return None
    tune = dict(_SUBJECT_TRACKING.get(preset) or _SUBJECT_TRACKING["talking_head"])
    afps = min(fps, _ANALYSIS_FPS_FAST if fast else _ANALYSIS_FPS)
    if fast:
        tune = dict(tune, detect_in=416)
    detect_every = max(1, int(round(afps / max(0.5, tune["detect_fps"]))))
    detect_in = int(tune["detect_in"])
    max_zoom = float(tune.get("max_zoom", 1.5))
    ah = int(round(_ANALYSIS_W * ih / iw))
    ah -= ah % 2
    if ah < 2:
        ah = 2
    frame_size = _ANALYSIS_W * ah * 3

    cuts = list(_find_cuts(src, start, duration))
    if cancel is not None and cancel.is_set():
        raise Cancelled()

    cmd = [FFMPEG, "-v", "error", "-hide_banner",
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
           "-vf", f"fps={afps:.3f},scale={_ANALYSIS_W}:{ah},format=rgb24",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=NO_WINDOW)
    thumb_prev = None
    last_cut_t = -10.0
    diff_base = _CUT_THUMB_DIFF          # EMA baseline: a cut must also stand out from recent motion
    lock = None            # locked subject box {cx, cy, w, h, score}
    lock_vel = 0.0         # estimated subject speed, px/s (full res)
    last_match_t = None
    last_detect_t = None
    last_seen = [None]     # last x where the subject was seen (proximity tiebreak on re-acquire)
    targets = []           # sparse (t, cx, cy, cw) targets in full-res px
    dbg = [] if os.environ.get("REFRAME_DEBUG") else None
    index = 0
    total = max(1, int(round(duration * afps)))
    step_y = max(1, ah // 16)
    step_x = max(1, _ANALYSIS_W // 16)
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            index += 1
            t = (index - 1) / afps
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(ah, _ANALYSIS_W, 3)
            # in-pass cut check on a ~16x16 gray thumbnail
            g = frame[::step_y, ::step_x].mean(axis=2)
            if thumb_prev is not None and g.shape == thumb_prev.shape:
                diff = float(np.abs(g.astype(np.int16) - thumb_prev.astype(np.int16)).mean())
                if (diff > _CUT_THUMB_DIFF and diff > 2.5 * diff_base
                        and t - last_cut_t > _CUT_MIN_GAP and t > 0.05):
                    cuts.append(round(t, 3))
                    last_cut_t = t
                diff_base = 0.9 * diff_base + 0.1 * diff
            thumb_prev = g
            # detect on a cadence, and right after a cut (re-acquire in the new shot)
            just_cut = any(abs(t - c) <= 0.6 for c in cuts)
            if just_cut:
                # New shot: do not carry the old lock across the cut -- re-acquire
                # the biggest/most-confident person in the new shot instead.
                lock = None
                last_match_t = None
            if (index - 1) % detect_every == 0 or just_cut:
                dets = _nms(_dfine_detect(sess, frame, _ANALYSIS_W, ah, detect_in))
                sx, sy = iw / _ANALYSIS_W, ih / ah
                for d in dets:
                    d["cx"] *= sx
                    d["cy"] *= sy
                    d["w"] *= sx
                    d["h"] *= sy
                people = [d for d in dets if d["label"] == _PERSON_CLASS]
                cands = people  # only real persons: never lock onto slide text/graphics
                dt_step = max(1e-3, t - last_detect_t) if last_detect_t is not None else 1.0 / afps
                if cands and lock is not None and last_match_t is not None and t - last_match_t <= _REACQUIRE_S:
                    # follow the locked subject: nearest candidate to the predicted position
                    pred = lock["cx"] + lock_vel * (t - last_match_t)
                    gate = max(0.18 * iw, 1.0 * lock["w"])
                    best = None
                    best_d = None
                    for d in cands:
                        dist = abs(d["cx"] - pred)
                        if dist <= gate and (best_d is None or dist < best_d):
                            best, best_d = d, dist
                    if best is not None and best["score"] >= _LOCK_KEEP_SCORE:
                        # confident match: keep following the same person
                        old_cx = lock["cx"]
                        for k in ("cx", "cy", "w", "h"):
                            lock[k] = 0.6 * best[k] + 0.4 * lock[k]
                        lock["score"] = 0.5 * best["score"] + 0.5 * lock.get("score", best["score"])
                        lock_vel = 0.6 * ((lock["cx"] - old_cx) / dt_step) + 0.4 * lock_vel
                        last_match_t = t
                        last_seen[0] = lock["cx"]
                        if dbg is not None:
                            dbg.append((round(t, 2), "keep", round(lock["cx"]), round(best["score"], 2)))
                        targets.append((t, lock["cx"], lock["cy"],
                                        _target_cw(lock["cx"], iw, cw, max_zoom)))
                    else:
                        # weak or no in-gate match: a much stronger detection elsewhere
                        # (e.g. the speaker stepping into frame) takes over the lock
                        ov = None
                        for d in cands:
                            if d["score"] >= 0.70 and (ov is None or d["score"] > ov["score"]):
                                ov = d
                        if ov is not None and (best is None or ov["score"] >= best["score"] + 0.10):
                            lock = dict(ov)
                            lock_vel = 0.0
                            last_match_t = t
                            last_seen[0] = lock["cx"]
                            if dbg is not None:
                                dbg.append((round(t, 2), "override", round(lock["cx"]), round(ov["score"], 2)))
                            targets.append((t, lock["cx"], lock["cy"],
                                            _target_cw(lock["cx"], iw, cw, max_zoom)))
                        else:
                            # coast on the last position, but do not refresh the grace
                            # clock so a real subject wins next
                            if dbg is not None:
                                dbg.append((round(t, 2), "coast", round(lock["cx"]),
                                            round(best["score"], 2) if best else -1.0))
                            targets.append((t, lock["cx"], lock.get("cy", ih / 2.0),
                                            _target_cw(lock["cx"], iw, cw, max_zoom)))
                elif cands and any(d["score"] >= _ACQUIRE_MIN_SCORE for d in cands):
                    # (re-)acquire: prefer a confident person; rank by score*size with
                    # centrality + proximity-to-last-seen tiebreaks so we stay on the
                    # same person instead of hopping to a lookalike in the crowd
                    strong = [d for d in cands if d["score"] >= _ACQUIRE_MIN_SCORE]
                    def rank(d):
                        area = (d["w"] * d["h"]) / float(iw * ih)
                        central = 1.0 - abs(d["cx"] - iw / 2.0) / (iw / 2.0)
                        prox = 0.0
                        if last_seen[0] is not None:
                            prox = 1.0 - min(1.0, abs(d["cx"] - last_seen[0]) / (0.6 * iw))
                        return d["score"] * (max(area, 1e-4) ** 0.5) + 0.03 * central + 0.25 * prox
                    best = max(strong, key=rank)
                    if dbg is not None:
                        dbg.append((round(t, 2), "acquire", round(best["cx"]), round(best["score"], 2)))
                    lock = dict(best)
                    lock_vel = 0.0
                    last_match_t = t
                    last_seen[0] = lock["cx"]
                    targets.append((t, lock["cx"], lock["cy"],
                                    _target_cw(lock["cx"], iw, cw, max_zoom)))
                else:
                    if lock is not None and last_match_t is not None and t - last_match_t <= _REACQUIRE_S:
                        if dbg is not None:
                            dbg.append((round(t, 2), "hold", round(lock["cx"]), -1.0))
                        targets.append((t, lock["cx"], lock.get("cy", ih / 2.0),
                                        _target_cw(lock["cx"], iw, cw, max_zoom)))   # hold
                    else:
                        lock = None
                        if dbg is not None:
                            dbg.append((round(t, 2), "drift", iw // 2, -1.0))
                        targets.append((t, iw / 2.0, ih / 2.0, float(cw)))  # drift to centre
                last_detect_t = t
            if progress is not None and index % 10 == 0:
                progress(min(1.0, index / total) * 0.5)
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    if cancel is not None and cancel.is_set():
        raise Cancelled()

    merged = []
    for c in sorted(set(round(c, 3) for c in cuts)):
        if not merged or c - merged[-1] > _CUT_MIN_GAP:
            merged.append(c)
    cuts = merged

    n = max(1, int(round(duration * fps)))
    raw_path = _interp_path(targets, n, fps)
    raw_path = [(iw / 2.0, ih / 2.0, float(cw)) if v is None else v for v in raw_path]
    plan = _smooth_plan(raw_path, fps, iw, ih, cw, cuts, tune)
    centres = [p["cx"] for p in plan]
    # centering quality: mean |smoothed centre - subject centre| at detection times
    errs = [abs(centres[min(n - 1, int(round(t * fps)))] - tgt[1]) for tgt in targets]
    steady = [e for tgt, e in zip(targets, errs) if all(abs(tgt[0] - c) > 1.0 for c in cuts)]
    meta = {"method": "dfine-subject", "cuts": cuts, "detections": len(targets),
            "track_err": round(float(sum(errs) / max(1, len(errs))), 1),
            "track_err_steady": round(float(sum(steady) / max(1, len(steady))), 1) if steady else None}
    if dbg is not None:
        meta["debug_trail"] = dbg[:600]
    return plan, meta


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

    # Primary: D-FINE subject tracking (cut-aware lock-on + smoothed pan/zoom plan).
    plan, meta = None, {"method": "motion", "cuts": []}
    analysed = _analyse_subject(src, start, duration, iw, ih, fps, cw, preset, fast,
                                cancel, lambda f: progress(f * 0.5) if progress else None)
    if analysed is not None:
        plan, meta = analysed
    if plan is None:
        # Fallback: motion-centroid tracker (no ONNX model/runtime available).
        alpha, deadzone_lores = _TRACKING.get(preset, _TRACKING["talking_head"])
        if fast:
            deadzone_lores *= 0.5
        # scale deadzone from low-res canvas to full resolution
        deadzone = deadzone_lores * (iw / _LORES_W)
        lores_w = _LORES_W_FAST if fast else _LORES_W
        centres = _track(src, iw, start, duration, lores_w, alpha, deadzone, cancel,
                         lambda f: progress(f * 0.5) if progress else None)
        plan = [{"cx": float(c), "cy": float(y0 + ch // 2), "cw": cw, "ch": ch}
                for c in centres]

    # Client-visible tracking data for the overlay (crop window + centre per frame).
    fps_f = float(fps) or 1.0
    tracking_data = {
        "frames": [{"t": round(i / fps_f, 3), "cx": round(float(p["cx"]), 2),
                    "cy": round(float(p["cy"]), 2), "cw": int(p["cw"]), "ch": int(p["ch"])}
                   for i, p in enumerate(plan)],
        "iw": iw, "ih": ih, "cw": cw, "ch": ch,
        "method": meta.get("method", "motion"),
        "cuts": meta.get("cuts", []),
        "detections": meta.get("detections", 0),
        "track_err": meta.get("track_err"),
        "track_err_steady": meta.get("track_err_steady"),
    }

    total = len(plan) or nb_frames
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
                p = plan[min(index - 1, len(plan) - 1)] if plan else None
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(ih, iw, 3)
                crop = _crop_frame(frame, p or {"cx": iw / 2.0, "cy": y0 + ch // 2,
                                                "cw": cw, "ch": ch}, iw, ih, cw, ch)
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
                          ffmpeg_preset="veryfast", encoder="libx264",
                          progress=None, cancel=None):
    """Encode src[start:end] as a 9:16 MP4 using client-supplied per-frame crop
    data. *tracking* is a dict with {frames: [{t, cx, cy, cw?, ch?}], iw, ih, cw, ch}
    where t is seconds into the clip and cx/cy are full-resolution crop centres
    (per-frame cw/ch, when present, drive the adaptive zoom).

    The encoding pipeline mirrors _reframe_builtin: the source is decoded to
    rawvideo, each frame is cropped at the interpolated/smoothed plan in numpy
    (zoomed crops are rescaled to the base size), and the cropped frames are
    piped to FFmpeg with the original audio copied over.
    """
    src = Path(src)
    out_path = Path(out_path)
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

    # Sort tracking frames by time for interpolation.
    frames_sorted = sorted(frames, key=lambda f: f["t"])

    def _centre_at(t, key="cx", default=None):
        """Interpolate a tracking value (cx/cy/cw) at clip-relative time t (seconds)."""
        if default is None:
            default = iw / 2.0 if key == "cx" else (ih / 2.0 if key == "cy" else cw)
        if not frames_sorted:
            return float(default)
        if t <= frames_sorted[0]["t"]:
            return float(frames_sorted[0].get(key, default))
        if t >= frames_sorted[-1]["t"]:
            return float(frames_sorted[-1].get(key, default))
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
        v0 = float(f0.get(key, default))
        if span <= 0:
            return v0
        v1 = float(f1.get(key, default))
        frac = (t - f0["t"]) / span
        return v0 + (v1 - v0) * frac

    total = max(1, int(round(duration * fps)))
    x264_preset = ffmpeg_preset or "veryfast"

    # Resample the client's sparse tracking to one plan per source frame, then
    # smooth the pan/zoom plan (deadband + One Euro + damped springs) so the crop
    # glides instead of jumping; client-reported scene changes get a speed boost.
    # Missing per-frame crop widths are derived from cx (adaptive edge zoom).
    _tune = dict(_SUBJECT_TRACKING.get("talking_head"))
    max_zoom = float(_tune.get("max_zoom", 1.5))
    scuts = [float(c) for c in (tracking.get("sceneChanges") or [])]
    has_cw = any("cw" in f for f in frames_sorted)
    raw_plan = []
    for i in range(total):
        t = i / max(1, fps)
        cx = _centre_at(t, "cx", iw / 2.0)
        cy = _centre_at(t, "cy", ih / 2.0)
        cwf = _centre_at(t, "cw", cw) if has_cw else _target_cw(cx, iw, cw, max_zoom)
        raw_plan.append((cx, cy, float(cwf)))
    plan = _smooth_plan(raw_plan, fps, iw, ih, cw, scuts, _tune)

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
                p = plan[min(index - 1, len(plan) - 1)] if plan else None
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(ih, iw, 3)
                crop = _crop_frame(frame, p or {"cx": iw / 2.0, "cy": y0 + ch // 2,
                                                "cw": cw, "ch": ch}, iw, ih, cw, ch)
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
