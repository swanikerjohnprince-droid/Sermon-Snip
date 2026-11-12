/* Client-side subject tracking for Sermon-Snip reframing.
 *
 * Uses ONNX Runtime Web with the D-FINE nano object detection model to track
 * a subject (preferably a person) through a video. Produces per-frame crop
 * centre coordinates that the server uses to FFmpeg-encode a reframed clip.
 *
 * Tracking behaviour mirrors Versely's auto-reframe:
 *   - Detection runs at a low frame rate (2-4 fps)
 *   - Person (COCO class 0) is preferred; any confident detection is a fallback
 *   - A centre deadband keeps the crop still for steady shots
 *   - When the subject leaves the deadband the crop glides toward them
 *   - The crop never leaves the source frame
 *
 * The tracking data is sent to the Sermon-Snip server (POST /api/tracking/save)
 * which stores it and returns a tracking id.  The reframe API then uses that id
 * to encode the clip with the tracked crop window.
 */

"use strict";

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.0/dist/ort.min.js";
const TRACKING_FPS = 4;          // detection frame rate
const DEADBAND_RATIO = 0.25;     // deadband is 25% of crop width/height
const SMOOTH_ALPHA = 0.35;       // EMA smoothing for crop centre movement
const MAX_CLASS_SCORE = 0.30;    // minimum confidence to accept a detection
const PERSON_CLASS = 0;          // COCO person class
const SCENE_THRESHOLD = 0.35;    // normalized frame-diff threshold for scene change
const THUMBNAIL_SIZE = 16;       // thumbnail size for scene-change comparison
const TEXT_EDGE_THRESHOLD = 0.12;    // edge density threshold for text frame detection
const TEXT_CONTRAST_THRESHOLD = 0.5; // contrast threshold for text frame detection
const TEXT_MIN_DURATION = 1.5;       // minimum seconds for a text segment

let ort = null;                  // ONNX Runtime Web (set once loaded)
let session = null;              // inference session
let modelReady = false;
let modelError = null;

// ------------------------------------------------------------------ model loading

async function loadOrt() {
  if (ort) return ort;
  const script = document.createElement("script");
  script.src = ORT_CDN;
  document.head.appendChild(script);
  await new Promise((res, rej) => { script.onload = res; script.onerror = rej; });
  ort = window.onnxruntime || window.ort;
  if (!ort) throw new Error("ONNX Runtime Web failed to load");
  return ort;
}

async function loadModel(token) {
  if (modelReady) return session;
  if (modelError) throw new Error(modelError);

  await loadOrt();
  const modelUrl = `/models/dfine-nano.onnx?t=${encodeURIComponent(token)}`;
  try {
    session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["webgl", "wasm", "cpu"] });
    modelReady = true;
    return session;
  } catch (e) {
    modelError = e.message;
    throw new Error(`D-FINE model failed to load: ${e.message}`);
  }
}

// ------------------------------------------------------------------ inference helpers

function _parseDetections(outputs, inputW, inputH) {
  /* Parse raw ONNX outputs into a list of {cx, cy, score, label} in source coords. */
  const detections = [];
  const keys = Object.keys(outputs);

  if (typeof console !== "undefined" && console.log) {
    console.log("[onnx-tracker] model outputs:", keys.map(k => `${k}: [${(outputs[k] && outputs[k].dims) || "?"}]`));
  }

  // Case 1: a single fused tensor [1, N, 6+] -> [x1, y1, x2, y2, score, label]
  for (const k of keys) {
    const t = outputs[k];
    if (!t || !(t.data instanceof Float32Array)) continue;
    const dims = t.dims || [];
    if (dims.length === 3 && dims[2] >= 6) {
      const data = t.data;
      const N = dims[1];
      const stride = dims[2];
      for (let i = 0; i < N; i++) {
        const off = i * stride;
        const score = data[off + 4];
        if (score < MAX_CLASS_SCORE) continue;
        detections.push({
          cx: ((data[off] + data[off + 2]) / 2) * inputW,
          cy: ((data[off + 1] + data[off + 3]) / 2) * inputH,
          score,
          label: data[off + 5],
        });
      }
      console.log(`[onnx-tracker] Case 1 (fused): ${detections.length} detections`);
      return detections;
    }
  }

  // Case 2: separate outputs for boxes / scores / labels
  let boxes = null, scores = null, labels = null;
  for (const k of keys) {
    const t = outputs[k];
    if (!t || !(t.data instanceof Float32Array)) continue;
    const dims = t.dims || [];
    const lowerK = String(k).toLowerCase();
    const isScoreName = /score|conf|prob/.test(lowerK);
    const isLabelName = /label|class/.test(lowerK);
    const isBoxName = /box/.test(lowerK);

    if (dims.length === 3 && dims[2] === 4 && (!boxes || isBoxName)) {
      boxes = t.data;
    } else if ((dims.length === 2 && dims[1] === 1) || dims.length === 1 || (dims.length === 2 && dims[0] === 1 && dims[1] > 1)) {
      // scores: [N], [N,1], [1,N] — prefer name match, else first unassigned
      if (!scores || isScoreName) scores = t.data;
    } else if (dims.length === 2 && dims[1] === 1 || dims.length === 1 || (dims.length === 2 && dims[0] === 1 && dims[1] > 1)) {
      // labels: [N], [N,1], [1,N] — prefer name match, else first unassigned
      if (!labels || isLabelName) labels = t.data;
    } else if (dims.length === 3 && dims[0] === 1 && dims[2] > 1 && dims[2] !== 4 && !scores) {
      // [1, N, C] class probabilities — take max over classes, argmax for labels
      const data = t.data;
      const N = dims[1], C = dims[2];
      scores = new Float32Array(N);
      labels = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        let maxScore = -Infinity, maxLabel = 0;
        for (let c = 0; c < C; c++) {
          const v = data[i * C + c];
          if (v > maxScore) { maxScore = v; maxLabel = c; }
        }
        scores[i] = maxScore;
        labels[i] = maxLabel;
      }
    }
  }

  if (boxes && scores) {
    const N = scores.length;
    const stride = boxes.length / N;
    for (let i = 0; i < N; i++) {
      const off = i * stride;
      const score = scores[i];
      if (score < MAX_CLASS_SCORE) continue;
      detections.push({
        cx: ((boxes[off] + boxes[off + 2]) / 2) * inputW,
        cy: ((boxes[off + 1] + boxes[off + 3]) / 2) * inputH,
        score,
        label: labels ? labels[i] : -1,
      });
    }
  }
  console.log(`[onnx-tracker] Case 2 (separate): ${detections.length} detections`);
  return detections;
}

function _pickSubject(detections, prevCx, prevCy, iw, ih) {
  /* Choose the subject detection: person preferred, then nearest previous centre. */
  if (detections.length === 0) return null;

  const people = detections.filter((d) => d.label === PERSON_CLASS);
  const candidates = people.length ? people : detections;

  if (prevCx == null) {
    candidates.sort((a, b) => {
      const ad = Math.abs(a.cx - iw / 2), bd = Math.abs(b.cx - iw / 2);
      return ad - bd || b.score - a.score;
    });
    return candidates[0];
  }

  candidates.sort((a, b) => {
    const ad = Math.hypot(a.cx - prevCx, a.cy - prevCy);
    const bd = Math.hypot(b.cx - prevCx, b.cy - prevCy);
    return ad - bd;
  });
  return candidates[0];
}

// ------------------------------------------------------------------ tracking session

class Tracker {
  constructor(iw, ih, cw, ch, preset = "talking_head") {
    this.iw = iw; this.ih = ih;           // source dimensions
    this.cw = cw; this.ch = ch;           // crop dimensions
    this.cx = iw / 2; this.cy = ih / 2;   // current crop centre
    const tuning = {
      talking_head: { alpha: 0.25, dbRatio: 0.25 },
      sports:       { alpha: 0.60, dbRatio: 0.15 },
      pets:         { alpha: 0.45, dbRatio: 0.20 },
      cars:         { alpha: 0.50, dbRatio: 0.15 },
      movie:        { alpha: 0.20, dbRatio: 0.30 },
    };
    const t = tuning[preset] || tuning.talking_head;
    this.alpha = t.alpha;
    this.deadband = { x: cw * t.dbRatio, y: ch * t.dbRatio };
    this.frames = [];   // output: {t, cx, cy}
    this._lastDetectT = -1;
  }

  async step(now, detect) {
    const detectDue = this._lastDetectT < 0 || now - this._lastDetectT >= 1.0 / TRACKING_FPS;
    let target = null;
    if (detectDue) {
      target = await detect();
      this._lastDetectT = now;
    }

    if (target) {
      const dx = Math.abs(target.cx - this.cx);
      const dy = Math.abs(target.cy - this.cy);
      if (dx <= this.deadband.x && dy <= this.deadband.y) {
        // weak centre-seeking pull
        this.cx += (this.iw / 2 - this.cx) * 0.02;
        this.cy += (this.ih / 2 - this.cy) * 0.02;
      } else {
        this.cx = this.alpha * target.cx + (1 - this.alpha) * this.cx;
        this.cy = this.alpha * target.cy + (1 - this.alpha) * this.cy;
      }
    } else {
      this.cx += (this.iw / 2 - this.cx) * 0.02;
      this.cy += (this.ih / 2 - this.cy) * 0.02;
    }

    const halfW = this.cw / 2, halfH = this.ch / 2;
    this.cx = Math.min(Math.max(this.cx, halfW), this.iw - halfW);
    this.cy = Math.min(Math.max(this.cy, halfH), this.ih - halfH);

    this.frames.push({ t: now, cx: this.cx, cy: this.cy });
    return { cx: this.cx, cy: this.cy };
  }

  export() {
    return { frames: this.frames, iw: this.iw, ih: this.ih, cw: this.cw, ch: this.ch };
  }
}

// ------------------------------------------------------------------ public API

const onnxTracker = {
  modelReady() { return modelReady; },
  modelError() { return modelError; },
  async load(token) {
    await loadModel(token);
    return modelReady;
  },
  /* Track a video element from start to end (seconds). Returns tracking data. */
  async track(video, start, end, preset, onProgress) {
    if (!session) throw new Error("D-FINE model not loaded");

    const iw = video.videoWidth || 1920;
    const ih = video.videoHeight || 1080;

    // 9:16 crop: full height, width = height * 9/16
    let cw = Math.min(iw, Math.round(ih * 9 / 16));
    cw -= cw % 2;
    let ch = (cw * 16 / 9);
    ch -= ch % 2;
    if (ch > ih) {
      ch = ih - (ih % 2);
      cw = (ch * 9 / 16);
      cw -= cw % 2;
    }
    cw = Math.min(cw, iw - (iw % 2));

    const tracker = new Tracker(iw, ih, cw, ch, preset);

    const canvas = document.createElement("canvas");
    canvas.width = 640; canvas.height = 640;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    const inputTensor = new ort.Tensor("float32", new Float32Array(1 * 3 * 640 * 640), [1, 3, 640, 640]);

    function computeThumbnail(imgData) {
      const size = THUMBNAIL_SIZE;
      const step = 640 / size;
      const gray = new Float32Array(size * size);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const sx = Math.floor(x * step);
          const sy = Math.floor(y * step);
          const i = (sy * 640 + sx) * 4;
          gray[y * size + x] = (imgData.data[i] + imgData.data[i + 1] + imgData.data[i + 2]) / (3 * 255);
        }
      }
      return gray;
    }

    function thumbnailDiff(a, b) {
      let diff = 0;
      for (let i = 0; i < a.length; i++) diff += Math.abs(a[i] - b[i]);
      return diff / a.length;
    }

    function isTextFrame(imgData) {
      const data = imgData.data;
      const width = 640;
      const height = 640;
      const step = 8;
      let edgeCount = 0;
      let totalPixels = 0;
      let minB = 255, maxB = 0;

      for (let y = 0; y < height; y += step) {
        for (let x = 0; x < width; x += step) {
          const i = (y * width + x) * 4;
          const b = (data[i] + data[i+1] + data[i+2]) / 3;
          minB = Math.min(minB, b);
          maxB = Math.max(maxB, b);

          if (x < width - step) {
            const i2 = (y * width + (x + step)) * 4;
            const b2 = (data[i2] + data[i2+1] + data[i2+2]) / 3;
            if (Math.abs(b - b2) > 35) edgeCount++;
          }
          totalPixels++;
        }
      }

      const edgeDensity = edgeCount / totalPixels;
      const contrast = (maxB - minB) / 255;
      return edgeDensity > TEXT_EDGE_THRESHOLD && contrast > TEXT_CONTRAST_THRESHOLD;
    }

    const detect = async () => {
      ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 640, 640);
      const scale = Math.min(640 / iw, 640 / ih);
      const sw = iw * scale, sh = ih * scale;
      ctx.drawImage(video, (640 - sw) / 2, (640 - sh) / 2, sw, sh);

      const imgData = ctx.getImageData(0, 0, 640, 640);

      // Scene change detection via frame differencing
      const thumb = computeThumbnail(imgData);
      if (prevThumbnail) {
        const diff = thumbnailDiff(prevThumbnail, thumb);
        if (diff > SCENE_THRESHOLD) {
          const ct = video.currentTime;
          sceneChanges.push(ct);
          tracker.cx = iw / 2;
          tracker.cy = ih / 2;
          console.log(`[onnx-tracker] scene change at ${ct.toFixed(2)}s (diff=${diff.toFixed(3)})`);
        }
      }
      prevThumbnail = thumb;

      // Text / scripture slide detection
      const isText = isTextFrame(imgData);
      const ct = video.currentTime;
      if (isText && textSegmentStart === null) {
        textSegmentStart = ct;
      } else if (!isText && textSegmentStart !== null) {
        if (ct - textSegmentStart >= TEXT_MIN_DURATION) {
          textSegments.push({ start: textSegmentStart, end: ct });
        }
        textSegmentStart = null;
      }

      const data = inputTensor.data;
      for (let i = 0; i < 640 * 640; i++) {
        data[i] = imgData.data[i * 4] / 255;
        data[640 * 640 + i] = imgData.data[i * 4 + 1] / 255;
        data[2 * 640 * 640 + i] = imgData.data[i * 4 + 2] / 255;
      }

      const outputs = await session.run({ images: inputTensor });
      const detections = _parseDetections(outputs, 640, 640);
      const people = detections.filter((d) => d.label === PERSON_CLASS);
      if (detections.length) framesWithAny++;
      if (people.length) framesWithPerson++;
      console.log(`[onnx-tracker] detect: ${detections.length} total, ${people.length} people, best score: ${detections.length ? Math.max(...detections.map(d => d.score)).toFixed(3) : "none"}`);

      // Map detection coords from 640x640 letterbox back to source coords.
      // d.cx/d.cy are already in 0-640 pixel space (from _parseDetections with inputW=inputH=640).
      const s = Math.min(640 / iw, 640 / ih);
      const sw2 = iw * s, sh2 = ih * s;
      const ox = (640 - sw2) / 2, oy = (640 - sh2) / 2;
      return detections.map((d) => ({
        cx: ((d.cx - ox) / sw2) * iw,
        cy: ((d.cy - oy) / sh2) * ih,
        score: d.score,
        label: d.label,
      }));
    };

    console.log(`[onnx-tracker] track: ${start}s→${end}s (${duration.toFixed(1)}s), crop ${cw}x${ch} of ${iw}x${ih}`);
    video.currentTime = start;
    await new Promise((res) => { video.onseeked = res; video.onerror = res; });

    const frameInterval = 1.0 / 30;
    let t = 0;
    const duration = end - start;
    let framesWithPerson = 0, framesWithAny = 0;
    let prevThumbnail = null;
    const sceneChanges = [];
    let textSegmentStart = null;
    const textSegments = [];

    while (t <= duration) {
      video.currentTime = start + t;
      await new Promise((res) => { video.onseeked = res; video.onerror = res; });
      await new Promise((res) => setTimeout(res, 0));

      await tracker.step(t, detect);
      if (onProgress) onProgress(t / duration);
      t += frameInterval;
    }

    video.currentTime = start;
    const data = tracker.export();
    data.sceneChanges = sceneChanges;
    if (textSegmentStart !== null) {
      textSegments.push({ start: textSegmentStart, end: duration });
    }
    data.textSegments = textSegments;
    console.log(`[onnx-tracker] track done: ${data.frames.length} frames, ${framesWithPerson} with person, ${framesWithAny} with any detection, ${sceneChanges.length} scene changes, ${textSegments.length} text segments`);
    return data;
  },

  /* Send tracking data to the server. Returns { tracking_id }. */
  async save(token, clipId, tracking) {
    const r = await fetch(`/api/tracking/save?t=${encodeURIComponent(token)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Token": token },
      body: JSON.stringify({ clip_id: clipId, tracking }),
    });
    const j = await r.json();
    if (j.ok === false) throw new Error(j.error || "tracking save failed");
    return j;
  },

  /* Debug info for diagnosing tracking issues. */
  getDebugInfo() {
    return {
      modelReady, modelError, ortLoaded: !!ort,
    };
  },
};

window.onnxTracker = onnxTracker;
