"""Optional: let NVIDIA's Nemotron re-judge the shortlisted moments.

Parallel to gemini_rank.py: Sermon-Snip's own scoring shortlists candidates, and a
language model scores, titles and explains them; the two scores are blended.

Privacy: this sends shortlisted transcript text (not audio or video) to NVIDIA's
Nemotron API. The feature is off unless you add a key.

Nemotron is accessed through NVIDIA's NIM API (OpenAI-compatible chat completions):
https://integrate.api.nvidia.com/v1/chat/completions
"""
import json
import os
import urllib.error
import urllib.request

DEFAULT_MODEL = "nvidia/nemotron-4-340b-instruct"
ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MAX_WORDS = 170            # per candidate; a 60 s clip is ~150 words

PROMPT = """You are an editor choosing the best short vertical-video clips (TikTok / Reels / Shorts) from a church sermon.

Below are candidate clips, each with an id, its transcript, and a delivery score (a % showing how passionate/loud the delivery was — higher = more energy). Judge each one as a STAND-ALONE clip for someone who has never seen the sermon. Consider: a strong hook in the first sentence; a complete thought with a clear beginning and end; one clear message; emotional or spiritual impact; quotable lines; strong delivery energy; no dependence on earlier context ("as I said before", "turn to page"); no housekeeping (announcements, offering, greetings).

Return JSON: an array with one object per candidate:
  id (integer, copied exactly), score (0-100, be discriminating: use the full range), title (max 8 words, a compelling hook, no hashtags), reason (one short sentence).

Candidates:
"""

SCHEMA = {"type": "object", "properties": {
    "moments": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "integer"}, "score": {"type": "number"}, "title": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["id", "score", "title", "reason"]}},
    "required": ["moments"]}}

SCHEMA_FIND = {"type": "object", "properties": {
    "moments": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "integer"}, "start": {"type": "number"}, "end": {"type": "number"},
        "title": {"type": "string"}, "reason": {"type": "string"}, "score": {"type": "number"}},
        "required": ["id", "start", "end", "title", "reason", "score"]}},
    "required": ["moments"]}}

PROMPT_FIND = """You are an editor choosing the best short vertical-video clips (TikTok / Reels / Shorts) from a church sermon transcript.

Below is the full sermon transcript, every line stamped with its start time in seconds and a delivery score (a % showing how passionate/loud the delivery was at that point — higher = more energy).

Identify the best moments to turn into standalone vertical clips, each roughly {target_seconds} seconds (acceptable range 30-90s). Each moment must:
- Start and end at real transcript points (use the timestamps shown).
- Be a complete, compelling thought that stands alone for someone who has never seen the sermon.
- Have a strong hook in the first sentence, one clear message, emotional or spiritual impact, and strong delivery energy.
- Avoid housekeeping (announcements, greetings, offering, "turn to page B").

Return JSON: an object with a "moments" array; each moment has id (integer starting at 1), start (seconds), end (seconds), title (max 8 words hook), reason (one short sentence), score (0-100).
Prefer complete sentences and about {target_seconds}s each. Do not return overlapping moments. Return at most {max_moments} moments.

Transcript:
"""


class NemotronError(RuntimeError):
    pass


def get_key(config=None):
    return (os.environ.get("NEMOTRON_API_KEY") or (config or {}).get("nemotron_key") or "").strip()


def _call(body, key="", timeout=90):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(ENDPOINT, data=data, method="POST",
                                 headers={"Content-Type": "application/json",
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
            raise NemotronError("Nemotron rejected the API key. Check it in NVIDIA NIM.") from exc
        if exc.code == 429:
            raise NemotronError("Nemotron says the rate limit or free quota is used up. Wait a minute or switch to a paid key.") from exc
        raise NemotronError(f"Nemotron error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NemotronError(f"Could not reach Nemotron: {exc}") from exc


MODELS_ENDPOINT = "https://integrate.api.nvidia.com/v1/models"


def list_models(key):
    """List models available for this NVIDIA NIM API key."""
    req = urllib.request.Request(MODELS_ENDPOINT, method="GET",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        if exc.code in (400, 403) and ("api key" in detail.lower() or "unauthorized" in detail.lower()):
            raise NemotronError("Nemotron rejected the API key. Check it in NVIDIA NIM.") from exc
        if exc.code == 429:
            raise NemotronError("Nemotron says the rate limit or free quota is used up.") from exc
        raise NemotronError(f"Nemotron error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NemotronError(f"Could not reach Nemotron: {exc}") from exc
    models = []
    for item in data.get("data", []) or []:
        if isinstance(item, dict) and item.get("id"):
            models.append(item["id"])
    return models


def test_key(key, model=None):
    """Check that the key works. If model is given, test it with a tiny completion;
    otherwise list all models available for the key. Returns model names."""
    if not key:
        raise NemotronError("Enter a Nemotron API key first.")
    if model:
        body = {"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5}
        _call(body, key, timeout=20)
        return [model]
    return list_models(key)


def _clip_text(text):
    words = text.split()
    return " ".join(words[:MAX_WORDS]) + (" …" if len(words) > MAX_WORDS else "")


def _delivery_energy(moment, energy):
    """Average delivery energy over a moment's time range (0-1)."""
    if not energy:
        return 0.0
    s = max(0, int(moment["start"]))
    e = min(len(energy), int(moment["end"]) + 1)
    vals = [v for v in energy[s:e] if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else 0.0


def rerank(moments, key, model=DEFAULT_MODEL, timeout=120, energy=None):
    """Ask Nemotron to score/title the moments. Returns {id: {'score','title','reason'}}."""
    if not key:
        raise NemotronError("No Nemotron API key set.")
    if not moments:
        return {}
    listing = "\n\n".join(
        f"[id {m['id']}] ({round(m['end'] - m['start'])}s"
        + (f", delivery {_delivery_energy(m, energy) * 100:.0f}%" if energy else "")
        + f")\n{_clip_text(m['text'])}"
        for m in moments
    )
    body = {"model": model,
            "messages": [{"role": "user", "content": PROMPT + listing}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"}}
    data = _call(body, key, timeout)
    try:
        text = data["choices"][0]["message"]["content"]
        rows = json.loads(text)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise NemotronError("Nemotron returned no usable ranking") from exc
    known = {m["id"] for m in moments}
    out = {}
    for row in (rows.get("moments") if isinstance(rows, dict) else rows) or []:
        try:
            mid = int(row["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if mid in known and mid not in out:
            out[mid] = {"score": max(0.0, min(100.0, float(row.get("score", 0)))),
                        "title": str(row.get("title", "")).strip()[:90],
                        "reason": str(row.get("reason", "")).strip()[:220]}
    if not out:
        raise NemotronError("Nemotron's answer did not mention any of the candidate ids.")
    return out


def blend(local_score, ai_score, weight=0.7):
    """Final score: weight on Nemotron's judgement, the rest on the local score."""
    return round(weight * ai_score + (1 - weight) * local_score, 1)


def _build_moment(transcript, start, end, duration, mid, score, title, reason,
                  min_seconds=12.0):
    """Snap [start, end] to whole transcript segments and build a moment dict."""
    start = max(0.0, min(start, duration))
    end = max(0.0, min(end, duration))
    if end <= start:
        return None
    segs = [s for s in transcript if s.get("text")]
    if not segs:
        return None
    i_start = i_end = None
    for i, seg in enumerate(segs):
        if i_start is None and seg["start"] <= start < seg["end"]:
            i_start = i
        if seg["start"] <= end <= seg["end"]:
            i_end = i
            break
    if i_start is None:
        i_start = min(range(len(segs)), key=lambda i: abs(segs[i]["start"] - start))
    if i_end is None or i_end < i_start:
        i_end = i_start
    s0 = segs[i_start]["start"]
    s1 = segs[i_end]["end"]
    while s1 - s0 < min_seconds and i_end + 1 < len(segs):
        i_end += 1
        s1 = segs[i_end]["end"]
    s1 = min(s1, duration)
    length = s1 - s0
    if length < 2.0:
        return None
    text = " ".join(segs[i]["text"].strip() for i in range(i_start, i_end + 1)).strip()
    return {
        "start": round(s0, 2), "end": round(s1, 2), "duration": round(length, 1),
        "score": round(max(0.0, min(100.0, score)), 1), "text": text,
        "title": title, "reason": reason,
        "signals": [], "complete_thought": True,
        "audio_score": 0.0, "peak_score": 0.0,
    }


def find_moments(transcript, duration, key, model=DEFAULT_MODEL,
                 target_seconds=60, max_moments=12, timeout=300, energy=None):
    """Ask Nemotron to identify the best clip moments from the full transcript.

    Returns a list of moment dicts (start/end/text/title/reason/score), sorted
    by score descending, de-duplicated against overlaps. Raises NemotronError on
    any problem (no key, bad answer, nothing usable).
    """
    if not key:
        raise NemotronError("No Nemotron API key set.")
    if not transcript:
        return []
    if duration <= 0:
        duration = float(transcript[-1]["end"]) if transcript else 0.0
    lines = []
    for seg in transcript:
        if not seg.get("text"):
            continue
        t = float(seg["start"])
        if energy:
            idx = min(int(t), len(energy) - 1)
            lines.append(f"[{t:>7.1f}s, delivery {energy[idx] * 100:.0f}%] {seg['text'].strip()}")
        else:
            lines.append(f"[{t:>7.1f}s] {seg['text'].strip()}")
    if not lines:
        return []
    listing = "\n".join(lines)
    prompt = (PROMPT_FIND.format(target_seconds=target_seconds, max_moments=max_moments)
              + "\n\nTranscript:\n" + listing)
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"}}

    last_exc = None
    for attempt in range(2):
        try:
            data = _call(body, key, timeout)
            break
        except NemotronError as exc:
            last_exc = exc
            if "timed out" in str(exc).lower() and attempt == 0:
                continue  # retry once on read timeout
            raise

    try:
        text = data["choices"][0]["message"]["content"]
        rows = json.loads(text)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise NemotronError("Nemotron returned no usable moments") from exc
    if not isinstance(rows, dict) or not isinstance(rows.get("moments"), list):
        raise NemotronError("Nemotron did not return a list of moments.")
    moments = []
    for row in rows["moments"]:
        try:
            start = float(row["start"]); end = float(row["end"])
            score = float(row.get("score", 0))
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        moment = _build_moment(transcript, start, end, duration,
                               len(moments) + 1, score,
                               str(row.get("title", "")).strip()[:90],
                               str(row.get("reason", "")).strip()[:220])
        if moment:
            moments.append(moment)
    if not moments:
        raise NemotronError("Nemotron did not return any usable moments.")
    # De-duplicate overlaps: keep the highest-scoring non-overlapping set.
    moments.sort(key=lambda m: m["score"], reverse=True)
    chosen = []
    for m in moments:
        if all(m["end"] <= o["start"] or m["start"] >= o["end"] for o in chosen):
            chosen.append(m)
        if len(chosen) >= max_moments:
            break
    chosen.sort(key=lambda m: m["score"], reverse=True)
    return chosen
