"""Test the full reframe → scripture overlay flow with a standalone video file."""

import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from session import Session, WorkflowError
from resolve_link import ResolveLink
from reframe import probe
import scripture_detect

VIDEO = r"C:\Users\John Swaniker\Videos\JOHN 9 Short Clip 1.mp4"


def main():
    s = Session(link=ResolveLink())
    s.cancel_event = threading.Event()

    # 1. Load the file
    print(f"Loading: {VIDEO}")
    s.load_file(VIDEO)
    snap = s.snapshot
    print(f"Timeline: {snap.get('timeline')}")
    print(f"Selected video: {s.sel['video']}, audio: {s.sel['audio']}")

    # 2. Get video duration for the moment
    first_video = None
    for t in snap["tracks"]:
        if t["type"] == "video":
            for it in t.get("items", []):
                if it.get("file"):
                    first_video = it["file"]
                    break
    info = probe(first_video) if first_video else None
    dur = info["duration"] if info else snap.get("duration", 60.0)
    print(f"Video: {info['width']}x{info['height']} if info else N/A, duration={dur:.2f}s")

    # 3. Create a moment (skip heavy audio analysis)
    start = 0.0
    end = min(dur, 30.0)
    if end - start < 3.0:
        end = start + 3.0
    moment = {
        "id": 1,
        "start": start,
        "end": end,
        "text": "Test moment for scripture overlay",
        "selected": True,
        "ver": 0,
        "orig": (start, end),
        "preview": {"status": "idle"},
        "reframe": {"status": "idle"},
        "captions": {"status": "idle"},
        "cpreview": {"status": "idle"},
        "final": {"status": "idle"},
    }
    s.moments = [moment]
    s.set_selected([1])
    print(f"Created moment: {start:.2f}s - {end:.2f}s")

    # 4. Run reframe
    print("\n--- Step 1: Reframing (9:16) ---")
    t0 = time.time()
    s.reframe([1], {"aspect": "9:16", "smart": True, "preset": "talking_head", "fast": False})
    while s.job["status"] in ("queued", "running"):
        time.sleep(1)
        print(f"  {s.job['status']} - {s.job['message']} ({s.job.get('fraction', 0)*100:.0f}%)")

    m = s.get_moment(1)
    ref = m.get("reframe", {})
    if ref.get("status") != "done":
        print(f"Reframe failed: {ref}")
        return False
    print(f"Reframe done: {ref.get('method')}, {ref.get('width')}x{ref.get('height')}")
    print(f"Reframed file: {ref['full']}")

    # 5. Run scripture overlay
    print("\n--- Step 2: Scripture overlay ---")
    s.detect_and_overlay_scripture([1])
    while s.job["status"] in ("queued", "running"):
        time.sleep(1)
        print(f"  {s.job['status']} - {s.job['message']} ({s.job.get('fraction', 0)*100:.0f}%)")

    m = s.get_moment(1)
    so = m.get("scripture_overlay", {})
    print(f"\nScripture overlay status: {so.get('status')}")
    if so.get("status") == "done":
        sections = so.get("sections", [])
        print(f"  Sections detected: {len(sections)}")
        for i, sec in enumerate(sections):
            print(f"    Section {i}: {sec.get('start_seconds')}s - {sec.get('end_seconds')}s "
                  f"(text='{sec.get('text', '')}', ref='{sec.get('reference', '')}')")
        print(f"  Output file: {so.get('file')}")
        if sections:
            print(f"  File exists: {Path(so['file']).is_file()}")
    elif so.get("status") == "error":
        print(f"  Error: {so.get('error')}")
        return False

    total = time.time() - t0
    print(f"\nTotal time: {total:.1f}s")
    print("SUCCESS")
    return True


if __name__ == "__main__":
    ok = main()
    print(f"\n{'SUCCESS' if ok else 'FAILED'}")
