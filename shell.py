"""Frameless WebView2 desktop shell for the Sermon-Snip web UI.

pywebview's edgechromium backend is Microsoft Edge WebView2 hosted in a WinForms
form.  We keep the native resize frame (WS_THICKFRAME) so Windows provides edge/
corner resizing and Win11 snapping natively, and hide the title bar with a
WM_NCCALCSIZE override (the standard "custom frame" technique).  Dragging is done
natively by returning HTCAPTION from WM_NCHITTEST inside the title-bar strip, so
drag-to-snap and double-click-to-maximize keep working.

If pywebview or the WebView2 runtime is unavailable we fall back to the previous
behaviour: Edge/Chrome in --app mode (native.open_app_window).
"""
import ctypes
import threading
import time
from ctypes import wintypes

import native

TITLE = "Sermon-Snip"
WIDTH, HEIGHT = 1320, 900
MIN_W, MIN_H = 940, 620
BACKGROUND = "#0a0a0c"

# Invisible resize hitbox, CSS px (scaled by DPI at hit-test time).  Sides/bottom
# are generous; the top edge lives inside the title-bar strip and stays thin.
RESIZE_X = 14.0
RESIZE_TOP = 5.0
RESIZE_BOTTOM = 14.0
SCROLLBAR_W = 10.0  # custom scrollbar strip at the right edge, excluded from right-edge resize

# ---- Win32 constants -------------------------------------------------------
WM_CLOSE = 0x0010
WM_NCCALCSIZE = 0x0083
WM_NCHITTEST = 0x0084
HTCLIENT = 1
HTCAPTION = 2
HTLEFT, HTRIGHT, HTTOP, HTBOTTOM = 10, 11, 12, 15
HTTOPLEFT, HTTOPRIGHT, HTBOTTOMLEFT, HTBOTTOMRIGHT = 13, 14, 16, 17
GWLP_WNDPROC = -4
MONITOR_DEFAULTTONEAREST = 2
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWCP_ROUND = 2

user32 = ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi

LRESULT = ctypes.c_ssize_t  # LONG_PTR; wintypes has no LRESULT on some versions
user32.CallWindowProcW.restype = LRESULT
user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.SetWindowLongPtrW.restype = ctypes.c_void_p
user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
user32.GetWindowLongPtrW.restype = ctypes.c_void_p
user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetDpiForWindow.restype = wintypes.UINT
user32.GetDpiForWindow.argtypes = [wintypes.HWND]
user32.MonitorFromWindow.restype = wintypes.HMONITOR
user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.IsZoomed.restype = wintypes.BOOL
user32.IsZoomed.argtypes = [wintypes.HWND]
user32.PostMessageW.restype = wintypes.BOOL
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.ScreenToClient.restype = wintypes.BOOL


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(POINT)]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]


class NCCALCSIZE_PARAMS(ctypes.Structure):
    _fields_ = [("rgrc", RECT * 3), ("lppos", ctypes.c_void_p)]


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", RECT),
                ("rcWork", RECT), ("dwFlags", wintypes.DWORD)]


user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]

WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT,
                             wintypes.WPARAM, wintypes.LPARAM)

_state = {
    "hwnd": 0,
    "old_proc": None,
    "callback": None,
    "drag_h": 44.0,    # title-bar height in CSS px
    "keep": None,      # [[x0, x1], ...] CSS-px intervals in the top strip that stay clickable (None = default right-side reserve)
    "sb_w": SCROLLBAR_W,  # width of the custom scrollbar strip at the right edge (excluded from right resize)
}


def set_frame(drag_h, keep, sb_w=None):
    """Called from the HTTP API with the title bar's height, clickable intervals and scrollbar width."""
    try:
        _state["drag_h"] = float(drag_h)
    except (TypeError, ValueError):
        pass
    try:
        _state["keep"] = [[float(a), float(b)] for a, b in (keep or [])]
    except (TypeError, ValueError):
        _state["keep"] = []
    if sb_w is not None:
        try:
            _state["sb_w"] = float(sb_w)
        except (TypeError, ValueError):
            pass


def _dpi_scale(hwnd):
    try:
        return user32.GetDpiForWindow(hwnd) / 96.0
    except Exception:
        return 1.0


def _wndproc(hwnd, msg, wparam, lparam):
    old = _state["old_proc"]
    if msg == WM_NCCALCSIZE and wparam:
        # Client area covers the whole window: the native caption is hidden, but
        # WS_THICKFRAME keeps native edge resize and snapping alive.
        ncc = ctypes.cast(lparam, ctypes.POINTER(NCCALCSIZE_PARAMS))
        if user32.IsZoomed(hwnd):
            mi = MONITORINFO()
            mi.cbSize = ctypes.sizeof(MONITORINFO)
            hmon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
            if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                ncc.contents.rgrc[0] = mi.rcMonitor
        else:
            wr = RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(wr))
            ncc.contents.rgrc[0] = wr
        return 0
    if msg == WM_NCHITTEST:
        x = ctypes.c_short(lparam & 0xFFFF).value
        y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
        pt = POINT(x, y)
        if user32.ScreenToClient(hwnd, ctypes.byref(pt)):
            scale = _dpi_scale(hwnd)
            cr = RECT()
            user32.GetClientRect(hwnd, ctypes.byref(cr))
            ww, wh = cr.right, cr.bottom  # pt is in client coords, so measure the client rect
            px, py = pt.x, pt.y
            dh = _state["drag_h"] * scale
            if 0 <= py < dh:
                # title-bar strip: buttons/pills stay clickable, the rest drags the window
                keep = _state["keep"]
                if keep is None:  # before the page reports, keep the right side (window buttons) clickable
                    keep = [[ww - 320 * scale, ww]]
                for x0, x1 in keep:
                    if x0 * scale <= px <= x1 * scale:
                        return HTCLIENT
                if not user32.IsZoomed(hwnd) and py < max(2, int(RESIZE_TOP * scale)):
                    return HTTOP
                return HTCAPTION
            if user32.IsZoomed(hwnd):
                return HTCLIENT
            bx = max(2, int(RESIZE_X * scale))
            bb = max(2, int(RESIZE_BOTTOM * scale))
            sb = _state["sb_w"] * scale
            edge_right = ww - sb  # custom scrollbar owns the outermost strip
            left = px < bx
            right = edge_right - bx <= px < edge_right
            bottom = py >= wh - bb
            if bottom and left:
                return HTBOTTOMLEFT
            if bottom and right:
                return HTBOTTOMRIGHT
            if left:
                return HTLEFT
            if right:
                return HTRIGHT
            if bottom:
                return HTBOTTOM
            return HTCLIENT
        return user32.CallWindowProcW(old, hwnd, msg, wparam, lparam)
    return user32.CallWindowProcW(old, hwnd, msg, wparam, lparam)


def _install(hwnd, force=False):
    """Subclass the HWND's WndProc. force=True re-asserts even if already installed."""
    if not hwnd:
        return
    cb = _state.get("callback") or WNDPROC(_wndproc)
    _state["callback"] = cb  # keep the callback alive
    cb_addr = ctypes.cast(cb, ctypes.c_void_p).value
    _state["cb_addr"] = cb_addr
    if _state["hwnd"] == hwnd and not force:
        return
    _state["hwnd"] = hwnd
    old = user32.SetWindowLongPtrW(hwnd, GWLP_WNDPROC, ctypes.cast(cb, ctypes.c_void_p)) or 0
    # Never chain to ourselves (re-install) — that would recurse forever. Keep the
    # original WinForms/DefWindowProc address captured on the first install.
    if old != cb_addr:
        _state["old_proc"] = ctypes.c_void_p(old)
    try:  # rounded corners on Windows 11
        pref = wintypes.DWORD(DWMWCP_ROUND)
        dwmapi.DwmSetWindowAttribute(wintypes.HWND(hwnd), DWMWA_WINDOW_CORNER_PREFERENCE,
                                      ctypes.byref(pref), 4)
    except Exception:
        pass
    # Force a non-client recalculation so WM_NCCALCSIZE runs through the new hook now
    # (the initial one went to the original WndProc before the hook was installed).
    SWP = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020  # NOMOVE|NOSIZE|NOZORDER|NOACTIVATE|FRAMECHANGED
    user32.SetWindowPos(wintypes.HWND(hwnd), 0, 0, 0, 0, 0, SWP)


def _watch(win):
    """Keep the WndProc hook installed: re-assert if the HWND changes or the
    subclass is silently lost (e.g. after an external SetWindowPos)."""
    last = 0
    err = None
    tick = 0
    while True:
        try:
            form = getattr(win, "native", None)
            if form is not None:
                hwnd = form.Handle.ToInt64()
                if hwnd:
                    cur = user32.GetWindowLongPtrW(wintypes.HWND(hwnd), GWLP_WNDPROC) or 0
                    cb_addr = _state.get("cb_addr") or 0
                    tick += 1
                    if hwnd != last or cur != cb_addr or tick % 20 == 0:  # re-assert every ~10 s too
                        _install(hwnd, force=True)
                        last = hwnd
                        tick = 0
                        print(f"[shell] frameless hooks installed on hwnd {hwnd}", flush=True)
            err = None
        except Exception as e:
            if err != str(e):
                err = str(e)
                print(f"[shell] watch error: {e!r}", flush=True)
        time.sleep(0.5)


def is_zoomed():
    hwnd = _state["hwnd"]
    return bool(hwnd) and bool(user32.IsZoomed(hwnd))


def close_window():
    hwnd = _state["hwnd"]
    if hwnd:
        user32.PostMessageW(wintypes.HWND(hwnd), WM_CLOSE, 0, 0)


def open(url, app, stop):
    """Open the UI in a frameless WebView2 window.  Blocks in the GUI loop and
    returns True; on any failure falls back to the browser app window and
    returns False."""
    try:
        import webview

        win = webview.create_window(
            TITLE, url=url, width=WIDTH, height=HEIGHT, min_size=(MIN_W, MIN_H),
            resizable=True, frameless=False, easy_drag=False, shadow=False,
            background_color=BACKGROUND, confirm_close=False,
        )
        app.window = win
        app.win_minimize = win.minimize
        app.win_toggle_maximize = lambda: win.restore() if is_zoomed() else win.maximize()
        app.close_window = close_window
        app.frame_hook = set_frame
        app.window_info = lambda: {"shell": "webview2", "maximized": is_zoomed()}
        try:
            win.events.shown += lambda: _install(win.native.Handle.ToInt64())
        except Exception:
            pass
        threading.Thread(target=_watch, args=(win,), daemon=True).start()
        webview.start(gui="edgechromium")
        stop.set()
        return True
    except Exception as exc:
        print(f"WebView2 shell unavailable ({exc}); falling back to the Edge/Chrome app window.")
        app.window = None
        app.win_minimize = None
        app.win_toggle_maximize = None
        app.close_window = None
        app.frame_hook = None
        app.window_info = lambda: {"shell": "browser", "maximized": False}
        native.open_app_window(url)
        return False
