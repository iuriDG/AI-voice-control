"""
Keep keyboard focus on the user's app, not on ours (macOS).

Our dashboard and overlay windows are Tk windows. On macOS, showing one
makes this Python app the active app, so a gesture's Enter or typed text
would go to our window instead of Chrome. This module remembers the last
app the user was in and hands focus back to it.

No-op on other systems (Windows overlays are already "no-activate").
"""

import os
import platform
import threading
import time

IS_MAC = platform.system() == "Darwin"
_last_other_app = None
# macOS only honours activation requests made on the main (Tk) thread. The
# dashboard registers a function that runs a callable there.
_run_on_main = None


def set_main_thread_runner(runner):
    global _run_on_main
    _run_on_main = runner


def _workspace():
    from AppKit import NSWorkspace
    return NSWorkspace.sharedWorkspace()


def _is_us(app) -> bool:
    return app is not None and app.processIdentifier() == os.getpid()


def remember():
    """Note the frontmost app, if it's the user's (not ours)."""
    global _last_other_app
    if not IS_MAC:
        return
    try:
        app = _workspace().frontmostApplication()
        if app is not None and not _is_us(app):
            _last_other_app = app
    except Exception:
        pass


def give_back_from_any_thread(timeout: float = 0.4):
    """give_back(), run on the main thread; waits until it has happened."""
    if not IS_MAC:
        return
    if _run_on_main is None or threading.current_thread() is threading.main_thread():
        give_back()
    else:
        done = threading.Event()
        _run_on_main(lambda: (give_back(), done.set()))
        done.wait(timeout)
    time.sleep(0.1)  # let the app come forward before keys arrive


def give_back(wait: float = 0.0):
    """If our app is in front, re-activate the user's last app (main thread)."""
    if not IS_MAC:
        return
    try:
        if _is_us(_workspace().frontmostApplication()) and _last_other_app is not None:
            _last_other_app.activateWithOptions_(0)
            if wait:
                time.sleep(wait)  # let the app come forward before keys arrive
    except Exception:
        pass
