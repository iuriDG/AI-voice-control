"""
Reads the accessible names of buttons, links, menus etc. in the window the
user is working in, using Windows UI Automation (the same information
screen readers like NVDA and Narrator use).

This is what lets a voice-only user say "click send" instead of pointing,
and lets the AI agent "see" the screen as text, without screenshots and
without a vision model.
"""

import difflib
import platform
import time
from dataclasses import dataclass
from typing import Optional

CLICKABLE = {
    "ButtonControl", "HyperlinkControl", "MenuItemControl", "TabItemControl",
    "ListItemControl", "CheckBoxControl", "RadioButtonControl", "TreeItemControl",
    "SplitButtonControl", "ComboBoxControl", "EditControl", "DocumentControl",
}
MAX_DEPTH = 25
MAX_ELEMENTS = 300
MATCH_CUTOFF = 0.6


@dataclass
class Element:
    name: str
    kind: str
    center: tuple[int, int]


def visible_elements() -> list[Element]:
    """Named, clickable, on-screen elements of the foreground window, plus
    the taskbar (so "click start" or "click chrome" works from anywhere)."""
    if platform.system() != "Windows":
        return []
    import uiautomation as auto

    found: list[Element] = []
    window = auto.GetForegroundControl()
    if window is not None:
        _collect(window, found)
        if not found:
            # Chromium/Electron apps (Chrome, Edge, Teams, Discord...) build
            # their accessibility tree only once something asks for it.
            time.sleep(0.4)
            _collect(window, found)
    taskbar = auto.PaneControl(searchDepth=1, ClassName="Shell_TrayWnd")
    if taskbar.Exists(0):
        _collect(taskbar, found)
    return found


def _collect(root, found: list):
    def walk(control, depth):
        if depth > MAX_DEPTH or len(found) >= MAX_ELEMENTS:
            return
        try:
            children = control.GetChildren()
        except Exception:
            return
        for child in children:
            try:
                if child.IsOffscreen:
                    continue
                name = (child.Name or "").strip()
                kind = child.ControlTypeName
                if name and kind in CLICKABLE:
                    r = child.BoundingRectangle
                    if r.width() > 0 and r.height() > 0:
                        found.append(Element(name, kind.replace("Control", ""),
                                             ((r.left + r.right) // 2, (r.top + r.bottom) // 2)))
            except Exception:
                continue
            walk(child, depth + 1)

    walk(root, 0)


def best_match(query: str, elements: list[Element]) -> Optional[Element]:
    """Exact (case-insensitive) name first, then 'contains', then fuzzy."""
    q = query.lower().strip()
    for e in elements:
        if e.name.lower() == q:
            return e
    containing = [e for e in elements if q in e.name.lower()]
    if containing:
        return min(containing, key=lambda e: len(e.name))
    names = [e.name.lower() for e in elements]
    close = difflib.get_close_matches(q, names, n=1, cutoff=MATCH_CUTOFF)
    if close:
        return elements[names.index(close[0])]
    return None


def find(query: str) -> Optional[Element]:
    return best_match(query, visible_elements())


def describe_screen(limit: int = 80) -> str:
    """Text summary of the screen for the AI agent."""
    elements = visible_elements()
    if not elements:
        return "No readable buttons or links found in the current window."
    lines = [f"- {e.kind}: {e.name}" for e in elements[:limit]]
    return "Clickable elements in the current window:\n" + "\n".join(lines)
