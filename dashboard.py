"""
Accessibility dashboard: a small always-on-top window in the top-right
corner showing what the assistant is doing and the current settings, plus
the full-screen mouse grid.

- A normal window: move it, minimise it, or close it (closing quits the app).

- Large, high-contrast text (yellow/white on black).
- The border flashes on every result (green ✓ / red ✗, with text, so it
  doesn't depend on colour vision): feedback for Deaf users.
- Shows the switch-scanning menu in very large text.
- The grid and calibration overlays are click-through on Windows, so a
  click can never land on them by accident.
- Thread-safe: other threads call set(...); Tk runs on the main thread.
"""

import platform
import queue
import tkinter as tk

import config
import focus

FLASH_COLOURS = {"ok": "#30D158", "error": "#FF453A", "awake": config.DASHBOARD_ACCENT,
                 "sleep": "#8E8E93", "tick": config.DASHBOARD_BG}
IS_WINDOWS = platform.system() == "Windows"
TRANSPARENT = "#FF00FE"  # colour Windows treats as see-through in the grid overlay


class Dashboard:
    def __init__(self):
        self._q: queue.Queue = queue.Queue()
        focus.remember()  # the app the user is in, before our window appears
        self.root = tk.Tk()
        self.root.title("Voice control")
        # A normal window (title bar with close / minimise), kept on top so
        # the status stays visible while the user works in other apps.
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.attributes("-alpha", 0.92)
        # The border is the flash. Tk uses highlightcolor when the window has
        # focus and highlightbackground when it doesn't, so set both.
        self.root.configure(bg=config.DASHBOARD_BG, highlightthickness=6,
                            highlightbackground=config.DASHBOARD_BG,
                            highlightcolor=config.DASHBOARD_BG)

        size = config.DASHBOARD_FONT_SIZE
        common = {"bg": config.DASHBOARD_BG, "anchor": "w", "justify": "left",
                  "wraplength": 440, "padx": 14}
        self.status = tk.Label(self.root, font=("Segoe UI", size + 6, "bold"),
                               fg=config.DASHBOARD_ACCENT, pady=6, **common)
        self.heard = tk.Label(self.root, font=("Segoe UI", size),
                              fg=config.DASHBOARD_FG, **common)
        self.reply = tk.Label(self.root, font=("Segoe UI", size),
                              fg=config.DASHBOARD_FG, **common)
        self.settings = tk.Label(self.root, font=("Segoe UI", size - 4),
                                 fg=config.DASHBOARD_ACCENT, pady=4, **common)
        self.camera = tk.Label(self.root, font=("Segoe UI", size - 4),
                               fg=config.DASHBOARD_FG, **common)
        # Switch-scanning menu: current item huge, next two items smaller.
        self.scan = tk.Label(self.root, font=("Segoe UI", size + 14, "bold"),
                             fg=config.DASHBOARD_BG, bg=config.DASHBOARD_ACCENT,
                             anchor="center", padx=14, pady=10)
        self.scan_next = tk.Label(self.root, font=("Segoe UI", size - 2),
                                  fg=config.DASHBOARD_FG, **common)
        for w in (self.status, self.heard, self.reply, self.settings, self.camera):
            w.pack(fill="x")

        self.root.update_idletasks()
        self._x = self.root.winfo_screenwidth() - 480
        self.root.geometry(f"+{self._x}+40")

        self.grid_win = None
        self.target_win = None
        focus.set_main_thread_runner(lambda fn: self._q.put({"call": fn}))
        self.root.after(100, self._poll)
        self.root.after(400, focus.give_back)  # don't keep focus at start-up

    # ---- API (any thread) -----------------------------------------------

    def set(self, **fields):
        """status=, heard=, reply=, settings=, camera=, visible=, flash=,
        scan=(label, upcoming) | None, grid=[cells] | None, quit=True"""
        self._q.put(fields)

    def run(self):
        self.root.mainloop()

    def _close(self):
        """The window's close button quits the whole app."""
        print("Dashboard closed. Quitting.")
        self.root.destroy()

    # ---- Tk thread -------------------------------------------------------

    def _poll(self):
        focus.remember()
        shown = False
        while not self._q.empty():
            fields = self._q.get_nowait()
            if "call" in fields:
                fields["call"]()
                continue
            if fields.get("quit"):
                self.root.destroy()
                return
            for name in ("status", "heard", "reply", "settings", "camera"):
                if name in fields:
                    getattr(self, name).config(text=fields[name])
            shown = shown or any(k in fields for k in ("visible", "grid", "target", "scan"))
            if "visible" in fields:
                if fields["visible"]:
                    self.root.deiconify()  # also restores it when minimised
                    self.root.lift()
                else:
                    self.root.withdraw()
            if "flash" in fields:
                self._flash(fields["flash"])
            if "scan" in fields:
                self._show_scan(fields["scan"])
            if "grid" in fields:
                self._show_grid(fields["grid"])
            if "target" in fields:
                self._show_target(fields["target"])
        if shown:
            # Showing a window makes us the active app on macOS: hand focus
            # straight back so keys still go to the user's app.
            self.root.after(30, focus.give_back)
        self.root.after(50, self._poll)

    def _flash(self, kind):
        colour = FLASH_COLOURS.get(kind)
        if not colour or kind == "tick":
            return
        self.root.configure(highlightbackground=colour, highlightcolor=colour)
        self.root.after(450, lambda: self.root.configure(
            highlightbackground=config.DASHBOARD_BG, highlightcolor=config.DASHBOARD_BG))

    def _show_scan(self, scan):
        if scan is None:
            self.scan.pack_forget()
            self.scan_next.pack_forget()
            return
        label, upcoming = scan
        self.scan.config(text=f"▶ {label}")
        self.scan_next.config(text="next: " + " · ".join(upcoming))
        if not self.scan.winfo_ismapped():
            self.scan.pack(fill="x", before=self.status)
            self.scan_next.pack(fill="x", before=self.status)
        self.root.deiconify()  # scanning only works if the user can see it

    def _show_grid(self, cells):
        if cells is None:
            if self.grid_win is not None:
                self.grid_win.destroy()
                self.grid_win = None
            return
        if self.grid_win is None:
            win = tk.Toplevel(self.root)
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            w, h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            win.geometry(f"{w}x{h}+0+0")
            if IS_WINDOWS:
                win.attributes("-transparentcolor", TRANSPARENT)
                bg = TRANSPARENT
            else:
                win.attributes("-alpha", 0.45)
                bg = "black"
            canvas = tk.Canvas(win, bg=bg, highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            win.canvas = canvas
            self._make_click_through(win)
            self.grid_win = win
        c = self.grid_win.canvas
        c.delete("all")
        for n, x, y, w, h in cells:
            # Black outline under yellow: readable on light and dark screens.
            c.create_rectangle(x, y, x + w, y + h, outline="black", width=6)
            c.create_rectangle(x, y, x + w, y + h, outline=config.DASHBOARD_ACCENT, width=3)
            size = int(max(14, min(72, h / 3)))
            cx, cy = x + w / 2, y + h / 2
            c.create_text(cx + 2, cy + 2, text=str(n), fill="black",
                          font=("Segoe UI", size, "bold"))
            c.create_text(cx, cy, text=str(n), fill=config.DASHBOARD_ACCENT,
                          font=("Segoe UI", size, "bold"))
        self.root.lift()

    def _show_target(self, target):
        """A big dot for hand calibration: target=(x, y, label) or None."""
        if self.target_win is not None:
            self.target_win.destroy()
            self.target_win = None
        if target is None:
            return
        x, y, label = target
        size = 170
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        left = int(min(max(x - size / 2, 0), sw - size))
        top = int(min(max(y - size / 2, 0), sh - size))
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.geometry(f"{size}x{size}+{left}+{top}")
        c = tk.Canvas(win, width=size, height=size, bg="black", highlightthickness=0)
        c.pack()
        cx, cy = x - left, y - top  # dot centre inside the window
        for r, colour in ((46, config.DASHBOARD_ACCENT), (30, "black"), (16, "#FF3B30")):
            c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=colour, outline="")
        ty = cy + 62 if cy < size / 2 else cy - 62
        c.create_text(size / 2, ty, text=label, fill="white", font=("Helvetica", 16, "bold"))
        self.target_win = win
        self._make_click_through(win)

    def _make_click_through(self, win):
        if not IS_WINDOWS:
            return
        try:
            import ctypes
            win.update_idletasks()
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(win.winfo_id())
            GWL_EXSTYLE = -20
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= 0x80000      # WS_EX_LAYERED
            style |= 0x20         # WS_EX_TRANSPARENT (mouse passes through)
            style |= 0x08000000   # WS_EX_NOACTIVATE (never steals focus)
            style |= 0x80         # WS_EX_TOOLWINDOW (no taskbar button)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception as e:
            print(f"Couldn't make overlay click-through: {e}")


class NullDashboard:
    """Used with --no-dashboard: same interface, does nothing."""

    def set(self, **fields):
        pass


class GridView:
    """Adapter the Controller uses to draw / hide the mouse grid."""

    def __init__(self, ui):
        self.ui = ui

    def show(self, grid_state):
        self.ui.set(grid=grid_state.cells())

    def hide(self):
        self.ui.set(grid=None)
