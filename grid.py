"""
Mouse grid: point anywhere on screen using only your voice.

"show grid" splits the screen into a numbered 3x3 grid. Saying a number
zooms into that square and splits it again, so two or three numbers reach
any spot on screen (3 numbers on a 1920px screen = a 71px square, then
"move left" etc. for fine adjustment). "click" clicks the centre.

This file is pure logic; dashboard.py draws it.
"""


class GridState:
    def __init__(self):
        self.active = False
        self.rect = (0.0, 0.0, 0.0, 0.0)  # x, y, w, h of the current area
        self.depth = 0

    def start(self, screen_w: int, screen_h: int):
        self.rect = (0.0, 0.0, float(screen_w), float(screen_h))
        self.depth = 0
        self.active = True

    def stop(self):
        self.active = False

    def select(self, n: int):
        """Zoom into square n (1-9, numbered like a phone keypad)."""
        if not 1 <= n <= 9:
            raise ValueError("grid squares are 1-9")
        x, y, w, h = self.rect
        col, row = (n - 1) % 3, (n - 1) // 3
        self.rect = (x + col * w / 3, y + row * h / 3, w / 3, h / 3)
        self.depth += 1

    def center(self) -> tuple[int, int]:
        x, y, w, h = self.rect
        return int(x + w / 2), int(y + h / 2)

    def cells(self):
        """[(number, x, y, w, h), ...] for drawing."""
        x, y, w, h = self.rect
        return [
            (n, x + ((n - 1) % 3) * w / 3, y + ((n - 1) // 3) * h / 3, w / 3, h / 3)
            for n in range(1, 10)
        ]
