"""
Webcam control: no special hardware, just the laptop's camera.

- Head pointer: the nose works like a joystick. Moving the head moves the
  pointer. Essentially a free software head mouse.
- Eye pointer (experimental): follows where the iris sits in the eye.
  Webcam gaze is only accurate to a few centimetres, so pair it with zoom,
  the mouse grid or big buttons.
- Head scrolling ("scroll mode"): tilt the head down or up to scroll, like
  a joystick. Small movements inside a dead zone are ignored; tilting
  further scrolls faster.
- One finger up (index only): the pointer follows the hand.
- Two hands: the one with a finger up points, the other one pinches
  (click / hold to scroll) or makes a fist (Enter), so the pointing hand
  never has to move to click.
- Hand gestures: "finger gun" (index pointing, thumb up) moves the pointer;
  lower the thumb against the hand to click. Pinch and hold to grab: the
  pointer locks and moving the hand up/down scrolls.
- Double blink = click (or "select" in switch scanning).
  Long blink (eyes shut ~2 s) = freeze / unfreeze the pointer, so the user
  can read or rest without the cursor wandering.
- Dwell click (optional): hold the pointer still to click, for people who
  can't blink on purpose.
- Tremor filter: a One-Euro filter smooths shaky movement but stays
  responsive to deliberate, faster movement.

Face tracking is Google MediaPipe Face Landmarker (runs locally on the CPU;
the camera image never leaves the computer).
"""

import collections
import math
import threading
import time
from typing import Optional

import config
from actions import Feedback
from commands import Command

# MediaPipe face-mesh landmark indices.
NOSE_TIP = 1
R_EYE_OUTER, R_EYE_INNER, R_EYE_TOP, R_EYE_BOTTOM, R_IRIS = 33, 133, 159, 145, 468
L_EYE_OUTER, L_EYE_INNER, L_EYE_TOP, L_EYE_BOTTOM, L_IRIS = 263, 362, 386, 374, 473
# MediaPipe hand landmark indices.
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE = 0, 4, 8, 9
# The pointer follows the index knuckle: tracked much more steadily than the
# fingertip, and it stays put when the finger curls for a pinch or a fist.
POINTER_ANCHOR = 5
# (tip, middle joint) for index, middle, ring and little finger.
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]


# ---- pure logic (unit-tested) ----------------------------------------------

class OneEuroFilter:
    """Casiez, Roussel & Vogel (2012). Adaptive low-pass filter: heavy
    smoothing when moving slowly (hides tremor), light smoothing when moving
    fast (no lag on purposeful movement)."""

    def __init__(self, min_cutoff=1.0, beta=0.004, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = None
        self._dx = 0.0
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._x, self._t = x, t
            return x
        dt = max(t - self._t, 1e-3)
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x


class BlinkDetector:
    """Turns an eye-closure score (0 open .. 1 closed) into events:
    "double" for two quick deliberate blinks, "long" for eyes held shut.
    A single natural blink does nothing."""

    def __init__(self, close_t=0.5, open_t=0.3, max_blink_s=0.5,
                 double_window_s=0.8, long_s=1.0, cooldown_s=0.8):
        self.close_t, self.open_t = close_t, open_t
        self.max_blink_s = max_blink_s
        self.double_window_s = double_window_s
        self.long_s = long_s
        self.cooldown_s = cooldown_s
        self.closed = False
        self._closed_at = 0.0
        self._long_fired = False
        self._last_blink: Optional[float] = None
        self._last_event = -math.inf

    def update(self, score: float, t: float) -> Optional[str]:
        if not self.closed:
            if score >= self.close_t:
                self.closed = True
                self._closed_at = t
                self._long_fired = False
            return None

        if score <= self.open_t:            # eyes opened again
            self.closed = False
            if self._long_fired:
                return None
            if t - self._closed_at > self.max_blink_s:
                self._last_blink = None
                return None
            if (self._last_blink is not None
                    and t - self._last_blink <= self.double_window_s
                    and t - self._last_event >= self.cooldown_s):
                self._last_blink = None
                self._last_event = t
                return "double"
            self._last_blink = t
            return None

        if not self._long_fired and t - self._closed_at >= self.long_s:
            self._long_fired = True
            self._last_blink = None
            self._last_event = t
            return "long"
        return None


class DwellClicker:
    """Fires once when the pointer stays within radius_px for dwell_s."""

    def __init__(self, radius_px: float):
        self.radius = radius_px
        self._anchor = None
        self._since = 0.0
        self._fired = False

    def update(self, x: float, y: float, t: float, dwell_s: float) -> bool:
        if self._anchor is None or math.dist(self._anchor, (x, y)) > self.radius:
            self._anchor, self._since, self._fired = (x, y), t, False
            return False
        if not self._fired and t - self._since >= dwell_s:
            self._fired = True
            return True
        return False


def head_feature(lm) -> tuple[float, float]:
    """Nose position relative to the eyes, in eye-distance units. Measures
    head rotation and doesn't change when you lean closer or further away."""
    mx = (lm[R_EYE_OUTER].x + lm[L_EYE_OUTER].x) / 2
    my = (lm[R_EYE_OUTER].y + lm[L_EYE_OUTER].y) / 2
    d = math.dist((lm[R_EYE_OUTER].x, lm[R_EYE_OUTER].y),
                  (lm[L_EYE_OUTER].x, lm[L_EYE_OUTER].y)) or 1e-6
    return (lm[NOSE_TIP].x - mx) / d, (lm[NOSE_TIP].y - my) / d


def eye_feature(lm) -> tuple[float, float]:
    """Where the irises sit inside the eye openings (0..1), averaged."""
    def one(outer, inner, top, bottom, iris):
        left = min(lm[outer].x, lm[inner].x)
        width = abs(lm[outer].x - lm[inner].x) or 1e-6
        height = (lm[bottom].y - lm[top].y) or 1e-6
        return (lm[iris].x - left) / width, (lm[iris].y - lm[top].y) / height

    r = one(R_EYE_OUTER, R_EYE_INNER, R_EYE_TOP, R_EYE_BOTTOM, R_IRIS)
    l = one(L_EYE_OUTER, L_EYE_INNER, L_EYE_TOP, L_EYE_BOTTOM, L_IRIS)
    return (r[0] + l[0]) / 2, (r[1] + l[1]) / 2


def to_screen(feature, center, ranges, gain, screen_w, screen_h) -> tuple[int, int]:
    """Map a feature offset from the calibrated centre to screen pixels.
    The webcam image isn't mirrored, so turning right moves the nose left in
    the image; x is flipped to match."""
    dx = -(feature[0] - center[0]) / ranges[0]
    dy = (feature[1] - center[1]) / ranges[1]
    x = screen_w / 2 + dx * gain * screen_w / 2
    y = screen_h / 2 + dy * gain * screen_h / 2
    return int(min(max(x, 0), screen_w - 1)), int(min(max(y, 0), screen_h - 1))


def pinch_ratio(hand) -> float:
    """Gap between thumb and index fingertips, relative to hand size, so it
    works whether the hand is near the camera or far from it."""
    # 3D (MediaPipe estimates depth too): a finger pointing at the camera
    # can sit right on top of the thumb in the picture without touching it.
    def p(i):
        return (hand[i].x, hand[i].y, getattr(hand[i], "z", 0.0))
    size = math.dist(p(WRIST), p(MIDDLE_KNUCKLE)) or 1e-6
    return math.dist(p(THUMB_TIP), p(INDEX_TIP)) / size


def finger_up(hand, tip: int, joint: int) -> bool:
    """A finger is up when its tip is further from the wrist than its middle
    joint. Works at any hand angle."""
    # 3D: a finger pointing at the camera looks short in the picture but
    # MediaPipe's depth estimate still shows it sticking out.
    def p(i):
        return (hand[i].x, hand[i].y, getattr(hand[i], "z", 0.0))
    w = p(WRIST)
    return math.dist(w, p(tip)) > 1.1 * math.dist(w, p(joint))


def one_finger_up(hand) -> bool:
    """Index finger up, the other three folded (the thumb is ignored)."""
    index, *others = [finger_up(hand, tip, joint) for tip, joint in FINGERS]
    return index and not any(others)


def fist_openness(hand) -> float:
    """How open the hand is: the most extended finger's tip-to-wrist distance
    over its middle-joint-to-wrist distance. ~1.5 with a finger up, under 1
    when every finger is curled into a fist. 3D, so pointing at the camera works."""
    def p(i):
        return (hand[i].x, hand[i].y, getattr(hand[i], "z", 0.0))
    w = p(WRIST)
    return max(math.dist(w, p(tip)) / (math.dist(w, p(joint)) or 1e-6)
               for tip, joint in FINGERS)


def thumb_press(hand) -> float:
    """How close the thumb tip is to the base of the index / middle finger,
    over hand size. Thumb sticking up (finger gun): ~0.6 or more. Thumb
    lowered against the side of the hand: ~0.3."""
    def p(i):
        return (hand[i].x, hand[i].y, getattr(hand[i], "z", 0.0))
    size = math.dist(p(WRIST), p(MIDDLE_KNUCKLE)) or 1e-6
    tip = p(THUMB_TIP)
    return min(math.dist(tip, p(i)) for i in (5, 6, 9, 10)) / size


class FistGesture:
    """Closing the hand into a fist fires "fist" once (after a short hold, so
    tracking flicker doesn't count). Open the hand again to re-arm."""

    def __init__(self, close_t=0.95, open_t=1.10, hold_s=0.2):
        self.close_t, self.open_t, self.hold_s = close_t, open_t, hold_s
        self.closed = False      # openness is in fist range right now
        self.closing = False     # fingers curling (pointer should hold still)
        self._since: Optional[float] = None
        self._fired = False

    def update(self, openness: Optional[float], t: float) -> Optional[str]:
        if openness is None:
            self.closed = self.closing = False
            self._since, self._fired = None, False
            return None
        self.closing = openness < self.open_t
        if openness <= self.close_t:
            self.closed = True
            if self._since is None:
                self._since = t
            if not self._fired and t - self._since >= self.hold_s:
                self._fired = True
                return "fist"
        elif openness >= self.open_t:
            self.closed = False
            self._since, self._fired = None, False
        return None


def split_hands(hands, prev_pointer_x: Optional[float]):
    """Two hands in view -> (pointing hand, clicking hand). The pointing hand
    is the one with one finger up; if that's unclear (both or neither), it's
    the one closest to where the pointing hand was last frame."""
    a, b = hands[0], hands[1]
    up_a, up_b = one_finger_up(a), one_finger_up(b)
    if up_a != up_b:
        return (a, b) if up_a else (b, a)
    if prev_pointer_x is not None:
        da = abs(a[POINTER_ANCHOR].x - prev_pointer_x)
        db = abs(b[POINTER_ANCHOR].x - prev_pointer_x)
        return (a, b) if da <= db else (b, a)
    return a, b


def deadband(prev, new, radius: float):
    """Pointer stability: moves inside `radius` px of the last position are
    tracker wobble and ignored; beyond it the pointer follows, minus the
    radius, so it doesn't jump when movement starts."""
    if prev is None:
        return new
    dx, dy = new[0] - prev[0], new[1] - prev[1]
    d = math.hypot(dx, dy)
    if d <= radius:
        return prev
    k = (d - radius) / d
    return prev[0] + dx * k, prev[1] + dy * k


def ensure_min_box(box, min_w: float, min_h: float):
    """A tiny calibrated area magnifies tracker wobble; grow it around its
    centre to at least min_w x min_h (fractions of the camera picture)."""
    left, top, right, bottom = box
    cx, cy = (left + right) / 2, (top + bottom) / 2
    w, h = max(right - left, min_w), max(bottom - top, min_h)
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def hand_to_screen(x: float, y: float, box, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Fingertip position in the camera image -> screen pixels. The image
    isn't mirrored, so x is flipped: move your hand right, the pointer goes
    right."""
    left, top, right, bottom = box
    fx = ((1 - x) - left) / (right - left)
    fy = (y - top) / (bottom - top)
    fx, fy = min(max(fx, 0.0), 1.0), min(max(fy, 0.0), 1.0)
    return int(fx * (screen_w - 1)), int(fy * (screen_h - 1))


class EyeBaseline:
    """Learns how "closed" the user's eyes look while open (often 0.2-0.4
    with a laptop camera) and gives blink thresholds relative to that.
    Uses the median of the last few seconds, which blinks barely move."""

    def __init__(self, closed_above=0.30, open_above=0.12, window=90, initial=0.1):
        self.closed_above, self.open_above = closed_above, open_above
        self.scores: list[float] = []
        self.window = window
        self.initial = initial

    def update(self, score: float) -> tuple[float, float]:
        self.scores.append(score)
        if len(self.scores) > self.window:
            self.scores.pop(0)
        base = sorted(self.scores)[len(self.scores) // 2] if len(self.scores) >= 15 else self.initial
        close_t = min(base + self.closed_above, 0.95)
        open_t = min(base + self.open_above, close_t - 0.05)
        return close_t, open_t


class Calibrator:
    """Finds where "looking at the middle of the screen" is. Counts down
    first so the user can get into position, then averages the head
    position over a few seconds, starting over if the head moves."""

    def __init__(self, delay_s=3.0, duration_s=2.0, still=0.04):
        self.delay_s, self.duration_s, self.still = delay_s, duration_s, still
        self._started: Optional[float] = None
        self._samples: list = []
        self._measuring_since: Optional[float] = None

    def reset(self):
        self._started = None
        self._samples = []
        self._measuring_since = None

    def update(self, feature, t) -> tuple[str, float, Optional[tuple[float, float]]]:
        """Returns (status, seconds left, centre). status is "countdown",
        "measuring", "hold still" or "done" (with the centre)."""
        if self._started is None:
            self._started = t
        if t - self._started < self.delay_s:
            return "countdown", self.delay_s - (t - self._started), None

        if self._samples:
            n = len(self._samples)
            mx = sum(f[0] for f in self._samples) / n
            my = sum(f[1] for f in self._samples) / n
            if math.dist(feature, (mx, my)) > self.still:
                self._samples = [feature]          # moved: start measuring again
                self._measuring_since = t
                return "hold still", self.duration_s, None
        else:
            self._measuring_since = t
        self._samples.append(feature)

        if t - self._measuring_since >= self.duration_s:
            n = len(self._samples)
            center = (sum(f[0] for f in self._samples) / n,
                      sum(f[1] for f in self._samples) / n)
            self.reset()
            return "done", 0.0, center
        return "measuring", self.duration_s - (t - self._measuring_since), None


CORNERS = ("top left", "top right", "bottom right", "bottom left")

# 9-point calibration: corners, edge middles and centre, in a loop around the
# screen so the hand moves a short way each time.
CAL_POINTS = [("top left", 0, 0), ("top", 0.5, 0), ("top right", 1, 0),
              ("right", 1, 0.5), ("bottom right", 1, 1), ("bottom", 0.5, 1),
              ("bottom left", 0, 1), ("left", 0, 0.5), ("centre", 0.5, 0.5)]


def cal_targets(screen_w: int, screen_h: int, margin: float):
    """[(name, screen x, screen y, u, v)] for the 9 dots; u, v = 0..1 on screen."""
    out = []
    for name, fx, fy in CAL_POINTS:
        u = margin + fx * (1 - 2 * margin)
        v = margin + fy * (1 - 2 * margin)
        out.append((name, u * screen_w, v * screen_h, u, v))
    return out


def _poly_terms(x, y):
    return [1.0, x, y, x * y, x * x, y * y]


def fit_hand_map(points, targets_uv, min_size=(0.35, 0.30), max_error=0.12):
    """Learn the shape of the user's reach: a curved (2nd-order) mapping from
    where the hand was (mirrored camera x, y) to where the dot was on screen
    (u, v, 0..1). Bends with the arm's arc and the lens. Returns a dict to
    save, or None if the points don't make sense (hand moved, too close)."""
    import numpy as np
    pts = np.asarray(points, dtype=float)
    uv = np.asarray(targets_uv, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if (hi - lo)[0] < 0.05 or (hi - lo)[1] < 0.05:
        return None
    # A tiny reach magnifies tracker wobble: stretch the points about their
    # centre to a minimum size (you move a little more, the pointer shakes less).
    centre = (lo + hi) / 2
    scale = np.maximum(np.asarray(min_size) / (hi - lo), 1.0)
    pts = centre + (pts - centre) * scale
    a = np.array([_poly_terms(x, y) for x, y in pts])
    cu, *_ = np.linalg.lstsq(a, uv[:, 0], rcond=None)
    cv, *_ = np.linalg.lstsq(a, uv[:, 1], rcond=None)
    err = np.sqrt(np.mean((a @ cu - uv[:, 0]) ** 2 + (a @ cv - uv[:, 1]) ** 2))
    print(f"[cal] 9 points {[(round(float(x), 3), round(float(y), 3)) for x, y in points]}, "
          f"fit error {err:.3f} (max {max_error})", flush=True)
    if err > max_error:
        return None  # inconsistent dots: better to redo than to save a bad map
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = (hi - lo) * 0.15  # a little room past the dots to reach the screen edge
    return {"u": [round(c, 6) for c in cu], "v": [round(c, 6) for c in cv],
            "centre": [round(c, 6) for c in centre], "scale": [round(c, 4) for c in scale],
            "bounds": [round(v, 4) for v in (*(lo - pad), *(hi + pad))],
            "error": round(float(err), 4)}


def apply_hand_map(m, x: float, y: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Camera position (raw image x, y) -> screen pixels, using fit_hand_map's result."""
    x = 1 - x  # the image isn't mirrored
    cx, cy = m["centre"]
    sx, sy = m["scale"]
    x, y = cx + (x - cx) * sx, cy + (y - cy) * sy
    bx0, by0, bx1, by1 = m["bounds"]
    x, y = min(max(x, bx0), bx1), min(max(y, by0), by1)  # no wild extrapolation
    t = _poly_terms(x, y)
    u = sum(c * v for c, v in zip(m["u"], t))
    v = sum(c * w for c, w in zip(m["v"], t))
    u, v = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
    return int(u * (screen_w - 1)), int(v * (screen_h - 1))


def corner_targets(screen_w: int, screen_h: int, margin: float):
    """Screen positions of the calibration dots, inset by `margin`."""
    mx, my = margin * screen_w, margin * screen_h
    return [(mx, my), (screen_w - mx, my), (screen_w - mx, screen_h - my), (mx, screen_h - my)]


def hand_box_from_corners(points, margin: float):
    """Fingertip positions (mirrored image x, y) recorded while pointing at
    the four dots -> the camera area that should map to the whole screen.
    The dots sit `margin` in from the edges, so the box is widened to match."""
    tl, tr, br, bl = points
    xl, xr = (tl[0] + bl[0]) / 2, (tr[0] + br[0]) / 2
    yt, yb = (tl[1] + tr[1]) / 2, (bl[1] + br[1]) / 2
    if xr - xl < 0.05 or yb - yt < 0.05:
        return None  # corners too close together (or swapped): try again
    w = (xr - xl) / (1 - 2 * margin)
    h = (yb - yt) / (1 - 2 * margin)
    left, top = xl - margin * w, yt - margin * h
    return [left, top, left + w, top + h]


def accel_gain(speed: float, slow_gain: float, fast_gain: float,
               slow_speed: float, fast_speed: float) -> float:
    """Pointer acceleration, like a mouse: slow movement is scaled down for
    precision, fast movement scaled up to cover distance."""
    if speed <= slow_speed:
        return slow_gain
    if speed >= fast_speed:
        return fast_gain
    f = (speed - slow_speed) / (fast_speed - slow_speed)
    return slow_gain + f * (fast_gain - slow_gain)


class PinchGesture:
    """Turns the pinch ratio into events:
      "grab"    pinch held -> pointer locks, hand movement scrolls
      "release" grab ended (fingers opened, or the hand left the picture)
      "tap"     one quick pinch (sent once no second pinch follows)
      "double"  two quick pinches
    While grabbing, update() also returns how far the hand moved (image
    heights, + = down) since the last frame."""

    def __init__(self, close_t=0.25, open_t=0.40, hold_s=0.6,
                 double_window_s=0.6, min_s=0.12, tap_on_press=False):
        self.close_t, self.open_t = close_t, open_t
        self.hold_s = hold_s                    # shorter = tap, longer = grab
        self.double_window_s = double_window_s  # gap allowed before the 2nd pinch starts
        self.min_s = min_s
        # tap_on_press: "tap" fires once the pinch has lasted min_s (fast
        # clicks, e.g. chess), instead of when the fingers open again.
        self.tap_on_press = tap_on_press
        self._tapped = False
        self.pinched = False
        self.grabbing = False
        self._pinched_at = 0.0
        self._last_tap: Optional[float] = None  # when a tap ended, waiting to see if a 2nd follows
        self._second = False                    # this pinch began soon after a tap
        self._last_y: Optional[float] = None

    def cancel(self):
        """Forget the current pinch (e.g. the hand is becoming a fist)."""
        self.pinched = self._second = self.grabbing = False
        self._last_tap = None

    def update(self, ratio: Optional[float], y: float, t: float) -> tuple[Optional[str], float]:
        if ratio is None:  # no hand in view
            self.pinched = self._second = False
            self._last_tap = None
            if self.grabbing:
                self.grabbing = False
                return "release", 0.0
            return None, 0.0

        # A tap and no second pinch started in time: it was a single tap.
        if (self._last_tap is not None and not self.pinched
                and t - self._last_tap > self.double_window_s):
            self._last_tap = None
            return "tap", 0.0

        if not self.pinched:
            if ratio <= self.close_t:
                self.pinched = True
                self._pinched_at = t
                self._last_y = y
                self._second = self._last_tap is not None
                self._tapped = False
            return None, 0.0

        if ratio >= self.open_t:  # fingers opened
            self.pinched = False
            if self.grabbing:
                self.grabbing = False
                self._second = False
                return "release", 0.0
            if t - self._pinched_at < self.min_s:
                return None, 0.0  # tracking flicker, not a real pinch
            if self._tapped:
                return None, 0.0  # already clicked when the pinch began
            if self._second:
                self._second = False
                self._last_tap = None
                return "double", 0.0
            self._last_tap = t  # any pinch shorter than a grab is a tap
            return None, 0.0

        # Still pinched.
        if (self.tap_on_press and not self._tapped and not self.grabbing
                and t - self._pinched_at >= self.min_s):
            self._tapped = True
            return "tap", 0.0
        if not self.grabbing:
            if t - self._pinched_at >= self.hold_s:
                self.grabbing = True
                self._last_tap = None
                self._second = False
                self._last_y = y
                return "grab", 0.0
            return None, 0.0
        dy, self._last_y = y - self._last_y, y
        return None, dy


def scroll_speed(offset: float, dead_zone: float, range_: float) -> float:
    """Head tilt (offset from the calibrated centre) -> scroll speed in
    -1..1, positive = down. Zero inside the dead zone, then linear."""
    excess = abs(offset) - dead_zone
    if excess <= 0:
        return 0.0
    return math.copysign(min(excess / range_, 1.0), offset)


# ---- the camera loop (needs opencv + mediapipe) ----------------------------

class CameraInput:
    def __init__(self, session, presenter, ui, scanner=None):
        self.session = session
        self.controller = session.controller
        self.profile = session.profile
        self.presenter = presenter
        self.ui = ui
        self.scanner = scanner
        self.blinks = BlinkDetector(close_t=config.BLINK_CLOSED, open_t=config.BLINK_OPEN,
                                    long_s=config.LONG_BLINK_S)
        self.dwell = DwellClicker(config.DWELL_RADIUS_PX)
        self.eyes = EyeBaseline(config.BLINK_CLOSED_ABOVE, config.BLINK_OPEN_ABOVE)
        self._center = None
        self.calibrator = Calibrator(config.CALIBRATION_DELAY_S, config.CALIBRATION_S,
                                     config.CALIBRATION_STILL)
        self._cal_status = None
        self._filters = None
        self._smoothing_used = None
        self._scroll_acc = 0.0     # fractional notches waiting to be scrolled
        self.pinch = PinchGesture(config.PINCH_CLOSED, config.PINCH_OPEN, config.PINCH_HOLD_S,
                                  double_window_s=config.PINCH_DOUBLE_GAP_S,
                                  min_s=config.PINCH_MIN_S,
                                  tap_on_press=config.PINCH_CLICK_ON_PRESS)
        self._hand_scroll_acc = 0.0
        self.fist = FistGesture(config.FIST_CLOSED, config.FIST_OPEN, config.FIST_HOLD_S)
        # Same "close, hold briefly, fire once, re-arm on open" logic, for the thumb.
        self.trigger = FistGesture(config.THUMB_PRESSED, config.THUMB_RELEASED, config.THUMB_HOLD_S)
        self.hand_pointing = False        # one finger up: hand drives the pointer
        self._finger_since = None         # when the finger state last changed
        self._finger_filters = None
        self._screen = (1, 1)
        self._hand_cal = None      # corner calibration in progress: {"i", "points", "cal"}
        if (config.HAND_CALIBRATE_EVERY_START and self.profile.camera_pointer == "off"
                and self.profile.hand_gestures):
            self.controller.hand_calibration_requested = True
        self._finger_prev = None   # last filtered fingertip (x, y, t), trackpad mode
        self._two_hands = False    # one hand points, the other clicks
        self._pointer_x = None     # pointing hand's last x, to keep the roles stable
        self._ptr = None           # where the trackpad mode put the pointer
        self._history = collections.deque(maxlen=30)  # recent (t, x, y) pointer positions
        self._pinch_near = False                     # thumb and finger coming together
        self._approach_t = 0.0
        self._tap_target = None
        self._still_until = 0.0
        self._last_t = None

    def _present(self, fb):
        """Beeps / speech in the background: the camera thread must keep
        tracking (a beep takes ~0.4 s, which froze the pointer after clicks)."""
        threading.Thread(target=self.presenter.present, args=(fb,), daemon=True).start()

    def _cue(self, kind):
        threading.Thread(target=self.presenter.cue, args=(kind,), daemon=True).start()

    def start(self):
        # Open the camera here, on the main thread: on macOS the camera
        # permission prompt can only be shown from the main thread, so
        # opening it from the camera thread fails with "not authorized".
        import cv2
        self._cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_SIZE[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_SIZE[1])
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame, not a queued old one
        if not self._cap.isOpened():
            self._cap.release()
            print("No camera access. On a Mac, allow it in System Settings > "
                  "Privacy & Security > Camera, then restart.")
            self.presenter.present(Feedback(
                "I can't use the camera. Please allow camera access, then restart me.",
                ok=False))
            return
        threading.Thread(target=self._run_safely, daemon=True).start()

    def _run_safely(self):
        try:
            self._run()
        except Exception as e:
            print(f"Camera stopped: {e}")
            self.presenter.present(Feedback("The camera stopped working.", ok=False))

    def _run(self):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.FACE_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,  # gives eyeBlinkLeft / eyeBlinkRight
        )
        hands = self._make_hand_landmarker(vision, BaseOptions)
        cap = self._cap
        screen_w, screen_h = self.controller.screen_size()
        self._screen = (screen_w, screen_h)
        print("Camera on.")
        self.ui.set(camera="Camera on")
        last_seen = last_frame = time.monotonic()

        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                t_read = time.monotonic()
                ok, frame = cap.read()
                self._dbg_read = time.monotonic() - t_read
                if not ok:
                    # No picture. If that lasts, the camera session is stuck
                    # (e.g. another app just let go of it): reopen it.
                    if time.monotonic() - last_frame > 2.0:
                        print("Camera isn't sending pictures; reopening it.", flush=True)
                        self.ui.set(camera="Camera: reconnecting…")
                        cap.release()
                        time.sleep(0.5)
                        cap = cv2.VideoCapture(config.CAMERA_INDEX)
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_SIZE[0])
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_SIZE[1])
                        last_frame = time.monotonic()
                    else:
                        time.sleep(0.05)
                    continue
                last_frame = time.monotonic()
                t = last_frame
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if hands is not None and self.profile.hand_gestures:
                    found = hands.detect_for_video(image, int(t * 1000)).hand_landmarks
                    self._on_hands(found or [], t)

                if not self._face_needed():
                    continue  # hand only: skip face tracking, it halves the frame rate
                result = landmarker.detect_for_video(image, int(t * 1000))
                if not result.face_landmarks:
                    if t - last_seen > 1.5:
                        self.ui.set(camera="Camera: can't see your face")
                    continue
                last_seen = t
                lm = result.face_landmarks[0]
                scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
                # Both eyes must close: a one-eye squint shouldn't click.
                closed = min(scores.get("eyeBlinkLeft", 0), scores.get("eyeBlinkRight", 0))
                if config.HAND_DEBUG:
                    self._debug_face(closed, t)
                self._on_frame(lm, closed, t, screen_w, screen_h)

    def _on_frame(self, lm, closed, t, screen_w, screen_h):
        self.blinks.close_t, self.blinks.open_t = self.eyes.update(closed)
        event = self.blinks.update(closed, t)
        if event == "double":
            self._double_blink()
        elif event == "long":
            self.controller.camera_paused = not self.controller.camera_paused
            self._present(Feedback(
                "Pointer frozen." if self.controller.camera_paused else "Pointer moving."))

        mode = self.profile.camera_pointer
        if (mode == "off" or self.controller.camera_paused or self.controller.grid.active
                or self.pinch.grabbing      # a hand grab locks the pointer
                or self.hand_pointing       # the finger is driving it
                or self._pointer_held(t)):  # mid-pinch: keep the click target
            return
        if closed > self.blinks.open_t:
            return  # hold still during blinks so the click lands where you looked

        feature = eye_feature(lm) if mode == "eyes" else head_feature(lm)

        if self.controller.recenter_requested or self._center is None:
            self._calibrate(feature, t)
            return

        if mode == "scroll":
            self._head_scroll(feature, t)
            return

        ranges = config.HEAD_RANGE if mode == "head" else config.EYE_RANGE
        gain = self.profile.cursor_speed / 5
        x, y = to_screen(feature, self._center, ranges, gain, screen_w, screen_h)

        if self._filters is None or self._smoothing_used != self.profile.smoothing:
            cutoff = self.profile.filter_cutoff()
            self._filters = (OneEuroFilter(cutoff), OneEuroFilter(cutoff))
            self._smoothing_used = self.profile.smoothing
        x, y = self._filters[0](x, t), self._filters[1](y, t)
        self._moved(x, y, t)

        if self.profile.dwell_click and self.dwell.update(x, y, t, self.profile.dwell_seconds):
            fb = self.session.run_command(Command("click"), label="Dwell click")
            self._present(fb)

    def _face_needed(self) -> bool:
        """Face tracking drives the head/eye pointer and blinks. With both
        off, the camera only follows the hand."""
        return self.profile.camera_pointer != "off" or self.profile.blink_action != "off"

    def _make_hand_landmarker(self, vision, BaseOptions):
        import os
        if not os.path.exists(config.HAND_MODEL_PATH):
            print(f"Hand gestures off: {config.HAND_MODEL_PATH} not found.")
            return None
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.HAND_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2 if config.TWO_HANDS else 1,
        ))

    def _on_hands(self, found, t):
        if len(found) >= 2:
            pointer, clicker = split_hands(found, self._pointer_x)
            self._pointer_x = pointer[POINTER_ANCHOR].x
            if not self._two_hands:
                self._two_hands = True
                self.ui.set(camera="Hands: one points, the other clicks")
            self._on_hand(clicker, t, pointer_hand=pointer)
        else:
            hand = found[0] if found else None
            if self._two_hands:
                self._two_hands = False
                self._pinch_near = False
            self._pointer_x = hand[POINTER_ANCHOR].x if hand is not None else None
            self._on_hand(hand, t)

    def _on_hand(self, hand, t, pointer_hand=None):
        """Gestures come from `hand`. The pointer follows `pointer_hand` when
        a second hand is pointing, otherwise `hand` itself."""
        two_hands = pointer_hand is not None
        pointer_hand = pointer_hand if two_hands else hand
        if self._hand_calibrating(pointer_hand, t):
            return
        was_pinched = self.pinch.pinched
        ratio = pinch_ratio(hand) if hand is not None else None
        openness = fist_openness(hand) if hand is not None else None
        self._last_open = openness
        fist_event = self.fist.update(openness, t)
        if self.fist.closed:
            self._no_pinch_until = t + 0.5  # opening the fist isn't a pinch either
        if self.fist.closed or t < getattr(self, "_no_pinch_until", 0.0):
            # A fist also brings thumb and finger together: that's not a pinch.
            if self.pinch.grabbing:
                self.ui.set(camera="Hand: released")
            self.pinch.cancel()
            event, dy = None, 0.0
        elif hand is None:
            event, dy = self.pinch.update(None, 0.0, t)
        else:
            event, dy = self.pinch.update(ratio, hand[MIDDLE_KNUCKLE].y, t)
        if fist_event == "fist" and config.FIST_PRESSES_ENTER:
            print(f"[hand] fist -> pressing Enter (openness {openness:.2f})", flush=True)
            self._present(
                self.session.run_command(Command("key", "enter"), label="Fist"))
        # Thumb trigger: only while the index is pointing and the hand isn't
        # curling into a fist (lowering the thumb is part of making a fist too),
        # and not while pinching.
        press = None
        if hand is not None:
            press = thumb_press(hand)
            if (not one_finger_up(hand) or self.fist.closing
                    or (ratio is not None and ratio < self.pinch.open_t)):
                press = max(press, config.THUMB_RELEASED)  # treat as thumb up
        trigger_event = self.trigger.update(press, t)
        self._last_press = press
        if config.CLICK_GESTURE == "thumb" and trigger_event == "fist":
            print(f"[hand] thumb -> click (press {press:.2f})", flush=True)
            self._present(self.session.run_command(Command("click"), label="Thumb"))

        if config.HAND_DEBUG:
            self._debug_hand(ratio, t, was_pinched, event)

        # Fingers closing in for a pinch move the fingertip (and the pointer
        # with it). Freeze as soon as they approach, and undo the last moment
        # of movement, so the click lands where the user was pointing.
        near = (not two_hands  # the pointing hand doesn't move when the other clicks
                and ratio is not None and (ratio < self.pinch.open_t or self.pinch.pinched
                                           or self.fist.closing    # curling into a fist
                                           or self.trigger.closing))  # thumb going down
        if near and not self._pinch_near:
            self._approach_t = t
        if self._pinch_near and not near:
            self._still_until = t + config.HAND_POINTER_SETTLE_S
            # Where the user was pointing before the fingers started closing:
            # a click from this pinch lands there (not where the finger slipped to).
            self._tap_target = self._position_at(self._approach_t - config.HAND_POINTER_REWIND_S)
        self._pinch_near = near

        if event == "grab":
            self._hand_scroll_acc = 0.0
            self.ui.set(camera="Hand: grabbed. Move up or down to scroll")
            self._cue("tick")
        elif event == "release":
            self.ui.set(camera="Hand: released")
        elif event == "tap" and config.CLICK_GESTURE == "thumb":
            pass  # pinch is only for scrolling; the thumb trigger clicks
        elif event == "tap":
            print("[hand] pinch -> click" + (" (other hand)" if two_hands else ""), flush=True)
            if two_hands:
                self._tap_target = None  # click right where the pointer is
            elif self.pinch.tap_on_press:
                # Mid-pinch: click where the pointer was before the fingers moved.
                self._tap_target = self._position_at(
                    self._approach_t - config.HAND_POINTER_REWIND_S)
            if self._tap_target is not None:
                self.controller.move_to(*self._tap_target)
            fb = self.session.run_command(Command("click"), label="Pinch")
            self._present(fb)
        elif event == "double":
            print("[hand] double pinch -> pressing Enter", flush=True)
            fb = self.session.run_command(Command("key", "enter"), label="Double pinch")
            self._present(fb)

        self._finger_pointer(pointer_hand, t)

        if self.pinch.grabbing and dy:
            sign = -1 if config.HAND_SCROLL_NATURAL else 1
            self._hand_scroll_acc += sign * dy * config.HAND_SCROLL_GAIN
            lines = int(self._hand_scroll_acc)
            if lines:
                self._hand_scroll_acc -= lines
                self.controller.scroll_lines(lines)

    def _debug_face(self, closed, t):
        d = getattr(self, "_fdbg", None)
        if d is None:
            d = self._fdbg = {"since": t, "n": 0, "closed": 0.0, "over": 0, "read": 0.0}
        d["n"] += 1
        d["closed"] += closed
        d["over"] += closed > self.blinks.open_t
        d["read"] += getattr(self, "_dbg_read", 0.0)
        if t - d["since"] >= 3:
            n = d["n"]
            print(f"[face] eyes-closed avg {d['closed'] / n:.2f} "
                  f"({100 * d['over'] // n}% of frames count as closed), "
                  f"camera wait {1000 * d['read'] / n:.0f} ms/frame, "
                  f"frozen={self.controller.camera_paused}, mode={self.profile.camera_pointer}, "
                  f"calibrated={self._center is not None}", flush=True)
            d.update(since=t, n=0, closed=0.0, over=0, read=0.0)

    def _debug_hand(self, ratio, t, was_pinched, event):
        d = getattr(self, "_dbg", None)
        if d is None:
            d = self._dbg = {"since": t, "frames": 0, "min": 9.0, "closed_at": t}
        d["frames"] += 1
        if ratio is not None:
            d["min"] = min(d["min"], ratio)
        if hand_open := getattr(self, "_last_open", None):
            self._dbg_open = hand_open
        if self.pinch.pinched and not was_pinched:
            d["closed_at"] = t
            print(f"[hand] pinch closed  (gap {ratio:.2f}, openness {self._last_open:.2f})", flush=True)
        elif was_pinched and not self.pinch.pinched:
            print(f"[hand] pinch opened after {t - d['closed_at']:.2f}s", flush=True)
        if event:
            print(f"[hand] EVENT: {event}", flush=True)
        if t - d["since"] >= 3:
            fps = d["frames"] / (t - d["since"])
            seen = f"smallest gap {d['min']:.2f}" if d["min"] < 9 else "no hand seen"
            print(f"[hand] {fps:.0f} fps, {seen} (pinch needs <= {self.pinch.close_t}), "
                  f"openness {getattr(self, '_dbg_open', 0):.2f} (fist <= {self.fist.close_t}), "
                  f"thumb {getattr(self, '_last_press', None) or 0:.2f} "
                  f"(click <= {self.trigger.close_t})",
                  flush=True)
            d.update(since=t, frames=0, min=9.0)

    # ---- hand calibration: point at four corner dots ----------------------

    def _hand_calibrating(self, hand, t) -> bool:
        """Runs the corner calibration if one is due. True while it's busy
        (gestures and pointing are paused)."""
        if self._hand_cal is None:
            due = (self.controller.hand_calibration_requested
                   or (self.profile.hand_box is None and self.profile.camera_pointer == "off"))
            if not due:
                return False
            self.controller.hand_calibration_requested = False
            self._hand_cal = {"i": 0, "points": [], "cal": None, "started": t}
            self._present(Feedback(
                "Let's set up your hand. Point your finger at each dot and hold still until the beep."))
            self._show_corner()

        cal = self._hand_cal
        if config.HAND_DEBUG and t - cal.get("dbg_t", 0) >= 2:
            cal["dbg_t"] = t
            if hand is None:
                seen = "no hand seen"
            else:
                ups = [finger_up(hand, tip, joint) for tip, joint in FINGERS]
                seen = ("one finger up, OK" if one_finger_up(hand) else
                        "hand seen, fingers up (index, middle, ring, little): "
                        + ", ".join("up" if u else "down" for u in ups))
            print(f"[cal] dot {cal['i'] + 1}: {seen}", flush=True)
        if (config.HAND_CAL_TIMEOUT_S and self.profile.hand_box is not None
                and t - cal.get("started", t) > config.HAND_CAL_TIMEOUT_S):
            # Don't hold gestures hostage: keep last time's calibration.
            self._hand_cal = None
            self.ui.set(target=None, camera="Hand: ready (saved setup)")
            print("Hand calibration skipped; using the saved one.", flush=True)
            self._present(Feedback(
                "I'll use your saved hand setup. Say calibrate hand to redo it."))
            return False
        if hand is None or not one_finger_up(hand):
            cal["cal"].reset()  # wait for one finger up
            self._corner_text("raise one finger and point at the dot")
            return True
        status, left, center = cal["cal"].update(
            (1 - hand[POINTER_ANCHOR].x, hand[POINTER_ANCHOR].y), t)
        if status == "countdown":
            self._corner_text("point at the dot…")
        elif status in ("measuring", "hold still"):
            self._corner_text("hold still…")
        elif status == "done":
            cal["points"].append(center)
            self._cue("tick")
            cal["i"] += 1
            if cal["i"] < len(CAL_POINTS):
                self._show_corner()
            else:
                self._finish_hand_calibration()
        return True

    def _show_corner(self):
        cal = self._hand_cal
        cal["cal"] = Calibrator(config.HAND_CAL_SETTLE_S, config.HAND_CAL_HOLD_S,
                                config.HAND_CAL_STILL)
        name, x, y, _, _ = cal_targets(*self._screen, config.HAND_CAL_MARGIN)[cal["i"]]
        self._corner_label = f"{cal['i'] + 1} of {len(CAL_POINTS)}"
        self.ui.set(target=(x, y, self._corner_label))
        self._corner_text("point at the dot")
        print(f"Hand calibration: point at the {name} dot.", flush=True)

    def _corner_text(self, text):
        msg = f"Hand setup {self._corner_label}: {text}"
        if msg != getattr(self, "_last_corner_msg", None):
            self._last_corner_msg = msg
            self.ui.set(camera=msg)

    def _finish_hand_calibration(self):
        uv = [(u, v) for _, _, _, u, v in cal_targets(*self._screen, config.HAND_CAL_MARGIN)]
        points = self._hand_cal["points"]
        hand_map = fit_hand_map(points, uv, config.HAND_MIN_BOX)
        self.ui.set(target=None)
        if hand_map is None:
            # Curved fit too inconsistent: fall back to the simple rectangle
            # from the four corner dots rather than making the user redo it.
            corners = [points[i] for i in (0, 2, 4, 6)]  # TL, TR, BR, BL
            box = hand_box_from_corners(corners, config.HAND_CAL_MARGIN)
            if box is not None:
                self._hand_cal = None
                self.profile.hand_map = None
                self.profile.hand_box = [round(v, 4) for v in box]
                self.controller._save()
                self._finger_filters = None
                self._finger_prev = None
                print(f"Hand calibrated (corners only): camera area {self.profile.hand_box}.",
                      flush=True)
                self.ui.set(camera="Hand: ready")
                self._present(Feedback("Done. Point like a finger gun, and lower your thumb to click."))
                return
        if hand_map is None:
            print("Hand calibration failed (dots inconsistent or too close); starting again.",
                  flush=True)
            self._present(Feedback(
                "That didn't quite work. Let's try again: point at each dot, "
                "and keep your hand still until the beep.", ok=False))
            self._hand_cal = {"i": 0, "points": [], "cal": None}
            self._show_corner()
            return
        self._hand_cal = None
        self.profile.hand_map = hand_map
        self.profile.hand_box = hand_map["bounds"]
        self.controller._save()
        self._finger_filters = None
        self._finger_prev = None
        print(f"Hand calibrated (9 points, fit error {hand_map['error']:.3f}): "
              f"camera area {hand_map['bounds']}.", flush=True)
        self.ui.set(camera="Hand: ready")
        self._present(Feedback("Done. Point like a finger gun, and lower your thumb to click."))

    def _pointer_held(self, t) -> bool:
        """True while a pinch is happening, so nothing moves the pointer.
        (Never with two hands: the pointing hand isn't the one clicking.)"""
        if self._two_hands:
            return False
        return self._pinch_near or t < self._still_until

    def _position_at(self, when):
        """Where the pointer was at time `when` (None if unknown)."""
        for ht, hx, hy in reversed(self._history):
            if ht <= when:
                return hx, hy
        if self._history:
            return self._history[0][1:]
        return None

    def _moved(self, x, y, t):
        self._history.append((t, int(x), int(y)))
        self.controller.move_to(int(x), int(y))

    def _finger_pointer(self, hand, t):
        # Pinching keeps the hand in control (the finger bends, but the
        # user is still "pointing"), it just doesn't move.
        up = (hand is not None
              and (one_finger_up(hand) or self._pinch_near))
        # Debounce, so a finger flickering in and out doesn't fight the head pointer.
        if up != self.hand_pointing:
            if self._finger_since is None:
                self._finger_since = t
            wait = config.HAND_POINTER_START_S if up else config.HAND_POINTER_STOP_S
            if t - self._finger_since >= wait:
                self.hand_pointing = up
                self._finger_since = None
                self._finger_filters = None
                self.ui.set(camera="Hand: pointing" if up else "Hand: ready")
        else:
            self._finger_since = None

        # A raised finger is always deliberate, so it ignores "freeze"
        # (which is for the head pointer wandering while you read).
        if (not self.hand_pointing or hand is None or self.controller.grid.active
                or self._pointer_held(t)):
            self._finger_prev = None  # resume from wherever the pointer is now
            return
        if self.profile.hand_box is None and config.HAND_POINTER_RELATIVE:
            self._finger_trackpad(hand, t)
            return
        # Calibrated: where you point is where the pointer goes.
        anchor = hand[POINTER_ANCHOR]
        if self.profile.hand_map:
            x, y = apply_hand_map(self.profile.hand_map, anchor.x, anchor.y, *self._screen)
        else:
            box = ensure_min_box(self.profile.hand_box or config.HAND_POINTER_BOX,
                                 *config.HAND_MIN_BOX)
            x, y = hand_to_screen(anchor.x, anchor.y, box, *self._screen)
        if self._finger_filters is None:
            cutoff = self.profile.filter_cutoff() * config.HAND_SMOOTHING_FACTOR
            beta = config.HAND_FILTER_BETA
            self._finger_filters = (OneEuroFilter(cutoff, beta), OneEuroFilter(cutoff, beta))
        x, y = self._finger_filters[0](x, t), self._finger_filters[1](y, t)
        # Holding still: ignore the tracker's last few pixels of wobble.
        last = self._history[-1][1:] if self._history else None
        x, y = deadband(last, (x, y), config.HAND_STILL_PX)
        if last is not None and (int(x), int(y)) == last:
            return
        self._moved(x, y, t)

        if self.profile.dwell_click and self.dwell.update(x, y, t, self.profile.dwell_seconds):
            fb = self.session.run_command(Command("click"), label="Dwell click")
            self._present(fb)

    def _finger_trackpad(self, hand, t):
        if self._finger_filters is None:
            cutoff = self.profile.filter_cutoff()
            self._finger_filters = (OneEuroFilter(cutoff), OneEuroFilter(cutoff))
        # Filter in "per-mille of the image" units so the filter's tuning applies.
        fx = self._finger_filters[0]((1 - hand[POINTER_ANCHOR].x) * 1000, t) / 1000
        fy = self._finger_filters[1](hand[POINTER_ANCHOR].y * 1000, t) / 1000
        if self._finger_prev is None:
            self._finger_prev = (fx, fy, t)
            self._ptr = self.controller.position()
            return
        px, py, pt = self._finger_prev
        cam_w, cam_h = config.CAMERA_SIZE
        dx, dy = fx - px, (fy - py) * cam_h / cam_w   # same units both ways
        dist = math.hypot(dx, dy)
        if dist < config.HAND_JITTER:
            return  # tiny shake: ignore, and let slow moves add up
        gain = accel_gain(dist / max(t - pt, 1e-3), config.HAND_GAIN_SLOW,
                          config.HAND_GAIN_FAST, config.HAND_SPEED_SLOW,
                          config.HAND_SPEED_FAST)
        sw, sh = self._screen
        x = min(max(self._ptr[0] + dx * sw * gain, 0), sw - 1)
        y = min(max(self._ptr[1] + dy * sw * gain, 0), sh - 1)
        self._ptr = (x, y)
        self._finger_prev = (fx, fy, t)
        self._moved(x, y, t)
        if self.profile.dwell_click and self.dwell.update(x, y, t, self.profile.dwell_seconds):
            fb = self.session.run_command(Command("click"), label="Dwell click")
            self._present(fb)

    def _head_scroll(self, feature, t):
        dt = min(t - self._last_t, 0.2) if self._last_t else 0.0
        self._last_t = t
        speed = scroll_speed(feature[1] - self._center[1],
                             config.HEAD_SCROLL_DEAD_ZONE, config.HEAD_SCROLL_RANGE)
        if speed == 0:
            self._scroll_acc = 0.0
            return
        gain = self.profile.cursor_speed / 5  # "cursor faster/slower" tunes it too
        self._scroll_acc += speed * config.HEAD_SCROLL_MAX_RATE * gain * dt
        notches = int(self._scroll_acc)
        if notches:
            self._scroll_acc -= notches
            self.controller.scroll_by(notches)

    def _calibrate(self, feature, t):
        if self.controller.recenter_requested:
            self.controller.recenter_requested = False
            self.calibrator.reset()
            self._center = None
        status, left, center = self.calibrator.update(feature, t)
        if status == "done":
            self._center = center
            self._filters = None
            self._cal_status = None
            self.ui.set(camera=f"Camera: {self.profile.camera_pointer} pointer ready")
            print("Calibrated. Pointer ready.", flush=True)
            self._cue("ok")
            return
        text = {"countdown": f"Get ready: look at the middle of the screen in {math.ceil(left)}…",
                "measuring": f"Hold still, looking at the middle… {math.ceil(left)}",
                "hold still": "You moved. Hold still, looking at the middle…"}[status]
        if (status, math.ceil(left)) != self._cal_status:
            self._cal_status = (status, math.ceil(left))
            self.ui.set(camera=text)
            if status == "countdown":
                print(text, flush=True)

    def _double_blink(self):
        action = self.profile.blink_action
        if action == "switch" and self.scanner is not None:
            self.scanner.press()
        elif action in ("click", "switch"):
            fb = self.session.run_command(Command("click"), label="Double blink")
            self._present(fb)
