"""
Webcam control: no special hardware, just the laptop's camera.

- Head pointer: the nose works like a joystick. Moving the head moves the
  pointer. Essentially a free software head mouse.
- Eye pointer (experimental): follows where the iris sits in the eye.
  Webcam gaze is only accurate to a few centimetres, so pair it with zoom,
  the mouse grid or big buttons.
- Double blink = click (or "select" in switch scanning).
  Long blink (eyes shut ~1 s) = freeze / unfreeze the pointer, so the user
  can read or rest without the cursor wandering.
- Dwell click (optional): hold the pointer still to click, for people who
  can't blink on purpose.
- Tremor filter: a One-Euro filter smooths shaky movement but stays
  responsive to deliberate, faster movement.

Face tracking is Google MediaPipe Face Landmarker (runs locally on the CPU;
the camera image never leaves the computer).
"""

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


# ---- the camera loop (needs opencv + mediapipe) ----------------------------

class CameraInput:
    def __init__(self, session, presenter, ui, scanner=None):
        self.session = session
        self.controller = session.controller
        self.profile = session.profile
        self.presenter = presenter
        self.ui = ui
        self.scanner = scanner
        self.blinks = BlinkDetector(close_t=config.BLINK_CLOSED, open_t=config.BLINK_OPEN)
        self.dwell = DwellClicker(config.DWELL_RADIUS_PX)
        self._center = None
        self._calibration = []
        self._filters = None
        self._smoothing_used = None

    def start(self):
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
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError("no camera found")
        screen_w, screen_h = self.controller.screen_size()
        print("Camera on. Look at the middle of the screen.")
        self.ui.set(camera="Camera: look at the middle of the screen")
        last_seen = time.monotonic()

        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                t = time.monotonic()
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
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
                self._on_frame(lm, closed, t, screen_w, screen_h)

    def _on_frame(self, lm, closed, t, screen_w, screen_h):
        event = self.blinks.update(closed, t)
        if event == "double":
            self._double_blink()
        elif event == "long":
            self.controller.camera_paused = not self.controller.camera_paused
            self.presenter.present(Feedback(
                "Pointer frozen." if self.controller.camera_paused else "Pointer moving."))

        mode = self.profile.camera_pointer
        if mode == "off" or self.controller.camera_paused or self.controller.grid.active:
            return
        if closed > config.BLINK_OPEN:
            return  # hold still during blinks so the click lands where you looked

        feature = head_feature(lm) if mode == "head" else eye_feature(lm)

        if self.controller.recenter_requested or self._center is None:
            self._calibrate(feature)
            return

        ranges = config.HEAD_RANGE if mode == "head" else config.EYE_RANGE
        gain = self.profile.cursor_speed / 5
        x, y = to_screen(feature, self._center, ranges, gain, screen_w, screen_h)

        if self._filters is None or self._smoothing_used != self.profile.smoothing:
            cutoff = self.profile.filter_cutoff()
            self._filters = (OneEuroFilter(cutoff), OneEuroFilter(cutoff))
            self._smoothing_used = self.profile.smoothing
        x, y = self._filters[0](x, t), self._filters[1](y, t)
        self.controller.move_to(int(x), int(y))

        if self.profile.dwell_click and self.dwell.update(x, y, t, self.profile.dwell_seconds):
            fb = self.session.run_command(Command("click"), label="Dwell click")
            self.presenter.present(fb)

    def _calibrate(self, feature):
        if self.controller.recenter_requested:
            self._calibration = []
            self.controller.recenter_requested = False
            self._center = None
        self._calibration.append(feature)
        if len(self._calibration) >= config.CALIBRATION_FRAMES:
            n = len(self._calibration)
            self._center = (sum(f[0] for f in self._calibration) / n,
                            sum(f[1] for f in self._calibration) / n)
            self._calibration = []
            self._filters = None
            self.ui.set(camera=f"Camera: {self.profile.camera_pointer} pointer ready")
            self.presenter.cue("ok")

    def _double_blink(self):
        action = self.profile.blink_action
        if action == "switch" and self.scanner is not None:
            self.scanner.press()
        elif action in ("click", "switch"):
            fb = self.session.run_command(Command("click"), label="Double blink")
            self.presenter.present(fb)
