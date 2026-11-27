"""
Tests for the parts that don't need a mic, speakers, camera or Ollama.
Run from the project folder:  python -m unittest discover tests
"""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402
import llm  # noqa: E402
from actions import Controller  # noqa: E402
from camera import (BlinkDetector, Calibrator, DwellClicker, OneEuroFilter, head_feature,  # noqa: E402
                    PinchGesture, hand_to_screen, one_finger_up, pinch_ratio,
                    scroll_speed, to_screen)
from actions import IS_MAC  # noqa: E402
from commands import Command, parse, parse_steps  # noqa: E402
from grid import GridState  # noqa: E402
from llm import Assistant, AssistantReply  # noqa: E402
from session import Session  # noqa: E402
from switch_scan import MENU, SwitchScanner  # noqa: E402
from ui_elements import Element, best_match  # noqa: E402
from user_profile import Profile  # noqa: E402


CLOSE_KEYS = "hotkey('command', 'w')" if IS_MAC else CLOSE_KEYS


# ---- parsing --------------------------------------------------------------

class ParseTests(unittest.TestCase):
    def check(self, said, name, arg=None, amount=None, custom=None):
        cmd = parse(said, custom_phrases=custom)
        self.assertIsNotNone(cmd, f"{said!r} wasn't recognised")
        self.assertEqual((cmd.name, cmd.arg, cmd.amount), (name, arg, amount), said)

    def test_whisper_style_punctuation(self):
        self.check("Click.", "click")
        self.check("Double-click.", "double_click")
        self.check("Right click!", "right_click")
        self.check("Please click", "click")
        self.check("click it please", "click")

    def test_scroll(self):
        self.check("Scroll down.", "scroll", "down", 3)
        self.check("scroll up 5", "scroll", "up", 5)
        self.check("scroll down a lot", "scroll", "down", 10)

    def test_apps_and_dashboard(self):
        self.check("Open Word.", "open_app", "word")
        self.check("Open the dashboard", "dashboard", "show")
        self.check("start dictation", "dictation", "on")

    def test_type_keeps_original_case(self):
        self.check("Type Hello World.", "type_text", "Hello World")

    def test_keys_not_swallowed_by_click_by_name(self):
        self.check("press enter", "key", "enter")
        self.check("select all", "hotkey", "ctrl+a")

    def test_settings(self):
        self.check("Cursor slower.", "cursor_speed", "slower")
        self.check("set cursor speed to 7", "cursor_speed", "set", 7)
        self.check("I'm tired.", "rest_mode", "on")
        self.check("talk more", "verbose", "more")
        self.check("sounds off", "sounds", "off")
        self.check("voice off", "speech", "off")

    def test_voice_only_pointing(self):
        self.check("Show grid.", "grid", "show")
        self.check("Five.", "number", amount=5)
        self.check("for", "number", amount=4)      # Whisper homophone
        self.check("Click Send.", "click_element", "send")
        self.check("click on the reply button", "click_element", "reply")
        self.check("move left a little", "move", "left", 2)

    def test_camera_commands(self):
        self.check("head mode", "pointer_mode", "head")
        self.check("eye tracking", "pointer_mode", "eyes")
        self.check("freeze", "freeze", "on")
        self.check("steadier", "smoothing", "more")
        self.check("dwell on", "dwell", "on")
        self.check("blink switch", "blink", "switch")

    def test_fuzzy_near_misses(self):
        self.check("scroll town", "scroll", "down", 3)
        self.check("klick", "click")
        self.check("zoom inn", "zoom", "in")

    def test_fuzzy_ignores_long_sentences(self):
        self.assertIsNone(parse("could you scroll town the page and find my email"))

    def test_personal_phrases(self):
        custom = {"tap": "click", "boom": "double click"}
        self.check("Tap.", "click", custom=custom)
        self.check("boom", "double_click", custom=custom)

    def test_learn_phrase(self):
        cmd = parse("When I say tap, do click")
        self.assertEqual((cmd.name, cmd.arg, cmd.target), ("learn", "tap", "click"))

    def test_multi_step_requests_go_to_ai(self):
        self.check("open my email", "open_app", "email")
        self.assertIsNone(parse("open my email and reply to anna"))
        self.assertIsNone(parse("click reply then type I'll be late"))

    def test_unrecognised_goes_to_ai(self):
        self.assertIsNone(parse("what's the weather like tomorrow"))
        self.assertIsNone(parse("¿puedes abrir mi correo?"))
        self.assertIsNone(parse(""))


# ---- controller -----------------------------------------------------------

class TempProfileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old = config.PROFILE_PATH
        config.PROFILE_PATH = os.path.join(self.tmp.name, "profile.json")
        self.profile = Profile()
        self.ctl = Controller(self.profile, dry_run=True)

    def tearDown(self):
        config.PROFILE_PATH = self._old
        self.tmp.cleanup()


class ControllerTests(TempProfileTest):
    def test_click_is_silent_unless_verbose(self):
        self.assertIsNone(self.ctl.execute(Command("click")).speech)
        self.ctl.execute(Command("verbose", "more"))
        self.assertEqual(self.ctl.execute(Command("click")).speech, "Clicked.")

    def test_close_requires_confirmation(self):
        fb = self.ctl.execute(Command("close_window"))
        self.assertIn("yes or no", fb.speech)
        self.assertNotIn(CLOSE_KEYS, self.ctl.log)
        self.ctl.execute(Command("confirm", "yes"))
        self.assertIn(CLOSE_KEYS, self.ctl.log)

    def test_other_command_cancels_pending(self):
        self.ctl.execute(Command("close_window"))
        self.ctl.execute(Command("click"))
        self.ctl.execute(Command("confirm", "yes"))
        self.assertNotIn(CLOSE_KEYS, self.ctl.log)

    def test_repeat(self):
        self.ctl.execute(Command("scroll", "down", 2))
        self.ctl.execute(Command("repeat"))
        self.assertEqual(sum("scroll" in e for e in self.ctl.log), 2)

    def test_cursor_speed_clamped_and_saved(self):
        for _ in range(20):
            self.ctl.execute(Command("cursor_speed", "faster"))
        self.assertEqual(self.profile.cursor_speed, 10)
        self.assertEqual(Profile.load().cursor_speed, 10)

    def test_rest_mode_round_trip(self):
        self.profile.cursor_speed = 6
        self.ctl.execute(Command("rest_mode", "on"))
        self.assertEqual(self.profile.cursor_speed, 4)
        self.ctl.execute(Command("rest_mode", "off"))
        self.assertEqual(self.profile.cursor_speed, 6)

    def test_learn_and_forget(self):
        fb = self.ctl.execute(parse("when I say tap do click"))
        self.assertTrue(fb.ok)
        self.assertEqual(Profile.load().custom_phrases, {"tap": "click"})
        self.ctl.execute(parse("forget tap"))
        self.assertEqual(self.profile.custom_phrases, {})

    def test_learn_rejects_unknown_command(self):
        fb = self.ctl.execute(parse("when I say boom do explode"))
        self.assertFalse(fb.ok)
        self.assertEqual(self.profile.custom_phrases, {})

    def test_grid_then_click(self):
        self.ctl.execute(Command("grid", "show"))
        self.ctl.execute(Command("number", amount=5))     # middle of 1920x1080
        self.ctl.execute(Command("click"))
        self.assertIn("moveTo(960, 540)", self.ctl.log)
        self.assertEqual(self.ctl.log[-1], "click()")
        self.assertFalse(self.ctl.grid.active)

    def test_no_cancels_grid(self):
        self.ctl.execute(Command("grid", "show"))
        self.ctl.execute(Command("confirm", "no"))
        self.assertFalse(self.ctl.grid.active)

    def test_number_without_grid(self):
        self.assertFalse(self.ctl.execute(Command("number", amount=3)).ok)


class GridTests(unittest.TestCase):
    def test_three_levels_reach_small_area(self):
        g = GridState()
        g.start(1920, 1080)
        for n in (9, 1, 5):
            g.select(n)
        x, y, w, h = g.rect
        self.assertAlmostEqual(w, 1920 / 27)
        self.assertEqual(g.center(), (int(1280 + 1920 / 9 / 3 * 1.5), int(720 + 1080 / 9 / 3 * 1.5)))


class HeadScrollTests(unittest.TestCase):
    def test_dead_zone_then_proportional(self):
        self.assertEqual(scroll_speed(0.03, 0.06, 0.2), 0.0)    # small nod: nothing
        self.assertAlmostEqual(scroll_speed(0.16, 0.06, 0.2), 0.5)  # tilt down: half speed
        self.assertAlmostEqual(scroll_speed(-0.16, 0.06, 0.2), -0.5)  # tilt up
        self.assertEqual(scroll_speed(1.0, 0.06, 0.2), 1.0)     # capped

    def test_voice_command(self):
        self.assertEqual(parse("scroll mode"), Command("pointer_mode", "scroll"))
        self.assertEqual(parse("head scrolling"), Command("pointer_mode", "scroll"))
        self.assertEqual(parse("scroll down").name, "scroll")    # unchanged


def fake_hand(up):
    """Hand pointing upward; `up` = which of index/middle/ring/little are raised."""
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    pts[0] = SimpleNamespace(x=0.5, y=0.9)                       # wrist
    for (tip, joint), raised in zip([(8, 6), (12, 10), (16, 14), (20, 18)], up):
        pts[joint] = SimpleNamespace(x=0.5, y=0.6)
        pts[tip] = SimpleNamespace(x=0.5, y=0.4 if raised else 0.7)
    return pts


class HintEchoTests(unittest.TestCase):
    def test_echo_detected(self):
        import importlib, types
        sys.modules.setdefault("faster_whisper", types.SimpleNamespace(WhisperModel=None))
        t = importlib.import_module("transcribe")
        hint = "Click. Double click. Right click. Scroll down."
        self.assertTrue(t.is_hint_echo("Click. Double click.", hint))
        self.assertFalse(t.is_hint_echo("Double click.", hint))        # one command: real
        self.assertFalse(t.is_hint_echo("Scroll down. Click.", hint))  # not in hint order

    def test_repeat_loop_detected(self):
        import importlib
        t = importlib.import_module("transcribe")
        self.assertTrue(t.is_repeat_loop("Zoom in. Zoom in. Zoom in. Zoom in. Zoom in."))
        self.assertFalse(t.is_repeat_loop("Open Chrome. Open Chrome."))  # twice is allowed
        self.assertFalse(t.is_repeat_loop("Scroll down. Scroll down. Click."))


class FingerPointerTests(unittest.TestCase):
    def test_one_finger(self):
        self.assertTrue(one_finger_up(fake_hand([True, False, False, False])))
        self.assertFalse(one_finger_up(fake_hand([True, True, False, False])))   # two fingers
        self.assertFalse(one_finger_up(fake_hand([False, False, False, False])))  # fist
        self.assertFalse(one_finger_up(fake_hand([True, True, True, True])))     # open hand

    def test_hand_box_from_corners(self):
        from camera import corner_targets, hand_box_from_corners
        # User reaches 0.3..0.7 of the picture for dots inset 10% from the edges.
        box = hand_box_from_corners([(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)], 0.1)
        self.assertEqual([round(v, 3) for v in box], [0.25, 0.25, 0.75, 0.75])
        # ...so pointing where the top-left dot was lands on the top-left dot.
        tx, ty = corner_targets(1001, 1001, 0.1)[0]
        x, y = hand_to_screen(1 - 0.3, 0.3, box, 1001, 1001)
        self.assertAlmostEqual(x, tx, delta=2)
        self.assertAlmostEqual(y, ty, delta=2)
        self.assertIsNone(hand_box_from_corners([(0.5, 0.5)] * 4, 0.1))  # didn't move

    def test_acceleration(self):
        from camera import accel_gain
        self.assertEqual(accel_gain(0.01, 0.4, 2.5, 0.08, 0.8), 0.4)   # slow: precise
        self.assertEqual(accel_gain(2.0, 0.4, 2.5, 0.08, 0.8), 2.5)    # fast: far
        self.assertAlmostEqual(accel_gain(0.44, 0.4, 2.5, 0.08, 0.8), 1.45)

    def test_mapping_is_mirrored_and_clamped(self):
        box = (0.2, 0.15, 0.8, 0.7)
        self.assertEqual(hand_to_screen(0.8, 0.15, box, 1001, 501), (0, 0))      # your left, top
        self.assertEqual(hand_to_screen(0.2, 0.7, box, 1001, 501), (1000, 500))  # your right, bottom
        self.assertEqual(hand_to_screen(0.0, 1.0, box, 1001, 501), (1000, 500))  # outside: clamped


class EyeBaselineTests(unittest.TestCase):
    def test_thresholds_follow_your_open_eyes(self):
        from camera import EyeBaseline
        eyes = EyeBaseline(closed_above=0.3, open_above=0.12)
        for _ in range(40):
            close_t, open_t = eyes.update(0.33)      # laptop camera: open eyes read 0.33
        self.assertAlmostEqual(close_t, 0.63)
        self.assertAlmostEqual(open_t, 0.45)
        self.assertLess(0.33, open_t)                 # open eyes no longer count as closed
        for _ in range(3):
            eyes.update(0.9)                          # a blink barely moves the baseline
        self.assertAlmostEqual(eyes.update(0.33)[0], 0.63)


class CalibratorTests(unittest.TestCase):
    def test_counts_down_then_measures(self):
        c = Calibrator(delay_s=3, duration_s=2, still=0.04)
        self.assertEqual(c.update((0.0, 0.0), 0.0)[0], "countdown")
        self.assertEqual(c.update((0.5, 0.5), 2.9)[0], "countdown")   # moving is fine here
        self.assertEqual(c.update((0.1, 0.1), 3.0)[0], "measuring")
        self.assertEqual(c.update((0.11, 0.1), 4.0)[0], "measuring")
        status, _, center = c.update((0.1, 0.11), 5.0)
        self.assertEqual(status, "done")
        self.assertAlmostEqual(center[0], 0.1033, places=3)

    def test_moving_restarts_measurement(self):
        c = Calibrator(delay_s=0, duration_s=2, still=0.04)
        c.update((0.0, 0.0), 0.0)
        self.assertEqual(c.update((0.3, 0.0), 1.5)[0], "hold still")
        self.assertEqual(c.update((0.3, 0.0), 3.0)[0], "measuring")   # 1.5 s since restart
        self.assertEqual(c.update((0.3, 0.0), 3.6)[0], "done")


class PinchTests(unittest.TestCase):
    def run_frames(self, g, frames):
        """frames: (t, ratio, y). Returns the events that fired."""
        return [g.update(r, y, t) for t, r, y in frames]

    def test_ratio_ignores_distance_to_camera(self):
        def hand(scale):
            pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
            pts[0] = SimpleNamespace(x=0.5, y=0.5 + 0.2 * scale)   # wrist
            pts[4] = SimpleNamespace(x=0.5, y=0.5)                  # thumb tip
            pts[8] = SimpleNamespace(x=0.5 + 0.02 * scale, y=0.5)   # index tip
            return pts
        self.assertAlmostEqual(pinch_ratio(hand(1)), pinch_ratio(hand(2)))

    def test_hold_grabs_and_scrolls_then_releases(self):
        g = PinchGesture(hold_s=0.3)
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.4, 0.1, 0.5), (0.5, 0.1, 0.45),
                                  (0.6, 1.0, 0.45)])
        self.assertEqual(out[1][0], "grab")
        self.assertAlmostEqual(out[2][1], -0.05)   # hand moved up
        self.assertEqual(out[3][0], "release")

    def test_double_pinch(self):
        g = PinchGesture()
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.1, 1.0, 0.5),
                                  (0.3, 0.1, 0.5), (0.4, 1.0, 0.5)])
        self.assertEqual([e for e, _ in out], [None, None, None, "double"])

    def test_flicker_is_not_a_pinch(self):
        g = PinchGesture()
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.03, 1.0, 0.5),
                                  (0.2, 0.1, 0.5), (0.23, 1.0, 0.5)])
        self.assertTrue(all(e is None for e, _ in out))

    def test_single_pinch_is_a_tap_once_no_second_follows(self):
        g = PinchGesture()
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.15, 1.0, 0.5),   # pinch
                                  (0.5, 1.0, 0.5),                     # still waiting
                                  (1.0, 1.0, 0.5), (1.1, 1.0, 0.5)])
        self.assertEqual([e for e, _ in out], [None, None, None, "tap", None])

    def test_slow_natural_double_pinch(self):
        # Pinches of ~0.45 s with a 0.3 s gap (what the camera log showed).
        g = PinchGesture()
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.45, 1.0, 0.5),
                                  (0.75, 0.1, 0.5), (1.2, 1.0, 0.5)])
        self.assertEqual([e for e, _ in out], [None, None, None, "double"])

    def test_longer_pinch_is_still_a_click(self):
        g = PinchGesture()
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.45, 1.0, 0.5), (1.2, 1.0, 0.5)])
        self.assertEqual([e for e, _ in out], [None, None, "tap"])

    def test_double_pinch_is_not_also_a_tap(self):
        g = PinchGesture()
        out = self.run_frames(g, [(0.0, 0.1, 0.5), (0.15, 1.0, 0.5),
                                  (0.3, 0.1, 0.5), (0.45, 1.0, 0.5), (2.0, 1.0, 0.5)])
        self.assertEqual([e for e, _ in out], [None, None, None, "double", None])

    def test_hand_leaving_view_releases(self):
        g = PinchGesture(hold_s=0.3)
        self.run_frames(g, [(0.0, 0.1, 0.5), (0.4, 0.1, 0.5)])
        self.assertEqual(g.update(None, 0.0, 0.5)[0], "release")

    def test_input_choice(self):
        from commands import input_choice
        self.assertEqual(input_choice("My head."), "head")
        self.assertEqual(input_choice("I'm using my hand"), "hand")
        self.assertEqual(input_choice("both please"), "both")
        self.assertIsNone(input_choice("banana"))
        self.assertEqual(parse("use my hand"), Command("input_mode", "hand"))

    def test_calibrate_command(self):
        self.assertEqual(parse("calibrate hand"), Command("calibrate_hand"))
        self.assertEqual(parse("recalibrate my finger"), Command("calibrate_hand"))

    def test_voice_command(self):
        self.assertEqual(parse("hands off"), Command("hands", "off"))
        self.assertEqual(parse("hand gestures on"), Command("hands", "on"))


# ---- session, dictation and the AI ---------------------------------------

class FakeAssistant:
    """Runs a scripted list of command batches through the real executor."""

    def __init__(self, batches, text="Done."):
        self.batches = batches
        self.text = text

    def ask(self, text, execute, read_screen=None):
        reply = AssistantReply()
        for batch in self.batches:
            results, stop = execute(batch)
            reply.commands += batch
            if stop:
                reply.text = results[-1]
                return reply
        reply.text = self.text
        return reply


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class SessionTests(TempProfileTest):
    def test_ai_commands_run_through_same_controller(self):
        s = Session(self.ctl, FakeAssistant([["cursor slower", "open outlook"]]))
        fb = s.handle("could you make the pointer a bit slower and open my email")
        self.assertEqual(self.profile.cursor_speed, 4)
        self.assertTrue(any("outlook" in e for e in self.ctl.log))
        self.assertEqual(fb.speech, "Done.")

    def test_ai_cannot_bypass_confirmation(self):
        s = Session(self.ctl, FakeAssistant([["close window"], ["click"]]))
        fb = s.handle("get rid of this")
        self.assertIn("yes or no", fb.speech)
        self.assertNotIn(CLOSE_KEYS, self.ctl.log)
        self.assertNotIn("click()", self.ctl.log)  # agent stopped and waited

    def test_bad_ai_command_is_ignored(self):
        s = Session(self.ctl, FakeAssistant([["format the hard drive"]]))
        s.handle("do something weird")
        self.assertEqual(self.ctl.log, [])

    def test_command_chain_skips_the_ai(self):
        s = Session(self.ctl, FakeAssistant([["format the hard drive"]]))
        s.handle("open safari and zoom in")
        self.assertTrue(any("safari" in e.lower() for e in self.ctl.log))
        self.assertGreater(len(self.ctl.log), 1)

    def test_chain_parsing(self):
        self.assertEqual([c.name for c in parse_steps("scroll down twice then press enter")],
                         ["scroll", "scroll", "key"])
        self.assertIsNone(parse_steps("click save and exit"))        # "exit" unknown -> AI
        self.assertIsNone(parse_steps("type hi and press enter"))    # ambiguous -> AI
        self.assertEqual(parse_steps("open notes and type fish and chips")[-1].arg,
                         "fish and chips")

    def test_whisper_repeat_is_collapsed(self):
        Session(self.ctl).handle("Open Chrome. Open Chrome.")
        self.assertFalse(any("open chrome" in e.lower() for e in self.ctl.log))
        self.assertTrue(any("chrome" in e.lower() for e in self.ctl.log))

    def test_personal_phrase_in_session(self):
        self.profile.custom_phrases["tap"] = "click"
        Session(self.ctl).handle("Tap.")
        self.assertIn("click()", self.ctl.log)

    def test_dictation(self):
        s = Session(self.ctl)
        s.handle("start dictation")
        s.handle("Dear Anna, I'll be late.")
        s.handle("new line")
        s.handle("click")                   # typed, not clicked, while dictating
        s.handle("stop dictation")
        s.handle("click")
        self.assertIn("write" + str(("Dear Anna, I'll be late. ",)), self.ctl.log)
        self.assertIn("press('enter',)", self.ctl.log)
        self.assertIn("write('click ',)", self.ctl.log)
        self.assertEqual(self.ctl.log[-1], "click()")

    def test_works_without_ai(self):
        s = Session(self.ctl, assistant=None)
        self.assertTrue(s.handle("click").ok)
        self.assertFalse(s.handle("tell me a joke").ok)

    def test_hint_after_repeated_misses(self):
        s = Session(self.ctl, assistant=None)
        s.handle("blah blah blah")
        s.handle("blah blah blah")
        self.assertIn("having trouble", s.handle("blah blah blah").speech)

    def test_break_reminder_once_per_interval(self):
        clock = FakeClock()
        s = Session(self.ctl, clock=clock)
        limit = config.BREAK_REMINDER_MINUTES * 60
        s.handle("click")
        for t in range(60, limit, 300):
            clock.t = t
            self.assertIsNone(s.handle("click").speech)
        clock.t = limit
        self.assertIn("working for", s.handle("click").speech)
        clock.t = limit + 60
        self.assertIsNone(s.handle("click").speech)


class OllamaAgentTests(TempProfileTest):
    def scripted(self, responses):
        a = Assistant()
        replies = iter(responses)
        sent = []

        def fake_chat(messages):
            sent.append(list(messages))
            return next(replies)
        a._chat = fake_chat
        return a, sent

    @staticmethod
    def said(*commands):
        return {"role": "assistant", "content": json.dumps({"commands": list(commands)})}

    def test_multi_step_with_screen_reading(self):
        a, sent = self.scripted([
            self.said("open outlook", "read screen"),
            self.said("click reply", "type I'll be late"),
        ])
        old_delay, config.AGENT_STEP_DELAY_S = config.AGENT_STEP_DELAY_S, 0
        try:
            s = Session(self.ctl, a, read_screen=lambda: "- Button: Reply")
            fb = s.handle("reply to the last email saying I'll be late")
        finally:
            config.AGENT_STEP_DELAY_S = old_delay
        self.assertIsNone(fb.speech)  # success is silent: the user can see it
        self.assertTrue(fb.ok)
        self.assertTrue(any("outlook" in e for e in self.ctl.log))
        self.assertIn("click_element('reply')", self.ctl.log)
        self.assertIn("- Button: Reply", sent[1][-1]["content"])  # screen fed back

    def test_ai_question_is_spoken(self):
        a, _ = self.scripted([self.said("ask Which file should I delete?")])
        fb = Session(self.ctl, a).handle("delete it")
        self.assertEqual(fb.speech, "Which file should I delete?")
        self.assertEqual(self.ctl.log, [])

    def test_small_model_slips_are_repaired(self):
        self.assertEqual(llm.clean_commands(["type", "hello world", "press enter."]),
                         ["type hello world", "press enter"])
        self.assertEqual(llm.clean_commands(["open", "notes", "format the hard drive"]),
                         ["open notes"])

    def test_commands_extracted_from_messy_reply(self):
        msg = {"content": '```json\n{"commands": ["zoom in"]}\n```'}
        self.assertEqual(llm.extract_commands(msg), ["zoom in"])
        self.assertEqual(llm.extract_commands({"content": "sure!"}), [])

    def test_nothing_usable_is_a_failure(self):
        a, _ = self.scripted([self.said("format the hard drive")])
        reply = a.ask("do something weird", lambda c: ([], False))
        self.assertFalse(reply.ok)

    def test_ollama_not_running(self):
        a = Assistant(host="http://127.0.0.1:9")
        reply = a.ask("hello", lambda c: ([], False))
        self.assertFalse(reply.ok)
        self.assertIn("isn't running", reply.text)


class UiElementTests(unittest.TestCase):
    ELEMENTS = [Element("Reply", "Button", (1, 1)), Element("Reply all", "Button", (2, 2)),
                Element("Forward", "Button", (3, 3)), Element("Search mail", "Edit", (4, 4))]

    def test_matching(self):
        self.assertEqual(best_match("reply", self.ELEMENTS).name, "Reply")
        self.assertEqual(best_match("search", self.ELEMENTS).name, "Search mail")
        self.assertEqual(best_match("forwrd", self.ELEMENTS).name, "Forward")
        self.assertIsNone(best_match("delete", self.ELEMENTS))


# ---- switch scanning ------------------------------------------------------

class FakeUI:
    def __init__(self):
        self.last = {}

    def set(self, **fields):
        self.last.update(fields)


class FakePresenter:
    def __init__(self):
        self.shown = []

    def present(self, fb):
        self.shown.append(fb)

    def cue(self, kind):
        pass


class SwitchTests(TempProfileTest):
    def make(self, mode):
        ui = FakeUI()
        s = Session(self.ctl)
        return SwitchScanner(s, FakePresenter(), ui, mode=mode, auto=False), ui

    def test_one_switch(self):
        sc, ui = self.make("one")
        sc.press()                       # start
        self.assertEqual(ui.last["scan"][0], MENU[0][0])
        sc.tick()
        sc.tick()                        # now on "Right click"
        sc.press()
        self.assertIn("rightClick()", self.ctl.log)
        self.assertFalse(sc.scanning)

    def test_two_switch(self):
        sc, ui = self.make("two")
        sc.next()
        sc.next()                        # Double click
        sc.press()
        self.assertIn("doubleClick()", self.ctl.log)

    def test_grid_by_switch(self):
        sc, ui = self.make("one")
        sc.press()
        for _ in range(3):
            sc.tick()                    # "Point with grid"
        sc.press()
        self.assertTrue(self.ctl.grid.active)
        self.assertTrue(sc.scanning)     # continues with the grid squares
        self.assertEqual(ui.last["scan"][0], "Square 1")
        sc.press()                       # square 1
        sc.press()                       # restart scan...
        for _ in range(9):
            sc.tick()                    # "Click here"
        sc.press()
        self.assertEqual(self.ctl.log[-1], "click()")
        self.assertFalse(self.ctl.grid.active)

    def test_stops_after_idle_cycles(self):
        sc, ui = self.make("one")
        sc.press()
        for _ in range(len(MENU) * config.SCAN_MAX_CYCLES):
            sc.tick()
        self.assertFalse(sc.scanning)
        self.assertIsNone(ui.last["scan"])


# ---- camera maths ---------------------------------------------------------

class BlinkTests(unittest.TestCase):
    def run_blinks(self, pattern, step=0.033):
        """pattern: list of (closed?, seconds)."""
        d, t, events = BlinkDetector(), 0.0, []
        for closed, secs in pattern:
            for _ in range(int(secs / step)):
                t += step
                e = d.update(0.9 if closed else 0.05, t)
                if e:
                    events.append(e)
        return events

    def test_single_natural_blink_does_nothing(self):
        self.assertEqual(self.run_blinks([(False, 1), (True, 0.15), (False, 2)]), [])

    def test_double_blink(self):
        events = self.run_blinks([(False, 1), (True, 0.2), (False, 0.25),
                                  (True, 0.2), (False, 1)])
        self.assertEqual(events, ["double"])

    def test_blinks_far_apart_are_not_double(self):
        events = self.run_blinks([(False, 1), (True, 0.2), (False, 1.5),
                                  (True, 0.2), (False, 1)])
        self.assertEqual(events, [])

    def test_long_close(self):
        self.assertEqual(self.run_blinks([(False, 1), (True, 1.3), (False, 1)]), ["long"])


class FilterAndPointerTests(unittest.TestCase):
    def test_one_euro_reduces_tremor(self):
        import math
        f = OneEuroFilter(min_cutoff=0.5)
        raw, out = [], []
        for i in range(300):            # 8 Hz, ±10 px tremor around x=500
            t = i / 30
            x = 500 + 10 * math.sin(2 * math.pi * 8 * t)
            raw.append(x)
            out.append(f(x, t))
        spread = lambda v: max(v[100:]) - min(v[100:])  # noqa: E731
        self.assertLess(spread(out), spread(raw) / 3)

    def test_dwell(self):
        d = DwellClicker(30)
        self.assertFalse(d.update(100, 100, 0.0, 1.0))
        self.assertFalse(d.update(105, 102, 0.5, 1.0))
        self.assertTrue(d.update(103, 99, 1.1, 1.0))
        self.assertFalse(d.update(103, 99, 2.5, 1.0))    # once per stop
        self.assertFalse(d.update(300, 300, 2.6, 1.0))   # moved away: re-arms

    def test_head_feature_and_mapping(self):
        def lm(points):
            pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
            for i, (x, y) in points.items():
                pts[i] = SimpleNamespace(x=x, y=y)
            return pts
        eyes = {33: (0.45, 0.4), 263: (0.55, 0.4)}
        centre = head_feature(lm({**eyes, 1: (0.50, 0.45)}))
        turned = head_feature(lm({**eyes, 1: (0.48, 0.45)}))   # nose moved image-left
        self.assertEqual(to_screen(centre, centre, config.HEAD_RANGE, 1, 1920, 1080), (960, 540))
        x, y = to_screen(turned, centre, config.HEAD_RANGE, 1, 1920, 1080)
        self.assertGreater(x, 960)       # = user turned right: pointer goes right
        self.assertEqual(y, 540)


if __name__ == "__main__":
    unittest.main()
