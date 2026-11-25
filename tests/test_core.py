"""
Tests for the parts that don't need a mic, speakers, camera or Ollama.
Run from the project folder:  python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402
import llm  # noqa: E402
from actions import Controller  # noqa: E402
from camera import (BlinkDetector, DwellClicker, OneEuroFilter, head_feature,  # noqa: E402
                    to_screen)
from commands import Command, parse  # noqa: E402
from grid import GridState  # noqa: E402
from llm import Assistant, AssistantReply  # noqa: E402
from session import Session  # noqa: E402
from switch_scan import MENU, SwitchScanner  # noqa: E402
from ui_elements import Element, best_match  # noqa: E402
from user_profile import Profile  # noqa: E402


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
        self.assertNotIn("hotkey('alt', 'f4')", self.ctl.log)
        self.ctl.execute(Command("confirm", "yes"))
        self.assertIn("hotkey('alt', 'f4')", self.ctl.log)

    def test_other_command_cancels_pending(self):
        self.ctl.execute(Command("close_window"))
        self.ctl.execute(Command("click"))
        self.ctl.execute(Command("confirm", "yes"))
        self.assertNotIn("hotkey('alt', 'f4')", self.ctl.log)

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
        self.assertNotIn("hotkey('alt', 'f4')", self.ctl.log)
        self.assertNotIn("click()", self.ctl.log)  # agent stopped and waited

    def test_bad_ai_command_is_ignored(self):
        s = Session(self.ctl, FakeAssistant([["format the hard drive"]]))
        s.handle("do something weird")
        self.assertEqual(self.ctl.log, [])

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

    def test_multi_step_with_screen_reading(self):
        a, sent = self.scripted([
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "run_command", "arguments": {"commands": ["open outlook"]}}}]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "read_screen", "arguments": {}}}]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "run_command",
                              "arguments": {"commands": ["click reply", "type I'll be late"]}}}]},
            {"role": "assistant", "content": "I replied to the email."},
        ])
        old_delay, config.AGENT_STEP_DELAY_S = config.AGENT_STEP_DELAY_S, 0
        try:
            s = Session(self.ctl, a, read_screen=lambda: "- Button: Reply")
            fb = s.handle("reply to the last email saying I'll be late")
        finally:
            config.AGENT_STEP_DELAY_S = old_delay
        self.assertEqual(fb.speech, "I replied to the email.")
        self.assertIn("click_element('reply')", self.ctl.log)
        self.assertIn("- Button: Reply", sent[2][-1]["content"])  # screen fed back

    def test_inline_json_tool_call(self):
        calls = llm._inline_tool_call('```json\n{"name": "run_command", '
                                      '"arguments": {"commands": ["zoom in"]}}\n```')
        self.assertEqual(calls, [("run_command", {"commands": ["zoom in"]})])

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
