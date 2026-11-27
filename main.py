"""
Accessible computer control, built to cover as many people as possible.
Every input can be used alone or combined:

  voice   - commands, mouse grid, "click <button>", dictation, and a local AI
            agent for multi-step tasks. Enough to run the whole computer.
  switch  - one or two adaptive buttons scan through a menu (no speech needed)
  camera  - head or eye pointer, double blink to click, dwell click
  (and any head mouse, such as Quha Zono, works alongside all of the above)

    python main.py                 # voice + dashboard
    python main.py --camera        # add webcam pointer and blinks
    python main.py --switch one    # one-switch scanning (key F8)
    python main.py --switch two    # two-switch scanning (F9 next, F8 select)
    python main.py --no-voice --camera --switch one   # no speech at all
    python main.py --text          # type commands instead of speaking
    python main.py --dry-run       # log actions instead of performing them
"""

import argparse
import sys
import threading
import time

import config
from actions import Controller
from dashboard import GridView, NullDashboard
from feedback import Presenter
from session import Session
from user_profile import Profile


def make_assistant():
    from llm import Assistant
    assistant = Assistant()
    assistant.warm_up()  # load the model now, not on the first request
    return assistant


def screen_reader():
    try:
        import ui_elements
        return ui_elements.describe_screen
    except Exception as e:
        print(f"Screen reading unavailable ({e}).")
        return None


def audio_output():
    """(speak, beep), or (None, None) if audio packages / models are missing."""
    try:
        from speak import beep, speak
        return speak, beep
    except Exception as e:
        print(f"Audio output unavailable ({e}). Feedback is visual only.")
        return None, None


def voice_loop(session: Session, presenter: Presenter, ui):
    # Heavy imports here so other modes work without the audio models.
    from transcribe import transcribe
    from wake_word import WakeWordListener

    listener = WakeWordListener()
    profile = session.profile
    wake = config.WAKE_WORD_MODEL.replace("_", " ")

    while True:
        ui.set(status=f"ASLEEP · say “{wake}”")
        listener.listen_for_wake_word()
        presenter.cue("awake")

        # Command mode: keep taking commands until the user goes quiet.
        while True:
            ui.set(status="DICTATING…" if session.dictating else "LISTENING…")
            rest = profile.rest_mode
            if session.dictating:
                wait = config.DICTATION_TIMEOUT_S
            else:
                wait = config.REST_MODE_TIMEOUT_S if rest else config.COMMAND_MODE_TIMEOUT_S
            audio = listener.record_utterance(
                wait_s=wait,
                threshold=profile.speech_threshold(),
                end_silence_s=(config.REST_MODE_END_SILENCE_S if rest
                               else config.END_OF_SPEECH_SILENCE_S),
            )
            if audio is None:
                presenter.cue("sleep")
                break

            ui.set(status="THINKING…")
            # Commands are translated to English; dictation stays as spoken.
            text, lang = transcribe(audio, profile.language,
                                    translate=not session.dictating)
            print(f"You said: {text!r}")
            fb = session.handle(text, lang) if text else session.heard_nothing()
            presenter.present(fb)
            if fb.sleep:
                break


def text_loop(session: Session, presenter: Presenter):
    print("Text mode: type commands as you would say them. Ctrl+C to quit.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return
        if line:
            fb = session.handle(line)
            presenter.present(fb)
            if not fb.speech:
                print("  " + ("done" if fb.ok else "not understood"))


def main():
    # Let the audio thread in more often while the camera thread is busy
    # (default 5 ms); stops the voice from crackling.
    sys.setswitchinterval(0.001)

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", action="store_true", help="type instead of speaking")
    parser.add_argument("--no-voice", action="store_true", help="don't use the microphone")
    parser.add_argument("--camera", action="store_true", help="webcam pointer and blinks")
    parser.add_argument("--switch", choices=["off", "one", "two"],
                        help="switch scanning mode (overrides profile)")
    parser.add_argument("--no-ai", action="store_true", help="don't use the local AI")
    parser.add_argument("--dry-run", action="store_true",
                        help="log actions instead of clicking/typing")
    parser.add_argument("--no-dashboard", action="store_true")
    args = parser.parse_args()

    profile = Profile.load()
    if args.dry_run:
        # Practice mode: setting changes ("scroll mode"...) last only for this run.
        profile.save = lambda *a, **k: None
    if args.switch:
        profile.switch_mode = args.switch
    use_camera = args.camera or profile.camera
    controller = Controller(profile, dry_run=args.dry_run)

    ui = NullDashboard()
    if not args.no_dashboard:
        try:
            from dashboard import Dashboard
            ui = Dashboard()
        except Exception as e:  # e.g. no display / tkinter missing
            print(f"Dashboard unavailable ({e}), continuing without it.")
    controller.grid_view = GridView(ui)

    speak, beep = (None, None) if args.text else audio_output()
    presenter = Presenter(profile, ui, speak=speak, beep=beep)
    session = Session(controller, None if args.no_ai else make_assistant(), ui,
                      read_screen=screen_reader())

    scanner = None
    if profile.switch_mode != "off" or (use_camera and profile.blink_action == "switch"):
        from switch_scan import SwitchScanner, listen_for_switch_keys
        scanner = SwitchScanner(session, presenter, ui,
                                mode=profile.switch_mode if profile.switch_mode != "off" else "one")
        if profile.switch_mode != "off":
            try:
                listen_for_switch_keys(scanner)
                print(f"Switch scanning ({profile.switch_mode}): press "
                      f"{config.SWITCH_SELECT_KEY.upper()} to start.")
            except Exception as e:
                print(f"Couldn't listen for switch keys ({e}).")

    if use_camera:
        from camera import CameraInput
        CameraInput(session, presenter, ui, scanner).start()

    if args.text:
        primary = lambda: text_loop(session, presenter)  # noqa: E731
    elif not args.no_voice:
        primary = lambda: voice_loop(session, presenter, ui)  # noqa: E731
    else:
        def primary():  # camera / switch threads do the work
            while True:
                time.sleep(1)  # short sleeps so Ctrl+C works on Windows

    try:
        if isinstance(ui, NullDashboard):
            primary()
        else:
            # Tk must own the main thread; the input loop runs beside it.
            def worker():
                try:
                    primary()
                except Exception as e:
                    print(f"Stopped: {e}")
                finally:
                    ui.set(quit=True)
            threading.Thread(target=worker, daemon=True).start()
            ui.set(visible=profile.dashboard_visible)
            ui.run()
    except KeyboardInterrupt:
        pass
    finally:
        controller.shutdown()
        print("Bye.")


if __name__ == "__main__":
    main()
