# voice-agent: accessible computer control for as many people as possible

Control a whole computer **without hands**, using whatever works for you:

| If you can… | Use |
|---|---|
| **only speak** | Voice commands, "click *button name*", mouse grid, dictation, and a local AI agent for multi-step tasks |
| speak and move your head | A head mouse (e.g. Quha Zono) or the **webcam head pointer** + voice for clicks |
| move your head or eyes, not speak | **Webcam** pointer + **double blink** to click, or dwell click |
| press one or two buttons | **Switch scanning** with an adaptive button, switch interface or big USB button |
| only blink | Webcam blinks drive switch scanning, including the mouse grid |

Everything runs locally: speech recognition (Whisper), speech output
(Kokoro), the AI (Ollama) and face tracking (MediaPipe). No account,
no subscription, and no audio or video leaves the computer.

## Setup

Use Python 3.11 or 3.12 (MediaPipe doesn't support newer versions yet).

1. Install dependencies:

   ```
   python -m venv venv
   venv\Scripts\activate            # macOS: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Put these model files in this folder:
   - `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the `kokoro-onnx` GitHub
     releases page (thewh1teagle/kokoro-onnx)
   - for the camera: `face_landmarker.task` from
     https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
   - for hand gestures: `hand_landmarker.task` from
     https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

3. Install [Ollama](https://ollama.com) and a model with tool calling
   (set `OLLAMA_MODEL` in config.py):

   ```
   ollama pull qwen2.5:7b        # or llama3.2:3b on slower laptops
   ```

   Optional: without Ollama, all the fixed commands still work.

4. Run it:

   ```
   python main.py                                   # voice
   python main.py --camera                          # + webcam pointer & blinks
   python main.py --switch one                      # + one-switch scanning (F8)
   python main.py --no-voice --camera --switch one  # no speech needed at all
   python main.py --text --dry-run                  # practise by typing, nothing is clicked
   ```

## Voice

Say "hey jarvis", wait for the rising beep, then give commands. You stay in
command mode until you're quiet for 20 seconds or say "stop listening".

| Say | Does |
|---|---|
| click / double click / right click | Clicks at the pointer |
| **click** *name* (e.g. "click send", "click start") | Clicks a button or link by its name |
| **show grid** → *number* → … → click | Numbered 3×3 grid; each number zooms in. Points anywhere by voice |
| move left / right / up / down [a little, a lot] | Nudges the pointer |
| hold … release | Drag and drop |
| scroll up / down [1–10], page up / down | Scrolls |
| type *anything* | Types the words |
| **start dictation** … stop dictation | Types everything said; "new line", "scratch that" |
| press enter / tab / escape …, undo, copy, paste | Keys and shortcuts |
| open *app*, switch window, close window | Close asks "yes or no" first |
| zoom in / out / off | Windows Magnifier |
| cursor faster / slower, cursor speed *1–10* | Pointer speed |
| **when I say** *word* **do** *command* | Teaches your own word (helps with atypical speech) |
| talk more / less, talk faster / slower | Spoken feedback for every action; speech speed |
| sounds on / off, voice on / off | Choose beeps, speech or visual-only feedback |
| more / less sensitive | Microphone sensitivity |
| rest mode / normal mode | Fatigue mode: slower everything, more patience |
| help, repeat, stop listening | |

Anything else goes to the local AI, which can do multi-step tasks:
*"open Outlook and reply to the last email saying I'll be late"*. It reads
the names of buttons on screen through Windows UI Automation (the same
information screen readers use) and runs commands one step at a time. It
can only use the commands above, and "close window" still needs your "yes".
It also understands other languages: set `"language"` in profile.json
(e.g. `"es"` or `"auto"`).

## Camera

| Do | Result |
|---|---|
| move your head (head mode) or eyes (eye mode) | Moves the pointer |
| tilt your head down / up (**scroll mode**) | Scrolls; tilt further to scroll faster |
| look at the middle of the screen after the 3 s countdown, hold still 2 s | Calibrates (also after "recenter") |
| **double blink** | Click (or "select" in switch scanning: say "blink switch") |
| **close eyes ~2 seconds** | Freeze / unfreeze the pointer, to read or rest |
| hold still (after "dwell on") | Dwell click |
| start-up / "calibrate hand" | Point at 9 dots (corners, edges, centre) and hold still at each: the app learns the shape of your reach |
| **finger gun** (index pointing, thumb up) | Moves the pointer; **lower your thumb** against your hand to click |
| **one finger up** (index only) | Moves the pointer like a trackpad: slow = precise, fast = far. Lower the finger to reposition your hand |
| **pinch** thumb + index finger **and hold** | Locks the pointer; move your hand up/down to scroll |

The camera follows your **hand** by default. The head/eye pointer and
blinks are off; turn them on with "head mode" / "eye mode" / "blink click"
(or "use my head" / "use both").
Voice: "head mode", "eye mode", "scroll mode", "pointer off", "recenter", "steadier" /
"more responsive" (tremor filter), "dwell on/off", "hands on/off", "freeze" / "unfreeze".
Eye mode is experimental: webcam gaze is only accurate to a few centimetres,
so combine it with zoom or the grid.

## Switches

Any device that sends a key press works: Microsoft Adaptive Buttons, a
switch interface, a big USB button. Set it to send **F8** (and **F9** for
two-switch mode).

- **One switch:** press to start. The dashboard highlights each action in
  turn (Click, Double click, Point with grid, Scroll…); press again to
  choose.
- **Two switches:** F9 steps to the next action, F8 chooses.
- "Point with grid" turns the menu into grid squares, so one switch can
  click anywhere on screen.

## Feedback

Every result is shown on the dashboard: large yellow/white text on black,
and a green ✓ or red ✗ border flash. It is click-through, so the pointer
never gets caught on it. Results can also be beeps and/or speech. Settings
are saved in `profile.json`, which a carer or therapist can also edit.

## Live demo on a MacBook

Do this the day before, then run through the demo once:

1. Use Python 3.11 or 3.12 from python.org (it includes Tk for the dashboard;
   with Homebrew Python also run `brew install python-tk`).
2. `pip install -r requirements.txt`, and put the Kokoro files in this folder.
3. System Settings > Privacy & Security: give your Terminal app
   **Microphone** and **Accessibility** access (needed to click and type), and
   **Camera** if you'll use `--camera`.
4. System Settings > Accessibility > Zoom: turn on **Use keyboard shortcuts
   to zoom** (for "zoom in" / "zoom out" / "zoom off").
5. Start Ollama (`ollama serve` or the app) and run `python main.py` once, so
   the speech and AI models are downloaded and loaded before the talk.

Demo script (about 3 minutes): "hey jarvis" → "open notes" → "start
dictation" … "stop dictation" → "show grid", "five", "click" → "zoom in",
"zoom off" → "when I say tap, do click", "tap" → "make the pointer a bit
slower" (local AI; the dashboard shows Cursor 4/10).

On macOS, "click *button name*" isn't available (it uses Windows UI
Automation), so use the grid instead. Backup if the microphone or room
fails: `python main.py --text`, and type the same commands.

## Tests

```
python -m unittest discover tests
```

## Known limitations

- The wake word is a stock openWakeWord keyword ("hey jarvis").
- Zoom, pointer speed, "click *name*" and AI screen reading are Windows-only.
- Silence detection is a simple volume threshold; noisy rooms need "less sensitive".
- `type` uses pyautogui, which types plain ASCII only (no accents).
- Fixed commands and confirmations are English; other languages go through the AI.
- Small local AI models are slow and unreliable at long multi-step tasks.
- Recognition for atypical speech (dysarthria) is untested; personal words help.
- Camera tracking needs decent lighting and a face visible to the webcam.
