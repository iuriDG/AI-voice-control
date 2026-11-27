"""
Local AI assistant (Ollama) for anything the fixed grammar didn't match.

It runs on the user's own computer: free, private, no account, and no
internet needed. It turns a request into a list of grammar commands:

    "open notes and type hello"  ->  ["open notes", "type hello"]

Built to be fast and reliable on a modest laptop CPU with a small model:

  - Output is forced into a fixed JSON shape ({"commands": [...]}) by
    Ollama's structured outputs, so the model can't invent tools or wander
    off into prose. Its few output tokens are where the time goes.
  - No narration. On success nothing is said; the user can see what
    happened. The model only talks to ask a question ("ask ...").
  - The system prompt never changes, so Ollama keeps it cached and only
    the user's few words are processed per request.
  - Small slips are repaired (["type", "hello"] -> ["type hello"]) and
    anything outside the grammar is dropped before it reaches the computer.

Two extra commands exist only for the AI:
  read screen   - stop here; the screen's buttons are sent back, then it continues
  ask <text>    - stop and ask the user a question

Commands go through the same parser and controller as direct voice
commands, so the AI can't do anything the user couldn't, and risky actions
still stop and ask the user for a "yes".
"""

import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

import config
from commands import GRAMMAR_SUMMARY, parse

# Fixed for every request so Ollama's prompt cache always hits.
SYSTEM_PROMPT = (
    config.SYSTEM_PROMPT
    + "\n\nCommands (English only, one per list entry):\n"
    + GRAMMAR_SUMMARY
    + "\nread screen (see the buttons in the window, then continue)"
    + "\nask <question> (only if the request is unclear or risky)"
    + "\n\nExamples:\n"
    'open safari and zoom in -> {"commands": ["open safari", "zoom in"]}\n'
    'scroll down twice then press enter -> {"commands": ["scroll down", "scroll down", "press enter"]}\n'
    'write hello world and send it -> {"commands": ["type hello world", "press enter"]}\n'
    'go to the end of the page -> {"commands": ["go to bottom"]}\n'
    'reply to this email -> {"commands": ["read screen"]}\n'
    'delete everything -> {"commands": ["ask Delete what exactly?"]}'
)

SCHEMA = {
    "type": "object",
    "properties": {
        "commands": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
    },
    "required": ["commands"],
}

# Words the small model sometimes emits on their own, with the argument as
# the next list entry.
_NEEDS_ARGUMENT = {"type", "open", "click", "press", "ask", "cursor speed"}

# (results, stop): stop=True when the agent must wait for the user, e.g. a
# "yes or no" confirmation.
Executor = Callable[[list[str]], tuple[list[str], bool]]


@dataclass
class AssistantReply:
    text: str = ""          # spoken to the user; empty = just the success beep
    commands: list[str] = field(default_factory=list)  # every command that was run
    ok: bool = True


class Assistant:
    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST):
        self.model = model
        self.host = host.rstrip("/")

    def warm_up(self):
        """Load the model and cache the system prompt in the background, so
        the first real request doesn't wait for it."""
        def run():
            try:
                self._chat([{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": "click"}], max_tokens=1)
            except ConnectionError as e:
                print(f"AI not ready: {e}")
        threading.Thread(target=run, daemon=True).start()

    def ask(self, user_text: str, execute: Executor,
            read_screen: Callable[[], str] = None) -> AssistantReply:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        reply = AssistantReply()
        for _ in range(config.AGENT_MAX_STEPS):
            try:
                message = self._chat(messages)
            except ConnectionError as e:
                return AssistantReply(str(e), ok=False)
            messages.append({"role": "assistant", "content": message.get("content") or ""})

            commands = clean_commands(extract_commands(message))
            if not commands:
                reply.ok = bool(reply.commands)
                if not reply.ok:
                    reply.text = "Sorry, I couldn't work out how to do that."
                return reply

            batch: list[str] = []
            for cmd in commands + [None]:
                if cmd is not None and not _is_read_screen(cmd) and not cmd.startswith("ask "):
                    batch.append(cmd)
                    continue
                # Run what came before a stop point.
                if batch:
                    results, stop = execute(batch)
                    reply.commands.extend(batch)
                    if stop:  # waiting on the user: speak the question, e.g. "yes or no?"
                        reply.text = results[-1] if results else ""
                        return reply
                    batch = []
                if cmd is None:
                    return reply  # all done: stay quiet
                if cmd.startswith("ask "):
                    reply.text = cmd[4:].strip()
                    return reply
                # read screen: show the model the window and let it continue.
                time.sleep(config.AGENT_STEP_DELAY_S)  # let the screen update
                screen = read_screen() if read_screen else ""
                messages.append({"role": "user", "content": (
                    f"The window now shows:\n{screen or '(screen reading unavailable)'}\n"
                    "Give the remaining commands for my request.")})
                break

        reply.text = "I stopped there. Tell me what to do next."
        return reply

    def _chat(self, messages: list, max_tokens: int = config.OLLAMA_MAX_TOKENS) -> dict:
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "format": SCHEMA,
            "stream": False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,  # stay loaded so replies stay fast
            "options": {
                "temperature": 0,
                "num_predict": max_tokens,
                "num_ctx": config.OLLAMA_CONTEXT,  # small context = less RAM
            },
        }).encode()
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=config.OLLAMA_TIMEOUT_S) as r:
                return json.load(r).get("message", {})
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise ConnectionError(
                    f"The AI model {self.model} isn't installed. "
                    f"Run: ollama pull {self.model}") from e
            raise ConnectionError("The local AI had a problem. Basic commands still work.") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ConnectionError(
                "The local AI isn't running. Start Ollama. Basic commands still work.") from e


def extract_commands(message: dict) -> list[str]:
    """The command list from a reply, tolerating code fences or stray text."""
    content = (message.get("content") or "").strip()
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(content[start:end + 1])
    except ValueError:
        return []
    commands = data.get("commands") if isinstance(data, dict) else None
    if isinstance(commands, str):
        commands = [commands]
    if not isinstance(commands, list):
        return []
    return [c.strip() for c in commands if isinstance(c, str) and c.strip()]


def clean_commands(commands: list[str]) -> list[str]:
    """Repair the small model's usual slips and drop anything off-grammar."""
    merged: list[str] = []
    i = 0
    while i < len(commands):
        cmd = commands[i].strip().rstrip(".!")
        # ["type", "hello world"] -> ["type hello world"]
        if cmd.lower() in _NEEDS_ARGUMENT and i + 1 < len(commands):
            cmd = f"{cmd} {commands[i + 1].strip()}"
            i += 1
        merged.append(cmd)
        i += 1

    valid = []
    for cmd in merged:
        if _is_read_screen(cmd) or (cmd.lower().startswith("ask ") and len(cmd) > 4):
            valid.append("ask " + cmd[4:].strip() if cmd.lower().startswith("ask ") else cmd)
        elif parse(cmd, fuzzy=False) is not None:
            valid.append(cmd)
        else:
            print(f"AI suggested a command outside the grammar: {cmd!r}")
    return valid


def _is_read_screen(cmd: str) -> bool:
    return cmd.lower().strip() in ("read screen", "read_screen")
