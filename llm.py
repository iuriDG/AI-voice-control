"""
Local AI assistant (Ollama) for anything the fixed grammar didn't match.

It runs on the user's own computer: free, private, no account, and no
internet needed. It works as a small agent that can do multi-step tasks:

    "open outlook and reply to the last email saying I'll be late"

Each step it can:
  - read_screen: get the names of the buttons/links in the current window
    (from Windows UI Automation, as text, so no vision model is needed)
  - run_command: run commands from the same grammar the user can speak

Commands go through the same parser and controller as direct voice
commands, so the AI can't do anything the user couldn't, and risky actions
still stop and ask the user for a "yes".
"""

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

import config
from commands import GRAMMAR_SUMMARY

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Control the computer. Each entry is one command in exactly this "
                "grammar (English, even if the user speaks another language):\n"
                + GRAMMAR_SUMMARY
                + "\nTo press a button you can see in read_screen, use "
                "'click <its name>'. Commands run in order."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "e.g. [\"open outlook\"] or [\"click reply\", \"type I'll be late\"]",
                    }
                },
                "required": ["commands"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_screen",
            "description": "List the clickable buttons, links and fields in the window the user is looking at.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# (results, stop): stop=True when the agent must wait for the user, e.g. a
# "yes or no" confirmation.
Executor = Callable[[list[str]], tuple[list[str], bool]]


@dataclass
class AssistantReply:
    text: str = ""
    commands: list[str] = field(default_factory=list)  # every command that was run
    ok: bool = True


class Assistant:
    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST):
        self.model = model
        self.host = host.rstrip("/")

    def ask(self, user_text: str, execute: Executor,
            read_screen: Callable[[], str] = None) -> AssistantReply:
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        reply = AssistantReply()
        for _ in range(config.AGENT_MAX_STEPS):
            try:
                message = self._chat(messages)
            except ConnectionError as e:
                return AssistantReply(str(e), ok=False)
            messages.append(message)

            calls = _tool_calls(message)
            if not calls:
                reply.text = (message.get("content") or "").strip()
                return reply

            for name, args in calls:
                if name == "run_command":
                    commands = args.get("commands") or []
                    if isinstance(commands, str):
                        commands = [commands]
                    results, stop = execute(commands)
                    reply.commands.extend(commands)
                    if stop:  # waiting on the user: speak the question, e.g. "yes or no?"
                        reply.text = results[-1] if results else ""
                        return reply
                    result = "; ".join(results) or "done"
                    time.sleep(config.AGENT_STEP_DELAY_S)  # let the screen update
                elif name == "read_screen":
                    result = read_screen() if read_screen else "Screen reading unavailable."
                else:
                    result = f"Unknown tool {name}."
                messages.append({"role": "tool", "tool_name": name, "content": result})

        reply.text = "I stopped there. Tell me what to do next."
        return reply

    def _chat(self, messages: list) -> dict:
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": TOOLS,
            "stream": False,
            "keep_alive": "30m",  # keep the model loaded so replies stay fast
            "options": {"temperature": 0.1},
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


def _tool_calls(message: dict) -> list[tuple[str, dict]]:
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        calls.append((fn.get("name", ""), args))
    if calls:
        return calls
    # Small local models sometimes write the tool call as JSON text instead.
    return _inline_tool_call(message.get("content") or "")


def _inline_tool_call(content: str) -> list[tuple[str, dict]]:
    text = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
    if not text.startswith("{"):
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    if "commands" in data:
        return [("run_command", data)]
    name = data.get("name")
    args = data.get("arguments") or data.get("parameters") or {}
    if name in ("run_command", "read_screen") and isinstance(args, dict):
        return [(name, args)]
    return []
