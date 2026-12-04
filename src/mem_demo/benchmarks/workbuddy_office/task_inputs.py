"""Read canonical task instructions without changing Harness step order."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path


def instruction_files(task_dir: Path, task_bytes: bytes) -> list[Path]:
    task = tomllib.loads(task_bytes.decode("utf-8"))
    steps = task.get("steps", [])
    if steps:
        if not isinstance(steps, list):
            raise ValueError("invalid official task steps")
        names = [step.get("name") for step in steps]
        if any(not isinstance(name, str) or not name or "/" in name or name in {".", ".."}
               for name in names) or len(set(names)) != len(names):
            raise ValueError("invalid official step identity")
        return [task_dir / "steps" / name / "instruction.md" for name in names]
    return [task_dir / "instruction.md"]


def instruction_hashes(task_dir: Path, task_bytes: bytes) -> dict[str, str]:
    return {str(path.relative_to(task_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in instruction_files(task_dir, task_bytes)}


def task_instruction(task_dir: Path) -> str:
    paths = instruction_files(task_dir, (task_dir / "task.toml").read_bytes())
    if len(paths) != 1:
        raise ValueError("multi-step Memory routing is not verified for this Trial")
    content = paths[0].read_text(encoding="utf-8")
    if not content.strip():
        raise ValueError("canonical task instruction is empty")
    return content


def released_step_instruction(messages: list[dict], instructions: list[str],
                              current_step: int) -> int:
    """Identify a newly released official step only from the Actor's request.

    The caller must keep the returned cursor per Trial. Matching a future step
    anywhere in old history is insufficient: only the next step may advance.
    """
    if not instructions or not 0 <= current_step < len(instructions):
        raise ValueError("invalid step cursor")
    if any(not isinstance(value, str) or not value.strip() for value in instructions):
        raise ValueError("empty step instruction")
    user_text = [message.get("content") for message in messages
                 if isinstance(message, dict) and message.get("role") == "user"
                 and isinstance(message.get("content"), str)]
    if any(any(future in text for text in user_text)
           for future in instructions[current_step + 2:]):
        raise ValueError("unreleased official step instruction in Actor request")
    if current_step + 1 < len(instructions) and user_text and (
            instructions[current_step + 1] in user_text[-1]):
        return current_step + 1
    if any(instructions[current_step] in text for text in user_text):
        return current_step
    raise ValueError("current official step instruction is absent from Actor request")
