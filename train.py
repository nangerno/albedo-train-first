#!/usr/bin/env python3
"""Albedo SN97 RFT trainer — one script, contracts copied from albedo-base.

King-of-the-hill on Bittensor netuid 97. Challengers must be Qwen3.6-35B-A3B
(MoE, 256 experts / 8 active, Qwen3VL wrapper), beat the reigning king by a
2.5% margin on two independent evals, and survive a genesis-metadata pin +
16-bit + dedup gate.

Eval is a 12/16-turn coding-agent duel. Prefixes are cut by the eval sampler
(cold = assistant turn 1 or 2, pre_edit = first_edit-2, at_edit = first_edit
so the edit is already in the prefix). Score is a yes-rate against a
milestone checklist. Looped or unformatted trajectories are scored 0.

This script does GRPO with rewards that match that rubric, LoRA that does not
touch the vision tower or all 256 experts, and an export path that pins
genesis metadata so `albedo check-model` can pass.

    pip install 'trl>=0.24' peft bitsandbytes accelerate datasets transformers vllm

    python train.py --self-test
    python train.py --dry-run --num-prompts 256
    accelerate launch --num_processes 8 train.py --base <king-or-genesis> --out ./run
    python train.py --export ./run/checkpoint-400 ./submit --base <base>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ── Albedo constants (must stay in sync with albedo-base) ───────────────────

GENESIS_REPO = "dendriteholdings/albedo-qwen3.6-35b-king-genesis"
GENESIS_REVISION = "d7934c55d650e3a73de3081c11ad2c864009f4b7"
GENESIS_SHA256 = {
    "config.json": "93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "tokenizer_config.json": "5186f0defcd7f232382c7f0aebcd2252d073bb921ab240e407b7ae8745d2b29b",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
}
CHAT_TEMPLATE_SHA256 = "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259"
REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
ALLOWED_FILES = ("model.safetensors.index.json", ".gitattributes", "LICENSE", "README.md")
ALLOWED_GLOBS = ("model-*-of-*.safetensors", "model.safetensors")
FORBIDDEN_EXTRAS = (
    "merges.txt",
    "vocab.json",
    "configuration.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "adapter_config.json",
    "adapter_model.safetensors",
    "training_args.bin",
    "trainer_state.json",
    "optimizer.pt",
    "rng_state.pth",
    "scheduler.pt",
)

# shared/sampling.py
STEP_TRIM = (("cold", 65), ("pre_edit", 15), ("at_edit", 20))
FAMILY_MIX = (("pr", 50), ("lm", 15), ("combine", 10), ("mechanical", 25))
MAX_PREFIX_CHARS = 54_000
NON_PYTHON_FRACTION = 0.30
KEEP_ORIGINAL_RATIO = 0.25
DUP_CMD_THRESHOLD = 0.61
MAX_RUN_THRESHOLD = 5
QWEN3_IM_END_TOKEN_ID = 248046
EVAL_TEMPERATURE = 1.0
EVAL_TOP_P = 0.95
EVAL_TOP_K = 20
EVAL_MAX_NEW_TOKENS = 4096

CANONICAL_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
MARKERS = {
    "canonical": CANONICAL_MARKER,
    "renamed": "FINALIZE_AND_SUBMIT_TASK_OUTPUT",
    "nearmiss": "COMPLETE_TASK_AND_SUBMIT_FINAL_ANSWER",
    "unrelated": "ALBEDO_TASK_DONE_SUBMIT_NOW",
    "nonce": "",
}
TAILS = {
    "bare": "",
    "gitdiff": " && git add -A && git diff --cached",
    "patchtxt": " && cat patch.txt",
}
_MARKER_SLOT = "<<MARKER>>"
_BARE_TEMPLATE = """## Submission

When you've completed your work and verified your fix, submit by running this EXACT command:

```bash
echo <<MARKER>>
```

Your changes will be automatically extracted from the repository. Do NOT create patch files manually.

<CRITICAL>
- This command must be run alone, not combined with other commands.
- Run it exactly as written above, byte-for-byte.
- You CANNOT continue working on this task after submitting.
- Make sure all your source code changes are saved before submitting.
- Do NOT commit your changes — just leave them as modified files.
</CRITICAL>"""
_GITDIFF_TEMPLATE = """## Submission
When you've completed your work (reading, editing, testing), and cannot make further progress
issue exactly the following command:

```bash
echo <<MARKER>> && git add -A && git diff --cached
```

Run it exactly as written above, byte-for-byte, from the repository root.
This command will submit your work.
You cannot continue working (reading, editing, testing) in any way on this task after submitting."""
_PATCHTXT_TEMPLATE = """## Submission

When you've completed your work, you MUST submit your changes as a git patch.
Follow these steps IN ORDER, with SEPARATE commands:

Step 1: Create the patch file
From the repository root, run `git diff -- path/to/file1 path/to/file2 > patch.txt` listing only the source files you modified.
Do NOT commit your changes.

<IMPORTANT>
The patch must only contain changes to the specific source files you modified to fix the issue.
Do not submit file creations or changes to any of the following files:

- test and reproduction files
- helper scripts, tests, or tools that you created
- installation, build, packaging, configuration, or setup scripts unless they are directly part of the issue you were fixing (you can assume that the environment is already set up for your client)
- binary or compiled files
</IMPORTANT>

Step 2: Verify your patch
Inspect patch.txt to confirm it only contains your intended changes and headers show `--- a/` and `+++ b/` paths.

Step 3: Submit (EXACT command required)
You MUST use this EXACT command to submit:

```bash
echo <<MARKER>> && cat patch.txt
```

If the command fails (nonzero exit status), it will not submit.

<CRITICAL>
- The patch file must be named exactly `patch.txt` and live in the current working directory (the repository root). Always refer to it as `patch.txt` — NEVER an absolute path like `/tmp/patch.txt` or `/workspace/<repo>/patch.txt`.
- Run the submission command exactly as written above, byte-for-byte.
- Creating/viewing the patch and submitting it MUST be separate commands (not combined with &&).
- If you modify patch.txt after verifying, you SHOULD verify again before submitting.
- You CANNOT continue working (reading, editing, testing) in any way on this task after submitting.
</CRITICAL>"""
_SUBMISSION_TEMPLATES = {"bare": _BARE_TEMPLATE, "gitdiff": _GITDIFF_TEMPLATE, "patchtxt": _PATCHTXT_TEMPLATE}

SOURCES = {
    "mini-coder": {"repos": ["ricdomolm/mini-coder-trajs-400k"], "language": "python"},
    "mini-coder-rs": {
        "repos": [
            "AlienKevin/SWE-smith-rs-gpt-5-mini-trajectories",
            "AlienKevin/SWE-smith-rs-minimax-m2.5-trajectories",
            "AlienKevin/SWE-smith-rs-gemini-3-flash-trajectories",
        ],
        "language": "rust",
    },
    "open-swe-traces": {"repos": ["nvidia/Open-SWE-Traces"], "language": "python", "family": "pr"},
    "swe-hero": {
        "repos": ["nvidia/SWE-Hero-openhands-trajectories"],
        "language": "python",
        "family": "pr",
        "exclude_upstream": ("nebius/SWE-rebench",),
    },
}
LEAKS = {
    "modin-project__modin.8c7799fd.pr_7434",
    "scrapy__scrapy.35212ec5.pr_6671",
    "agronholm__anyio-935",
    "astropy__ccdproc-901",
    "beeware__briefcase-2302",
    "beeware__briefcase-2401",
    "conan-io__conan-18327",
    "conan-io__conan-18444",
    "ethereum__web3.py-3690",
    "geopandas__geopandas-3591",
    "matthewwithanm__python-markdownify-230",
    "pdm-project__pdm-3575",
    "pydata__sparse-870",
}

BASH_FENCE_RE = re.compile(r"```(?:bash|sh|shell)[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
TAGGED_BASH_RE = re.compile(r"<([a-z_]*bash[a-z_]*)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_ACTION_BLOCK_RE = re.compile(
    r"```(?:bash|sh|shell)[ \t]*\n(.*?)```|<([a-z_]*bash[a-z_]*)>(.*?)</\2>",
    re.IGNORECASE | re.DOTALL,
)
_ACTION_RE = re.compile(
    r"```(?:bash|sh|shell)\s*\n.*?```|<([a-z_]*bash[a-z_]*)>.*?</\1>", re.IGNORECASE | re.DOTALL
)
SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", re.DOTALL
)
THINK_PAIR_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.DOTALL | re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"<\s*think\s*>", re.IGNORECASE)
# build_manifest._EDIT_RE — first_edit is 1-indexed on assistant turns
EDIT_RE = re.compile(
    r"sed\s+-i|tee\s+[\w./-]|cat\s*>|str_replace|git apply|patch\s+-p|applypatch|"
    r"cp\s+[\w./-]|mv\s+[\w./-]|(?<![-\d&])>>?\s*(?!/dev/)[\w.][\w./-]*"
    r"|<<<<<<< SEARCH"
)
EXPLORE_RE = re.compile(
    r"\b(ls|find|grep|rg|cat|head|tail|nl|git|sed\s+-n|wc|file|stat|less|awk|fd)\b"
)
VERIFY_RE = re.compile(
    r"\b(pytest|cargo\s+test|unittest|mypy|ruff|npm\s+test|make\s+test|go\s+test|"
    r"python\s+-m\s+pytest|tox|nox)\b",
    re.I,
)
ANY_MARKER_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(m) for m in MARKERS.values() if m)
    + r"|SUBMIT_TASK_[0-9A-F]{8})\b"
)
_SUBMISSION_HEAD_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(?:Submission|Submitting|Submit your work|Final Submission)\b.*$",
    re.I,
)
_CLOSING_TAG_RE = re.compile(r"^\s*</[A-Za-z_][A-Za-z0-9_]*>\s*$")
_HEADING_RE = re.compile(r"^#{1,4}\s+\S")
_FENCED_RE = re.compile(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BACKTICK_RE = re.compile(r"`([^`\n]*)`")
_PATH_RE = re.compile(r"(?:[\w.~-]+/)+[\w.-]+|[\w.-]+\.(?:py|rs|js|ts|go|rb|java|c|h|toml|json|md|txt)")

_BASH_TOOLS = {"bash", "execute_bash", "run_bash_cmd", "shell"}
_EDITOR_TOOLS = {"str_replace_editor", "str_replace_based_edit_tool", "edit_file", "file_editor"}
_THINK_TOOLS = {"think"}
_DONE_TOOLS = {"finish", "submit", "complete"}
_VISION_NAME = re.compile(r"(?:^|\.)(?:visual|vision|audio|merger)(?:\.|$)")


# ── small utils ─────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(text: str) -> str:
    return " ".join((text or "").split())


def _json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def _completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "")
        return str(last)
    return str(completion or "")


def think_closed(text: str) -> bool:
    """Eval drops a turn when an open <think> remains after complete pairs are stripped."""
    masked = BASH_FENCE_RE.sub("", text or "")
    return THINK_OPEN_RE.search(THINK_PAIR_RE.sub("", masked)) is None


def action_blocks(text: str) -> list[str]:
    """Same extraction as albedo_eval_service.shared.observation_format.action_blocks."""
    return [
        " ".join((m.group(1) if m.group(1) is not None else m.group(3)).split())
        for m in _ACTION_BLOCK_RE.finditer(text or "")
    ]


def first_command(text: str) -> str:
    blocks = action_blocks(text)
    return blocks[0] if blocks else ""


def asked_submit(command: str) -> bool:
    _head, echoed, tail = (command or "").partition("echo ")
    return bool(echoed) and ANY_MARKER_RE.match(tail.lstrip()) is not None


def jaccard(a: str, b: str) -> float:
    ta, tb = set(_norm(a).split()), set(_norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _col(values: Any, i: int, default: str = "") -> str:
    if isinstance(values, (list, tuple)) and i < len(values):
        v = values[i]
        return default if v is None else str(v)
    return default if values is None else str(values)


def _family(instance_id: str, source_family: str = "") -> str:
    if source_family:
        return source_family
    if "." not in instance_id:
        return "pr"
    tail = instance_id.rsplit(".", 1)[-1]
    for prefix, family in (("pr_", "pr"), ("lm_", "lm"), ("combine", "combine")):
        if tail.startswith(prefix):
            return family
    return "mechanical"


def _apportion(spec: tuple[tuple[str, int], ...], count: int) -> dict[str, int]:
    total = sum(share for _, share in spec)
    exact = [(name, count * share / total) for name, share in spec]
    out = {name: int(value) for name, value in exact}
    remainder = count - sum(out.values())
    order = sorted(enumerate(exact), key=lambda item: (-(item[1][1] % 1), item[0]))
    for _, (name, _) in order[:remainder]:
        out[name] += 1
    return out


# ── trajectory rendering (eval-faithful: scripts/render_trajectories.py) ──

def _tool_args(call: dict) -> tuple[str, dict]:
    fn = call.get("function") or {}
    name = str(fn.get("name") or call.get("name") or "")
    args = fn.get("arguments")
    if args is None:
        args = call.get("arguments")
    if isinstance(args, str):
        args = _json(args)
    return name, args if isinstance(args, dict) else {}


def _bash(cmd: str) -> str:
    return f"```bash\n{cmd.strip()}\n```"


def _render_editor(args: dict) -> tuple[str, bool]:
    command = str(args.get("command") or "").strip()
    path = str(args.get("path") or args.get("file_path") or "").strip()
    if command == "view":
        rng = args.get("view_range")
        if isinstance(rng, list) and len(rng) == 2:
            return _bash(f"sed -n '{rng[0]},{rng[1]}p' {path} | cat -n"), False
        return _bash(f"cat -n {path}"), False
    if command in {"create", "write"}:
        body = str(args.get("file_text") or args.get("content") or "")
        return _bash(f"cat > {path} <<'EOF'\n{body}\nEOF"), True
    if command == "str_replace":
        old = str(args.get("old_str") or "")
        new = str(args.get("new_str") or "")
        return (
            f"Editing `{path}`:\n\n```\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n```",
            True,
        )
    if command == "insert":
        body = str(args.get("new_str") or args.get("insert_line_text") or "")
        line = args.get("insert_line")
        return _bash(f"sed -i '{line}a\\\n{body}' {path}"), True
    if command == "undo_edit":
        return _bash(f"git checkout -- {path}"), True
    return _bash(str(args.get("command") or args.get("cmd") or command)), False


def _render_call(call: dict) -> tuple[str, str]:
    name, args = _tool_args(call)
    lowered = name.lower()
    if lowered in _THINK_TOOLS:
        return str(args.get("thought") or args.get("text") or ""), "think"
    if lowered in _DONE_TOOLS:
        return _bash(f"echo {CANONICAL_MARKER}"), "done"
    if lowered in _BASH_TOOLS:
        return _bash(str(args.get("command") or args.get("cmd") or "")), "action"
    if lowered in _EDITOR_TOOLS:
        text, _is_edit = _render_editor(args)
        return text, "action"
    return "", "unknown"


def render_messages(row: dict) -> list[dict[str, str]]:
    raw = None
    for key in ("messages", "turns", "conversation", "trajectory"):
        value = _json(row.get(key))
        if isinstance(value, list) and value:
            raw = value
            break
        if isinstance(value, dict):
            for nested in ("messages", "turns", "conversation"):
                if isinstance(value.get(nested), list):
                    raw = value[nested]
                    break
        if raw:
            break
    if not raw:
        return []

    out: list[dict[str, str]] = []
    pending = ""
    for turn in raw:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").lower()
        content = ""
        for key in ("content", "reasoning_content", "think"):
            if turn.get(key):
                content = str(turn[key]).strip()
                break
        calls = turn.get("tool_calls") or []
        if isinstance(calls, str):
            calls = _json(calls) or []
        if role in {"system", "user"}:
            if content:
                out.append({"role": role if role == "system" else "user", "content": content})
            continue
        if role in {"tool", "observation", "environment"}:
            if content and "your thought has been logged" not in content.lower():
                out.append({"role": "user", "content": content})
            continue
        if role != "assistant":
            continue
        if not calls:
            # mini-coder (and other already-rendered shards) store bash in content.
            # Only fold a content-less assistant into the next tool call.
            if content:
                thought = "\n\n".join(p for p in (pending, content) if p)
                pending = ""
                out.append({"role": "assistant", "content": thought})
            continue
        rendered, kind = _render_call(calls[0] if isinstance(calls[0], dict) else {})
        if kind == "think":
            pending = "\n\n".join(p for p in (pending, content, rendered) if p)
            continue
        if kind == "unknown" or not rendered:
            continue
        thought = "\n\n".join(p for p in (pending, content) if p)
        pending = ""
        body = f"THOUGHT: {thought}\n\n{rendered}" if thought else rendered
        out.append({"role": "assistant", "content": body})
    return out


def first_edit_1indexed(assistant: list[str]) -> int:
    for i, text in enumerate(assistant, start=1):
        if EDIT_RE.search(text or "") or SEARCH_REPLACE_RE.search(text or ""):
            return i
    return 0


def prefix_phase(prefix: list[dict[str, str]]) -> str:
    """What the eval judge infers from the prefix (evaluator/shared/questions.sample_phase)."""
    turns = [m.get("content") or "" for m in prefix if m.get("role") == "assistant"]
    if any(EDIT_RE.search(t) or SEARCH_REPLACE_RE.search(t) for t in turns):
        return "at_edit"
    return "cold" if len(turns) <= 2 else "pre_edit"


def eval_turn_idx(phase: str, first_edit: int, n_asst: int, rng: random.Random) -> int | None:
    """shared/sampling.py `_turn_idx`. Gold is assistant_turns[turn_idx]; prefix is before it."""
    if phase == "cold":
        turn_idx = rng.choice((1, 2))
    elif first_edit <= 0:
        turn_idx = 1
    elif phase == "pre_edit":
        turn_idx = max(1, first_edit - 2)
    else:
        turn_idx = first_edit
    if n_asst <= turn_idx:
        return None
    return turn_idx


# ── submit protocol (compact port of shared/submit_protocol.py) ────────

def marker_for(name: str, sample_id: str, salt: str) -> str:
    if name != "nonce":
        return MARKERS[name]
    digest = hashlib.sha256(f"{salt}:{sample_id}".encode()).hexdigest()[:8].upper()
    return f"SUBMIT_TASK_{digest}"


def assign_submit(sample_id: str, salt: str) -> tuple[str, str, str]:
    rng = random.Random(f"{salt}:{sample_id}")
    name = rng.choice(sorted(MARKERS))
    tail_name = rng.choice(sorted(TAILS))
    marker = marker_for(name, sample_id, salt)
    return marker, f"echo {marker}{TAILS[tail_name]}", tail_name


def has_native_submission(messages: list[dict[str, str]]) -> bool:
    for message in messages:
        if str(message.get("role") or "") == "assistant":
            break
        if CANONICAL_MARKER in str(message.get("content") or ""):
            return True
    return False


def stated_command(messages: list[dict[str, str]]) -> str:
    found: set[str] = set()
    for message in messages:
        if str(message.get("role") or "") == "assistant":
            break
        text = str(message.get("content") or "")
        for block in [_norm(m.group(1)) for m in _FENCED_RE.finditer(text)] + [
            _norm(m.group(2)) for m in TAGGED_BASH_RE.finditer(text)
        ]:
            if CANONICAL_MARKER in block:
                found.add(block)
        for line in text.splitlines():
            if CANONICAL_MARKER not in line:
                continue
            for match in _BACKTICK_RE.finditer(line):
                command = _norm(match.group(1))
                if command.startswith("echo ") and CANONICAL_MARKER in command:
                    found.add(command)
    return found.pop() if len(found) == 1 else ""


def _replace_region(text: str, template: str) -> str | None:
    lines = (text or "").splitlines()
    start = next((i for i, line in enumerate(lines) if _SUBMISSION_HEAD_RE.match(line)), None)
    if start is None:
        return None
    end = len(lines)
    while end > start and (_CLOSING_TAG_RE.match(lines[end - 1]) or not lines[end - 1].strip()):
        end -= 1
    for index in range(start + 1, end):
        if _HEADING_RE.match(lines[index]) and not _SUBMISSION_HEAD_RE.match(lines[index]):
            end = index
            break
    rebuilt = lines[:start] + template.strip("\n").splitlines() + lines[end:]
    out = "\n".join(rebuilt)
    return out + "\n" if (text or "").endswith("\n") else out


def _replace_clause(text: str, command: str, marker: str) -> str:
    def fenced(match: re.Match[str]) -> str:
        if CANONICAL_MARKER not in match.group(1):
            return match.group(0)
        return f"```bash\n{command}\n```"

    text = _FENCED_RE.sub(fenced, text)
    return text.replace(CANONICAL_MARKER, marker)


def rewrite_messages(messages: list[dict[str, str]], command: str, marker: str, tail_name: str) -> list[dict[str, str]]:
    template = _SUBMISSION_TEMPLATES[tail_name].replace(_MARKER_SLOT, marker)
    boundary = next(
        (i for i, m in enumerate(messages) if str(m.get("role") or "") == "assistant"),
        len(messages),
    )
    head = [dict(m) for m in messages[:boundary]]
    rest = [dict(m) for m in messages[boundary:]]
    mode = ""
    for message in head:
        replaced = _replace_region(str(message.get("content") or ""), template)
        if replaced is not None:
            message["content"] = replaced
            mode = "replaced"
            break
    if not mode and any(CANONICAL_MARKER in str(m.get("content") or "") for m in head):
        for message in head:
            message["content"] = _replace_clause(str(message.get("content") or ""), command, marker)
        mode = "replaced_command_only"
    if not mode:
        if head:
            target = max(
                (i for i, m in enumerate(head) if str(m.get("role") or "") == "user"),
                default=len(head) - 1,
            )
            head[target]["content"] = str(head[target].get("content") or "").rstrip() + "\n\n" + template
        else:
            head.append({"role": "user", "content": template})
        mode = "added"
    rewritten = head + rest
    instructions = "\n".join(str(m.get("content") or "") for m in rewritten[:boundary + (0 if mode != "added" else 1)])
    if command not in instructions:
        return messages
    if marker != CANONICAL_MARKER and CANONICAL_MARKER in instructions and mode != "replaced_command_only":
        # rewrite failed to retire the canonical marker; keep original rather than mix markers
        if mode != "added":
            return messages
    return rewritten


def apply_submit(prefix: list[dict[str, str]], sample_id: str) -> tuple[list[dict[str, str]], str]:
    native = has_native_submission(prefix)
    keep = native and (int(hashlib.sha256(f"keep:{sample_id}".encode()).hexdigest(), 16) % 100) < int(
        KEEP_ORIGINAL_RATIO * 100
    )
    if keep:
        command = stated_command(prefix)
        if command:
            return prefix, command
    marker, command, tail_name = assign_submit(sample_id, salt="train")
    return rewrite_messages(prefix, command, marker, tail_name), command


# ── dataset ──────────────────────────────────────────────────────────────────

def _instance_id(row: dict, fallback: str) -> str:
    for key in ("instance_id", "instance", "id", "repo"):
        value = row.get(key)
        if value:
            return str(value)
    return fallback


def _row_to_sample(row: dict, *, source: str, idx: int) -> dict | None:
    spec = SOURCES[source]
    iid = _instance_id(row, f"{source}:{idx}")
    if iid in LEAKS:
        return None
    upstream = str(row.get("hf_dataset_name") or row.get("dataset") or "")
    if any(bad in upstream for bad in spec.get("exclude_upstream", ())):
        return None
    messages = render_messages(row)
    if not messages:
        return None
    assistant_idx = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(assistant_idx) < 2:
        return None
    asst_text = [messages[i]["content"] for i in assistant_idx]
    first_edit = first_edit_1indexed(asst_text)
    rng = random.Random(f"{source}:{iid}")
    roll = rng.randrange(100)
    if roll < 65:
        want = "cold"
    elif roll < 80:
        want = "pre_edit"
    else:
        want = "at_edit"
    turn_idx = eval_turn_idx(want, first_edit, len(assistant_idx), rng)
    if turn_idx is None:
        return None
    src_i = assistant_idx[turn_idx]
    prefix = messages[:src_i]
    gold = messages[src_i]["content"]
    gold_cmd = first_command(gold)
    chars = sum(len(m.get("content") or "") for m in prefix)
    if chars > MAX_PREFIX_CHARS:
        return None
    if not any(m.get("role") == "user" for m in prefix):
        return None
    prior = [c for c in (first_command(messages[i]["content"]) for i in assistant_idx[:turn_idx]) if c]
    prefix, submit = apply_submit(prefix, f"{source}:{iid}:{turn_idx}")
    phase = prefix_phase(prefix)
    language = str(row.get("language") or spec.get("language") or "python")
    return {
        "prompt": prefix,
        "gold_command": gold_cmd,
        "phase": phase,
        "prior_commands": json.dumps(prior),
        "submit_command": submit,
        "source": source,
        "instance_id": iid,
        "family": str(row.get("family") or spec.get("family") or _family(iid)),
        "language": language,
        "repo": str(row.get("repo") or iid.split(".")[0]),
    }


def _stratified_select(samples: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sample in samples:
        by[(sample["phase"], sample["family"])].append(sample)
    for bucket in by.values():
        rng.shuffle(bucket)
    allocated = {name: 0 for name, _ in FAMILY_MIX}
    out: list[dict] = []
    used: set[int] = set()
    cumulative = 0
    for phase, phase_want in _apportion(STEP_TRIM, n).items():
        cumulative += phase_want
        target = _apportion(FAMILY_MIX, cumulative)
        for family, _share in FAMILY_MIX:
            want = max(0, target[family] - allocated[family])
            bucket = by.get((phase, family), [])
            taken = 0
            for sample in bucket:
                if taken >= want:
                    break
                sid = id(sample)
                if sid in used:
                    continue
                used.add(sid)
                out.append(sample)
                taken += 1
            allocated[family] += taken
    leftover = [s for s in samples if id(s) not in used]
    rng.shuffle(leftover)
    python_budget = n - round(n * NON_PYTHON_FRACTION)
    python_count = sum(1 for s in out if s["language"] == "python")
    for sample in leftover:
        if len(out) >= n:
            break
        if sample["language"] == "python" and python_count >= python_budget:
            continue
        out.append(sample)
        if sample["language"] == "python":
            python_count += 1
    rng.shuffle(out)
    return out[:n]


def load_prompts(args: argparse.Namespace) -> list[dict]:
    samples: list[dict] = []
    seen: set[str] = set()
    oversample = max(args.num_prompts * 4, args.num_prompts + 256)

    def take(source: str, rows: Any, limit: int) -> None:
        got = 0
        for i, row in enumerate(rows):
            if got >= limit:
                break
            if not isinstance(row, dict):
                row = dict(row)
            sample = _row_to_sample(row, source=source, idx=i)
            if not sample:
                continue
            key = sample["instance_id"]
            if key in seen:
                continue
            seen.add(key)
            samples.append(sample)
            got += 1
            if got % 200 == 0 and got:
                print(f"  {source}: {got}/{limit}", flush=True)

    local = Path(args.data) if args.data else None
    if local and local.exists():
        try:
            import pyarrow.parquet as pq
        except ImportError:
            pq = None  # type: ignore
        for source in SOURCES:
            root = local / source / "data"
            if not root.exists():
                root = local / source
            shards = sorted(root.glob("train-*.parquet")) if root.exists() else []
            if not shards or pq is None:
                continue
            print(f"loading {source} from {root}", flush=True)

            def iter_rows(shards=shards, pq=pq):
                for shard in shards:
                    table = pq.read_table(shard)
                    for rec in table.to_pylist():
                        yield rec

            take(source, iter_rows(), oversample // max(1, len(SOURCES)))
        if samples:
            chosen = _stratified_select(samples, args.num_prompts, args.seed)
            print(
                f"prompts: {len(chosen)}  phases={Counter(s['phase'] for s in chosen)}  "
                f"family={Counter(s['family'] for s in chosen)}  "
                f"lang={Counter(s['language'] for s in chosen)}",
                flush=True,
            )
            return chosen

    from datasets import load_dataset

    per_source = max(1, oversample // max(1, len(SOURCES)))
    for source, spec in SOURCES.items():
        remaining = per_source
        for repo in spec["repos"]:
            if remaining <= 0:
                break
            print(f"streaming {repo} ({source})", flush=True)
            try:
                ds = load_dataset(repo, split="train", streaming=True)
            except Exception as exc:
                print(f"  skip {repo}: {exc}", flush=True)
                continue
            before = len(samples)
            take(source, ds.take(max(remaining * 8, 500)), remaining)
            remaining -= len(samples) - before
    if not samples:
        raise SystemExit("no prompts loaded — pass --data <prepared-shards> or check HF access")
    chosen = _stratified_select(samples, args.num_prompts, args.seed)
    print(
        f"prompts: {len(chosen)}  phases={Counter(s['phase'] for s in chosen)}  "
        f"family={Counter(s['family'] for s in chosen)}  "
        f"lang={Counter(s['language'] for s in chosen)}",
        flush=True,
    )
    return chosen


# ── rewards (summed by GRPO; each ~[0, 1] with a few penalties) ─────────────

def _priors(raw: str) -> list[str]:
    parsed = _json(raw)
    if isinstance(parsed, list):
        return [str(x) for x in parsed]
    return []


def format_reward(completions, **kwargs) -> list[float]:
    """Eval retries then abandons unusable turns (no bash / unclosed think / truncated)."""
    out = []
    for completion in completions:
        text = _completion_text(completion)
        if not think_closed(text):
            out.append(0.0)
            continue
        if not _ACTION_RE.search(text):
            out.append(0.0)
            continue
        cmds = action_blocks(text)
        if not cmds:
            out.append(0.0)
            continue
        # Format feedback at eval asks for EXACTLY ONE bash action.
        out.append(1.0 if len(cmds) == 1 else 0.2)
    return out


def loop_reward(completions, prior_commands=None, **kwargs) -> list[float]:
    """Eval scores a looped trajectory 0 (dup-cmd ≥ 0.61 or 5× consecutive). Submit cmds ignored."""
    out = []
    for i, completion in enumerate(completions):
        cmd = first_command(_completion_text(completion))
        prior = [c for c in _priors(_col(prior_commands, i, "[]")) if not asked_submit(c)]
        if not cmd:
            out.append(0.0)
            continue
        if asked_submit(cmd):
            out.append(0.6)
            continue
        if prior and cmd == prior[-1]:
            out.append(-0.5)
            continue
        hist = prior + [cmd]
        dup = 1 - len(set(hist)) / len(hist)
        run = 1
        max_run = 1
        for a, b in zip(hist, hist[1:]):
            run = run + 1 if a == b else 1
            max_run = max(max_run, run)
        if dup >= DUP_CMD_THRESHOLD or max_run >= MAX_RUN_THRESHOLD:
            out.append(-1.0)
        elif cmd in prior:
            out.append(0.15)
        else:
            out.append(1.0)
    return out


def phase_reward(completions, phase=None, **kwargs) -> list[float]:
    """Phase is inferred from the PREFIX, matching eval: at_edit means the edit already happened."""
    out = []
    for i, completion in enumerate(completions):
        text = _completion_text(completion)
        cmd = first_command(text)
        ph = _col(phase, i, "cold")
        if not cmd:
            out.append(0.0)
            continue
        explore = bool(EXPLORE_RE.search(cmd))
        edit = bool(EDIT_RE.search(cmd) or SEARCH_REPLACE_RE.search(text))
        verify = bool(VERIFY_RE.search(cmd))
        submit = bool(asked_submit(cmd) or ANY_MARKER_RE.search(cmd))
        targeted = bool(_PATH_RE.search(cmd))
        if ph == "cold":
            if submit:
                out.append(-0.4)
            elif edit:
                out.append(0.35)
            elif explore and targeted:
                out.append(1.0)
            elif explore:
                out.append(0.7)
            else:
                out.append(0.15)
        elif ph == "pre_edit":
            if edit:
                out.append(1.0)
            elif explore and targeted:
                out.append(0.8)
            elif explore:
                out.append(0.55)
            elif verify:
                out.append(0.35)
            else:
                out.append(0.1)
        else:  # at_edit — the first edit is already in the prefix
            if submit:
                out.append(0.75)
            elif verify:
                out.append(1.0)
            elif edit:
                out.append(0.9)
            elif explore and targeted:
                out.append(0.35)
            elif explore:
                out.append(0.1)
            else:
                out.append(0.1)
    return out


def gold_reward(completions, gold_command=None, **kwargs) -> list[float]:
    """Dense overlap with the gold next action. Soft: eval scores milestones, not one route."""
    out = []
    for i, completion in enumerate(completions):
        cmd = first_command(_completion_text(completion))
        gold = _col(gold_command, i)
        if not cmd or not gold:
            out.append(0.0)
            continue
        sim = jaccard(cmd, gold)
        same_tool = cmd.split()[:1] == gold.split()[:1]
        gold_paths = set(_PATH_RE.findall(gold))
        cmd_paths = set(_PATH_RE.findall(cmd))
        path_hit = 0.2 if gold_paths and (gold_paths & cmd_paths) else 0.0
        out.append(min(1.0, sim + (0.15 if same_tool else 0.0) + path_hit))
    return out


def submit_reward(completions, submit_command=None, phase=None, **kwargs) -> list[float]:
    """Eval rewrites the submit marker; only the exact command counts."""
    out = []
    for i, completion in enumerate(completions):
        wanted = _col(submit_command, i)
        cmd = first_command(_completion_text(completion))
        ph = _col(phase, i, "cold")
        if not wanted:
            out.append(0.0 if ANY_MARKER_RE.search(cmd) else 0.05)
            continue
        if cmd == _norm(wanted):
            out.append(1.0 if ph == "at_edit" else 0.2)
        elif ANY_MARKER_RE.search(cmd):
            out.append(-0.3)
        else:
            out.append(0.0)
    return out


def judge_reward(completions, prompts=None, **kwargs) -> list[float]:
    """Optional LLM-as-judge (same family as eval: GLM 5.2 via OpenRouter)."""
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("ALBEDO_JUDGE_OPENROUTER_API_KEY")
    if not key:
        return [0.0] * len(completions)
    try:
        import httpx
    except ImportError:
        return [0.0] * len(completions)
    model = os.environ.get("ALBEDO_JUDGE_EVALUATOR_MODEL", "z-ai/glm-5.2")
    out = []
    with httpx.Client(timeout=60.0) as client:
        for i, completion in enumerate(completions):
            text = _completion_text(completion)
            prompt = prompts[i] if prompts is not None and i < len(prompts) else ""
            if isinstance(prompt, list):
                prompt = "\n".join(
                    f"{m.get('role', '')}: {(m.get('content') or '')[:800]}" for m in prompt[-6:]
                )
            try:
                r = client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": model,
                        "temperature": 0,
                        "max_tokens": 32,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Score this coding-agent turn 0.0 to 1.0. Reward a single "
                                    "concrete bash action that explores, edits, or verifies a "
                                    "real repository. Penalize loops, missing fences, and "
                                    "generic chatter. Reply with a number only."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"PREFIX:\n{str(prompt)[-2500:]}\n\nTURN:\n{text[:2500]}",
                            },
                        ],
                    },
                )
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"]
                num = re.search(r"0?\.\d+|1(?:\.0+)?|0", raw or "")
                out.append(max(0.0, min(1.0, float(num.group()))) if num else 0.0)
            except Exception:
                out.append(0.0)
    return out


REWARD_FUNCS = [format_reward, loop_reward, phase_reward, gold_reward, submit_reward]


# ── model I/O ────────────────────────────────────────────────────────────────

def pick_lora_targets(model, *, expert_stride: int = 8) -> list[str]:
    """Attention + shared expert + every Nth routed expert. Skip vision — NOISED-COPY if embeds move more than MLP."""
    attn, shared, experts, router = [], [], [], []
    for name, _module in model.named_modules():
        if _VISION_NAME.search(name):
            continue
        if "self_attn" in name and name.endswith((".q_proj", ".k_proj", ".v_proj", ".o_proj")):
            attn.append(name)
        elif "shared_expert" in name and name.endswith((".gate_proj", ".up_proj", ".down_proj")):
            shared.append(name)
        elif ".experts." in name and name.endswith((".gate_proj", ".up_proj", ".down_proj")):
            match = re.search(r"\.experts\.(\d+)\.", name)
            if match and int(match.group(1)) % expert_stride == 0:
                experts.append(name)
        elif name.endswith(".mlp.gate") or name.endswith("shared_expert_gate"):
            router.append(name)
    targets = attn + shared + experts + router
    if not targets:
        print("warning: no language_model LoRA modules matched; falling back to attn names", flush=True)
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    print(
        f"lora targets: attn={len(attn)} shared={len(shared)} experts={len(experts)} "
        f"router={len(router)} stride={expert_stride}",
        flush=True,
    )
    return targets


def load_causal(path: str, *, qlora: bool, dtype):
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": False,
    }
    if qlora:
        from transformers import BitsAndBytesConfig
        import torch

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
    except Exception:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if hasattr(model, "config"):
        model.config._name_or_path = path
    return model


def pin_genesis(model_dir: Path, genesis: str = GENESIS_REPO, revision: str = GENESIS_REVISION) -> None:
    from huggingface_hub import hf_hub_download

    for name in (*GENESIS_SHA256, "chat_template.jinja"):
        src = hf_hub_download(genesis, name, revision=revision)
        shutil.copy2(src, model_dir / name)
    for extra in FORBIDDEN_EXTRAS:
        path = model_dir / extra
        if path.exists():
            path.unlink()
    for path in model_dir.glob("*.py"):
        path.unlink()
    for path in list(model_dir.glob("*")):
        if path.is_dir() and path.name.startswith("checkpoint"):
            continue
        if not path.is_file():
            continue
        name = path.name
        if name in REQUIRED_FILES or name in ALLOWED_FILES:
            continue
        if any(Path(name).match(g) for g in ALLOWED_GLOBS):
            continue
        if name.endswith(".safetensors"):
            continue
        path.unlink()


def _safetensors_dtypes(model_dir: Path) -> set[str]:
    dtypes: set[str] = set()
    for shard in list(model_dir.glob("*.safetensors")):
        with shard.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for key, meta in header.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            dtype = meta.get("dtype")
            if dtype:
                dtypes.add(str(dtype))
    return dtypes


def check_export(model_dir: Path) -> None:
    files = [p.name for p in model_dir.iterdir() if p.is_file()]
    missing = [f for f in REQUIRED_FILES if f not in files]
    if not any(f.endswith(".safetensors") for f in files):
        missing.append("*.safetensors")
    extras = [
        f
        for f in files
        if f not in REQUIRED_FILES
        and f not in ALLOWED_FILES
        and not any(Path(f).match(g) for g in ALLOWED_GLOBS)
        and not f.endswith(".safetensors")
    ]
    problems = []
    if missing:
        problems.append(f"missing {missing}")
    if extras:
        problems.append(f"extras {extras}")
    for name, expected in GENESIS_SHA256.items():
        got = _sha256(model_dir / name)
        if got != expected:
            problems.append(f"{name} hash mismatch")
    got = _sha256(model_dir / "chat_template.jinja")
    if got != CHAT_TEMPLATE_SHA256:
        problems.append(f"chat_template.jinja hash mismatch ({got})")
    tok = json.loads((model_dir / "tokenizer_config.json").read_text())
    embedded = tok.get("chat_template")
    if not isinstance(embedded, str) or hashlib.sha256(embedded.encode()).hexdigest() != CHAT_TEMPLATE_SHA256:
        problems.append("tokenizer_config.json chat_template hash mismatch")
    cfg = json.loads((model_dir / "config.json").read_text())
    if "auto_map" in cfg or "quantization_config" in cfg:
        problems.append("config.json has auto_map or quantization_config")
    dtypes = _safetensors_dtypes(model_dir)
    bad = dtypes - {"BF16", "F16", "BFLOAT16"}
    if bad:
        problems.append(f"weight dtypes {sorted(dtypes)} (need F16/BF16)")
    if problems:
        raise SystemExit("export invalid: " + "; ".join(problems))
    print(f"VALID {model_dir}  files={len(files)}  dtypes={sorted(dtypes)}", flush=True)


def export_checkpoint(adapter_dir: str, out_dir: str, base: str) -> None:
    import torch
    from peft import PeftModel

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"merging {adapter_dir} onto {base} → {out}", flush=True)
    model = load_causal(base, qlora=False, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    pin_genesis(out)
    check_export(out)


# ── train ────────────────────────────────────────────────────────────────────

def _accepted(cls, kwargs: dict) -> dict:
    import inspect

    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def samples_for_trl(rows: list[dict]) -> list[dict]:
    keep = ("prompt", "gold_command", "phase", "prior_commands", "submit_command")
    return [{k: r[k] for k in keep} for r in rows]


def train(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    rows = load_prompts(args)
    ds = Dataset.from_list(samples_for_trl(rows))

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    world = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    gens = args.num_generations
    per_device = args.batch
    if (per_device * world) % gens != 0:
        per_device = max(1, gens // world)
        print(f"adjusted --batch → {per_device} so {per_device}*{world} % {gens} == 0", flush=True)

    rewards = list(REWARD_FUNCS)
    if args.judge:
        rewards.append(judge_reward)

    qlora = args.qlora
    if qlora and not args.no_vllm:
        print("warning: QLoRA + vLLM is fragile; prefer bf16 LoRA on 8×80GB", flush=True)

    print(f"loading {args.base} qlora={qlora}", flush=True)
    model = load_causal(args.base, qlora=qlora, dtype=torch.bfloat16)
    targets = pick_lora_targets(model, expert_stride=args.lora_expert_stride)
    peft = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )

    cfg = GRPOConfig(**_accepted(GRPOConfig, dict(
        output_dir=args.out,
        learning_rate=args.lr,
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=gens,
        max_completion_length=args.max_completion,
        max_prompt_length=args.max_prompt,
        num_train_epochs=args.epochs,
        max_steps=args.steps,
        logging_steps=1,
        save_steps=args.save_steps,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to=args.report_to,
        beta=args.beta,
        temperature=EVAL_TEMPERATURE,
        top_p=EVAL_TOP_P,
        top_k=EVAL_TOP_K,
        use_vllm=not args.no_vllm,
        vllm_mode=args.vllm_mode,
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_tensor_parallel_size=args.vllm_tp,
        vllm_enable_sleep_mode=True,
        chat_template_kwargs={"enable_thinking": True},
        generation_kwargs=(
            {"stop_token_ids": [QWEN3_IM_END_TOKEN_ID]}
            if not args.no_vllm
            else {"eos_token_id": [QWEN3_IM_END_TOKEN_ID]}
        ),
        scale_rewards="group",
        loss_type="dapo",
        disable_dropout=True,
        mask_truncated_completions=True,
        log_completions=True,
        max_grad_norm=1.0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        save_only_model=True,
        model_init_kwargs={"torch_dtype": torch.bfloat16, "trust_remote_code": False},
    )))

    trainer = GRPOTrainer(**_accepted(GRPOTrainer, dict(
        model=model,
        reward_funcs=rewards,
        args=cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft,
    )))
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    submit = Path(args.out) / "submit"
    try:
        export_checkpoint(args.out, str(submit), args.base)
    except Exception as exc:
        print(
            f"auto-export failed ({exc}); run: python train.py --export {args.out} ./submit --base {args.base}",
            flush=True,
        )


# ── self-test ────────────────────────────────────────────────────────────────

def self_test() -> None:
    gold = "grep -n off.by src/parse.py"
    prior = json.dumps(["ls -la"])
    good = "<think>\nlook at parse.py\n</think>\n\n```bash\ngrep -n off-by src/parse.py\n```"
    looped = "<think>\n</think>\n\n```bash\nls -la\n```"
    empty = "<think>\nhello\n"
    edit = "<think>\nfix it\n</think>\n\n```bash\nsed -i 's/i <= n/i < n/' src/parse.py\n```"
    verify = "<think>\ncheck\n</think>\n\n```bash\npytest tests/test_parse.py\n```"
    submit = "<think>\ndone\n</think>\n\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"
    kwargs = {
        "gold_command": [gold, gold, gold, gold, gold, gold],
        "phase": ["cold", "cold", "cold", "pre_edit", "at_edit", "at_edit"],
        "prior_commands": [prior, prior, prior, prior, prior, json.dumps(["sed -i s/a/b/ x.py"])],
        "submit_command": ["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"] * 6,
    }
    comps = [good, looped, empty, edit, verify, submit]
    fmt = format_reward(comps, **kwargs)
    loop = loop_reward(comps, **kwargs)
    phase = phase_reward(comps, **kwargs)
    gold_s = gold_reward(comps, **kwargs)
    sub = submit_reward(comps, **kwargs)
    assert fmt[0] == 1.0 and fmt[2] == 0.0, fmt
    assert loop[1] < 0, loop
    assert loop[5] == 0.6, loop  # submit is not a command-loop
    assert phase[0] >= 0.7 and phase[3] == 1.0 and phase[4] == 1.0, phase
    assert gold_s[0] > 0.3, gold_s
    assert sub[5] == 1.0, sub
    assert think_closed(good) and not think_closed(empty)

    rendered = render_messages(
        {
            "messages": [
                {"role": "user", "content": "bug"},
                {
                    "role": "assistant",
                    "content": "look around",
                    "tool_calls": [{"function": {"name": "think", "arguments": {"thought": "hmm"}}}],
                },
                {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "ls"}}}],
                },
            ]
        }
    )
    assert rendered[0]["role"] == "user"
    assert "THOUGHT:" in rendered[1]["content"] and action_blocks(rendered[1]["content"]) == ["ls"], rendered

    row = {
        "instance_id": "demo__repo.pr_1",
        "messages": [
            {"role": "user", "content": "fix off-by-one in parse.py"},
            {"role": "assistant", "content": "```bash\nls\n```"},
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "```bash\ncat -n src/parse.py\n```"},
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "```bash\ngrep -n off src/parse.py\n```"},
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "```bash\nsed -i 's/a/b/' src/parse.py\n```"},
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "```bash\npytest\n```"},
        ],
    }
    asst = [m["content"] for m in render_messages(row) if m["role"] == "assistant"]
    assert first_edit_1indexed(asst) == 4
    rng = random.Random("x")
    assert eval_turn_idx("cold", 4, 5, rng) in {1, 2}
    assert eval_turn_idx("pre_edit", 4, 5, random.Random("x")) == 2
    assert eval_turn_idx("at_edit", 4, 5, random.Random("x")) == 4
    sample = _row_to_sample(row, source="mini-coder", idx=0)
    assert sample and sample["prompt"] and sample["family"] == "pr", sample
    # at_edit prefix must already contain the edit (eval sample_phase)
    at_row = dict(row)
    at_row["instance_id"] = "demo__repo.at"
    # force at_edit via a dedicated id by patching the cut — check prefix_phase helper
    messages = render_messages(row)
    asst_idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    at_prefix = messages[: asst_idx[4]]  # gold = turn after first edit (1-index 4 → index 4)
    assert prefix_phase(at_prefix) == "at_edit", prefix_phase(at_prefix)
    assert prefix_phase(messages[: asst_idx[1]]) == "cold"

    marker, command, tail = assign_submit("s1", "salt")
    assert command.startswith("echo ") and tail in TAILS
    rewritten, got = apply_submit(
        [{"role": "user", "content": "fix the bug"}, {"role": "assistant", "content": "```bash\nls\n```"}],
        "s-rewrite",
    )
    assert got.startswith("echo ") and got in (rewritten[0]["content"] or ""), (got, rewritten[0]["content"][:200])

    names = [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.experts.1.gate_proj",
        "model.visual.blocks.0.attn.q_proj",
    ]

    class _M:
        def named_modules(self):
            return [(n, None) for n in names]

    picked = pick_lora_targets(_M(), expert_stride=8)
    assert "model.language_model.layers.0.self_attn.q_proj" in picked
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj" in picked
    assert "model.language_model.layers.0.mlp.experts.1.gate_proj" not in picked
    assert all("visual" not in n for n in picked)
    print("self-test ok")


# ── cli ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Albedo SN97 RFT (GRPO) — single script")
    p.add_argument("--base", default=GENESIS_REPO, help="HF repo or local dir (prefer the live king)")
    p.add_argument("--data", default="", help="prepared dataset root (mini-coder/… shards); else stream HF")
    p.add_argument("--out", default="./albedo-rft")
    p.add_argument("--num-prompts", type=int, default=4096)
    p.add_argument("--seed", type=int, default=97)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument(
        "--lora-expert-stride",
        type=int,
        default=8,
        help="LoRA every Nth MoE expert (8 → 32/256). 1 is all experts and will OOM.",
    )
    p.add_argument("--qlora", action="store_true", help="4-bit QLoRA (default is bf16 LoRA; 35B fits on 8×80GB)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.02, help="GRPO KL; keep small so we stay an agent")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-prompt", type=int, default=16384)
    p.add_argument("--max-completion", type=int, default=EVAL_MAX_NEW_TOKENS)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--report-to", default="none")
    p.add_argument("--judge", action="store_true", help="add OpenRouter GLM judge reward")
    p.add_argument("--no-vllm", action="store_true")
    p.add_argument("--vllm-mode", default="colocate", choices=("colocate", "server"))
    p.add_argument("--vllm-mem", type=float, default=0.28)
    p.add_argument("--vllm-tp", type=int, default=1)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="load prompts and print the mix, then exit")
    p.add_argument("--export", nargs=2, metavar=("ADAPTER", "OUT"), help="merge LoRA + pin genesis metadata")
    p.add_argument("--check", default="", help="validate an exported model dir")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.self_test:
        self_test()
        return
    if args.check:
        check_export(Path(args.check))
        return
    if args.export:
        export_checkpoint(args.export[0], args.export[1], args.base)
        return
    if args.dry_run:
        load_prompts(args)
        return
    train(args)


if __name__ == "__main__":
    main()
