"""Constant-Context Coding & Debugging Agent over a 4-Slot Blackboard.

A practical application of Search-to-Markov Amortization for software debugging:
  - Fixed-capacity 4-slot Blackboard (`facts`, `subgoals`, `draft`, `dead_ends`)
    keeps prompt size strictly O(1) regardless of debugging iterations.
  - `PATCH_DRAFT` applies compact search/replace or unified-diff hunks in Python
    instead of rewriting the full file on every step.
  - `COMMIT` runs a real test command (`pytest`, `unittest`, etc.) in a sandboxed
    temp directory; failing tests automatically trigger a `PRUNE` transition that
    logs a 1-line failure summary into `dead_ends` without growing chat history.

Usage:
  python3 coding_blackboard_agent.py --backend demo
  GEMINI_API_KEY=... python3 coding_blackboard_agent.py --backend gemini --file buggy.py --test-cmd "pytest -q"
  OPENAI_API_KEY=... python3 coding_blackboard_agent.py --backend openai --file buggy.py --test-cmd "pytest -q"
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Optional, Protocol
import urllib.error
import urllib.request


class CodeEditOp(str, Enum):
    DERIVE = "DERIVE"
    DECOMPOSE = "DECOMPOSE"
    PATCH_DRAFT = "PATCH_DRAFT"
    PRUNE = "PRUNE"
    COMMIT = "COMMIT"


@dataclass(frozen=True)
class CodingLimits:
    max_facts: int = 8
    max_subgoals: int = 4
    max_dead_ends: int = 4
    max_item_chars: int = 200
    max_draft_chars: int = 6000


@dataclass
class CodingBlackboard:
    facts: list[str] = field(default_factory=list)
    subgoals: list[str] = field(default_factory=list)
    draft: str = ""
    dead_ends: list[str] = field(default_factory=list)
    committed: bool = False

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "facts": self.facts,
            "subgoals": self.subgoals,
            "draft": self.draft,
            "dead_ends": self.dead_ends,
        }

    def copy(self) -> "CodingBlackboard":
        return CodingBlackboard(
            facts=list(self.facts),
            subgoals=list(self.subgoals),
            draft=self.draft,
            dead_ends=list(self.dead_ends),
            committed=self.committed,
        )


@dataclass
class CodingAction:
    op: CodeEditOp
    payload: dict[str, Any]


@dataclass
class DebugStepRecord:
    step: int
    op: str
    prompt_chars: int
    test_passed: Optional[bool]
    note: str


@dataclass
class DebugResult:
    solved: bool
    steps_used: int
    max_prompt_chars: int
    final_code: str
    records: list[DebugStepRecord] = field(default_factory=list)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _push_bounded(items: list[str], item: str, max_items: int, max_chars: int) -> list[str]:
    cleaned = _clip(item, max_chars)
    if not cleaned:
        return items
    out = [x for x in items if x != cleaned]
    out.append(cleaned)
    return out[-max_items:]


def apply_patch_to_code(code: str, payload: dict[str, Any]) -> tuple[str, Optional[str]]:
    """Apply either a search/replace patch or a unified-diff hunk to `code`.

    Returns (updated_code, error_message_if_failed).
    """
    # Mode 1: Compact search/replace (most reliable for LLMs)
    if "old" in payload and "new" in payload:
        old_seg = str(payload["old"])
        new_seg = str(payload["new"])
        if old_seg not in code:
            return code, f"patch target not found: {old_seg[:60]!r}"
        return code.replace(old_seg, new_seg, 1), None

    # Mode 2: Unified diff hunk (`diff` field with context/+/− lines)
    if "diff" in payload:
        lines = code.splitlines()
        diff_lines = str(payload["diff"]).splitlines()
        old_block, new_block = [], []
        for dl in diff_lines:
            if dl.startswith(("---", "+++", "@@")):
                continue
            if dl.startswith("-"):
                old_block.append(dl[1:])
            elif dl.startswith("+"):
                new_block.append(dl[1:])
            elif dl.startswith(" "):
                old_block.append(dl[1:])
                new_block.append(dl[1:])
        old_str = "\n".join(old_block)
        new_str = "\n".join(new_block)
        if not old_str or old_str not in code:
            return code, "unified diff hunk did not match current draft"
        return code.replace(old_str, new_str, 1), None

    return code, "PATCH_DRAFT requires either {old, new} or {diff}"


def run_test_verifier(
    candidate_code: str,
    target_filename: str,
    test_code: Optional[str],
    test_cmd: str,
    timeout_sec: float = 3.0,
) -> tuple[bool, str]:
    """Execute a real test command against `candidate_code` in an isolated temp dir."""
    with tempfile.TemporaryDirectory(prefix="bb_verify_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / target_filename).write_text(candidate_code, encoding="utf-8")
        if test_code is not None:
            (tmp / "test_target.py").write_text(test_code, encoding="utf-8")

        try:
            proc = subprocess.run(
                test_cmd,
                shell=True,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError: test timed out after {timeout_sec:.1f}s (possible infinite loop)"
        if proc.returncode == 0:
            return True, "all tests passed"
        combined = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
        # Extract the most informative last error line (e.g., AssertionError / FAILED)
        summary = next(
            (ln.strip() for ln in reversed(combined) if any(k in ln for k in ("Error", "FAILED", "Assertion"))),
            combined[-1].strip() if combined else f"exit code {proc.returncode}",
        )
        return False, _clip(summary, 180)


SYSTEM_PROMPT = """\
You are a constant-context Markovian debugging agent over a 4-slot Blackboard.
You have NO prior conversation history; rely strictly on the Task and current Blackboard x_t.

Return EXACTLY ONE JSON action:
1. {"op": "DERIVE", "payload": {"fact": "<confirmed root cause or invariant>"}}
2. {"op": "DECOMPOSE", "payload": {"subgoals": ["<fix 1>", "<fix 2>"]}}
3. {"op": "PATCH_DRAFT", "payload": {"old": "<exact snippet to replace>", "new": "<replacement snippet>"}}
4. {"op": "PRUNE", "payload": {"dead_end": "<1-line failed idea>", "reset_to_original": false}}
5. {"op": "COMMIT", "payload": {"summary": "<brief summary of fix>"}}

Rules:
- Never repeat any failed fix listed in `dead_ends`.
- Prefer minimal `PATCH_DRAFT` edits; call `COMMIT` to run the test suite.
- Output raw JSON only.
"""


def build_prompt(task: str, bb: CodingBlackboard, step: int, max_steps: int) -> str:
    return (
        f"[Step {step}/{max_steps}]\n\n"
        f"[Task x_0]\n{task.strip()}\n\n"
        f"[Blackboard x_t]\n{json.dumps(bb.to_prompt_dict(), ensure_ascii=False, indent=2)}\n\n"
        "Emit the next single JSON action:"
    )


def parse_action(raw: str) -> CodingAction:
    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        text = m.group(1)
    else:
        m2 = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if m2:
            text = m2.group(1)
    data = json.loads(text)
    return CodingAction(op=CodeEditOp(data["op"]), payload=dict(data.get("payload", {})))


class PolicyBackend(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc


class GeminiBackend:
    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("Set GEMINI_API_KEY or pass api_key=...")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = _post_json(
            url,
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
            },
            {"x-goog-api-key": self.api_key},
        )
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(str(p.get("text", "")) for p in parts)


class OpenAICompatibleBackend:
    def __init__(self, model: str = "gpt-4o-mini", base_url: Optional[str] = None, api_key: Optional[str] = None) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers,
        )
        return str(data["choices"][0]["message"]["content"])


def run_coding_blackboard_loop(
    task: str,
    initial_code: str,
    target_filename: str,
    test_cmd: str,
    policy: PolicyBackend,
    test_code: Optional[str] = None,
    max_steps: int = 10,
    limits: CodingLimits = CodingLimits(),
) -> DebugResult:
    """Constant-context O(1) debugging loop with real subprocess test verification."""
    bb = CodingBlackboard(
        subgoals=["Diagnose failing tests and patch code"],
        draft=_clip(initial_code, limits.max_draft_chars),
    )
    records: list[DebugStepRecord] = []
    max_prompt_chars = 0

    for step in range(max_steps):
        user_prompt = build_prompt(task, bb, step, max_steps)
        prompt_chars = len(SYSTEM_PROMPT) + len(user_prompt)
        max_prompt_chars = max(max_prompt_chars, prompt_chars)

        try:
            action = parse_action(policy.generate(SYSTEM_PROMPT, user_prompt))
        except Exception as exc:
            bb.dead_ends = _push_bounded(bb.dead_ends, f"JSON parse error: {exc}", limits.max_dead_ends, limits.max_item_chars)
            records.append(DebugStepRecord(step, "PARSE_ERR", prompt_chars, None, str(exc)))
            continue

        test_passed: Optional[bool] = None
        note = ""

        if action.op == CodeEditOp.DERIVE:
            bb.facts = _push_bounded(bb.facts, str(action.payload.get("fact", "")), limits.max_facts, limits.max_item_chars)
            note = str(action.payload.get("fact", ""))

        elif action.op == CodeEditOp.DECOMPOSE:
            bb.subgoals = [_clip(str(s), limits.max_item_chars) for s in action.payload.get("subgoals", [])][: limits.max_subgoals]
            note = f"{len(bb.subgoals)} subgoal(s)"

        elif action.op == CodeEditOp.PATCH_DRAFT:
            updated, err = apply_patch_to_code(bb.draft, action.payload)
            if err:
                bb.dead_ends = _push_bounded(bb.dead_ends, err, limits.max_dead_ends, limits.max_item_chars)
                note = f"patch failed -> pruned ({err})"
            else:
                bb.draft = _clip(updated, limits.max_draft_chars)
                note = "applied patch to draft"

        elif action.op == CodeEditOp.PRUNE:
            bb.dead_ends = _push_bounded(bb.dead_ends, str(action.payload.get("dead_end", "abandoned")), limits.max_dead_ends, limits.max_item_chars)
            if action.payload.get("reset_to_original", False):
                bb.draft = _clip(initial_code, limits.max_draft_chars)
            note = str(action.payload.get("dead_end", ""))

        elif action.op == CodeEditOp.COMMIT:
            ok, msg = run_test_verifier(bb.draft, target_filename, test_code, test_cmd)
            test_passed = ok
            note = msg
            if ok:
                bb.committed = True
                bb.subgoals = []
                records.append(DebugStepRecord(step, "COMMIT", prompt_chars, True, msg))
                return DebugResult(True, step + 1, max_prompt_chars, bb.draft, records)
            # Test failed -> automatic O(1) PRUNE into dead_ends!
            bb.dead_ends = _push_bounded(
                bb.dead_ends,
                f"failed COMMIT ({action.payload.get('summary', 'patch')}): {msg}",
                limits.max_dead_ends,
                limits.max_item_chars,
            )

        records.append(DebugStepRecord(step, action.op.value, prompt_chars, test_passed, note))

    return DebugResult(False, max_steps, max_prompt_chars, bb.draft, records)


# ---------------------------------------------------------------------------
# Self-contained runnable demo with real unittest subprocess verification
# ---------------------------------------------------------------------------

DEMO_BUGGY_CODE = """\
def binary_search(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid  # Bug: can infinite-loop when lo + 1 == hi
        else:
            hi = mid
    return -1
"""

DEMO_TEST_CODE = """\
import unittest
from buggy_module import binary_search

class TestBinarySearch(unittest.TestCase):
    def test_found_middle(self):
        self.assertEqual(binary_search([1, 3, 5, 7, 9], 5), 2)

    def test_found_last(self):
        self.assertEqual(binary_search([1, 3, 5, 7, 9], 9), 4)

    def test_missing_high(self):
        self.assertEqual(binary_search([1, 3, 5, 7, 9], 10), -1)

    def test_empty(self):
        self.assertEqual(binary_search([], 42), -1)

if __name__ == "__main__":
    unittest.main()
"""


class DemoDebuggingPolicy:
    """Demonstrates a failed first patch auto-pruned by real unittest, then a clean fix."""

    def __init__(self) -> None:
        self._steps = [
            {
                "op": "DERIVE",
                "payload": {"fact": "When arr[mid] < target, setting lo = mid stalls when hi == lo + 1."},
            },
            # First attempt: wrong boundary (sets hi = len(arr) - 1, breaking test_found_last!)
            {
                "op": "PATCH_DRAFT",
                "payload": {
                    "old": "lo, hi = 0, len(arr)",
                    "new": "lo, hi = 0, len(arr) - 1",
                },
            },
            {
                "op": "COMMIT",
                "payload": {"summary": "shrink hi to len(arr) - 1"},
            },
            # After unittest rejects it and logs to dead_ends, revert hi and fix lo = mid + 1
            {
                "op": "PATCH_DRAFT",
                "payload": {
                    "old": "lo, hi = 0, len(arr) - 1",
                    "new": "lo, hi = 0, len(arr)",
                },
            },
            {
                "op": "PATCH_DRAFT",
                "payload": {
                    "old": "lo = mid  # Bug: can infinite-loop when lo + 1 == hi",
                    "new": "lo = mid + 1",
                },
            },
            {
                "op": "COMMIT",
                "payload": {"summary": "advance lo = mid + 1 with half-open [lo, hi)"},
            },
        ]
        self._i = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        item = self._steps[min(self._i, len(self._steps) - 1)]
        self._i += 1
        return json.dumps(item, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Constant-context Blackboard coding agent.")
    parser.add_argument("--backend", choices=["demo", "gemini", "openai"], default="demo")
    parser.add_argument("--file", default=None, help="Path to buggy Python file (for gemini/openai).")
    parser.add_argument("--test-cmd", default="python3 -m unittest test_target.py", help="Shell command to verify fix.")
    parser.add_argument("--task", default="Fix all bugs in binary_search so every unit test passes.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()

    if args.backend == "demo":
        policy: PolicyBackend = DemoDebuggingPolicy()
        initial_code = DEMO_BUGGY_CODE
        target_name = "buggy_module.py"
        test_code: Optional[str] = DEMO_TEST_CODE
    else:
        if not args.file:
            raise ValueError("--file is required for gemini/openai backends.")
        src = Path(args.file)
        initial_code = src.read_text(encoding="utf-8")
        target_name = src.name
        test_code = None
        policy = (
            GeminiBackend(model=args.model or "gemini-2.5-flash")
            if args.backend == "gemini"
            else OpenAICompatibleBackend(model=args.model or "gpt-4o-mini", base_url=args.base_url)
        )

    res = run_coding_blackboard_loop(
        task=args.task,
        initial_code=initial_code,
        target_filename=target_name,
        test_cmd=args.test_cmd,
        policy=policy,
        test_code=test_code,
        max_steps=args.max_steps,
    )

    print(f"Solved: {res.solved} | Steps: {res.steps_used} | Max Prompt Chars (O(1)): {res.max_prompt_chars}")
    for r in res.records:
        status = "-" if r.test_passed is None else ("PASS" if r.test_passed else "FAIL->PRUNE")
        print(f"  step={r.step} | op={r.op:11s} | test={status:11s} | prompt_chars={r.prompt_chars} | {r.note}")


if __name__ == "__main__":
    main()
