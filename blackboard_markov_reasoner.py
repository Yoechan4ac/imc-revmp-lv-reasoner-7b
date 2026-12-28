"""Constant-Context Markovian Reasoner over a 4-Slot Blackboard State.

This module implements an inference loop that runs an LLM as a time-dependent
Markovian policy Q_t(x_t, y | x_0) over a bounded 4-slot Blackboard state x_t,
using 5 atomic edit operations (DERIVE, DECOMPOSE, REVISE_DRAFT, PRUNE, COMMIT).

Because only (x_0, x_t, t) is passed to the LLM at every step, the prompt length
remains O(|x_0| + |x_t|) regardless of the total number of reasoning steps T.
Each transition is also recorded so trajectories can be exported for
Reverse-Time Markovian Projection or Log-Variance Objective training.

Includes zero-dependency HTTP backends for both:
  - Gemini API (`GeminiPolicyBackend`, env: `GEMINI_API_KEY`)
  - OpenAI-compatible APIs (`OpenAICompatiblePolicyBackend`, env: `OPENAI_API_KEY`,
    works with OpenAI, vLLM, Ollama, LiteLLM, etc.)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import os
import re
from typing import Any, Callable, Optional, Protocol
import urllib.error
import urllib.request


class EditOp(str, Enum):
    """Five atomic edit operations defining transitions on the Blackboard."""

    DERIVE = "DERIVE"
    DECOMPOSE = "DECOMPOSE"
    REVISE_DRAFT = "REVISE_DRAFT"
    PRUNE = "PRUNE"
    COMMIT = "COMMIT"


@dataclass(frozen=True)
class BlackboardLimits:
    """Hard capacity bounds ensuring O(1) context length across steps."""

    max_facts: int = 8
    max_subgoals: int = 4
    max_dead_ends: int = 4
    max_item_chars: int = 200
    max_draft_chars: int = 1200


@dataclass
class BlackboardState:
    """Bounded 4-slot working memory x_t."""

    facts: list[str] = field(default_factory=list)
    subgoals: list[str] = field(default_factory=list)
    draft: str = ""
    dead_ends: list[str] = field(default_factory=list)
    committed_answer: Optional[str] = None

    @property
    def is_terminal(self) -> bool:
        return self.committed_answer is not None

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "facts": self.facts,
            "subgoals": self.subgoals,
            "draft": self.draft,
            "dead_ends": self.dead_ends,
        }

    def to_prompt_json(self) -> str:
        return json.dumps(self.to_prompt_dict(), ensure_ascii=False, indent=2)

    def copy(self) -> "BlackboardState":
        return BlackboardState(
            facts=list(self.facts),
            subgoals=list(self.subgoals),
            draft=self.draft,
            dead_ends=list(self.dead_ends),
            committed_answer=self.committed_answer,
        )


@dataclass
class BlackboardAction:
    """Structured output emitted by the Markovian policy at step t."""

    op: EditOp
    payload: dict[str, Any]
    log_prob: Optional[float] = None  # Optional: useful for LV / off-policy training


@dataclass
class TransitionRecord:
    """Single Markov transition (t, x_t, a_t, x_{t+1}) for trajectory logging."""

    step: int
    t_norm: float
    state_before: dict[str, Any]
    action: dict[str, Any]
    state_after: dict[str, Any]
    prompt_chars: int
    log_prob: Optional[float] = None


@dataclass
class ReasoningResult:
    """Final output and full trajectory trace of a Markovian reasoning run."""

    problem: str
    answer: Optional[str]
    solved: bool
    steps_used: int
    max_prompt_chars: int
    final_state: BlackboardState
    trajectory: list[TransitionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "answer": self.answer,
            "solved": self.solved,
            "steps_used": self.steps_used,
            "max_prompt_chars": self.max_prompt_chars,
            "final_state": asdict(self.final_state),
            "trajectory": [asdict(r) for r in self.trajectory],
        }


def _clip(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _push_bounded(items: list[str], new_item: str, limit: int, max_chars: int) -> list[str]:
    """Append an item without duplicates while enforcing a strict FIFO capacity."""
    cleaned = _clip(new_item, max_chars)
    if not cleaned:
        return items
    updated = [x for x in items if x != cleaned]
    updated.append(cleaned)
    if len(updated) > limit:
        updated = updated[-limit:]
    return updated


def apply_action(
    state: BlackboardState,
    action: BlackboardAction,
    limits: BlackboardLimits = BlackboardLimits(),
) -> BlackboardState:
    """Pure transition function x_{t+1} = T(x_t, a_t) enforcing slot bounds."""
    nxt = state.copy()
    p = action.payload

    if action.op == EditOp.DERIVE:
        drop_indices = set(p.get("replace_indices", []))
        if drop_indices:
            nxt.facts = [f for i, f in enumerate(nxt.facts) if i not in drop_indices]
        fact = str(p.get("fact", ""))
        nxt.facts = _push_bounded(nxt.facts, fact, limits.max_facts, limits.max_item_chars)

    elif action.op == EditOp.DECOMPOSE:
        idx = int(p.get("target_index", 0))
        new_subgoals = [
            _clip(str(sg), limits.max_item_chars)
            for sg in p.get("subgoals", [])
            if str(sg).strip()
        ]
        if 0 <= idx < len(nxt.subgoals):
            nxt.subgoals = nxt.subgoals[:idx] + new_subgoals + nxt.subgoals[idx + 1 :]
        else:
            nxt.subgoals = new_subgoals + nxt.subgoals
        nxt.subgoals = nxt.subgoals[: limits.max_subgoals]

    elif action.op == EditOp.REVISE_DRAFT:
        nxt.draft = _clip(str(p.get("draft", "")), limits.max_draft_chars)
        if p.get("resolve_subgoal_index") is not None:
            ridx = int(p["resolve_subgoal_index"])
            if 0 <= ridx < len(nxt.subgoals):
                nxt.subgoals.pop(ridx)

    elif action.op == EditOp.PRUNE:
        summary = str(p.get("dead_end", "abandoned hypothesis"))
        nxt.dead_ends = _push_bounded(
            nxt.dead_ends, summary, limits.max_dead_ends, limits.max_item_chars
        )
        if p.get("clear_draft", True):
            nxt.draft = ""
        if p.get("drop_subgoal_index") is not None:
            didx = int(p["drop_subgoal_index"])
            if 0 <= didx < len(nxt.subgoals):
                nxt.subgoals.pop(didx)

    elif action.op == EditOp.COMMIT:
        nxt.committed_answer = str(p.get("answer", "")).strip()
        nxt.subgoals = []

    return nxt


SYSTEM_INSTRUCTION = """\
You are a Markovian reasoning policy operating on a fixed-size 4-slot Blackboard.
You do NOT have access to prior conversation history; rely strictly on the Problem
and the current Blackboard state x_t.

Choose EXACTLY ONE atomic edit operation and return valid JSON only:
1. {"op": "DERIVE", "payload": {"fact": "<verified intermediate fact>", "replace_indices": []}}
2. {"op": "DECOMPOSE", "payload": {"target_index": 0, "subgoals": ["<subgoal 1>", "<subgoal 2>"]}}
3. {"op": "REVISE_DRAFT", "payload": {"draft": "<latest working solution snapshot>", "resolve_subgoal_index": null}}
4. {"op": "PRUNE", "payload": {"dead_end": "<1-line summary of failed approach>", "clear_draft": true}}
5. {"op": "COMMIT", "payload": {"answer": "<final verified answer>"}}

Rules:
- Never repeat an approach already listed in `dead_ends`.
- Keep `facts` concise and verified; keep `draft` self-contained.
- Output raw JSON with keys "op" and "payload" only.
"""


def build_markov_prompt(
    problem: str,
    state: BlackboardState,
    step: int,
    max_steps: int,
) -> str:
    """Build a strictly Markovian prompt containing only (x_0, x_t, t)."""
    t_norm = step / max(max_steps, 1)
    return (
        f"[Progress] step={step}/{max_steps} (t={t_norm:.2f})\n\n"
        f"[Problem x_0]\n{problem.strip()}\n\n"
        f"[Current Blackboard x_t]\n{state.to_prompt_json()}\n\n"
        "Emit the next single JSON action:"
    )


def parse_action_json(raw_text: str) -> BlackboardAction:
    """Extract and validate a JSON BlackboardAction from raw LLM output."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace_match:
            text = brace_match.group(1)

    data = json.loads(text)
    op = EditOp(data["op"])
    payload = data.get("payload", {})
    if not isinstance(payload, dict):
        raise ValueError("`payload` must be a JSON object.")
    return BlackboardAction(op=op, payload=payload)


class MarkovPolicyBackend(Protocol):
    """Protocol for any LLM backend implementing Q_t(a_t | x_0, x_t, t)."""

    def generate(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, Optional[float]]:
        """Return (raw_json_response, optional_log_prob)."""
        ...


class CallablePolicyBackend:
    """Adapter wrapping any `fn(system_prompt, user_prompt) -> str` LLM client."""

    def __init__(self, fn: Callable[[str, str], str]) -> None:
        self._fn = fn

    def generate(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, Optional[float]]:
        return self._fn(system_prompt, user_prompt), None


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Minimal stdlib JSON POST helper with clear HTTP error reporting."""
    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


class GeminiPolicyBackend:
    """Zero-dependency Gemini Developer API backend using JSON mode.

    Reads `GEMINI_API_KEY` from the environment unless `api_key` is passed.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "Gemini API key not found. Set GEMINI_API_KEY or pass api_key=..."
            )
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def build_request(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        return url, payload, headers

    @staticmethod
    def parse_response(data: dict[str, Any]) -> tuple[str, Optional[float]]:
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"No candidates in Gemini response: {data}")
        cand = candidates[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts)
        avg_logprobs = cand.get("avgLogprobs")
        log_prob = float(avg_logprobs) if isinstance(avg_logprobs, (int, float)) else None
        return text, log_prob

    def generate(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, Optional[float]]:
        url, payload, headers = self.build_request(system_prompt, user_prompt)
        data = _post_json(url, payload, headers, timeout_sec=self.timeout_sec)
        return self.parse_response(data)


class OpenAICompatiblePolicyBackend:
    """Zero-dependency OpenAI-compatible Chat Completions backend.

    Works with OpenAI, vLLM, Ollama (`/v1`), LiteLLM, OpenRouter, etc.
    Reads `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` from the environment.
    Set `request_logprobs=True` to collect sequence log-probs for LV training.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        use_json_mode: bool = True,
        request_logprobs: bool = False,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key and "api.openai.com" in self.base_url:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY or pass api_key=..."
            )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_json_mode = use_json_mode
        self.request_logprobs = request_logprobs
        self.timeout_sec = timeout_sec

    def build_request(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.request_logprobs:
            payload["logprobs"] = True
        return url, payload, headers

    @staticmethod
    def parse_response(data: dict[str, Any]) -> tuple[str, Optional[float]]:
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"No choices in OpenAI-compatible response: {data}")
        choice = choices[0]
        text = str(choice.get("message", {}).get("content", ""))
        log_prob: Optional[float] = None
        lp_info = choice.get("logprobs")
        if isinstance(lp_info, dict) and isinstance(lp_info.get("content"), list):
            token_lps = [
                float(tok["logprob"])
                for tok in lp_info["content"]
                if isinstance(tok, dict) and isinstance(tok.get("logprob"), (int, float))
            ]
            if token_lps:
                log_prob = sum(token_lps)
        return text, log_prob

    def generate(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, Optional[float]]:
        url, payload, headers = self.build_request(system_prompt, user_prompt)
        data = _post_json(url, payload, headers, timeout_sec=self.timeout_sec)
        return self.parse_response(data)


VerifierFn = Callable[[str, str], tuple[bool, str]]


def run_markov_reasoning(
    problem: str,
    policy: MarkovPolicyBackend,
    max_steps: int = 12,
    limits: BlackboardLimits = BlackboardLimits(),
    verifier: Optional[VerifierFn] = None,
    max_parse_retries: int = 2,
) -> ReasoningResult:
    """Execute the constant-context Markovian inference loop.

    Args:
        problem: Fixed problem statement x_0.
        policy: LLM backend implementing Q_t(a_t | x_0, x_t, t).
        max_steps: Hard upper bound on reasoning transitions.
        limits: Slot capacity limits guaranteeing O(1) context size.
        verifier: Optional verifier(problem, answer) -> (is_valid, reason).
            If COMMIT fails verification, the loop automatically converts it
            into a PRUNE transition rather than terminating.
        max_parse_retries: Retries if the LLM emits malformed JSON.
    """
    state = BlackboardState(subgoals=["Solve the problem"])
    trajectory: list[TransitionRecord] = []
    max_prompt_chars = 0

    for step in range(max_steps):
        user_prompt = build_markov_prompt(problem, state, step, max_steps)
        prompt_chars = len(SYSTEM_INSTRUCTION) + len(user_prompt)
        max_prompt_chars = max(max_prompt_chars, prompt_chars)

        action: Optional[BlackboardAction] = None
        last_error: Optional[Exception] = None
        for _ in range(max_parse_retries + 1):
            raw_output, log_prob = policy.generate(SYSTEM_INSTRUCTION, user_prompt)
            try:
                action = parse_action_json(raw_output)
                action.log_prob = log_prob
                break
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc

        if action is None:
            action = BlackboardAction(
                op=EditOp.PRUNE,
                payload={
                    "dead_end": f"step {step} format error: {last_error}",
                    "clear_draft": False,
                },
            )

        state_before = state.to_prompt_dict()

        if action.op == EditOp.COMMIT and verifier is not None:
            candidate = str(action.payload.get("answer", "")).strip()
            ok, reason = verifier(problem, candidate)
            if not ok:
                action = BlackboardAction(
                    op=EditOp.PRUNE,
                    payload={
                        "dead_end": f"rejected answer '{candidate}': {reason}",
                        "clear_draft": True,
                    },
                    log_prob=action.log_prob,
                )

        next_state = apply_action(state, action, limits)
        trajectory.append(
            TransitionRecord(
                step=step,
                t_norm=step / max(max_steps, 1),
                state_before=state_before,
                action={"op": action.op.value, "payload": action.payload},
                state_after=next_state.to_prompt_dict(),
                prompt_chars=prompt_chars,
                log_prob=action.log_prob,
            )
        )
        state = next_state

        if state.is_terminal:
            return ReasoningResult(
                problem=problem,
                answer=state.committed_answer,
                solved=True,
                steps_used=step + 1,
                max_prompt_chars=max_prompt_chars,
                final_state=state,
                trajectory=trajectory,
            )

    return ReasoningResult(
        problem=problem,
        answer=state.committed_answer,
        solved=False,
        steps_used=max_steps,
        max_prompt_chars=max_prompt_chars,
        final_state=state,
        trajectory=trajectory,
    )


# ---------------------------------------------------------------------------
# Self-contained demonstration & CLI entry point
# ---------------------------------------------------------------------------

class DemoODEPolicy:
    """Deterministic mock policy showing a PRUNE backtrack and O(1) prompt size."""

    def __init__(self) -> None:
        self._script = [
            {
                "op": "DECOMPOSE",
                "payload": {
                    "target_index": 0,
                    "subgoals": [
                        "Find candidate solution to f'(x) = 2f(x)",
                        "Prove uniqueness using f(0) = 1",
                    ],
                },
            },
            {
                "op": "REVISE_DRAFT",
                "payload": {"draft": "Try Taylor series f(x) = sum a_n x^n..."},
            },
            {
                "op": "PRUNE",
                "payload": {
                    "dead_end": "Taylor series requires proving analyticity first",
                    "clear_draft": True,
                },
            },
            {
                "op": "REVISE_DRAFT",
                "payload": {
                    "draft": "Define g(x) = f(x) * exp(-2x). Then g'(x) = (f'(x) - 2f(x))exp(-2x) = 0.",
                    "resolve_subgoal_index": 0,
                },
            },
            {
                "op": "DERIVE",
                "payload": {"fact": "g(x) = f(x)exp(-2x) is constant, so g(x) = g(0) = f(0) = 1."},
            },
            {
                "op": "COMMIT",
                "payload": {"answer": "f(x) = exp(2x)"},
            },
        ]
        self._cursor = 0

    def generate(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, Optional[float]]:
        item = self._script[min(self._cursor, len(self._script) - 1)]
        self._cursor += 1
        return json.dumps(item, ensure_ascii=False), -0.15


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a constant-context Markovian Blackboard reasoner."
    )
    parser.add_argument(
        "--backend",
        choices=["demo", "gemini", "openai"],
        default="demo",
        help="LLM backend to use (default: demo).",
    )
    parser.add_argument(
        "--problem",
        default="Find all differentiable functions f: R -> R such that f'(x) = 2f(x) and f(0) = 1.",
        help="Problem statement x_0.",
    )
    parser.add_argument("--model", default=None, help="Model name override.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Custom base URL for OpenAI-compatible servers (e.g. http://localhost:8000/v1).",
    )
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--logprobs",
        action="store_true",
        help="Request token logprobs from OpenAI-compatible backends.",
    )
    parser.add_argument(
        "--save-trajectory",
        default=None,
        help="Optional path to save the full ReasoningResult JSON.",
    )
    return parser


def main() -> None:
    args = _build_cli_parser().parse_args()

    verifier: Optional[VerifierFn] = None
    if args.backend == "demo":
        policy: MarkovPolicyBackend = DemoODEPolicy()
        verifier = lambda _p, ans: ("exp(2x)" in ans, "expected closed-form exp(2x)")
    elif args.backend == "gemini":
        policy = GeminiPolicyBackend(
            model=args.model or "gemini-2.5-flash",
            temperature=args.temperature,
        )
    else:
        policy = OpenAICompatiblePolicyBackend(
            model=args.model or "gpt-4o-mini",
            base_url=args.base_url,
            temperature=args.temperature,
            request_logprobs=args.logprobs,
        )

    result = run_markov_reasoning(
        problem=args.problem,
        policy=policy,
        max_steps=args.max_steps,
        verifier=verifier,
    )

    print(f"Solved: {result.solved} | Steps: {result.steps_used} | Answer: {result.answer}")
    print(f"Max prompt chars (constant-bound): {result.max_prompt_chars}")
    for rec in result.trajectory:
        print(
            f"  step={rec.step} (t={rec.t_norm:.2f}) | op={rec.action['op']:12s} "
            f"| prompt_chars={rec.prompt_chars} | log_prob={rec.log_prob}"
        )

    if args.save_trajectory:
        with open(args.save_trajectory, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, ensure_ascii=False, indent=2)
        print(f"Saved trajectory to {args.save_trajectory}")


if __name__ == "__main__":
    main()