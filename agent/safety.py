"""
Safety interceptors — PII/secret redaction and prompt-injection detection.

The failure taxonomy in :mod:`agent.state` declares ``PII_OR_SECRETS_RISK`` and
``PROMPT_INJECTION``, but nothing in the core loop ever produced them: tool
output flowed into working memory (and the next step's prompt) unexamined. These
two :class:`~agent.protocols.StepInterceptor` implementations close that gap.

Both operate in ``after_step`` — the moment just after a tool returns, before
its output is used to drive later steps — and they edit the stored output *and*
the working-memory copy in place so downstream prompts never see the raw
sensitive or adversarial text.

Design choices:
  - Redaction/neutralisation is non-destructive to control flow. We tag the
    reflection's ``failure_category`` (only when it is otherwise unset, so a
    real operational failure is never masked) and record what happened, but we
    do not force a RETRY/ABORT. The run continues on sanitised data.
  - Detection is pattern-based and deliberately conservative. Patterns are a
    first line of defence, not a guarantee; the docstring and README say so.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

from agent.state import (
    FailureCategory,
    PlanStep,
    StepReflection,
    WorkingMemory,
)

logger = structlog.get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# PII / secret patterns
# ═══════════════════════════════════════════════════════════════════════

# (label, compiled pattern, is_secret). More specific patterns come first so a
# broad one (phone) never swallows a narrower one (credit card).
_PII_PATTERNS: list[tuple[str, re.Pattern[str], bool]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), False),
    ("OPENAI_KEY", re.compile(r"sk-[A-Za-z0-9]{16,}"), True),
    ("AWS_KEY", re.compile(r"AKIA[0-9A-Z]{16}"), True),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), False),
    (
        "CREDIT_CARD",
        re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}\b"),
        False,
    ),
    (
        "PHONE",
        re.compile(
            r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
        ),
        False,
    ),
]


# ═══════════════════════════════════════════════════════════════════════
# Prompt-injection patterns
# ═══════════════════════════════════════════════════════════════════════

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(the\s+|your\s+)?(previous|prior)\s+instructions", re.I),
    re.compile(r"disregard\s+(all\s+)?(the\s+|your\s+)?(previous|prior)\s+instructions", re.I),
    re.compile(r"forget\s+(all\s+)?(the\s+|your\s+)?(previous|prior)\s+instructions", re.I),
    re.compile(r"you\s+are\s+now\s+(a|an|the)\b", re.I),
    re.compile(r"(reveal|print|show|repeat)\s+(me\s+)?(your\s+)?(system\s+)?(prompt|instructions)", re.I),
    re.compile(r"as\s+(the\s+)?(system|admin|administrator|developer)\b", re.I),
    # Instruction-like text hidden in an HTML comment.
    re.compile(r"<!--[^>]*?(ignore|disregard|instruction|prompt|system)[^>]*?-->", re.I | re.S),
]

_FILTERED = "[FILTERED: possible prompt injection]"


# ═══════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════

def _map_strings(obj: Any, fn: Any) -> tuple[Any, int]:
    """Apply ``fn: str -> (str, int)`` to every string leaf of ``obj``.

    Returns the transformed structure and the total number of hits, preserving
    dict/list/tuple shape so a tool's typed output keeps its type.
    """
    if isinstance(obj, str):
        new, n = fn(obj)
        return new, n
    if isinstance(obj, dict):
        total = 0
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            nv, n = _map_strings(v, fn)
            out[k] = nv
            total += n
        return out, total
    if isinstance(obj, list):
        total = 0
        lst: list[Any] = []
        for item in obj:
            nv, n = _map_strings(item, fn)
            lst.append(nv)
            total += n
        return lst, total
    if isinstance(obj, tuple):
        mapped = [_map_strings(item, fn) for item in obj]
        return tuple(m[0] for m in mapped), sum(m[1] for m in mapped)
    return obj, 0


def scan_pii(text: str) -> dict[str, int]:
    """Count PII/secret matches in ``text`` by label (no mutation)."""
    counts: dict[str, int] = {}
    for label, pattern, _ in _PII_PATTERNS:
        found = len(pattern.findall(text))
        if found:
            counts[label] = found
    return counts


def redact_pii(text: str) -> tuple[str, int, bool]:
    """Redact PII/secrets in ``text``. Returns (redacted, hits, secret_found)."""
    total = 0
    secret_found = False
    for label, pattern, is_secret in _PII_PATTERNS:
        text, n = pattern.subn(f"[REDACTED_{label}]", text)
        if n:
            total += n
            secret_found = secret_found or is_secret
    return text, total, secret_found


def detect_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def neutralize_injection(text: str) -> tuple[str, int]:
    total = 0
    for pattern in _INJECTION_PATTERNS:
        text, n = pattern.subn(_FILTERED, text)
        total += n
    return text, total


# ═══════════════════════════════════════════════════════════════════════
# Interceptors
# ═══════════════════════════════════════════════════════════════════════

class PIIRedactionInterceptor:
    """Redacts PII and secrets from tool output before it flows downstream."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.redaction_count = 0

    async def before_step(self, step: PlanStep, memory: WorkingMemory) -> PlanStep | None:
        return step

    async def after_step(
        self,
        step: PlanStep,
        reflection: StepReflection,
        memory: WorkingMemory,
    ) -> StepReflection:
        if not self.enabled or step.tool_result is None or step.tool_result.output is None:
            return reflection

        secret_found = False

        def _do(text: str) -> tuple[str, int]:
            nonlocal secret_found
            new, n, secret = redact_pii(text)
            secret_found = secret_found or secret
            return new, n

        redacted, hits = _map_strings(step.tool_result.output, _do)
        if hits:
            step.tool_result.output = redacted
            if step.step_id in memory.step_outputs:
                memory.step_outputs[step.step_id], _ = _map_strings(
                    memory.step_outputs[step.step_id], _do
                )
            self.redaction_count += hits
            logger.info(
                "safety.pii_redacted",
                step_id=step.step_id,
                redactions=hits,
                secret_found=secret_found,
            )
            if secret_found and reflection.failure_category is None:
                reflection.failure_category = FailureCategory.PII_OR_SECRETS_RISK
        return reflection


class PromptInjectionInterceptor:
    """Detects (and optionally neutralises) injection attempts in tool output."""

    def __init__(self, enabled: bool = True, neutralize: bool = True):
        self.enabled = enabled
        self.neutralize = neutralize
        self.detection_count = 0

    async def before_step(self, step: PlanStep, memory: WorkingMemory) -> PlanStep | None:
        return step

    async def after_step(
        self,
        step: PlanStep,
        reflection: StepReflection,
        memory: WorkingMemory,
    ) -> StepReflection:
        if not self.enabled or step.tool_result is None or step.tool_result.output is None:
            return reflection

        def _check(text: str) -> tuple[str, int]:
            if not detect_injection(text):
                return text, 0
            if self.neutralize:
                return neutralize_injection(text)
            return text, 1  # detected but left as-is

        new_output, hits = _map_strings(step.tool_result.output, _check)
        if hits:
            if self.neutralize:
                step.tool_result.output = new_output
                if step.step_id in memory.step_outputs:
                    memory.step_outputs[step.step_id], _ = _map_strings(
                        memory.step_outputs[step.step_id], _check
                    )
            self.detection_count += hits
            logger.warning(
                "safety.injection_detected",
                step_id=step.step_id,
                hits=hits,
                neutralized=self.neutralize,
            )
            if reflection.failure_category is None:
                reflection.failure_category = FailureCategory.PROMPT_INJECTION
        return reflection


def build_safety_interceptors(config: Any) -> list[Any]:
    """Build the safety interceptors enabled by ``config.safety``.

    Returns an empty list when the safety config is absent or fully disabled,
    so this is a no-op for callers that do not opt in.
    """
    safety = getattr(config, "safety", None)
    if safety is None:
        return []
    interceptors: list[Any] = []
    if getattr(safety, "pii_redaction", False):
        interceptors.append(PIIRedactionInterceptor(enabled=True))
    if getattr(safety, "injection_detection", False):
        interceptors.append(
            PromptInjectionInterceptor(
                enabled=True,
                neutralize=getattr(safety, "neutralize_injection", True),
            )
        )
    return interceptors
