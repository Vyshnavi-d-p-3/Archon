"""Tests for the strengthened answer-correctness + grounding metric."""

from __future__ import annotations

from evaluation.benchmarks.tasks import (
    BenchmarkTask,
    Difficulty,
    ExpectedStep,
    TaskCategory,
)
from evaluation.metrics import GROUNDING_FLOOR, evaluate_answer


def _task(**kw) -> BenchmarkTask:
    base = dict(
        task_id="t",
        description="d",
        category=TaskCategory.CALCULATION,
        difficulty=Difficulty.EASY,
        expected_steps=[ExpectedStep(tool="calculator", description="c")],
        success_criteria="s",
    )
    base.update(kw)
    return BenchmarkTask(**base)


EVIDENCE = "Tokyo population is about 14000000. The density is high in Tokyo."


def test_all_keywords_required_not_fraction():
    task = _task(expected_final_answer_contains=["Tokyo", "density"])
    partial = evaluate_answer("Tokyo is large.", task, EVIDENCE)
    assert partial.keyword_fraction == 0.5
    assert partial.keywords_all_present is False
    assert partial.correct is False

    full = evaluate_answer("Tokyo has high density.", task, EVIDENCE)
    assert full.keywords_all_present is True


def test_forbidden_keyword_flags_wrong_answer():
    task = _task(
        expected_final_answer_contains=["density"],
        forbidden_final_answer_contains=["New York is denser"],
    )
    ev = evaluate_answer("The density shows New York is denser.", task, EVIDENCE)
    assert ev.forbidden_present is True
    assert ev.correct is False


def test_numeric_tolerance():
    task = _task(expected_numeric_answer=11.36, numeric_tolerance=0.1)
    good = evaluate_answer("The result is 11.3 approximately.", task, "sqrt gives 11.3")
    assert good.numeric_correct is True

    bad = evaluate_answer("The result is 50.", task, "calc 50")
    assert bad.numeric_correct is False
    assert bad.correct is False

    na = evaluate_answer("no number task", _task(), "")
    assert na.numeric_correct is None


def test_grounding_rewards_evidence_backed_answers():
    task = _task(expected_final_answer_contains=["Tokyo"])
    grounded = evaluate_answer("Tokyo has about 14000000 people.", task, EVIDENCE)
    assert grounded.grounding_score >= GROUNDING_FLOOR
    assert grounded.grounding_ok is True

    # Confident but fabricated: salient tokens absent from the evidence.
    fabricated = evaluate_answer(
        "Tokyo was founded by Napoleon in 1492 with 99 provinces.", task, EVIDENCE
    )
    assert fabricated.grounding_score < GROUNDING_FLOOR
    assert fabricated.correct is False


def test_no_salient_tokens_or_no_evidence_is_not_penalised():
    task = _task()
    # No evidence to check against.
    assert evaluate_answer("Tokyo and Paris.", task, "").grounding_ok is True
    # No salient tokens in the answer.
    assert evaluate_answer("it is done.", task, EVIDENCE).grounding_ok is True
