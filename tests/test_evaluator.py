"""Tests for the deterministic groundedness evaluator."""

import json
from pathlib import Path

import pytest

from evaluator import (
    ClaimVerdict,
    OverallVerdict,
    evaluate_groundedness,
)


_DEMO_EXPECTATIONS = (
    (
        OverallVerdict.SUPPORTED,
        1.0,
        [
            ClaimVerdict.SUPPORTED,
            ClaimVerdict.SUPPORTED,
            ClaimVerdict.SUPPORTED,
        ],
    ),
    (
        OverallVerdict.UNSUPPORTED,
        0.0,
        [
            ClaimVerdict.UNSUPPORTED,
            ClaimVerdict.UNSUPPORTED,
            ClaimVerdict.UNSUPPORTED,
        ],
    ),
    (
        OverallVerdict.PARTIALLY_SUPPORTED,
        1 / 3,
        [
            ClaimVerdict.SUPPORTED,
            ClaimVerdict.CONTRADICTED,
            ClaimVerdict.UNSUPPORTED,
        ],
    ),
)


def test_demo_cases_have_expected_end_to_end_results() -> None:
    """Evaluate every bundled demo without relying on its reference wording."""
    examples_path = Path(__file__).parents[1] / "examples.json"
    cases = json.loads(examples_path.read_text(encoding="utf-8"))

    assert len(cases) == len(_DEMO_EXPECTATIONS)
    for case, (verdict, score, claim_verdicts) in zip(
        cases, _DEMO_EXPECTATIONS, strict=True
    ):
        report = evaluate_groundedness(case["reference"], case["answer"])
        assert report.overall_verdict is verdict
        assert report.groundedness_score == pytest.approx(score)
        assert [claim.verdict for claim in report.claims] == claim_verdicts


def test_fully_supported_answer_has_full_score() -> None:
    reference = (
        "The Meridian vault retains archived reports for 21 days. "
        "Vault administrators can restore a report during that period."
    )
    answer = (
        "Archived reports remain in the Meridian vault for 21 days. "
        "Vault administrators may restore reports during that period."
    )

    report = evaluate_groundedness(reference, answer)

    assert report.overall_verdict is OverallVerdict.SUPPORTED
    assert report.groundedness_score == 1.0
    assert all(claim.verdict is ClaimVerdict.SUPPORTED for claim in report.claims)


def test_completely_unsupported_answer_has_zero_score() -> None:
    reference = "The Bristle analytics workspace stores event records for 45 days."
    answer = (
        "Customers receive a complimentary design review every quarter. "
        "Invoices can be paid with collectible tokens."
    )

    report = evaluate_groundedness(reference, answer)

    assert report.overall_verdict is OverallVerdict.UNSUPPORTED
    assert report.groundedness_score == 0.0
    assert report.unsupported_count == report.total_claims
    assert all(claim.verdict is ClaimVerdict.UNSUPPORTED for claim in report.claims)


def test_mixed_supported_and_unsupported_claims_have_fractional_score() -> None:
    reference = "The Redwood console retains audit events for 60 days."
    answer = (
        "The Redwood console retains audit events for 60 days. "
        "The console includes a built-in payroll calculator."
    )

    report = evaluate_groundedness(reference, answer)

    assert report.overall_verdict is OverallVerdict.PARTIALLY_SUPPORTED
    assert report.groundedness_score == pytest.approx(0.5)
    assert [claim.verdict for claim in report.claims] == [
        ClaimVerdict.SUPPORTED,
        ClaimVerdict.UNSUPPORTED,
    ]


def test_conflicting_numeric_value_is_contradicted() -> None:
    reference = "The Copperline storage add-on costs $18 per workspace each month."
    answer = "The Copperline storage add-on costs $28 per workspace each month."

    report = evaluate_groundedness(reference, answer)

    assert report.total_claims == 1
    assert report.claims[0].verdict is ClaimVerdict.CONTRADICTED


def test_affirmative_claim_conflicts_with_negated_reference_rule() -> None:
    reference = (
        "The Summit export policy prohibits copying audit archives to personal devices."
    )
    answer = "The Summit export policy allows copying audit archives to personal devices."

    report = evaluate_groundedness(reference, answer)

    assert report.total_claims == 1
    assert report.claims[0].verdict is ClaimVerdict.CONTRADICTED


@pytest.mark.parametrize(
    ("reference", "answer"),
    [
        ("", ""),
        ("A reference with details.", ""),
        ("  \t\n", " \n "),
    ],
)
def test_empty_and_whitespace_inputs_have_no_claims(
    reference: str, answer: str
) -> None:
    report = evaluate_groundedness(reference, answer)

    assert report.overall_verdict is OverallVerdict.NO_CLAIMS
    assert report.groundedness_score == 0.0
    assert report.total_claims == 0


@pytest.mark.parametrize(
    ("reference", "answer"),
    [
        (None, "A valid answer."),
        ("A valid reference.", 42),
        ([], "A valid answer."),
    ],
)
def test_non_string_inputs_raise_type_error(reference: object, answer: object) -> None:
    with pytest.raises(TypeError):
        evaluate_groundedness(reference, answer)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "answer",
    [
        "Thank you!",
        "Sure, happy to help.",
        "Here is the summary.",
        "Hope this helps.",
    ],
)
def test_unrelated_reference_and_conversational_filler_have_no_claims(
    answer: str,
) -> None:
    report = evaluate_groundedness(
        "The Juniper portal supports SAML single sign-on for team accounts.",
        answer,
    )

    assert report.overall_verdict is OverallVerdict.NO_CLAIMS
    assert report.groundedness_score == 0.0
    assert report.total_claims == 0


def test_plural_verb_and_word_order_paraphrase_is_supported() -> None:
    reference = "A workspace owner can archive projects after 30 days of inactivity."
    answer = "Workspace owners may archive a project after 30 inactive days."

    report = evaluate_groundedness(reference, answer)

    assert report.total_claims == 1
    assert report.claims[0].verdict is ClaimVerdict.SUPPORTED


def test_high_keyword_overlap_with_wrong_tier_is_not_supported() -> None:
    reference = (
        "The Silver tier provides priority support to teams with at least 20 seats."
    )
    answer = "The Gold tier provides priority support to teams with at least 20 seats."

    report = evaluate_groundedness(reference, answer)

    assert report.total_claims == 1
    assert report.claims[0].verdict is ClaimVerdict.UNSUPPORTED
    assert report.claims[0].verdict is not ClaimVerdict.SUPPORTED
