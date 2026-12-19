"""Command-line interface for GroundCheck."""

import argparse
import json
from pathlib import Path
import sys

import evaluator
from evaluator import EvaluationReport


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate how well an answer is grounded in a reference."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="evaluate the three bundled example cases",
    )
    mode.add_argument(
        "--reference",
        type=Path,
        help="path to a UTF-8 reference text file",
    )
    parser.add_argument(
        "--answer",
        type=Path,
        help="path to a UTF-8 answer text file (required with --reference)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print formatted JSON instead of a text report",
    )
    return parser


def evaluate_groundedness(reference: str, answer: str) -> EvaluationReport:
    """Call the groundedness evaluator without adding evaluation logic here."""
    function = getattr(evaluator, "evaluate_groundedness", None)
    if not callable(function):
        raise RuntimeError(
            "evaluator.evaluate_groundedness is not available in evaluator.py"
        )
    return function(reference, answer)


def _verdict_value(verdict: object) -> str:
    """Return a readable value for either a string or enum verdict."""
    value = getattr(verdict, "value", verdict)
    return str(value)


def format_report(report: EvaluationReport, title: str | None = None) -> str:
    """Format one evaluation report as readable plain text."""
    lines: list[str] = []
    if title:
        lines.extend((title, "=" * len(title)))

    lines.extend(
        (
            f"Overall verdict: {_verdict_value(report.overall_verdict)}",
            f"Groundedness score: {report.groundedness_score:.1%}",
            (
                f"Claims: {report.total_claims} "
                f"(supported: {report.supported_count}, "
                f"unsupported: {report.unsupported_count}, "
                f"contradicted: {report.contradicted_count})"
            ),
        )
    )

    for index, claim_result in enumerate(report.claims, start=1):
        lines.append(
            f"\n{index}. [{_verdict_value(claim_result.verdict)}] "
            f"{claim_result.claim}"
        )
        lines.append(f"   Evidence: {claim_result.evidence or 'None'}")
        lines.append(f"   Explanation: {claim_result.explanation}")
    return "\n".join(lines)


def _load_demo_cases() -> list[dict[str, str]]:
    """Load bundled demo cases from beside this module."""
    examples_path = Path(__file__).parent / "examples.json"
    with examples_path.open(encoding="utf-8") as examples_file:
        cases = json.load(examples_file)
    if not isinstance(cases, list):
        raise ValueError("examples.json must contain a JSON array")
    return cases


def _read_text_file(path: Path) -> str:
    """Read a UTF-8 text file."""
    return path.read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the GroundCheck command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.demo and args.answer is not None:
        parser.error("--answer can only be used with --reference")
    if args.reference is not None and args.answer is None:
        parser.error("--answer is required with --reference")

    if args.demo:
        try:
            cases = _load_demo_cases()
        except FileNotFoundError as error:
            print(f"Error: demo examples file not found: {error.filename}", file=sys.stderr)
            return 1
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            print(f"Error: could not load demo examples: {error}", file=sys.stderr)
            return 1

        reports: list[tuple[str, EvaluationReport]] = []
        try:
            for case in cases:
                report = evaluate_groundedness(case["reference"], case["answer"])
                reports.append((case["name"], report))
        except (KeyError, RuntimeError) as error:
            print(f"Error: could not evaluate demo case: {error}", file=sys.stderr)
            return 1

        if args.json:
            output = [
                {"name": name, **report.to_dict()} for name, report in reports
            ]
            print(json.dumps(output, indent=2, ensure_ascii=False))
        else:
            print(
                "\n\n".join(
                    format_report(report, title=name)
                    for name, report in reports
                )
            )
        return 0

    try:
        reference = _read_text_file(args.reference)
        answer = _read_text_file(args.answer)
    except FileNotFoundError as error:
        missing_path = error.filename or "input file"
        print(f"Error: file not found: {missing_path}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError) as error:
        print(f"Error: could not read input file: {error}", file=sys.stderr)
        return 1

    try:
        report = evaluate_groundedness(reference, answer)
    except RuntimeError as error:
        print(f"Error: could not evaluate input: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
