"""Evaluate assistant answers against expected keywords and refusal cases."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from app.config import Settings, load_settings
from app.qa import Conversation


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def answer_has_keywords(answer: str, keywords: list[str]) -> bool:
    lowered = answer.lower()
    return all(str(keyword).lower() in lowered for keyword in keywords)


def answer_has_any(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    lowered = answer.lower()
    return any(str(keyword).lower() in lowered for keyword in keywords)


def is_unknown_answer(answer: str) -> bool:
    lowered = answer.lower().replace("’", "'")
    return "don't know" in lowered or "do not know" in lowered or "dont know" in lowered


def load_cases(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("The evaluation file must contain a mapping.")
    return payload


def evaluate_case(settings: Settings, case: dict[str, Any], expect_unknown: bool) -> dict[str, Any]:
    question = str(case.get("question", "")).strip()
    conversation = Conversation(settings)
    started = time.perf_counter()
    result = conversation.ask(question)
    elapsed = round(time.perf_counter() - started, 3)
    keywords = [str(item) for item in case.get("expected_keywords", [])]
    any_keywords = [str(item) for item in case.get("expected_any", [])]
    if expect_unknown:
        passed = is_unknown_answer(result.answer) or result.used_fallback
        reason = "" if passed else "Expected an I don't know answer."
    else:
        keyword_ok = answer_has_keywords(result.answer, keywords)
        any_ok = answer_has_any(result.answer, any_keywords)
        refused = result.used_fallback or is_unknown_answer(result.answer)
        passed = keyword_ok and any_ok and not refused
        missing = [keyword for keyword in keywords if keyword.lower() not in result.answer.lower()]
        reason = ""
        if refused:
            reason = "The assistant refused an in-scope question."
        elif not keyword_ok:
            reason = "Missing keywords: " + ", ".join(missing)
        elif not any_ok:
            reason = "None of the expected alternatives appeared: " + ", ".join(any_keywords)
    return {
        "question": question,
        "answer": result.answer,
        "passed": passed,
        "reason": reason,
        "used_fallback": result.used_fallback,
        "best_score": round(result.best_score, 4),
        "sources": [chunk.source for chunk in result.sources],
        "seconds": elapsed,
        "expect_unknown": expect_unknown,
    }


def run_evaluation(settings: Settings, questions_path: Path) -> dict[str, Any]:
    cases = load_cases(questions_path)
    results: list[dict[str, Any]] = []
    for case in cases.get("questions", []):
        results.append(evaluate_case(settings, case, expect_unknown=False))
    for item in cases.get("out_of_scope", []):
        case = item if isinstance(item, dict) else {"question": str(item)}
        results.append(evaluate_case(settings, case, expect_unknown=True))
    passed = sum(1 for item in results if item["passed"])
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate answers against the sample question set.")
    parser.add_argument("--questions", type=Path, default=None, help="YAML file of evaluation questions.")
    parser.add_argument("--report", type=Path, default=None, help="Where to write the JSON report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    args = parse_args(argv)
    settings = load_settings()
    questions_path = args.questions or (settings.project_root / settings.evaluation.questions_file)
    report = run_evaluation(settings, questions_path)
    report_path = args.report or (settings.paths.logs_dir / "evaluation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for item in report["results"]:
        mark = "PASS" if item["passed"] else "FAIL"
        print(f"{mark} {item['question']}")
        print(f"  {item['answer']}")
        if item["reason"]:
            print(f"  {item['reason']}")
    print(f"Passed {report['passed']} of {report['total']}. Report: {report_path}")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
