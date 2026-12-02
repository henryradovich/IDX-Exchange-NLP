#!/usr/bin/env python3
"""Evaluate rule-screening against independently adjudicated binary review labels.

Gold records have `text`, `violation` (boolean), and optional `id` and `category`.
`violation=true` means a reviewer expects an actionable error/warning flag.
The fixture suite bundled with this project is synthetic and development-oriented.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from compliance_checker import ComplianceChecker


def evaluate(records, checker=None):
    checker = checker or ComplianceChecker()
    tp = fp = tn = fn = 0
    errors = []
    by_category = defaultdict(lambda: Counter())
    cases = 0
    for n, record in enumerate(records, 1):
        if "text" not in record or "violation" not in record or not isinstance(record["violation"], bool):
            raise ValueError(f"Record {n} requires string text and boolean violation")
        if not isinstance(record["text"], str):
            raise ValueError(f"Record {n}: text must be string")
        predicted = checker.check_listing(record["text"])["status"] != "no_actionable_flags"
        actual = record["violation"]
        category = record.get("category", "unknown")
        outcome = ("tp" if predicted else "fn") if actual else ("fp" if predicted else "tn")
        by_category[category][outcome] += 1
        if outcome == "tp": tp += 1
        elif outcome == "fp": fp += 1
        elif outcome == "tn": tn += 1
        else: fn += 1
        if outcome in ("fp", "fn"):
            errors.append({"id": record.get("id", n), "category": category, "outcome": outcome, "text": record["text"], "flags": checker.check_listing(record["text"])["violations"]})
        cases += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "evaluated": cases, "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "target_recall_100pct_met": bool(tp + fn) and fn == 0,
        "target_precision_above_80pct_met": precision > 0.80,
        "by_gold_category": {key: dict(value) for key, value in sorted(by_category.items())},
        "limitations": [
            "This is rule-trigger agreement with labeled examples, NOT a determination that any ad violates the law.",
            "Bundled cases are synthetic, and rule coverage may not generalize to real MLS remarks.",
            "A human reviewer must adjudicate ambiguous contexts and applicable state/local rules.",
        ],
    }, errors


def main():
    p = argparse.ArgumentParser(description="Evaluate compliance screening precision and recall")
    p.add_argument("--gold", type=Path, default=Path("data/evaluation/fair_housing_cases.jsonl"))
    p.add_argument("--report", type=Path, default=Path("reports/week9_compliance_metrics.json"))
    p.add_argument("--errors", type=Path, default=Path("reports/week9_compliance_errors.jsonl"))
    args = p.parse_args()
    with args.gold.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    result, errors = evaluate(records)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.errors.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with args.errors.open("w", encoding="utf-8") as fh:
        for record in errors:
            fh.write(json.dumps(record) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Misclassified cases: {len(errors)}; details: {args.errors}")


if __name__ == "__main__":
    main()
