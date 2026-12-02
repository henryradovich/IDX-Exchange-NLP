#!/usr/bin/env python3
"""Screen a single listing or a CSV/JSONL collection using ComplianceChecker."""
import argparse
import csv
import json
from pathlib import Path
from compliance_checker import ComplianceChecker


def check_file(path: Path, checker: ComplianceChecker, text_field: str, id_field: str):
    with path.open(encoding="utf-8", newline="") as fh:
        if path.suffix.lower() == ".csv":
            records = csv.DictReader(fh)
            for row in records:
                yield row
        elif path.suffix.lower() == ".jsonl":
            for lineno, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON at {path}:{lineno}") from exc
        else:
            raise ValueError("Input must be a .csv or .jsonl file")


def main():
    p = argparse.ArgumentParser(description="Screen real-estate listing descriptions for potential Fair Housing Act advertising risks")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="One listing description")
    mode.add_argument("--input", type=Path, help="CSV or JSONL of listing records")
    p.add_argument("--output", type=Path, help="Write batch results to JSONL (required with --input)")
    p.add_argument("--text-field", default="L_Remarks")
    p.add_argument("--id-field", default="L_ListingID")
    args = p.parse_args()
    checker = ComplianceChecker()
    if args.text is not None:
        print(json.dumps(checker.check_listing(args.text), indent=2))
        return
    if args.output is None:
        p.error("--output is required when using --input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"blocked": 0, "review_required": 0, "no_actionable_flags": 0}
    total = 0
    with args.output.open("w", encoding="utf-8") as dest:
        for record in check_file(args.input, checker, args.text_field, args.id_field):
            if args.text_field not in record:
                raise KeyError(f"Column {args.text_field!r} not found; use --text-field to specify remarks column")
            text = record.get(args.text_field)
            if isinstance(text, str) and text.strip().lower() in ("nan", "none", "null"):
                text = ""
            result = checker.check_listing(text)
            counts[result["status"]] += 1
            total += 1
            dest.write(json.dumps({"listing_id": record.get(args.id_field, record.get("listing_id")), **result}, ensure_ascii=False) + "\n")
    print(json.dumps({"processed": total, "by_status": counts, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
