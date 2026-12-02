#!/usr/bin/env python3
"""Example listing moderation gate. Does NOT publish listings automatically."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from compliance_checker import ComplianceChecker


def submit_listing(listing: dict, checker=None) -> dict:
    checker = checker or ComplianceChecker()
    listing_id = listing.get("L_ListingID", listing.get("listing_id"))
    remarks = listing.get("L_Remarks", listing.get("remarks"))
    if not isinstance(remarks, str) or not remarks.strip():
        return {
            "listing_id": listing_id, "workflow_status": "needs_review",
            "can_publish_automatically": False,
            "reason": "Missing listing remarks; human screening required.",
            "screening": None,
        }
    screening = checker.check_listing(remarks)
    mapping = {"blocked": "revision_required", "review_required": "needs_review", "no_actionable_flags": "ready_for_human_approval"}
    return {
        "listing_id": listing_id,
        "workflow_status": mapping[screening["status"]],
        "can_publish_automatically": False,
        "screening": screening,
    }


def main():
    p = argparse.ArgumentParser(description="Example listing-submission screening gate")
    p.add_argument("--input", type=Path, required=True, help="JSON object containing L_ListingID and L_Remarks")
    p.add_argument("--output", type=Path, help="Optional output JSON file")
    args = p.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        p.error("Input must contain one JSON listing object")
    result = submit_listing(data)
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
