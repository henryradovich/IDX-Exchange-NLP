#!/usr/bin/env python3
"""Inspect Week 9 screening output and prepare independently reviewed real-data evaluation.

Usage from repository root:
  python scripts/evaluate_real_compliance.py audit \
    --screening data/processed/week9_compliance_10k.jsonl \
    --report reports/week9_real_screening.json \
    --flagged-csv reports/week9_flagged_listings.csv

  python scripts/evaluate_real_compliance.py prepare \
    --screening data/processed/week9_compliance_10k.jsonl \
    --listings data/processed/listing_sample_10k.csv \
    --unflagged-sample 300 \
    --output data/evaluation/fair_housing_real_review.csv \
    --manifest reports/week9_review_manifest.json

  # Manually set reviewed=true and gold_actionable=true/false in the CSV.
  python scripts/evaluate_real_compliance.py export-gold \
    --reviewed-csv data/evaluation/fair_housing_real_review.csv \
    --output data/evaluation/fair_housing_real_gold.jsonl

  python scripts/evaluate_compliance.py \
    --gold data/evaluation/fair_housing_real_gold.jsonl \
    --report reports/week9_real_labeled_metrics.json

Important: screening flag status is NEVER a gold label. Reviewers decide whether
advertising needs an actionable error/warning flag based on actual remark text.
The original evaluate_compliance.py measures P/R/F1 on the labeled sample only.
Oversampling flagged listings changes the sample composition, so do not
represent unweighted sample recall as a complete 10k population-level recall.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

STATUS = ('no_actionable_flags', 'review_required', 'blocked')
FIELDS = ['listing_id', 'remarks', 'reviewed', 'gold_actionable',
          'gold_category', 'review_notes']


def rows_jsonl(path):
    with path.open(encoding='utf-8') as fh:
        for i, line in enumerate(fh, 1):
            if line.strip():
                try:
                    item = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{i}: invalid JSON') from exc
                if not isinstance(item, dict):
                    raise ValueError(f'{path}:{i}: expected object')
                yield item


def load_screening(path):
    rows = {}
    for row in rows_jsonl(path):
        lid = str(row.get('listing_id', '')).strip()
        if not lid or lid in rows:
            raise ValueError(f'Empty or duplicate listing_id in screening file: {lid!r}')
        if row.get('status') not in STATUS:
            raise ValueError(f'Unexpected status for {lid}: {row.get("status")!r}')
        if not isinstance(row.get('violations'), list):
            raise ValueError(f'No violations list for {lid}')
        rows[lid] = row
    return rows


def write_json(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(item, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def audit(args):
    screened = load_screening(args.screening)
    statuses = Counter(row['status'] for row in screened.values())
    by_rule = Counter()
    by_rule_listings = Counter()
    by_severity = Counter()
    by_category = Counter()
    counts_mismatch = 0
    actionable = []
    for lid, row in screened.items():
        findings = row['violations']
        counted = Counter(f['severity'] for f in findings)
        if any(int(row.get('counts', {}).get(s, 0)) != counted[s]
               for s in ('error', 'warning', 'info')):
            counts_mismatch += 1
        seen_rules = set()
        for f in findings:
            rule = str(f.get('rule_id') or f.get('pattern') or '(missing rule)')
            by_rule[rule] += 1
            seen_rules.add(rule)
            by_severity[str(f.get('severity', '?'))] += 1
            by_category[str(f.get('category', '?'))] += 1
        by_rule_listings.update(seen_rules)
        if row['status'] != 'no_actionable_flags':
            for f in findings:
                if f.get('severity') in ('error', 'warning'):
                    actionable.append({
                        'listing_id': lid, 'status': row['status'],
                        'severity': f.get('severity', ''),
                        'category': f.get('category', ''),
                        'rule_id': f.get('rule_id', ''),
                        'matched_text': f.get('matched_text', ''),
                        'start': f.get('start', ''), 'end': f.get('end', ''),
                    })
    total = len(screened)
    report = {
        'source': str(args.screening), 'listings_screened': total,
        'unique_listing_ids': total,
        'by_status': {s: statuses[s] for s in STATUS},
        'by_status_pct': {s: round(100 * statuses[s] / total, 4) if total else 0
                          for s in STATUS},
        'actionable_listings': statuses['review_required'] + statuses['blocked'],
        'actionable_listings_pct': round(
            100*(statuses['review_required']+statuses['blocked'])/total, 4) if total else 0,
        'individual_findings': sum(by_severity.values()),
        'by_finding_severity': dict(sorted(by_severity.items())),
        'by_finding_category': dict(sorted(by_category.items())),
        'by_rule_findings': dict(sorted(by_rule.items())),
        'by_rule_listings': dict(sorted(by_rule_listings.items())),
        'count_inconsistencies': counts_mismatch,
        'real_data_precision': None, 'real_data_recall': None, 'real_data_f1': None,
        'accuracy_status': 'NOT MEASURABLE: independent human-review labels absent',
        'methodology': [
            'These are descriptive screening counts, NOT true/false positives and negatives.',
            'A no_actionable_flags status does not establish compliance.',
            'Severity warnings (e.g. 55+) are contextual review requests, not legal rulings.',
            'To estimate real-data accuracy, review original remarks, including unflagged listings.',
        ],
    }
    write_json(args.report, report)
    if args.flagged_csv:
        args.flagged_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.flagged_csv.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                'listing_id','status','severity','category','rule_id','matched_text','start','end'])
            writer.writeheader()
            writer.writerows(actionable)
    print(json.dumps(report, indent=2))


def read_listings(path, selected_ids, id_field, text_field):
    found = {}
    conflicting = []
    if path.suffix.lower() == '.csv':
        with path.open(newline='', encoding='utf-8-sig') as fh:
            reader = csv.DictReader(fh)
            if id_field not in (reader.fieldnames or []) or text_field not in (reader.fieldnames or []):
                raise ValueError(f'CSV needs columns {id_field!r} and {text_field!r}; found {reader.fieldnames!r}')
            for row in reader:
                lid = str(row.get(id_field, '')).strip()
                if lid not in selected_ids:
                    continue
                remarks = row.get(text_field)
                if not isinstance(remarks, str) or not remarks.strip() or remarks.strip().lower() in ('nan','null','none'):
                    continue
                if lid in found and found[lid] != remarks:
                    conflicting.append(lid)
                else:
                    found[lid] = remarks
    elif path.suffix.lower() == '.jsonl':
        for row in rows_jsonl(path):
            lid = str(row.get(id_field, '')).strip()
            if lid not in selected_ids:
                continue
            remarks = row.get(text_field)
            if not isinstance(remarks, str) or not remarks.strip():
                continue
            if lid in found and found[lid] != remarks:
                conflicting.append(lid)
            else:
                found[lid] = remarks
    else:
        raise ValueError('--listings must be a CSV or JSONL file')
    if conflicting:
        raise ValueError(f'Conflicting source remarks for {len(set(conflicting))} listing IDs; '
                         f'choose an authoritative record. Examples: {sorted(set(conflicting))[:5]}')
    return found


def prepare(args):
    screened = load_screening(args.screening)
    flagged = [lid for lid, row in screened.items() if row['status'] != 'no_actionable_flags']
    unflagged = [lid for lid, row in screened.items() if row['status'] == 'no_actionable_flags']
    rng = random.Random(args.seed)
    negatives = rng.sample(unflagged, min(args.unflagged_sample, len(unflagged)))
    selected = set(flagged + negatives)
    descriptions = read_listings(args.listings, selected, args.id_field, args.text_field)
    # Shuffle into random order without revealing prediction status to reviewers.
    ordered = sorted(descriptions)
    rng.shuffle(ordered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for lid in ordered:
            writer.writerow({'listing_id': lid, 'remarks': descriptions[lid],
                             'reviewed': 'false', 'gold_actionable': '',
                             'gold_category': '', 'review_notes': ''})
    manifest = {
        'total_screened': len(screened), 'flagged_selected': len(flagged),
        'unflagged_selected': len(negatives), 'seed': args.seed,
        'review_rows_with_remarks': len(ordered),
        'missing_source_remarks': sorted(selected - set(descriptions)),
        'sampled_flagged_present': sum(x in descriptions for x in flagged),
        'sampled_unflagged_present': sum(x in descriptions for x in negatives),
        'predicted_status_by_id': {lid: screened[lid]['status'] for lid in ordered},
        'sampling_note': 'This is a stratified sample deliberately overrepresenting flagged listings. '
                         'Metrics from the original evaluator describe this labeled sample only, '
                         'not population-level recall for all 10k listings.',
    }
    write_json(args.manifest, manifest)
    print(json.dumps({k:v for k,v in manifest.items()
                      if k not in ('predicted_status_by_id', 'missing_source_remarks')}, indent=2))
    print('Review template:', args.output, 'Manifest:', args.manifest)
    if manifest['missing_source_remarks']:
        print(f'WARNING: {len(manifest["missing_source_remarks"])} selected IDs missing source remarks. '
              'Use the original 10k CSV, not an unrelated subset.')


def export_gold(args):
    approved = []
    ignored = 0
    with args.reviewed_csv.open(newline='', encoding='utf-8-sig') as fh:
        for n, row in enumerate(csv.DictReader(fh), 2):
            reviewed = str(row.get('reviewed','')).strip().lower()
            if reviewed not in ('true','1','yes','y'):
                ignored += 1
                continue
            v = str(row.get('gold_actionable','')).strip().lower()
            if v not in ('true','false','1','0','yes','no','y','n'):
                raise ValueError(f'CSV row {n}: reviewed=true but gold_actionable must be true/false')
            text = row.get('remarks', '')
            if not text.strip():
                raise ValueError(f'CSV row {n}: missing original remarks')
            approved.append({'id':row['listing_id'], 'text':text,
                             'violation':v in ('true','1','yes','y'),
                             'category':row.get('gold_category','') or 'real_mls',
                             'review_notes':row.get('review_notes','')})
    if not approved:
        raise ValueError('No completed reviews. Fill reviewed=true and gold_actionable for actual human-reviewed listings.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w',encoding='utf-8') as fh:
        for record in approved:
            fh.write(json.dumps(record, ensure_ascii=False)+'\n')
    print(f'Exported {len(approved)} independently reviewed records to {args.output}; '
          f'skipped {ignored} unreviewed')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('audit', help='Describe status distribution on screening predictions (no P/R/F1)')
    a.add_argument('--screening', type=Path, required=True)
    a.add_argument('--report', type=Path, default=Path('reports/week9_real_screening.json'))
    a.add_argument('--flagged-csv', type=Path, default=Path('reports/week9_flagged_listings.csv'))
    a.set_defaults(func=audit)
    b = sub.add_parser('prepare', help='Create blind review template with original MLS remarks')
    b.add_argument('--screening', type=Path, required=True)
    b.add_argument('--listings', type=Path, required=True)
    b.add_argument('--id-field', default='L_ListingID')
    b.add_argument('--text-field', default='remarks')
    b.add_argument('--unflagged-sample', type=int, default=300)
    b.add_argument('--seed', type=int, default=42)
    b.add_argument('--output', type=Path, default=Path('data/evaluation/fair_housing_real_review.csv'))
    b.add_argument('--manifest', type=Path, default=Path('reports/week9_review_manifest.json'))
    b.set_defaults(func=prepare)
    c = sub.add_parser('export-gold', help='Export only independently reviewed rows in evaluator-compatible JSONL')
    c.add_argument('--reviewed-csv', type=Path, required=True)
    c.add_argument('--output', type=Path, default=Path('data/evaluation/fair_housing_real_gold.jsonl'))
    c.set_defaults(func=export_gold)
    args = p.parse_args()
    if getattr(args, 'unflagged_sample', 0) < 0:
        p.error('--unflagged-sample must be nonnegative')
    args.func(args)


if __name__ == '__main__':
    main()
