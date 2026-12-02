#!/usr/bin/env python3
"""Generate 2-3 sentence listing summaries from MLS CSV and Week 6 JSONL signals.

Run from repo root: python3 scripts/generate_summaries.py --csv ... --signals ...
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from listing_summarizer import ListingSummarizer


def index_signals(path: str | None) -> tuple[dict, int]:
    if not path:
        return {}, 0
    results = {}
    duplicates = 0
    with open(path, encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            key = str(obj.get('listing_id', '')).strip()
            if not key:
                raise ValueError(f'Missing listing_id at {path}:{line_number}')
            if key in results:
                duplicates += 1
                continue
            results[key] = obj
    return results, duplicates


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', default='data/processed/listing_sample_10k.csv')
    ap.add_argument('--signals', help='Week 6 listing_signals_full_v2.jsonl (optional)')
    ap.add_argument('--taxonomy', default='data/processed/taxonomy.json',
                    help='Optional taxonomy for on-the-fly Week 6 extraction if --signals omitted')
    ap.add_argument('--output', default='data/processed/listing_summaries.jsonl')
    ap.add_argument('--sentences', type=int, choices=(2, 3), default=3)
    ap.add_argument('--report', default='reports/week8_summary_generation.json')
    ap.add_argument('--limit', type=int, default=0, help='0 means all rows')
    args = ap.parse_args(argv)
    lookup, duplicates = index_signals(args.signals)
    extractor = None
    if not args.signals and Path(args.taxonomy).exists():
        try:
            from signal_extractor import SignalExtractor
        except ImportError:
            print('NOTE: signal_extractor.py not found. Summaries will omit unverified features.', file=sys.stderr)
        else:
            extractor = SignalExtractor(args.taxonomy, entity_extractor=None)
    if args.signals and duplicates:
        print(f'WARNING: {duplicates} duplicate signal IDs; keeping first.', file=sys.stderr)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = ListingSummarizer()
    counters = Counter()
    with open(args.csv, newline='', encoding='utf-8-sig') as input_file, \
         output.open('w', encoding='utf-8') as out:
        reader = csv.DictReader(input_file)
        required = {'L_ListingID', 'remarks'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Input CSV requires {sorted(required)}, found {reader.fieldnames}')
        for record in reader:
            if args.limit and counters['processed'] >= args.limit:
                break
            ident = str(record['L_ListingID']).strip()
            if not ident:
                counters['missing_id'] += 1
                continue
            signals = lookup.get(ident)
            if signals is None and extractor is not None:
                signals = extractor.extract_signals(record)
            if signals is None:
                signals = {}
                counters['missing_signal_record'] += 1
            result = summary.summarize_listing(record, signals, args.sentences)
            out.write(json.dumps(result, ensure_ascii=False) + '\n')
            counters['processed'] += 1
            counters['complete'] += bool(result['complete'])
            counters['missing_2_features'] += 'top_two_features' in result['missing_fields']
    report = {'output': str(output), 'counts': dict(counters),
              'complete_fraction': round(counters['complete'] / counters['processed'], 4) if counters['processed'] else None,
              'input_csv': args.csv, 'signals_file': args.signals,
              'note': 'Completeness checks presence only, not factual correctness or ROUGE quality.'}
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
