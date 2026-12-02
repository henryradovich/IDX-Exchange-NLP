#!/usr/bin/env python3
"""Check a user query before SQL, and optionally verify a saved CSV result set."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answerability_checker import AnswerabilityChecker


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('query')
    ap.add_argument('--schema', default='data/schema.json')
    ap.add_argument('--taxonomy', default='data/processed/taxonomy.json')
    ap.add_argument('--results-csv', default=None, help='Optional saved SQL output; does not execute SQL')
    args = ap.parse_args(argv)
    from query_parser import QueryParser, SchemaValidator
    taxonomy = json.loads(Path(args.taxonomy).read_text(encoding='utf-8')) if Path(args.taxonomy).exists() else {}
    parser = QueryParser(taxonomy_path=args.taxonomy, schema_path=args.schema)
    checker = AnswerabilityChecker(taxonomy, SchemaValidator(schema_path=args.schema), parser)
    result = checker.check_pre_query_detailed(args.query)
    if result['answerable'] and args.results_csv:
        with open(args.results_csv, newline='', encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
        result['post_query'] = checker.check_post_query_detailed(args.query, rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['answerable'] and result.get('post_query', {}).get('answerable', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
