#!/usr/bin/env python3
"""Check local Week 10 assets and saved-index / CSV ID alignment without loading a model."""
import csv
import json
import os
from pathlib import Path
import sys

root = Path(os.environ.get('NLP_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
paths = {
    'taxonomy': Path(os.environ.get('NLP_TAXONOMY_PATH', root/'data/processed/taxonomy.json')),
    'schema': Path(os.environ.get('NLP_SCHEMA_PATH', root/'data/schema.json')),
    'listings': Path(os.environ.get('NLP_LISTINGS_CSV', root/'data/processed/listing_sample_10k.csv')),
    'intent': Path(os.environ.get('NLP_INTENT_MODEL', root/'data/models/intent_classifier.joblib')),
    'index': Path(os.environ.get('NLP_FAISS_INDEX', root/'data/processed/search_index')),
}
for name, path in paths.items():
    if not path.is_absolute():
        path = root/path
    paths[name] = path

missing = []
for name, p in paths.items():
    ok = p.is_dir() if name == 'index' else p.is_file()
    print(f'{name:10s} {"OK" if ok else "MISSING"} {p}')
    if not ok: missing.append(name)

scripts = ['query_parser', 'entity_extractor', 'signal_extractor', 'semantic_search',
           'query_intent_classifier', 'listing_summarizer', 'answerability_checker', 'compliance_checker']
for name in scripts:
    if not (root/'scripts'/f'{name}.py').exists():
        print(f'MISSING scripts/{name}.py')
        missing.append(name)

if paths['listings'].exists() and (paths['index']/'listings.json').exists():
    with paths['listings'].open(encoding='utf-8-sig', newline='') as f:
        csv_ids = {str(r.get('L_ListingID') or r.get('listing_id')) for r in csv.DictReader(f)
                   if r.get('L_ListingID') or r.get('listing_id')}
    with (paths['index']/'listings.json').open(encoding='utf-8') as f:
        contents=json.load(f)
    index_ids = [str(r.get('id')) for r in contents.get('listings', [])]
    aligned = len(index_ids) == len(csv_ids) and set(index_ids) == csv_ids
    print(f'index_ids={len(index_ids)}; csv_unique_ids={len(csv_ids)}; aligned={aligned}')
    if not aligned: missing.append('index/CSV mismatch')

print('\nReady for full API features.' if not missing else '\nAction required: ' + ', '.join(missing))
sys.exit(bool(missing))
