#!/usr/bin/env python3
"""Create independent ROUGE references and teammate review templates; score ROUGE-L.

Run from project root. Ground-truth references and human ratings are NEVER
filled in automatically or copied from the model summaries.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import statistics
from pathlib import Path


def read_summaries(path: str) -> dict[str, dict]:
    summaries = {}
    with open(path, encoding='utf-8') as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            ident = str(obj.get('listing_id', '')).strip()
            if not ident:
                raise ValueError(f'No listing_id on line {i} of {path}')
            if ident in summaries:
                raise ValueError(f'Duplicate summary ID {ident}; resolve duplicates before evaluating')
            summaries[ident] = obj
    return summaries


def read_original(csv_path: str) -> dict[str, dict]:
    rows = {}
    with open(csv_path, newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            key = str(row.get('L_ListingID', '')).strip()
            if key and key not in rows:
                rows[key] = row
    return rows


def write_csv(path: str, columns: list[str], rows: list[dict]):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def make_reference_template(args):
    summaries = read_summaries(args.summaries)
    original = read_original(args.source_csv)
    eligible = [key for key, rec in summaries.items()
                if key in original and str(original[key].get('remarks', '')).strip()]
    sampled = random.Random(args.seed).sample(eligible, min(args.sample, len(eligible)))
    rows = []
    for key in sampled:
        rec = original[key]
        rows.append({'listing_id': key, 'remarks': rec.get('remarks',''),
                     'city': rec.get('L_City', ''), 'beds': rec.get('beds',''),
                     'baths': rec.get('baths',''), 'price': rec.get('price',''),
                     'generated_summary': summaries[key].get('summary', ''),
                     'reference_summary': '', 'annotator': '', 'reviewed': 'false'})
    write_csv(args.output, ['listing_id', 'remarks', 'city', 'beds', 'baths', 'price',
                            'generated_summary', 'reference_summary', 'annotator', 'reviewed'], rows)
    print(f'Wrote {len(rows)} unannotated reference rows to {args.output}')
    print('Write 2-3 sentence independent references and set reviewed=true before scoring.')


def rouge_l_f1(candidate: str, reference: str) -> tuple[float, float, float]:
    """ROUGE-L using longest common subsequence of whitespace-tokenized text.

    The main scoring CLI uses `rouge-score` for standard tokenization/stemming.
    This dependency-free implementation is NOT used for the submitted metric.
    """
    a = candidate.lower().split()
    b = reference.lower().split()
    if not a or not b:
        return 0.0, 0.0, 0.0
    prev = [0] * (len(b)+1)
    for token in a:
        current = [0]
        for j, other in enumerate(b, 1):
            current.append(prev[j-1]+1 if token == other else max(current[-1], prev[j]))
        prev = current
    lcs = prev[-1]
    p, r = lcs/len(a), lcs/len(b)
    f = 2*p*r/(p+r) if p+r else 0.0
    return p, r, f


def score(args):
    try:
        from rouge_score import rouge_scorer
    except ImportError as e:
        raise SystemExit('Install ROUGE scorer: python -m pip install rouge-score') from e
    summaries = read_summaries(args.summaries)
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rows = []
    total_rows = 0
    skipped_unreviewed = 0
    with open(args.references, newline='', encoding='utf-8-sig') as stream:
        for record in csv.DictReader(stream):
            total_rows += 1
            if str(record.get('reviewed','')).lower() not in ('true','yes','1'):
                skipped_unreviewed += 1
                continue
            ref = str(record.get('reference_summary','')).strip()
            if not ref:
                raise ValueError(f"Listing {record.get('listing_id')} reviewed but has empty reference")
            ident = str(record.get('listing_id','')).strip()
            if ident not in summaries:
                raise ValueError(f'Reference listing_id not present in prediction file: {ident}')
            generated = str(summaries[ident].get('summary','')).strip()
            if not generated:
                raise ValueError(f'Empty generated summary for {ident}')
            result = scorer.score(ref, generated)['rougeL']
            rows.append({'listing_id':ident, 'precision':round(result.precision,5),
                         'recall':round(result.recall,5), 'f1':round(result.fmeasure,5)})
    if not rows:
        raise ValueError('No reviewed, nonempty reference summaries to score.')
    report = {
        'reference_source': args.references, 'summaries_source': args.summaries,
        'reviewed_pairs_scored': len(rows), 'reference_rows_total': total_rows,
        'unreviewed_rows_skipped': skipped_unreviewed,
        'rouge_l': {
            'mean_precision': round(statistics.mean(row['precision'] for row in rows),4),
            'mean_recall': round(statistics.mean(row['recall'] for row in rows),4),
            'mean_f1': round(statistics.mean(row['f1'] for row in rows),4),
            'median_f1': round(statistics.median(row['f1'] for row in rows),4),
        },
        'target': 0.4,
        'target_met_on_scored_subset': statistics.mean(row['f1'] for row in rows) > 0.4,
        'caveat': 'Only independently written, reviewed reference summaries support a credible ROUGE-L result.'
    }
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.per_listing:
        write_csv(args.per_listing, ['listing_id','precision','recall','f1'], rows)
    print(json.dumps(report, indent=2))


def make_human_template(args):
    summaries = read_summaries(args.summaries)
    original = read_original(args.source_csv)
    eligible = [ident for ident in summaries if ident in original and str(original[ident].get('remarks','')).strip()]
    sampled = random.Random(args.seed).sample(eligible, min(args.sample,len(eligible)))
    rows = []
    for ident in sampled:
        rows.append({'listing_id': ident, 'remarks': original[ident]['remarks'],
                     'city':original[ident].get('L_City',''),
                     'beds': original[ident].get('beds',''),
                     'baths': original[ident].get('baths',''),
                     'price': original[ident].get('price',''),
                     'generated_summary': summaries[ident]['summary'],
                     'accuracy_1to5':'', 'coverage_1to5':'', 'readability_1to5':'',
                     'hallucination_yes_no':'', 'reviewer':'', 'comments':''})
    write_csv(args.output, ['listing_id','remarks','city','beds','baths','price',
                            'generated_summary','accuracy_1to5','coverage_1to5',
                            'readability_1to5','hallucination_yes_no','reviewer','comments'], rows)
    print(f'Wrote {len(rows)} UNRATED teammate review examples to {args.output}')


def score_human(args):
    seen = set()
    rows = []
    with open(args.review_csv, newline='', encoding='utf-8-sig') as stream:
        for rec in csv.DictReader(stream):
            ident = str(rec.get('listing_id','')).strip()
            reviewer = str(rec.get('reviewer','')).strip()
            scorefields = ('accuracy_1to5','coverage_1to5','readability_1to5')
            if not reviewer or any(not str(rec.get(f,'')).strip() for f in scorefields):
                continue
            vals = [float(rec[f]) for f in scorefields]
            if any(not (1 <= n <= 5) or n != n for n in vals):
                raise ValueError(f'Invalid 1-to-5 rating for listing {ident}')
            hallucination = str(rec.get('hallucination_yes_no','')).strip().lower()
            if hallucination not in ('yes','no'):
                raise ValueError(f'Hallucination yes/no required for reviewed listing {ident}')
            rows.append((ident, *vals, hallucination))
            seen.add(ident)
    if not rows:
        raise ValueError('No completed human reviews to score')
    report = {'completed_reviews':len(rows), 'distinct_listings_reviewed':len(seen),
              'mean_accuracy_1to5': round(statistics.mean(x[1] for x in rows),3),
              'mean_coverage_1to5': round(statistics.mean(x[2] for x in rows),3),
              'mean_readability_1to5': round(statistics.mean(x[3] for x in rows),3),
              'hallucination_rate':round(sum(x[4]=='yes' for x in rows)/len(rows),4),
              'target_20_listings_met': len(seen)>=20}
    Path(args.report).parent.mkdir(parents=True,exist_ok=True)
    Path(args.report).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    rp = sub.add_parser('reference-template')
    rp.add_argument('--summaries',default='data/processed/listing_summaries.jsonl')
    rp.add_argument('--source-csv',default='data/processed/listing_sample_10k.csv')
    rp.add_argument('--sample',type=int,default=100)
    rp.add_argument('--seed',type=int,default=42)
    rp.add_argument('--output',default='data/processed/week8_rouge_reference_template.csv')
    rp.set_defaults(func=make_reference_template)
    ev = sub.add_parser('score')
    ev.add_argument('--summaries',default='data/processed/listing_summaries.jsonl')
    ev.add_argument('--references',required=True)
    ev.add_argument('--report',default='reports/week8_rouge.json')
    ev.add_argument('--per-listing',default='reports/week8_rouge_by_listing.csv')
    ev.set_defaults(func=score)
    hr = sub.add_parser('human-template')
    hr.add_argument('--summaries',default='data/processed/listing_summaries.jsonl')
    hr.add_argument('--source-csv',default='data/processed/listing_sample_10k.csv')
    hr.add_argument('--sample',type=int,default=20)
    hr.add_argument('--seed',type=int,default=101)
    hr.add_argument('--output',default='data/processed/week8_teammate_review_template.csv')
    hr.set_defaults(func=make_human_template)
    hs = sub.add_parser('human-score')
    hs.add_argument('--review-csv',required=True)
    hs.add_argument('--report',default='reports/week8_human_review.json')
    hs.set_defaults(func=score_human)
    args = p.parse_args(argv)
    args.func(args)


if __name__=='__main__':
    main()
