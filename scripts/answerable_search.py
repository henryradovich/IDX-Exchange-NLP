#!/usr/bin/env python3
"""Small integration adapter: Week 4 -> answerability -> SQL -> Week 8 summaries.

`execute_sql` is a *caller-provided* function that must use prepared statements
with `sql` and `parameters` (never interpolate the parameters into the SQL text).
This module does not open connections or make network requests.
"""
from __future__ import annotations
from typing import Any, Callable

from answerability_checker import AnswerabilityChecker
from listing_summarizer import ListingSummarizer


def search_and_summarize(query: str,
                         checker: AnswerabilityChecker,
                         execute_sql: Callable[[str, list], Any],
                         summarizer: ListingSummarizer | None = None,
                         signals_by_listing_id: dict | None = None,
                         max_results: int = 10) -> dict:
    """Return an actionable reason when pre- or post-query verification fails."""
    if max_results < 1:
        raise ValueError('max_results must be >= 1')
    pre = checker.check_pre_query_detailed(query)
    if not pre['answerable']:
        return {'answerable': False, 'stage': 'pre_query', 'reason': pre['message'],
                'code': pre['code'], 'filters': pre['filters'], 'results': []}
    # Only execute already validated and parameterized SQL; any DB errors should
    # be handled and logged by the caller, never reclassified as "no listings".
    rows = execute_sql(pre['sql'], pre['parameters'])
    post = checker.check_post_query_detailed(query, rows)
    if not post['answerable']:
        return {'answerable': False, 'stage': 'post_query', 'reason': post['message'],
                'code': post['code'], 'filters': pre['filters'], 'results': []}
    if hasattr(rows, 'to_dict') and hasattr(rows, 'columns'):
        rows = rows.to_dict(orient='records')
    if isinstance(rows, dict):
        rows = [rows]
    summary_engine = summarizer or ListingSummarizer()
    lookup = signals_by_listing_id or {}
    formatted = []
    for row in rows[:max_results]:
        ident = str(row.get('L_ListingID', row.get('listing_id', '')))
        info = lookup.get(ident, {})
        formatted.append(summary_engine.summarize_listing(row, info))
    return {'answerable': True, 'stage': 'complete', 'reason': 'Matching listings found.',
            'code': 'results_found', 'filters': pre['filters'], 'results': formatted}
