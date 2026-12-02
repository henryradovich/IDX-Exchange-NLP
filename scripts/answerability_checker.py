#!/usr/bin/env python3
"""Week 8 answerability gates for an MLS-backed listing search system.

Pre-query: domain, scope, Week 4 parsing, schema validation, SQL support.
Post-query: empty/all-null result checks. Never executes SQL on its own.
"""
from __future__ import annotations
import re
from typing import Any

# Domain classification is deliberately conservative and not a general-purpose
# semantic classifier. Questions about houses as an abstract topic are not enough
# to guarantee that the database can answer them.
DOMAIN_PATTERNS = [
    r'\b(?:real[ -]estate|homes?|houses?|housing|properties|property|listings?|'
    r'condos?|townhomes?|townhouses?|apartments?|duplex|triplex|bedrooms?|beds?|'
    r'bathrooms?|baths?|garage|pool|fireplaces?|square\s+feet|sq\.?\s*ft|sqft|'
    r'amenities|hoa|open\s+houses?|seller\s+financing|price|under\s+\$?\d+[km]?)\b',
    r'\b(?:for\s+sale|show\s+me|find\s+me|available\s+listings?)\b',
]
# A recognized real estate term can occur in an unsupported or unrelated question.
OFF_DOMAIN = [
    (r'\b(?:weather|forecast|temperature|rain|snow)\b', 'Weather information is outside the listing database.'),
    (r'\b(?:house\s+music|music|movie|film|song\s+lyrics|recipes?)\b', 'The question is not a listing search.'),
]
UNSUPPORTED = [
    (r'\b(?:crime\s+rates?|safety\s+statistics|school\s+ratings?|school\s+rankings?|school\s+scores?)\b',
     'School ratings and crime statistics are not available in the listing schema.'),
    (r'\b(?:mortgage\s+rates?|interest\s+rates?|apr|monthly\s+payment|affordability\s+calculator)\b',
     'Mortgage rates and affordability calculations require other data sources.'),
    (r'\b(?:property\s+tax(?:es)?|tax\s+history|tax\s+assessments?|historical\s+price\s+trends?)\b',
     'Property tax and price-history data are not supported by the configured listing fields.'),
    (r'\b(?:how\s+much\s+(?:are|is)\s+(?:the\s+)?hoa\s+fees?|hoa\s+(?:fee|dues)\s+(?:amount|cost))\b',
     'HOA fee amounts are not a supported structured MLS column.'),
    (r'\b(?:forecast\s+the\s+market|predict\s+future\s+prices?|appraise\s+my\s+home|estimate\s+my\s+home\s+value)\b',
     'Predictions and appraisals cannot be derived from listing search alone.'),
    (r'\b(?:who\s+owns|owner\s+phone|seller\s+email|private\s+contact)\b',
     'Private ownership and contact details are not available in the supported search schema.'),
]


class AnswerabilityChecker:
    """Check whether a user query can be answered by the configured MLS dataset.

    `parser` must provide parse(query) and to_sql(filters), matching Week 4.
    `schema_validator` must provide validate_query(filters) -> (valid, errors).
    `taxonomy` is accepted for integration compatibility; term recognition is not
    automatically treated as proof of answerability.
    """

    def __init__(self, taxonomy: dict | None = None,
                 schema_validator: Any = None, parser: Any = None):
        self.taxonomy = taxonomy or {}
        self.validator = schema_validator
        self.parser = parser

    def check_pre_query_detailed(self, query: str) -> dict:
        def fail(code, explanation, filters=None):
            return {'answerable': False, 'code': code, 'message': explanation,
                    'filters': filters or {}, 'sql': None, 'parameters': []}
        if not isinstance(query, str) or not query.strip():
            return fail('empty_query', 'Please provide a real-estate listing search query.')
        lowered = query.strip().lower()
        for pattern, explanation in OFF_DOMAIN:
            if re.search(pattern, lowered):
                return fail('out_of_domain', explanation)
        for pattern, explanation in UNSUPPORTED:
            if re.search(pattern, lowered):
                return fail('unsupported_data', explanation)
        if not any(re.search(pattern, lowered) for pattern in DOMAIN_PATTERNS):
            return fail('out_of_domain', 'This does not clearly appear to be a real-estate listing search.')
        if self.parser is None or self.validator is None:
            return fail('configuration_missing', 'The Week 4 parser and schema validator are required.')
        try:
            filters = self.parser.parse(query)
        except (ValueError, TypeError) as exc:
            return fail('parse_error', f'Unable to parse query: {exc}')
        if not isinstance(filters, dict):
            return fail('parse_error', 'The query parser did not return a filter dictionary.')
        try:
            valid, errors = self.validator.validate_query(filters)
        except (ValueError, TypeError, AttributeError) as exc:
            return fail('validation_error', f'Unable to validate query: {exc}', filters)
        if not valid:
            return fail('invalid_filters', 'Query references invalid data: ' + '; '.join(map(str, errors)), filters)
        # Queries with no filters may still be valid broad searches ("show me homes").
        # A relevant term isn't sufficient to answer factual question types that
        # the parser doesn't model; reject unsupported questions, not ALL questions.
        try:
            sql, parameters = self.parser.to_sql(filters)
        except (ValueError, TypeError) as exc:
            return fail('unsupported_filters', f'Cannot execute the query with current listing fields: {exc}', filters)
        return {'answerable': True, 'code': 'supported',
                'message': 'The query can be searched in the available listing database.',
                'filters': filters, 'sql': sql, 'parameters': parameters}

    def check_pre_query(self, query: str) -> tuple[bool, str]:
        result = self.check_pre_query_detailed(query)
        return result['answerable'], result['message']

    @staticmethod
    def check_post_query_detailed(query: str, results: Any) -> dict:
        del query
        if results is None:
            return {'answerable': False, 'code': 'no_results', 'message': 'No results were returned.'}
        # Pandas DataFrame is optional; use duck typing to keep runtime light.
        if hasattr(results, 'empty') and hasattr(results, 'isna'):
            if results.empty:
                return {'answerable': False, 'code': 'no_matching_listings',
                        'message': 'No listings match your criteria.'}
            substantive = [c for c in results.columns if str(c).lower() not in
                           ('listing_id', 'l_listingid', 'id')]
            if not substantive or bool(results[substantive].isna().all().all()):
                return {'answerable': False, 'code': 'all_null_results',
                        'message': 'Matching rows contain no meaningful listing data.'}
            return {'answerable': True, 'code': 'results_found', 'message': 'Matching listings found.'}
        if isinstance(results, dict):
            rows = [results]
        elif isinstance(results, (list, tuple)):
            rows = results
        else:
            return {'answerable': False, 'code': 'invalid_results',
                    'message': 'Unsupported result container; expected a DataFrame or list of records.'}
        if not rows:
            return {'answerable': False, 'code': 'no_matching_listings',
                    'message': 'No listings match your criteria.'}
        def meaningful(x):
            if isinstance(x, dict):
                return any(v is not None and str(v).strip() != '' and
                           str(v).lower() not in ('nan', 'none')
                           for k, v in x.items() if str(k).lower() not in
                           ('listing_id', 'l_listingid', 'id'))
            return x is not None and str(x).strip() != ''
        if not any(meaningful(r) for r in rows):
            return {'answerable': False, 'code': 'all_null_results',
                    'message': 'Matching rows contain no meaningful listing data.'}
        return {'answerable': True, 'code': 'results_found', 'message': 'Matching listings found.'}

    def check_post_query(self, query: str, results: Any) -> tuple[bool, str]:
        result = self.check_post_query_detailed(query, results)
        return result['answerable'], result['message']
