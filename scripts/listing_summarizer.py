#!/usr/bin/env python3
"""Week 8: faithful, metadata-enriched extractive listing summaries.

No network calls, model downloads or LLM generation required.
Pure `extractive_summary` returns existing remark sentences only.
`summarize_listing` adds a structured-data sentence and 1-2 selected source sentences.
"""
from __future__ import annotations

import html
import re
from typing import Any

# Explicit positive features are sourced from Week 6, never inferred from speculation.
GENERIC_FEATURES = {
    'home', 'house', 'property', 'listing', 'bedroom', 'bathroom', 'kitchen',
    'other', 'community amenities', 'floor plan', 'built in', 'rooms',
    'conveniently located', 'great location', 'desirable location', 'prime location',
}
BOILERPLATE = re.compile(
    r'\b(?:buyer\s+to\s+verify|information\s+deemed|not\s+guaranteed|'
    r'call\s+(?:today|now|for\s+details)|schedule\s+(?:your\s+)?showing|'
    r'won.t\s+last|don.t\s+miss|agent\s+remarks|seller\s+makes\s+no)\b', re.I
)
FEATURE_PRIORITY = {
    'pool': 13, 'ocean views': 13, 'mountain views': 12,
    'fireplace': 11, 'solar panels': 11, 'garage': 10,
    'hardwood floors': 10, 'remodeled kitchen': 11,
    'new construction': 12, 'walk in closet': 8,
    'backyard': 8, 'patio': 8, 'balcony': 8,
}
SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=["“\'\(]?[A-Z0-9])')


def clean_remarks(remarks: Any) -> str:
    if remarks is None:
        return ''
    if not isinstance(remarks, str):
        remarks = str(remarks)
    text = html.unescape(re.sub(r'<[^>]+>', ' ', remarks))
    text = text.replace('\u00a0', ' ').replace('\r', ' ').replace('\n', ' ')
    # Some MLS descriptions concatenate sentence boundaries without whitespace.
    text = re.sub(r'(?<=[a-z0-9])\.(?=[A-Z][a-z]{2})', '. ', text)
    return re.sub(r'\s+', ' ', text).strip()


def split_sentences(remarks: str) -> list[str]:
    """Local deterministic tokenizer; avoids NLTK punkt downloads on user machines."""
    text = clean_remarks(remarks)
    if not text:
        return []
    # Protect common property abbreviations while splitting, restoring afterward.
    protected = {'sq. ft.': 'sq\ue000 ft\ue000', 'sq.ft.': 'sq\ue000ft\ue000',
                 'Mr.': 'Mr\ue000', 'Mrs.': 'Mrs\ue000', 'Dr.': 'Dr\ue000',
                 'St.': 'St\ue000', 'Ave.': 'Ave\ue000', 'approx.': 'approx\ue000',
                 'e.g.': 'e\ue000g\ue000', 'i.e.': 'i\ue000e\ue000'}
    for original, replacement in protected.items():
        text = re.sub(re.escape(original), lambda _: replacement, text, flags=re.I)
    return [s.replace('\ue000', '.').strip() for s in SENTENCE_END.split(text) if s.strip()]


def _safe_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(',', '').replace('$', '').strip())
    except (TypeError, ValueError):
        return None
    if number != number or number < 0 or number == float('inf'):
        return None
    return number


def _format_count(value: Any, noun: str) -> str | None:
    n = _safe_number(value)
    if n is None:
        return None
    number = str(int(n)) if n.is_integer() else f'{n:g}'
    return f'{number}-{noun}'


def _words(text: str) -> set[str]:
    return set(re.findall(r'[a-z0-9]+', text.lower()))


class ListingSummarizer:
    """Extract relevant sentences and construct source-grounded listing cards."""

    def __init__(self, max_source_words: int = 65):
        self.max_source_words = max_source_words

    @staticmethod
    def _feature_candidates(signals: dict | None) -> list[tuple[str, str]]:
        if not isinstance(signals, dict):
            return []
        items: list[tuple[str, str]] = []
        accepted = set()
        # Match-evidence verification whenever Week 6 match data is provided.
        matches = signals.get('matches')
        allowed: set[str] | None = None
        if isinstance(matches, list) and matches:
            allowed = {str(m.get('term', '')).strip().lower() for m in matches
                       if isinstance(m, dict) and not m.get('negated', False)}
        for category in ('amenities', 'location_features', 'condition_keywords'):
            values = signals.get(category) or []
            if not isinstance(values, list):
                continue
            for term in values:
                term = str(term).strip().lower()
                if (not term or term in accepted or term in GENERIC_FEATURES
                        or (allowed is not None and term not in allowed)):
                    continue
                accepted.add(term)
                items.append((term, category))
        # Appearance in two source groups is a secondary signal, not sufficient
        # alone to overcome generic or negated candidates.
        items.sort(key=lambda x: (-FEATURE_PRIORITY.get(x[0], 5),
                                  0 if x[1] == 'amenities' else 1, x[0]))
        return items

    @staticmethod
    def _score_sentence(sentence: str, index: int, entities: dict | None,
                        features: list[tuple[str, str]]) -> float:
        clean = sentence.strip()
        if not clean:
            return -1e4
        score = 2.0 if index == 0 else max(0, 1.0 - index * 0.08)
        if BOILERPLATE.search(clean):
            score -= 8
        w = len(clean.split())
        if w < 5:
            score -= 2
        if w > 65:
            score -= (w - 65) * 0.1
        low = clean.lower()
        for term, _ in features:
            if re.search(r'(?<!\w)' + re.escape(term).replace(r'\ ', r'[\s-]+') + r'(?!\w)', low):
                score += 2.5
        if entities:
            for key in ('bedrooms', 'bathrooms', 'sqft'):
                n = _safe_number(entities.get(key))
                if n is not None and re.search(r'(?<!\d)' + re.escape(f'{n:g}') + r'(?!\d)', low):
                    score += 0.35
        if any(word in low for word in ('renovated', 'updated', 'new roof', 'natural light',
                                        'mountain view', 'open floor', 'fireplace')):
            score += 0.9
        return score

    def _select_sentences(self, remarks: str, entities: dict | None,
                          features: list[tuple[str, str]], n: int) -> list[str]:
        if n <= 0:
            return []
        sentences = split_sentences(remarks)
        if not sentences:
            return []
        ranked = sorted(range(len(sentences)),
                        key=lambda i: (-self._score_sentence(sentences[i], i, entities, features), i))
        chosen: list[int] = []
        for i in ranked:
            sentence = sentences[i]
            if BOILERPLATE.search(sentence) or len(sentence.split()) > self.max_source_words:
                continue
            if any(len(_words(sentence) & _words(sentences[j])) /
                   max(1, len(_words(sentence) | _words(sentences[j]))) > 0.80
                   for j in chosen):
                continue
            chosen.append(i)
            if len(chosen) >= n:
                break
        # No made-up text when the only source is long or promotional.
        return [sentences[i] if sentences[i].endswith(('.', '!', '?')) else sentences[i] + '.'
                for i in sorted(chosen)]

    def extractive_summary(self, remarks: str, entities: dict | None = None,
                           num_sentences: int = 2) -> str:
        """Select up to N verbatim remark sentences, maintaining original order."""
        if num_sentences < 1:
            raise ValueError('num_sentences must be >= 1')
        entities = entities or {}
        positive_features = [(str(x).lower(), 'amenities') for x in (entities.get('amenities') or [])
                             if isinstance(x, str) and x.strip()]
        return ' '.join(self._select_sentences(remarks, entities, positive_features, num_sentences))

    def summarize_listing(self, listing_record: dict, signals: dict | None = None,
                          num_sentences: int = 3) -> dict:
        """Generate a 2-3 sentence card where source material permits.

        The first sentence is constructed from authoritative listing fields;
        remaining sentences are selections from the seller-provided remarks.
        If fields are unavailable, the summary omits rather than invents them.
        """
        if num_sentences not in (2, 3):
            raise ValueError('num_sentences must be 2 or 3 for listing cards')
        signals = signals if isinstance(signals, dict) else {}
        structured = signals.get('structured') or {}
        remarks = clean_remarks(listing_record.get('L_Remarks',
                   listing_record.get('remarks_cleaned', listing_record.get('remarks', ''))))
        if not remarks:
            remarks = clean_remarks(signals.get('remarks', ''))
        def field(*keys: str):
            for key in keys:
                value = listing_record.get(key)
                if value is not None and str(value).strip() and str(value).lower() != 'nan':
                    return value
            for key in keys:
                value = structured.get({'L_City':'city','L_Keyword2':'bedrooms',
                                        'LM_Dec_3':'bathrooms','L_SystemPrice':'price'}.get(key,key))
                if value is not None and str(value).strip():
                    return value
            return None
        beds, baths = field('L_Keyword2', 'beds', 'bedrooms'), field('LM_Dec_3', 'baths', 'bathrooms')
        price, city = field('L_SystemPrice', 'price'), field('L_City', 'city')
        candidates = self._feature_candidates(signals)
        # Prefer two grounded, distinct features drawn from Week 6 signals.
        feature_terms = [term for term, _ in candidates[:2]]
        missing = []
        if _safe_number(beds) is None: missing.append('bedrooms')
        if _safe_number(baths) is None: missing.append('bathrooms')
        if _safe_number(price) is None: missing.append('price')
        if not city: missing.append('city')
        if len(feature_terms) < 2: missing.append('top_two_features')
        parts = [_format_count(beds, 'bedroom'), _format_count(baths, 'bath')]
        parts = [p for p in parts if p]
        residence = ', '.join(parts) + ' home' if parts else 'Home'
        if city:
            residence += f' in {str(city).strip()}'
        p = _safe_number(price)
        if p is not None and p > 0:
            residence += f' listed at ${p:,.0f}'
        if feature_terms:
            residence += ', featuring ' + ' and '.join(feature_terms)
        lead = residence.rstrip(' .') + '.'
        remaining = self._select_sentences(remarks, signals.get('entities') or {},
                                            candidates, num_sentences - 1)
        summary_sentences = [lead] + remaining
        return {
            'listing_id': listing_record.get('L_ListingID', listing_record.get('listing_id', signals.get('listing_id'))),
            'summary': ' '.join(summary_sentences),
            'mode': 'metadata_enriched_extractive',
            'source_sentences': remaining,
            'selected_features': feature_terms,
            'missing_fields': missing,
            'sentence_count': len(summary_sentences),
            'complete': not missing and len(summary_sentences) >= 2,
        }
