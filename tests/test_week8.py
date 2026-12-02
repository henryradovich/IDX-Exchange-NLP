"""Week 8 tests; scripts are sibling modules, no scripts/__init__.py required."""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from listing_summarizer import ListingSummarizer, split_sentences
from answerability_checker import AnswerabilityChecker


class StubParser:
    def parse(self, query):
        if 'Atlantis' in query:
            return {'city': 'Atlantis'}
        if 'pending' in query:
            return {'listing_status': 'pending'}
        return {'city':'Irvine'} if 'Irvine' in query else {}

    def to_sql(self, filters):
        if 'listing_status' in filters:
            raise ValueError('unsupported status field')
        return 'SELECT * FROM rets_property', []


class StubValidator:
    def validate_query(self, filters):
        if filters.get('city') == 'Atlantis':
            return False, ["City 'Atlantis' not found in database"]
        return True, []


def test_sentence_split_handles_decimal_and_missing_spaces():
    s = split_sentences('Bright 2.5 bath home.Updated kitchen. Large garage.')
    assert s == ['Bright 2.5 bath home.', 'Updated kitchen.', 'Large garage.']


def test_pure_extractive_uses_source_sentences():
    text = 'Modern home with pool. Bright interiors. Call today!'
    summary = ListingSummarizer().extractive_summary(text, {}, num_sentences=2)
    assert 'Call today' not in summary
    assert 'Modern home with pool' in summary


def test_card_contains_required_attributes_and_features():
    listing = {'L_ListingID':'123','L_City':'Irvine','L_Keyword2':3,'LM_Dec_3':2,
               'L_SystemPrice':900000,'L_Remarks':'Updated home with a pool. Enjoy the nearby park.'}
    signals = {'amenities':['pool','fireplace'],
               'matches':[{'term':'pool','negated':False},{'term':'fireplace','negated':False}]}
    r = ListingSummarizer().summarize_listing(listing, signals)
    assert '3-bedroom' in r['summary']
    assert '2-bath' in r['summary']
    assert 'Irvine' in r['summary']
    assert '$900,000' in r['summary']
    assert all(x in r['summary'] for x in ('pool','fireplace'))
    assert r['sentence_count'] in (2,3)
    assert r['complete']


def test_does_not_invent_missing_fields():
    r = ListingSummarizer().summarize_listing({'listing_id':'x', 'remarks':'Light filled spaces.'})
    assert '$' not in r['summary']
    assert not r['complete']
    assert 'price' in r['missing_fields']


def test_ignores_negated_feature_evidence():
    listing = {'L_ListingID':123, 'L_City':'Irvine','L_Keyword2':2,'LM_Dec_3':1,
               'L_SystemPrice':500000,'L_Remarks':'No pool at this home. Home has a garage.'}
    signals = {'amenities':['pool','garage'],
               'matches':[{'term':'pool','negated':True},{'term':'garage','negated':False}]}
    r = ListingSummarizer().summarize_listing(listing,signals)
    assert 'pool' not in r['selected_features']
    assert 'garage' in r['selected_features']


def test_invalid_sentence_count():
    import pytest
    with pytest.raises(ValueError):
        ListingSummarizer().summarize_listing({}, num_sentences=4)


def make_checker():
    return AnswerabilityChecker({}, StubValidator(), StubParser())


def test_supported_search():
    r = make_checker().check_pre_query_detailed('Show me homes in Irvine')
    assert r['answerable']
    assert r['filters']['city']=='Irvine'


def test_out_of_domain():
    r = make_checker().check_pre_query_detailed('What is the weather in Irvine?')
    assert not r['answerable'] and r['code']=='out_of_domain'


def test_invalid_city():
    r = make_checker().check_pre_query_detailed('Show me homes in Atlantis')
    assert not r['answerable'] and r['code']=='invalid_filters'


def test_unsupported_data():
    r = make_checker().check_pre_query_detailed('What are school ratings for homes?')
    assert not r['answerable'] and r['code']=='unsupported_data'


def test_unsupported_sql_field():
    r = make_checker().check_pre_query_detailed('Show pending homes')
    assert not r['answerable'] and r['code']=='unsupported_filters'


def test_post_query_no_rows_all_null_and_valid():
    checker=make_checker()
    assert not checker.check_post_query('home', [])[0]
    assert not checker.check_post_query('home', [{'L_ListingID':1,'L_City':None}])[0]
    assert checker.check_post_query('home', [{'L_ListingID':1,'L_City':'Irvine'}])[0]


def test_post_query_dataframe():
    import pandas as pd
    checker=make_checker()
    assert not checker.check_post_query('homes', pd.DataFrame())[0]
    assert not checker.check_post_query('homes', pd.DataFrame({'L_ListingID':[1], 'L_Remarks':[None]}))[0]
    assert checker.check_post_query('homes', pd.DataFrame({'L_ListingID':[1],'L_City':['Irvine']}))[0]


def test_end_to_end_prequery_block_does_not_run_sql():
    from answerable_search import search_and_summarize
    def fail_if_run(sql, params):
        raise AssertionError('SQL callback should not run for unsupported query')
    result=search_and_summarize('Tell me the weather', make_checker(), fail_if_run)
    assert not result['answerable']
    assert result['stage']=='pre_query'


def test_end_to_end_success():
    from answerable_search import search_and_summarize
    seen=[]
    def fake_execute(sql, params):
        seen.append((sql,params))
        return [{'L_ListingID':3,'L_City':'Irvine','L_Keyword2':2,
                 'LM_Dec_3':1,'L_SystemPrice':750000,
                 'L_Remarks':'Sunlit living room. Walkable to parks.'}]
    result=search_and_summarize('Show homes in Irvine', make_checker(), fake_execute)
    assert result['answerable']
    assert len(result['results'])==1
    assert '$750,000' in result['results'][0]['summary']
    assert seen[0][0].startswith('SELECT')


def test_end_to_end_no_results_explains_why():
    from answerable_search import search_and_summarize
    result=search_and_summarize('Show homes in Irvine', make_checker(), lambda s,p: [])
    assert not result['answerable']
    assert result['code']=='no_matching_listings'
    assert result['results']==[]
