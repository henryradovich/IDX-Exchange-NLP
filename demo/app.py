"""Week 11 — Streamlit front end. Launch from project root."""
from __future__ import annotations
import os
import json
import hmac
from urllib.parse import urlsplit
import pandas as pd
import streamlit as st
from api_client import APIClient, APIError
from workflow import compare, load_summary, load_detail, overlap, metrics, ENGINES

st.set_page_config(page_title='Real Estate Intelligent Search', page_icon='🏠', layout='wide')
LABELS = {'semantic':'NLP semantic · FAISS','bm25':'Keyword · BM25'}

def setting(name, default=''):
    # Environment variables are server-side; no user-controlled backend URL.
    return os.environ.get(name, default)

try:
    client = APIClient(setting('NLP_API_URL','http://127.0.0.1:8000'), setting('NLP_API_KEY'))
except ValueError as exc:
    st.error(str(exc)); st.stop()

# Hosted frontends must not become an unauthenticated proxy to a private API.
remote = urlsplit(client.base).hostname not in ('localhost','127.0.0.1','::1','nlp-api')
password = setting('DEMO_ACCESS_PASSWORD')
if remote and (not password or not setting('NLP_API_KEY')):
    st.error('Remote mode requires DEMO_ACCESS_PASSWORD and NLP_API_KEY on the server.')
    st.stop()
if password and not st.session_state.get('demo_authenticated', False):
    st.title('Real Estate Intelligent Search')
    with st.form('access'):
        entered = st.text_input('Demo access password', type='password')
        unlock = st.form_submit_button('Unlock demo')
    if unlock:
        if hmac.compare_digest(entered.encode(),password.encode()):
            st.session_state.demo_authenticated = True
            st.rerun()
        else: st.error('Incorrect password.')
    st.stop()

if 'events' not in st.session_state: st.session_state.events = []
if 'comparison' not in st.session_state: st.session_state.comparison = None

st.title('Real Estate Intelligent Search')
st.caption('IDX Exchange · Week 11 product demo | Natural language → filters → ranked listings → summaries')
with st.sidebar:
    st.header('Demo controls')
    st.caption('Both engines use the same Week 4 filters. Only ranking differs.')
    if st.button('Check API readiness'):
        try:
            status = client.get('/ready').data
            st.session_state['ready_assets'] = status.get('assets',{})
        except APIError as exc: st.error(str(exc))
    if 'ready_assets' in st.session_state:
        for name, present in st.session_state.ready_assets.items():
            st.text(('✓ ' if present else '✗ ') + name)
    st.divider()
    if st.button('Reset session metrics'):
        st.session_state.events = []
        st.session_state.comparison = None
        st.rerun()
    st.caption('Metrics are per browser session, not global production analytics. No search text is included in exported metrics.')

search_tab, dashboard_tab, tools_tab = st.tabs(['Search & compare','Metrics dashboard','NLP tools'])
with search_tab:
    with st.form('query_form'):
        query = st.text_input('What are you looking for?', '3-bedroom homes in Irvine under 900k with pool', max_chars=2000)
        top_k = st.slider('Maximum results per engine',1,10,5)
        submitted = st.form_submit_button('Search both engines', type='primary')
    if submitted:
        if len(query.strip()) < 2: st.warning('Enter a search query of at least two characters.')
        else:
            with st.spinner('Parsing the query and comparing rankings…'):
                state = compare(client,query.strip(),top_k,keyword_first=len(st.session_state.events)%2==1)
                st.session_state.events = (st.session_state.events + [state['event']])[-500:]
                st.session_state.comparison = state
            # Limit automatic summary calls; remaining cards can be expanded on demand.
            with st.spinner('Generating summaries for the first two results per engine…'):
                for e in ENGINES:
                    for item in state['engines'].get(e,{}).get('results',[])[:2]:
                        try: load_summary(client,state,item)
                        except APIError as exc: state['errors']['summary '+str(item['listing_id'])] = str(exc)
    state = st.session_state.comparison
    if state:
        st.subheader('Query understanding')
        st.text(state['query'])
        pre = state['extras'].get('answerability',{})
        if pre.get('answerable') is False: st.warning(pre.get('message','Query not supported.'))
        parsed = state['extras'].get('parsed',{})
        intent = state['extras'].get('intent')
        left,right = st.columns(2)
        with left:
            st.caption('Parsed filters')
            st.json(parsed.get('filters',pre.get('filters',{})))
            if parsed.get('executable') is False: st.warning(parsed.get('message','Filters not supported.'))
        with right:
            st.caption('Language-only intent classification')
            if intent:
                st.write(intent['intent'].replace('_',' ').title())
                st.progress(float(intent['confidence']),text=f"Model confidence {intent['confidence']:.1%}")
                if intent['uncertain']: st.warning('Uncertain classification')
                st.caption('Not a prediction of buyer behavior or conversion.')
            else: st.caption('Intent unavailable.')
        for key, error in state['errors'].items():
            if key not in ENGINES and not key.startswith('summary '): st.warning(f'{key}: {error}')
        st.divider(); st.subheader('Ranked search results')
        st.caption('Same corpus, same query, same parsed filters and top-k. BM25 is the lexical baseline, not raw SQL; the semantic engine ranks using embeddings. Scores are not comparable across engines.')
        stats = overlap(state)
        if stats:
            st.write(f"Shared listings: {stats['shared']} · Semantic only: {stats['semantic_only']} · BM25 only: {stats['bm25_only']}")
        columns = st.columns(2)
        for col,e in zip(columns,ENGINES):
            with col:
                st.markdown('### '+LABELS[e])
                data = state['engines'].get(e)
                if data is None:
                    st.info(state['errors'].get(e,'Search was not executed.')); continue
                measurement = state['event']['engines'][e]
                m1,m2 = st.columns(2)
                m1.metric('Returned',data['count']); m2.metric('API round trip',f"{measurement['latency_ms']:.0f} ms")
                st.caption('Cache: '+measurement['cache']+' · Returned count is capped at top-k, not the total number of matches.')
                if not data['count']: st.info(data.get('message','No matches.'))
                for rank,item in enumerate(data['results'],1):
                    ident = str(item['listing_id']); widget = f"{state['id']}-{e}-{rank}"
                    with st.container(border=True):
                        st.text(f"#{rank} · {item.get('city') or 'Location unavailable'} · ID {ident}")
                        price = item.get('price'); beds = item.get('bedrooms'); baths = item.get('bathrooms')
                        st.markdown(f"**{'$'+format(price,',.0f') if price is not None else 'Price unavailable'}**")
                        st.caption(f"{format(beds,'g') if beds is not None else '—'} beds · {format(baths,'g') if baths is not None else '—'} baths · Rank score {item['score']:.3f}")
                        if ident not in state['summaries']:
                            if st.button('Generate summary', key=widget+'-summary'):
                                try: load_summary(client,state,item)
                                except APIError as exc: st.error(str(exc))
                        summary = state['summaries'].get(ident)
                        if summary:
                            screening = summary.get('screening_status','unknown')
                            if screening != 'no_actionable_flags':
                                st.warning('Summary withheld: compliance review required ('+screening+').')
                            else:
                                st.text(summary['summary'].get('summary','Summary unavailable'))
                                if summary['summary'].get('missing_fields'): st.caption('Missing: '+', '.join(summary['summary']['missing_fields']))
                        elif 'summary '+ident in state['errors']: st.caption(state['errors']['summary '+ident])
                        if st.button('View listing details',key=widget+'-detail'):
                            try: load_detail(client,state,ident)
                            except APIError as exc: st.error(str(exc))
                        if ident in state['details']:
                            row = state['details'][ident]
                            st.text(str(row.get('L_Address') or row.get('address') or 'Address unavailable'))
                            screen = state['summaries'].get(ident,{}).get('screening_status')
                            if screen == 'no_actionable_flags':
                                st.caption('Source remarks · seller-provided, not independently verified')
                                st.text(str(row.get('remarks') or row.get('L_Remarks') or 'Remarks unavailable'))
                            else:
                                st.caption('Generate a summary to screen the remarks before displaying them. Flagged text is withheld.')
                            st.json({k:row[k] for k in ('L_ListingID','L_City','L_Keyword2','LM_Dec_3','L_SystemPrice','beds','baths','price') if k in row})
                if data['count']:
                    st.caption('Were these results useful? Optional feedback.')
                    yes,no = st.columns(2)
                    vote = None
                    if yes.button('Useful',key=state['id']+e+'yes'): vote=1
                    if no.button('Not useful',key=state['id']+e+'no'): vote=0
                    if vote is not None:
                        state['event']['ratings'][e]=vote
                        for event in st.session_state.events:
                            if event['id']==state['id']: event['ratings'][e]=vote
                    rating = state['event']['ratings'].get(e)
                    if rating is not None: st.caption('Feedback recorded: '+('Useful' if rating else 'Not useful'))
with dashboard_tab:
    st.subheader('Session metrics')
    events = st.session_state.events
    m = metrics(events)
    a,b,c = st.columns(3)
    a.metric('Submitted searches (last 500)',m['queries']); b.metric('Pre-query blocks',m['blocked']); c.metric('Mean search journey',f"{m['journey_mean_ms']:.0f} ms" if m['journey_mean_ms'] is not None else '—')
    rows = pd.DataFrame.from_dict(m['engines'],orient='index').rename(index=LABELS)
    if events:
        st.dataframe(rows, use_container_width=True)
        if rows['mean_ms'].notna().any(): st.bar_chart(rows[['mean_ms','p95_ms']])
        latency = [{'search':i,'engine':LABELS[e],'ms':x['latency_ms']} for i,event in enumerate(events,1) for e,x in event['engines'].items() if x['ok']]
        if latency: st.line_chart(pd.DataFrame(latency).pivot(index='search',columns='engine',values='ms'))
    else: st.info('Submit a search to collect actual API measurements.')
    st.caption('Latency includes HTTP and API computation, including cold starts/retries, but excludes summary/detail calls and intentional pacing before each request. Journey includes pre-check, intent, parsing and both engines. Success rate is not relevance. Nonempty rate and optional useful/not-useful votes are satisfaction proxies only; feedback_count is the denominator. Small-sample p95 is unstable.')
    st.download_button('Export session metrics (JSON)',json.dumps({'aggregate':m,'events':events},indent=2),file_name='week11_session_metrics.json',mime='application/json')
with tools_tab:
    st.subheader('Internal NLP inspection')
    st.caption('Use synthetic or authorized text only. Compliance flags are advisory; this tool cannot publish listings.')
    with st.form('tools'):
        text = st.text_area('Listing remarks', 'Updated home with a fireplace and mountain views.',max_chars=20000)
        run = st.form_submit_button('Extract entities, signals and compliance')
    if run:
        if not text.strip(): st.warning('Enter listing remarks.')
        else:
            for label,route,payload in [('Entities','/extract-entities',{'text':text}),('Signals','/extract-signals',{'listing':{'L_Remarks':text}}),('Compliance','/check-compliance',{'text':text})]:
                try:
                    with st.expander(label,expanded=True): st.json(client.post(route,payload).data)
                except APIError as exc: st.error(f'{label}: {exc}')
