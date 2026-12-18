"""Search comparison and metrics, deliberately independent of Streamlit."""
from __future__ import annotations
from time import perf_counter
from statistics import mean
from uuid import uuid4
from api_client import APIError

ENGINES = ('semantic', 'bm25')

def compare(client, query, top_k=5, *, keyword_first=False):
    start = perf_counter()
    state = {'id': uuid4().hex, 'query': query, 'top_k': top_k, 'engines': {}, 'errors': {}, 'extras': {}, 'summaries': {}, 'details': {}}
    event = {'id': state['id'], 'engines': {}, 'blocked': False, 'ratings': {}}
    try:
        state['extras']['answerability'] = client.post('/answerability', {'query':query}).data
    except APIError as exc:
        state['errors']['answerability'] = str(exc)
    if state['extras'].get('answerability', {}).get('answerable') is False:
        event['blocked'] = True
    elif 'answerability' not in state['errors']:
        for route, key in (('/parse-query','parsed'), ('/classify-intent','intent')):
            try:
                state['extras'][key] = client.post(route, {'query':query}).data
            except APIError as exc:
                state['errors'][key] = str(exc)
        if state['extras'].get('parsed', {}).get('executable') is False:
            event['blocked'] = True
        else:
            order = ENGINES[::-1] if keyword_first else ENGINES
            for engine in order:
                try:
                    reply = client.post('/search', {'query':query,'top_k':top_k,'engine':engine})
                    data = reply.data
                    if data.get('engine') != engine or not isinstance(data.get('results'), list) or data.get('count') != len(data['results']):
                        raise APIError('Search response does not match the Week 10 contract.')
                    state['engines'][engine] = data
                    event['engines'][engine] = {'ok':True,'count':data['count'],'latency_ms':reply.latency_ms,'cache':reply.cache}
                except APIError as exc:
                    state['errors'][engine] = str(exc)
                    event['engines'][engine] = {'ok':False,'status':exc.status}
    event['journey_ms'] = (perf_counter()-start)*1000
    state['event'] = event
    return state


def load_summary(client, state, item):
    ident = str(item['listing_id'])
    if ident not in state['summaries']:
        # Map the response fields back to the Week 10 ListingData contract.
        listing = {'L_ListingID':ident,'L_City':item.get('city'),
                   'L_Keyword2':item.get('bedrooms'),'LM_Dec_3':item.get('bathrooms'),
                   'L_SystemPrice':item.get('price'),'L_Remarks':item.get('remarks')}
        result = client.post('/summarize', {'listing':listing,'num_sentences':3}).data
        if not isinstance(result.get('summary'),dict):
            raise APIError('Invalid summary response.')
        state['summaries'][ident] = result
    return state['summaries'][ident]


def load_detail(client, state, ident):
    ident = str(ident)
    if ident not in state['details']:
        state['details'][ident] = client.listing(ident).data
    return state['details'][ident]


def overlap(state):
    data = state['engines']
    if not all(e in data for e in ENGINES):
        return None
    sets = [{str(x['listing_id']) for x in data[e]['results']} for e in ENGINES]
    union = sets[0] | sets[1]
    return {'shared':len(sets[0]&sets[1]),'semantic_only':len(sets[0]-sets[1]),
            'bm25_only':len(sets[1]-sets[0]),'jaccard':len(sets[0]&sets[1])/len(union) if union else None}


def percentile(values, p):
    if not values: return None
    a = sorted(values); pos = (len(a)-1)*p; i = int(pos)
    return a[i] + (a[min(i+1,len(a)-1)]-a[i])*(pos-i)


def metrics(events):
    out = {'queries':len(events),'blocked':sum(x['blocked'] for x in events),
           'journey_mean_ms':mean([x['journey_ms'] for x in events]) if events else None, 'engines':{}}
    for e in ENGINES:
        attempts = [x['engines'][e] for x in events if e in x['engines']]
        ok = [x for x in attempts if x['ok']]
        times = [x['latency_ms'] for x in ok]
        ratings = [x['ratings'][e] for x in events if e in x['ratings']]
        misses = [x['latency_ms'] for x in ok if x['cache']=='MISS']
        out['engines'][e] = {'attempts':len(attempts),'successful':len(ok),'failures':len(attempts)-len(ok),
            'mean_ms':mean(times) if times else None,'p50_ms':percentile(times,.5),'p95_ms':percentile(times,.95),
            'nonempty_rate':sum(x['count']>0 for x in ok)/len(ok) if ok else None,
            'cache_hits':sum(x['cache']=='HIT' for x in ok),'cache_misses':len(misses),
            'miss_mean_ms':mean(misses) if misses else None,
            'feedback_count':len(ratings),'positive_feedback_rate':sum(ratings)/len(ratings) if ratings else None}
    return out
