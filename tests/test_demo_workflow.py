"""Deterministic contract and metric tests; no network or ML dependencies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'demo'))
import pytest
from api_client import APIClient, APIError, Reply
from workflow import compare, load_summary, load_detail, overlap, metrics

class Stub:
    def __init__(self, blocked=False, fail_semantic=False):
        self.blocked=blocked; self.fail_semantic=fail_semantic; self.calls=[]
    def post(self, path, payload):
        self.calls.append((path,payload))
        if path=='/answerability': data={'answerable':not self.blocked,'message':'Unsupported' if self.blocked else 'ok','filters':{'city':'Irvine'}}
        elif path=='/parse-query': data={'executable':True,'filters':{'city':'Irvine'}}
        elif path=='/classify-intent': data={'intent':'browsing','confidence':.8,'uncertain':False}
        elif path=='/search':
            e=payload['engine']
            if e=='semantic' and self.fail_semantic: raise APIError('Unavailable',503)
            ids=['1','2'] if e=='semantic' else ['2','3']
            results=[{'listing_id':i,'city':'Irvine','price':700000.,'bedrooms':3.,'bathrooms':2.,'remarks':'Pool','score':.5} for i in ids]
            data={'engine':e,'results':results,'count':len(results),'answerable':True}
        elif path=='/summarize': data={'summary':{'summary':'Home in Irvine.'},'screening_status':'no_actionable_flags'}
        else: raise AssertionError(path)
        return Reply(data,10.,'MISS','test')
    def listing(self, ident):
        self.calls.append(('listing',ident));return Reply({'L_ListingID':ident},2.,'—','test')

def test_comparison_and_order():
    c=Stub();s=compare(c,'homes in Irvine',2,keyword_first=True)
    assert [p['engine'] for r,p in c.calls if r=='/search']==['bm25','semantic']
    assert overlap(s)=={'shared':1,'semantic_only':1,'bm25_only':1,'jaccard':1/3}
    assert all(p['query']=='homes in Irvine' and p['top_k']==2 for r,p in c.calls if r=='/search')

def test_blocked_query_never_searches():
    c=Stub(blocked=True);s=compare(c,'weather')
    assert s['event']['blocked'] and not s['engines'] and len(c.calls)==1

def test_failure_never_fabricates_results():
    s=compare(Stub(fail_semantic=True),'homes')
    assert 'semantic' not in s['engines'] and 'bm25' in s['engines'] and overlap(s) is None
    assert metrics([s['event']])['engines']['semantic']['failures']==1

def test_summary_and_details_deduplicated():
    c=Stub();s=compare(c,'homes')
    item=s['engines']['semantic']['results'][1]
    load_summary(c,s,item);load_summary(c,s,s['engines']['bm25']['results'][0]);load_detail(c,s,'2');load_detail(c,s,'2')
    calls=[p for r,p in c.calls if r=='/summarize']
    assert len(calls)==1 and calls[0]['listing']['L_ListingID']=='2' and calls[0]['listing']['L_Keyword2']==3
    assert sum(r=='listing' for r,p in c.calls)==1

def test_metrics_feedback_denominator_and_empty():
    a=compare(Stub(),'homes')['event'];b=compare(Stub(),'condos')['event']
    a['ratings']['semantic']=1;b['ratings']['semantic']=0
    a['engines']['semantic']['latency_ms']=20;b['engines']['semantic']['latency_ms']=40
    a['engines']['semantic']['cache']='HIT'
    m=metrics([a,b])['engines']['semantic']
    assert m['mean_ms']==30 and m['p95_ms']==39 and m['miss_mean_ms']==40
    assert m['feedback_count']==2 and m['positive_feedback_rate']==.5
    assert metrics([])['engines']['bm25']['p95_ms'] is None
    assert metrics([a])['engines']['bm25']['positive_feedback_rate'] is None

class Response:
    def __init__(self,status,data,headers=None):self.status_code=status;self.data=data;self.headers=headers or {}
    def json(self):return self.data
class Transport:
    def __init__(self,responses):self.responses=iter(responses);self.calls=[]
    def request(self,*a,**kw):self.calls.append((a,kw));return next(self.responses)

def test_http_client_auth_contract():
    t=Transport([Response(200,{'ready':True},{'X-Cache':'MISS'})]);c=APIClient('http://127.0.0.1:8000','secret',transport=t,min_interval=0)
    assert c.get('/ready').cache=='MISS';assert t.calls[0][1]['headers']['X-API-Key']=='secret'
    assert t.calls[0][1]['allow_redirects'] is False

def test_http_client_retry(monkeypatch):
    monkeypatch.setattr('api_client.sleep',lambda _:None)
    t=Transport([Response(429,{}, {'Retry-After':'1'}),Response(200,{'ok':True})]);c=APIClient('http://localhost:8000',transport=t,min_interval=0)
    assert c.get('/health').data['ok'] and len(t.calls)==2

def test_http_error_sanitized_and_remote_tls():
    t=Transport([Response(503,{'detail':'private path'})]);c=APIClient('http://localhost:8000',transport=t,min_interval=0)
    with pytest.raises(APIError) as exc:c.get('/ready')
    assert exc.value.status==503 and 'private path' not in str(exc.value)
    with pytest.raises(ValueError):APIClient('http://remote.example.com')
