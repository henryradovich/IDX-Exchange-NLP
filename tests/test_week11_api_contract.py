"""Optional integration test against the actual Week 10 route contracts with isolated services."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root));sys.path.insert(0,str(root/'demo'))
import pytest
pytest.importorskip('api.main',reason='Extract into project with Week 10 API first')
from fastapi.testclient import TestClient
from api.main import create_app
from api.config import Settings
from api_client import APIClient
from workflow import compare, load_summary, load_detail

class Services:
    def answerability(self,q):return {'answerable':True,'code':'supported','message':'ok','filters':{'city':'Irvine'}}
    def parse_query(self,q):return {'query':q,'filters':{'city':'Irvine'},'valid':True,'validation_errors':[],'executable':True,'message':'ok'}
    def classify_intent(self,q,t):return {'intent':'browsing','confidence':.8,'uncertain':False,'probabilities':{'browsing':.8,'researching':.1,'high_intent_inquiry':.1}}
    def search(self,q,k,e):return {'query':q,'engine':e,'filters':{'city':'Irvine'},'results':[{'listing_id':'1','score':.7,'city':'Irvine','price':700000,'bedrooms':3,'bathrooms':2,'remarks':'Pool'}],'count':1,'answerable':True,'message':'ok'}
    def summarize(self,listing,n,signals):return {'summary':{'summary':'Fixture summary.','listing_id':listing['L_ListingID']},'screening_status':'no_actionable_flags','requires_human_review':True}
    def _metadata(self):return {'1':{'L_ListingID':'1','L_Address':'Fixture address'}}

class Adapter:
    def __init__(self,client):self.client=client
    def request(self,method,url,**kw):
        kw.pop('timeout',None); kw['follow_redirects']=kw.pop('allow_redirects',False)
        return self.client.request(method,url,**kw)

def test_actual_week10_http_contract():
    settings=Settings(root,root/'taxonomy.json',root/'schema.json',root/'listings.csv',root/'index',root/'model',requests_per_second=100,api_key='demo-test-key')
    with TestClient(create_app(settings,Services())) as transport:
        c=APIClient('http://localhost:8000','demo-test-key',transport=Adapter(transport),min_interval=0)
        s=compare(c,'homes in Irvine')
        assert not s['errors'] and set(s['engines'])=={'semantic','bm25'}
        assert load_summary(c,s,s['engines']['semantic']['results'][0])['summary']['summary']=='Fixture summary.'
        assert load_detail(c,s,'1')['L_Address']=='Fixture address'
