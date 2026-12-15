"""HTTP contract tests with isolated fake services; no network, GPU, MySQL or ML downloads."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from api.config import Settings
from api.main import create_app
from api.services import ServiceError


class FakeServices:
    calls = 0
    def assets(self):
        return {"taxonomy": True, "schema": True, "query_parser.py": True,
                "compliance_checker.py": True, "semantic_index": True}
    def parse_query(self, query):
        self.calls += 1
        return {"query": query, "filters": {"city": "Irvine"}, "valid": True,
                "validation_errors": [], "executable": True, "message": "ok"}
    def answerability(self, query):
        return {"answerable": True, "code": "supported", "message": "ok", "filters": {},
                "sql": "SELECT * FROM rets_property", "parameters": []}
    def classify_intent(self, query, threshold):
        return {"intent": "browsing", "confidence": 0.75, "uncertain": 0.75 < threshold,
                "probabilities": {"browsing": 0.75, "researching": 0.20, "high_intent_inquiry": 0.05}}
    def search(self, query, top_k, engine):
        return {"query": query, "engine": engine, "filters": {}, "results": [
            {"listing_id": "1", "score": 0.87, "city": "Irvine", "price": 500000,
             "bedrooms": 3, "bathrooms": 2, "remarks": "Pool"}], "count": 1,
            "answerable": True, "message": "ok"}
    def extract_entities(self, text):
        return {"entities": {"bedrooms": 3, "amenities": ["pool"]}}
    def extract_signals(self, listing):
        return {"signals": {"listing_id": listing.get("L_ListingID"), "amenities": ["pool"]}}
    def summarize(self, listing, num_sentences, signals):
        return {"summary": {"listing_id": listing.get("L_ListingID"),
                            "summary": "3-bedroom home.", "sentence_count": 2},
                "screening_status": "no_actionable_flags", "requires_human_review": True}
    def check_compliance(self, text):
        return {"status": "no_actionable_flags", "compliant": True, "can_publish_automatically": False,
                "violations": [], "counts": {"error": 0, "warning": 0, "info": 0},
                "disclaimer": "Automated screening only"}
    def submission_preview(self, listing):
        return {"listing_id": listing.get("L_ListingID"), "workflow_status": "ready_for_human_approval",
                "can_publish_automatically": False, "screening": self.check_compliance(""), "summary": None}
    def _metadata(self):
        return {"1": {"L_ListingID": "1", "L_City": "Irvine"}}


def make_client(rate=10, key=None):
    root = Path(__file__).resolve().parents[1]
    s = Settings(root, root/'data/taxonomy.json', root/'data/schema.json',
                 root/'data/listings.csv', root/'data/index', root/'models/model.joblib',
                 requests_per_second=rate, api_key=key)
    stub = FakeServices()
    stub.calls = 0
    return TestClient(create_app(settings=s, services=stub)), stub


def test_status_routes_and_openapi():
    c, _ = make_client()
    assert c.get('/health').json()['status'] == 'ok'
    assert c.get('/ready').status_code == 200
    paths = c.get('/openapi.json').json()['paths']
    for route in ['/search', '/parse-query', '/extract-entities', '/extract-signals',
                  '/summarize', '/check-compliance', '/classify-intent', '/answerability',
                  '/listing-submission-preview']:
        assert route in paths


def test_validation_and_cached_parse():
    c, stub = make_client()
    req = {'query': 'homes in Irvine'}
    first = c.post('/parse-query', json=req)
    second = c.post('/parse-query', json=req)
    assert first.status_code == second.status_code == 200
    assert first.headers['x-cache'] == 'MISS'
    assert second.headers['x-cache'] == 'HIT'
    assert stub.calls == 1
    assert c.post('/search', json={'query': 'ok', 'top_k': 51}).status_code == 422
    assert c.post('/parse-query', json={'query': '  '}).status_code == 422


def test_all_nlp_routes():
    c, _ = make_client()
    assert c.post('/answerability', json={'query': 'homes in Irvine'}).json()['answerable']
    assert c.post('/classify-intent', json={'query': 'homes in Irvine'}).json()['intent'] == 'browsing'
    assert c.post('/search', json={'query': 'homes in Irvine', 'engine': 'bm25'}).json()['count'] == 1
    assert c.post('/extract-entities', json={'text': '3 bedrooms, pool'}).json()['entities']['bedrooms'] == 3
    listing = {'L_ListingID': '5', 'L_Remarks': 'Pool and fireplace', 'L_City': 'Irvine'}
    assert c.post('/extract-signals', json={'listing': listing}).json()['signals']['amenities'] == ['pool']
    assert c.post('/summarize', json={'listing': listing}).json()['requires_human_review']
    comp = c.post('/check-compliance', json={'text': 'Beautiful home'}).json()
    assert comp['can_publish_automatically'] is False
    preview = c.post('/listing-submission-preview', json={'listing': listing}).json()
    assert preview['workflow_status'] == 'ready_for_human_approval'
    assert preview['can_publish_automatically'] is False
    assert c.get('/listings/1').json()['L_City'] == 'Irvine'
    assert c.get('/listings/999').status_code == 404


def test_api_key():
    c, _ = make_client(key='secret123')
    assert c.get('/health').status_code == 200
    assert c.post('/check-compliance', json={'text': 'home'}).status_code == 401
    assert c.post('/check-compliance', json={'text': 'home'}, headers={'X-API-Key': 'secret123'}).status_code == 200


def test_per_ip_rate_limit():
    c, _ = make_client(rate=3)
    for _ in range(3):
        assert c.get('/health').status_code == 200
    throttled = c.get('/health')
    assert throttled.status_code == 429
    assert throttled.headers['retry-after'] == '1'


def test_error_not_cached():
    class Failing(FakeServices):
        def search(self, query, top_k, engine):
            raise ServiceError('FAISS index missing', 503)
    root = Path(__file__).resolve().parents[1]
    s = Settings(root, root/'taxonomy.json', root/'schema.json', root/'x.csv', root/'index', root/'model')
    c = TestClient(create_app(s, Failing()))
    for _ in range(2):
        r = c.post('/search', json={'query': 'homes in Irvine'})
        assert r.status_code == 503
        assert r.json()['detail'] == 'FAISS index missing'
        assert 'x-cache' not in r.headers
