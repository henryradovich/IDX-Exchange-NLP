"""Tests for Week 4 filtering applied to Week 5 ranked search candidates."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.config import Settings
from api.services import ServiceHub, ServiceError

class RankedSearcher:
    listings = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
    def search(self, query, top_k):
        candidates = [{"id": "1", "score": 0.99}, {"id": "2", "score": 0.80},
                      {"id": "3", "score": 0.60}]
        return candidates[:top_k]

class FakeAnswer:
    def check_pre_query_detailed(self, query):
        return {"answerable": True, "filters": {"city": "Irvine", "price_max": 900000,
                "amenities_include": ["pool"]}}
    def check_post_query_detailed(self, query, results):
        return {"answerable": bool(results), "message": "ok" if results else "none"}


def test_filters_applied_before_topk():
    root = Path(__file__).resolve().parents[1]
    settings = Settings(root, root/'taxonomy', root/'schema', root/'listings.csv', root/'index', root/'model')
    hub = ServiceHub(settings)
    hub._services.update({
        "answerability": FakeAnswer(), "search_semantic": RankedSearcher(),
        "metadata": {
            "1": {"L_City": "Irvine", "L_SystemPrice": "910000", "remarks": "pool"},
            "2": {"L_City": "Irvine", "L_SystemPrice": "850000", "remarks": "pool and spa"},
            "3": {"L_City": "Irvine", "L_SystemPrice": "700000", "remarks": "pool and garage"},
        },
    })
    result = hub.search("homes with pool in Irvine under 900k", top_k=1, engine="semantic")
    assert result['count'] == 1
    assert result['results'][0]['listing_id'] == '2'
    assert result['results'][0]['price'] == 850000.0


def test_missing_index_yields_explicit_error():
    root = Path(__file__).resolve().parents[1]
    settings = Settings(root, root/'taxonomy', root/'schema', root/'listings.csv', root/'index', root/'model')
    hub = ServiceHub(settings)
    # Only test direct asset guard; no model or FAISS needs to load.
    assert not (settings.index_path / 'listings.faiss').exists()
    assert not hub.assets()['semantic_index']
