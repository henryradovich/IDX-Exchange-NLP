"""FastAPI application. Run from project root: uvicorn api.main:app --port 8000."""
from __future__ import annotations
import logging
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from .cache import TTLCache
from .config import Settings
from .middleware import APIProtectionMiddleware, IPWindowLimiter
from .schemas import (
    QueryRequest, SearchRequest, TextRequest, IntentRequest, ListingRequest,
    SummarizeRequest, QueryResult, SearchResponse, IntentResponse, EntityResponse,
    SignalResponse, SummaryResponse, ComplianceResponse, AnswerabilityResponse,
    SubmissionResponse,
)
from .services import ServiceError, ServiceHub

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def create_app(settings: Settings | None = None, services: ServiceHub | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(
        title="Real Estate NLP API", version="1.0.0",
        description=("Local NLP API integrating Weeks 3–9. Compliance results are screening flags, "
                     "not legal advice or publication clearance. Search requires matching Week 5 "
                     "index and source listing metadata. API key and TLS are recommended for deployment."),
    )
    app.state.services = services if services is not None else ServiceHub(settings)
    app.state.cache = TTLCache(settings.cache_ttl_seconds, settings.cache_max_entries)
    app.add_middleware(APIProtectionMiddleware,
                       limiter=IPWindowLimiter(settings.requests_per_second), api_key=settings.api_key)

    @app.exception_handler(ServiceError)
    async def handle_service_error(_request: Request, error: ServiceError):
        return JSONResponse(status_code=error.status, content={"detail": str(error)})

    def cached(response: Response, namespace: str, payload: dict, func):
        key = app.state.cache.key(namespace, payload)
        found = app.state.cache.get(key)
        if found is not None:
            response.headers["X-Cache"] = "HIT"
            return found
        result = func()
        app.state.cache.put(key, result)
        response.headers["X-Cache"] = "MISS"
        return result

    @app.get("/health", tags=["Operations"])
    def health():
        return {"status": "ok", "service": "real-estate-nlp-api", "version": "1.0.0"}

    @app.get("/ready", tags=["Operations"])
    def readiness():
        assets = app.state.services.assets()
        # Search artifacts are optional for non-search endpoints but surfaced transparently.
        core = ["taxonomy", "schema", "query_parser.py", "compliance_checker.py"]
        ready = all(assets.get(name, False) for name in core)
        return JSONResponse(status_code=200 if ready else 503, content={"ready": ready, "assets": assets})

    @app.get("/capabilities", tags=["Operations"])
    def capabilities():
        return {"endpoints": ["/search", "/parse-query", "/extract-entities", "/extract-signals",
                              "/classify-intent", "/summarize", "/check-compliance", "/answerability",
                              "/listing-submission-preview", "/listings/{listing_id}"],
                "semantic_index_available": app.state.services.assets().get("semantic_index", False),
                "indexing_mode": "prebuilt Week 5 index; not built during API startup",
                "rate_limit_per_ip_per_second": settings.requests_per_second,
                "cache": "in-memory TTL; per worker", "publishes_listings": False}

    @app.post("/parse-query", response_model=QueryResult, tags=["Query understanding"])
    def parse_query(req: QueryRequest, response: Response):
        return cached(response, "parse-query", req.model_dump(),
                      lambda: app.state.services.parse_query(req.query))

    @app.post("/answerability", response_model=AnswerabilityResponse, tags=["Query understanding"])
    def answerability(req: QueryRequest, response: Response):
        return cached(response, "answerability", req.model_dump(),
                      lambda: app.state.services.answerability(req.query))

    @app.post("/classify-intent", response_model=IntentResponse, tags=["Query understanding"])
    def classify(req: IntentRequest, response: Response):
        return cached(response, "classify-intent", req.model_dump(),
                      lambda: app.state.services.classify_intent(req.query, req.uncertainty_threshold))

    @app.post("/search", response_model=SearchResponse, tags=["Search"])
    def search(req: SearchRequest, response: Response):
        return cached(response, "search", req.model_dump(),
                      lambda: app.state.services.search(req.query, req.top_k, req.engine))

    @app.post("/extract-entities", response_model=EntityResponse, tags=["Listings"])
    def extract_entities(req: TextRequest):
        return app.state.services.extract_entities(req.text)

    @app.post("/extract-signals", response_model=SignalResponse, tags=["Listings"])
    def extract_signals(req: ListingRequest):
        return app.state.services.extract_signals(req.listing.model_dump(exclude_none=True))

    @app.post("/summarize", response_model=SummaryResponse, tags=["Listings"])
    def summarize(req: SummarizeRequest):
        return app.state.services.summarize(req.listing.model_dump(exclude_none=True),
                                            req.num_sentences, req.signals)

    @app.post("/check-compliance", response_model=ComplianceResponse, tags=["Compliance"])
    def compliance(req: TextRequest):
        return app.state.services.check_compliance(req.text)

    @app.post("/listing-submission-preview", response_model=SubmissionResponse, tags=["Compliance"])
    def submission_preview(req: ListingRequest):
        return app.state.services.submission_preview(req.listing.model_dump(exclude_none=True))

    @app.get("/listings/{listing_id}", tags=["Listings"])
    def get_listing(listing_id: str):
        if not listing_id.strip() or len(listing_id) > 120:
            raise HTTPException(status_code=422, detail="Invalid listing ID")
        row = app.state.services._metadata().get(listing_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Listing not found in configured CSV")
        return row

    return app


app = create_app()
