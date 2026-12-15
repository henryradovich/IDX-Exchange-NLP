"""Pydantic v2 request/response contracts."""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryRequest(StrictModel):
    query: str = Field(min_length=2, max_length=2000)
    @field_validator("query")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query cannot be blank")
        return value.strip()


class SearchRequest(QueryRequest):
    top_k: int = Field(default=10, ge=1, le=50)
    engine: Literal["semantic", "bm25"] = "semantic"


class TextRequest(StrictModel):
    text: str = Field(min_length=1, max_length=20000)
    @field_validator("text")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text cannot be blank")
        return value


class IntentRequest(QueryRequest):
    uncertainty_threshold: float = Field(default=0.60, ge=0.0, le=1.0)


class ListingData(BaseModel):
    """Recognized MLS fields; allow additional safely sized source metadata."""
    model_config = ConfigDict(extra="allow")
    L_ListingID: str | int | None = None
    L_Remarks: str | None = Field(default=None, max_length=20000)
    remarks: str | None = Field(default=None, max_length=20000)
    L_City: str | None = None
    L_Keyword2: int | float | str | None = None
    LM_Dec_3: int | float | str | None = None
    L_SystemPrice: int | float | str | None = None


class ListingRequest(StrictModel):
    listing: ListingData


class SummarizeRequest(ListingRequest):
    num_sentences: Literal[2, 3] = 3
    signals: dict[str, Any] | None = None


class QueryResult(StrictModel):
    query: str
    filters: dict[str, Any]
    valid: bool
    validation_errors: list[str]
    executable: bool
    message: str


class SearchResultItem(StrictModel):
    listing_id: str
    score: float
    city: str | None = None
    price: float | None = None
    bedrooms: float | None = None
    bathrooms: float | None = None
    remarks: str | None = None


class SearchResponse(StrictModel):
    query: str
    engine: str
    filters: dict[str, Any]
    results: list[SearchResultItem]
    count: int
    answerable: bool
    message: str


class IntentResponse(StrictModel):
    intent: str
    confidence: float
    uncertain: bool
    probabilities: dict[str, float]


class EntityResponse(StrictModel):
    entities: dict[str, Any]


class SignalResponse(StrictModel):
    signals: dict[str, Any]


class SummaryResponse(StrictModel):
    summary: dict[str, Any]
    screening_status: str
    requires_human_review: bool = True


class ComplianceResponse(StrictModel):
    status: str
    compliant: bool
    can_publish_automatically: bool
    violations: list[dict[str, Any]]
    counts: dict[str, int]
    disclaimer: str


class AnswerabilityResponse(StrictModel):
    answerable: bool
    code: str
    message: str
    filters: dict[str, Any] = Field(default_factory=dict)
    sql: str | None = None
    parameters: list[Any] = Field(default_factory=list)


class SubmissionResponse(StrictModel):
    listing_id: str | int | None = None
    workflow_status: str
    can_publish_automatically: bool = False
    screening: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
