"""Environment-driven configuration; no secrets or models at import time."""
from __future__ import annotations
from dataclasses import dataclass
import os
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    root: Path
    taxonomy_path: Path
    schema_path: Path
    listings_path: Path
    index_path: Path
    intent_model_path: Path
    cache_ttl_seconds: int = 60
    cache_max_entries: int = 512
    requests_per_second: int = 10
    api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(os.environ.get("NLP_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
        def path(env: str, default: str) -> Path:
            p = Path(os.environ.get(env, default)).expanduser()
            return (p if p.is_absolute() else root / p).resolve()
        return cls(
            root=root,
            taxonomy_path=path("NLP_TAXONOMY_PATH", "data/processed/taxonomy.json"),
            schema_path=path("NLP_SCHEMA_PATH", "data/schema.json"),
            listings_path=path("NLP_LISTINGS_CSV", "data/processed/listing_sample_10k.csv"),
            index_path=path("NLP_FAISS_INDEX", "data/processed/search_index"),
            intent_model_path=path("NLP_INTENT_MODEL", "data/models/intent_classifier.joblib"),
            cache_ttl_seconds=_int_env("NLP_CACHE_TTL", 60),
            cache_max_entries=_int_env("NLP_CACHE_SIZE", 512),
            requests_per_second=_int_env("NLP_RATE_LIMIT", 10),
            api_key=os.environ.get("NLP_API_KEY") or None,
        )
