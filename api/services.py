"""Adapters to the real Week 3–9 scripts, imported as standalone sibling files.

Expensive models and data are lazy-loaded. Missing artifacts return explicit 503s;
no fabricated scores and no automatic semantic-to-keyword fallback.
"""
from __future__ import annotations
import csv
import json
import logging
import math
from pathlib import Path
from threading import RLock
from typing import Any
from .config import Settings

logger = logging.getLogger("nlp_api.services")


class ServiceError(Exception):
    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.status = status


class ServiceHub:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._services: dict[str, Any] = {}
        self._lock = RLock()

    def _import(self, name: str):
        import importlib
        import sys
        scripts = str(self.settings.root / "scripts")
        if not Path(scripts).is_dir():
            raise ServiceError(f"Missing project scripts directory: {scripts}")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        try:
            return importlib.import_module(name)
        except (ModuleNotFoundError, ImportError) as exc:
            raise ServiceError(f"Cannot import {name}: {exc}. Install requirements-week10.txt and ensure your prior-week scripts are present.") from exc

    def _get(self, name: str, loader):
        with self._lock:
            if name not in self._services:
                try:
                    self._services[name] = loader()
                except (FileNotFoundError, OSError, ValueError) as exc:
                    raise ServiceError(f"Cannot initialize {name}: {exc}") from exc
            return self._services[name]

    def _taxonomy(self):
        def load():
            return json.loads(self.settings.taxonomy_path.read_text(encoding="utf-8"))
        return self._get("taxonomy", load)

    def _parser(self):
        def load():
            module = self._import("query_parser")
            return module.QueryParser(taxonomy_path=str(self.settings.taxonomy_path),
                                      schema_path=str(self.settings.schema_path))
        return self._get("parser", load)

    def _validator(self):
        return self._get("validator", lambda: self._import("query_parser").SchemaValidator(schema_path=str(self.settings.schema_path)))

    def _answerability(self):
        return self._get("answerability", lambda: self._import("answerability_checker").AnswerabilityChecker(
            self._taxonomy(), self._validator(), self._parser()))

    def _entities(self):
        return self._get("entities", lambda: self._import("entity_extractor").EntityExtractor(str(self.settings.taxonomy_path)))

    def _signals(self):
        return self._get("signals", lambda: self._import("signal_extractor").SignalExtractor(self._taxonomy(), self._entities()))

    def _summarizer(self):
        return self._get("summarizer", lambda: self._import("listing_summarizer").ListingSummarizer())

    def _compliance(self):
        return self._get("compliance", lambda: self._import("compliance_checker").ComplianceChecker())

    def _intent(self):
        return self._get("intent", lambda: self._import("query_intent_classifier").QueryIntentClassifier.load(self.settings.intent_model_path))

    def _metadata(self):
        def load():
            if not self.settings.listings_path.exists():
                raise FileNotFoundError(f"Listing CSV absent: {self.settings.listings_path}")
            mapping = {}
            with self.settings.listings_path.open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    ident = row.get("L_ListingID") or row.get("listing_id")
                    if ident and ident not in mapping:
                        mapping[str(ident)] = row
            if not mapping:
                raise ValueError("Listing CSV has no listing IDs")
            return mapping
        return self._get("metadata", load)

    def _searcher(self, engine: str):
        def load():
            module = self._import("semantic_search")
            if engine == "semantic":
                meta = self.settings.index_path / "listings.json"
                idx = self.settings.index_path / "listings.faiss"
                if not meta.exists() or not idx.exists():
                    raise FileNotFoundError(f"Saved FAISS index not found in {self.settings.index_path}. Build/save the Week 5 index first, or explicitly request engine='bm25'.")
                model_name = json.loads(meta.read_text(encoding="utf-8")).get("model_name")
                if not model_name:
                    raise ValueError("Saved FAISS index metadata has no model_name")
                index_ids = [str(item["id"]) for item in json.loads(meta.read_text(encoding="utf-8")).get("listings", [])]
                csv_ids = set(self._metadata())
                if set(index_ids) != csv_ids or len(index_ids) != len(csv_ids):
                    raise ValueError(
                        f"FAISS index has {len(index_ids)} IDs, CSV has {len(csv_ids)} unique IDs; "
                        "they must match exactly. Rebuild the saved index with the same --csv file."
                    )
                return module.SemanticSearcher(model_name=model_name).load(self.settings.index_path)
            if engine == "bm25":
                mapping = self._metadata()
                ids = list(mapping)
                remarks = [(mapping[i].get("remarks_cleaned") or mapping[i].get("remarks") or mapping[i].get("L_Remarks") or "") for i in ids]
                return module.BM25Searcher().build_index(remarks, listing_ids=ids)
            raise ServiceError("Unsupported engine", 422)
        return self._get("search_" + engine, load)

    def assets(self):
        script_names = ["query_parser.py", "entity_extractor.py", "signal_extractor.py",
                        "semantic_search.py", "query_intent_classifier.py", "listing_summarizer.py",
                        "answerability_checker.py", "compliance_checker.py"]
        paths = {"taxonomy": self.settings.taxonomy_path.exists(),
                 "schema": self.settings.schema_path.exists(),
                 "listings_csv": self.settings.listings_path.exists(),
                 "semantic_index": (self.settings.index_path / "listings.faiss").exists() and (self.settings.index_path / "listings.json").exists(),
                 "intent_model": self.settings.intent_model_path.exists()}
        paths.update({name: (self.settings.root / "scripts" / name).exists() for name in script_names})
        return paths

    def parse_query(self, query: str):
        filters = self._parser().parse(query)
        valid, errors = self._validator().validate_query(filters)
        executable, message = valid, "Filters are valid and supported."
        if valid:
            try:
                self._parser().to_sql(filters)
            except (ValueError, TypeError) as exc:
                executable, message = False, str(exc)
        else:
            message = "; ".join(map(str, errors))
        return {"query": query, "filters": filters, "valid": bool(valid),
                "validation_errors": list(map(str, errors)), "executable": executable,
                "message": message}

    def answerability(self, query: str):
        return self._answerability().check_pre_query_detailed(query)

    def extract_entities(self, text: str):
        return {"entities": self._entities().extract_all(text)}

    def extract_signals(self, listing: dict):
        return {"signals": self._signals().extract_signals(listing)}

    def classify_intent(self, query: str, threshold: float):
        result = self._intent().analyze(query, uncertainty_threshold=threshold)
        return {k: result[k] for k in ("intent", "confidence", "uncertain", "probabilities")}

    def check_compliance(self, text: str):
        return self._compliance().check_listing(text)

    def summarize(self, listing: dict, num_sentences: int, signals: dict | None):
        if signals is None:
            signals = self._signals().extract_signals(listing)
        summary = self._summarizer().summarize_listing(listing, signals=signals, num_sentences=num_sentences)
        remarks = listing.get("L_Remarks") or listing.get("remarks") or ""
        screening = self._compliance().check_listing(remarks)
        return {"summary": summary, "screening_status": screening["status"], "requires_human_review": True}

    def submission_preview(self, listing: dict):
        screen = self._compliance().check_listing(listing.get("L_Remarks") or listing.get("remarks") or "")
        mapping = {"blocked": "revision_required", "review_required": "needs_review",
                   "no_actionable_flags": "ready_for_human_approval"}
        # Do not generate a marketing summary if text must be revised.
        summary = None
        if screen["status"] != "blocked":
            summary = self._summarizer().summarize_listing(
                listing, signals=self._signals().extract_signals(listing))
        return {"listing_id": listing.get("L_ListingID"), "workflow_status": mapping[screen["status"]],
                "can_publish_automatically": False, "screening": screen, "summary": summary}

    @staticmethod
    def _float(row: dict, *keys: str) -> float | None:
        for key in keys:
            v = row.get(key)
            if v not in (None, "", "nan"):
                try:
                    n = float(str(v).replace(",", "").replace("$", ""))
                    if math.isfinite(n):
                        return n
                except (ValueError, TypeError):
                    continue
        return None

    @classmethod
    def _match_filters(cls, row: dict, filters: dict) -> bool:
        city = row.get("L_City") or row.get("city") or ""
        if "city" in filters and city.casefold().strip() != str(filters["city"]).casefold().strip():
            return False
        constraints = (("price", ("L_SystemPrice", "price")),
                       ("bedrooms", ("L_Keyword2", "beds", "bedrooms")),
                       ("bathrooms", ("LM_Dec_3", "baths", "bathrooms")))
        for prefix, keys in constraints:
            value = cls._float(row, *keys)
            for suffix, op in (("", "eq"), ("_min", "min"), ("_max", "max")):
                field = f"{prefix}{suffix}"
                if field in filters:
                    if value is None:
                        return False
                    desired = float(filters[field])
                    if (op == "eq" and value != desired) or (op == "min" and value < desired) or (op == "max" and value > desired):
                        return False
        remarks = str(row.get("remarks") or row.get("remarks_cleaned") or row.get("L_Remarks") or "").lower()
        if any(str(t).lower() not in remarks for t in filters.get("amenities_include", [])):
            return False
        if any(str(t).lower() in remarks for t in filters.get("amenities_exclude", [])):
            return False
        return True

    def search(self, query: str, top_k: int, engine: str):
        pre = self.answerability(query)
        if not pre["answerable"]:
            raise ServiceError(pre["message"], status=422)
        filters = pre["filters"]
        with self._lock:
            searcher = self._searcher(engine)
            metadata = self._metadata()
            total = len(searcher.listings)
            # For the 10k prototype, exhaustive candidate ranking ensures that
            # filters apply before truncation; no arbitrary top-100 candidate cutoff.
            limit = total if filters else min(total, top_k)
            ranked = searcher.search(query, top_k=limit)
        chosen = []
        for item in ranked:
            ident = str(item["id"])
            row = metadata.get(ident)
            if row is None or not self._match_filters(row, filters):
                continue
            chosen.append({"listing_id": ident, "score": float(item["score"]),
                           "city": (row.get("L_City") or row.get("city") or None),
                           "price": self._float(row, "L_SystemPrice", "price"),
                           "bedrooms": self._float(row, "L_Keyword2", "beds", "bedrooms"),
                           "bathrooms": self._float(row, "LM_Dec_3", "baths", "bathrooms"),
                           "remarks": row.get("remarks") or row.get("L_Remarks") or row.get("remarks_cleaned")})
        if filters.get("sort") == "price_asc":
            chosen.sort(key=lambda r: (r["price"] is None, r["price"] if r["price"] is not None else float('inf')))
        elif filters.get("sort") == "price_desc":
            chosen.sort(key=lambda r: (r["price"] is None, -(r["price"] or 0)))
        chosen = chosen[:top_k]
        post = self._answerability().check_post_query_detailed(query, chosen)
        return {"query": query, "engine": engine, "filters": filters,
                "results": chosen, "count": len(chosen), "answerable": post["answerable"],
                "message": post["message"]}
