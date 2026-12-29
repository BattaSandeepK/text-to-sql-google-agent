"""Pluggable embedding providers: Gemini Embeddings (google-genai) + Local Hybrid fallback."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import numpy as np

from text_to_sql.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("orders", "total_amount_usd", "sales", "spend", "bookings", "line_total_usd"),
    "sales": ("orders", "revenue", "sales_rep_id", "employees", "total_amount_usd"),
    "spend": ("orders", "total_amount_usd", "customers", "revenue"),
    "customer": ("customers", "company_name", "industry", "tier", "account"),
    "client": ("customers", "company_name", "tier"),
    "region": ("regions", "region_name", "territory", "country_group"),
    "territory": ("regions", "region_name"),
    "quota": ("revenue_targets", "target_revenue_usd", "fiscal_quarter", "attainment"),
    "target": ("revenue_targets", "target_revenue_usd", "fiscal_quarter"),
    "ticket": ("support_tickets", "severity", "resolution_hours", "sla", "incident"),
    "sla": ("support_tickets", "resolution_hours", "severity"),
    "incident": ("support_tickets", "severity", "status"),
    "product": ("products", "sku", "product_name", "category", "order_items"),
    "sku": ("products", "order_items"),
    "employee": ("employees", "full_name", "role", "departments", "headcount"),
    "rep": ("employees", "sales_rep_id", "orders"),
    "staff": ("employees", "departments", "headcount"),
    "department": ("departments", "department_name", "annual_budget_usd", "budget"),
    "budget": ("departments", "annual_budget_usd"),
    "headcount": ("employees", "departments"),
    "monthly": ("order_date", "orders", "trend"),
    "quarter": ("revenue_targets", "fiscal_quarter", "order_date"),
}


def _l2_normalize(vec: list[float] | np.ndarray) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class EmbeddingProvider(ABC):
    """Abstract embedding interface with consistent model ID and dimensionality."""

    model_id: str
    dimensions: int

    @abstractmethod
    def embed_document(self, text: str, title: str | None = None) -> list[float]:
        """Embed a schema slice or few-shot SQL example for indexing."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a natural-language analytical prompt for retrieval."""


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google GenAI embedding provider using gemini-embedding-001 or gemini-embedding-2."""

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str = "gemini-embedding-001",
        dimensions: int = 768,
    ) -> None:
        from google import genai  # local import keeps offline mode lightweight

        self.model_id = model_id
        self.dimensions = dimensions
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def embed_document(self, text: str, title: str | None = None) -> list[float]:
        from google.genai import types

        if self.model_id == "gemini-embedding-2":
            formatted = f"title: {title or 'schema'} | text: {text}"
            config = types.EmbedContentConfig(output_dimensionality=self.dimensions)
            resp = self._client.models.embed_content(
                model=self.model_id,
                contents=formatted,
                config=config,
            )
            return list(resp.embeddings[0].values)

        # gemini-embedding-001 uses task_type and requires L2 normalization below 3072 dims
        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=self.dimensions,
        )
        resp = self._client.models.embed_content(
            model=self.model_id,
            contents=text,
            config=config,
        )
        values = list(resp.embeddings[0].values)
        return _l2_normalize(values) if self.dimensions < 3072 else values

    def embed_query(self, query: str) -> list[float]:
        from google.genai import types

        if self.model_id == "gemini-embedding-2":
            formatted = f"task: code retrieval | query: {query}"
            config = types.EmbedContentConfig(output_dimensionality=self.dimensions)
            resp = self._client.models.embed_content(
                model=self.model_id,
                contents=formatted,
                config=config,
            )
            return list(resp.embeddings[0].values)

        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=self.dimensions,
        )
        resp = self._client.models.embed_content(
            model=self.model_id,
            contents=query,
            config=config,
        )
        values = list(resp.embeddings[0].values)
        return _l2_normalize(values) if self.dimensions < 3072 else values


class LocalHybridEmbeddingProvider(EmbeddingProvider):
    """Deterministic local semantic-lexical hashing embedder for offline/CI execution."""

    def __init__(self, dimensions: int = 384) -> None:
        self.model_id = "local-hybrid-hash-v1"
        self.dimensions = dimensions

    def _tokenize(self, text: str, expand_synonyms: bool = False) -> list[tuple[str, float]]:
        raw_tokens = _TOKEN_RE.findall(text.lower())
        weighted: list[tuple[str, float]] = []
        for tok in raw_tokens:
            if len(tok) <= 1:
                continue
            # Split snake_case identifiers into sub-tokens too
            sub_tokens = [s for s in tok.split("_") if len(s) > 1]
            weighted.append((tok, 1.5 if "_" in tok else 1.0))
            for sub in sub_tokens:
                if sub != tok:
                    weighted.append((sub, 0.85))
            # Character 4-grams capture morphology (customer/customers, revenue/revenues)
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    weighted.append((f"ng:{tok[i:i+4]}", 0.35))
            if expand_synonyms:
                stem = tok.rstrip("s")
                for key in (tok, stem):
                    for syn in _SYNONYMS.get(key, ()):
                        weighted.append((syn, 0.9))
        return weighted

    def _project(self, weighted_tokens: list[tuple[str, float]]) -> list[float]:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        for token, weight in weighted_tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * float(weight)
        # Sublinear TF scaling prevents repeated boilerplate terms from dominating
        vec = np.sign(vec) * np.log1p(np.abs(vec))
        norm = math.sqrt(float(np.dot(vec, vec)))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_document(self, text: str, title: str | None = None) -> list[float]:
        combined = f"{title or ''} {title or ''} {text}"
        return self._project(self._tokenize(combined, expand_synonyms=False))

    def embed_query(self, query: str) -> list[float]:
        return self._project(self._tokenize(query, expand_synonyms=True))


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate Gemini or Local Hybrid embedding provider based on settings."""
    if settings.embedding_backend == "gemini" and settings.gemini_api_key:
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model_id=settings.gemini_embedding_model,
            dimensions=settings.embedding_dimensions,
        )
    return LocalHybridEmbeddingProvider(dimensions=min(settings.embedding_dimensions, 384))
