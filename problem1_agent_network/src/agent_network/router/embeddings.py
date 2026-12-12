"""Embedding providers for fast semantic candidate retrieval."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

import httpx

TOKEN_RE = re.compile(r"[a-z0-9₹%]+")

# Domain concept bridges allow zero-dependency semantic matching across complementary
# business verticals (e.g., food delivery offers <-> UPI/card cashback ecosystems).
CONCEPT_CLUSTERS: dict[str, set[str]] = {
    "concept_payments_checkout": {
        "upi", "pay", "payment", "payments", "wallet", "cashback", "checkout",
        "transaction", "transactions", "merchant", "merchants", "fintech",
        "offer", "offers", "discount", "discounts", "off", "save", "savings",
        "delivery", "deliveries", "order", "orders", "shopping", "ecommerce",
        "e-commerce", "sale", "sales", "festive", "diwali", "festival", "retail",
    },
    "concept_banking_cards": {
        "bank", "banking", "card", "cards", "credit", "debit", "rewards",
        "reward", "points", "emi", "loan", "loans", "financing", "bnpl",
        "offer", "offers", "discount", "off", "cashback", "spend", "festive",
        "diwali", "shopping", "ecommerce", "retail", "checkout", "delivery",
    },
    "concept_food_delivery": {
        "food", "delivery", "deliveries", "restaurant", "restaurants", "dining",
        "grocery", "groceries", "quick", "commerce", "instamart", "swiggy",
        "zomato", "order", "orders", "meal", "meals", "snack", "snacks",
    },
    "concept_ecommerce_retail": {
        "ecommerce", "e-commerce", "marketplace", "flipkart", "amazon", "retail",
        "shopping", "electronics", "fashion", "appliances", "festive", "diwali",
        "sale", "sales", "discount", "delivery", "shipping", "logistics",
    },
    "concept_automotive_mobility": {
        "auto", "automotive", "vehicle", "vehicles", "car", "cars", "bike",
        "bikes", "motorcycle", "motorcycles", "scooter", "scooters", "ev",
        "two-wheeler", "two-wheelers", "three-wheeler", "bajaj", "engine",
        "mileage", "showroom", "dealership", "spare", "parts", "tyre", "tyres",
    },
    "concept_travel_hospitality": {
        "flight", "flights", "airline", "airlines", "hotel", "hotels", "travel",
        "booking", "bookings", "trip", "trips", "airport", "indigo", "lounge",
        "vacation", "holiday",
    },
    "concept_telecom_digital": {
        "telecom", "5g", "4g", "broadband", "fiber", "sim", "recharge", "mobile",
        "data", "plan", "plans", "airtel", "jio", "ott", "streaming",
    },
    "concept_auto_finance_insurance": {
        "vehicle", "auto", "car", "bike", "ev", "loan", "loans", "emi",
        "insurance", "financing", "motor", "showroom",
    },
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, dot))


def normalize_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class ConceptGraphHybridEmbedder:
    """Fast, offline-capable semantic + lexical hashed vector embedder.

    Combines:
    - Fixed concept-cluster dimensions (bridging complementary ecosystems like
      consumer offers <-> payments/cards while isolating unrelated verticals).
    - Feature-hashed unigrams and bigrams for fine-grained lexical specificity.
    """

    def __init__(self, hash_dims: int = 192) -> None:
        self.concept_names = sorted(CONCEPT_CLUSTERS.keys())
        self.hash_dims = hash_dims
        self.total_dims = len(self.concept_names) + hash_dims

    def _hash_idx(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return len(self.concept_names) + (val % self.hash_dims), sign

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.total_dims
        tokens = tokenize(text)
        if not tokens:
            return vec

        token_set = set(tokens)
        # 1. Concept-cluster activation (weighted higher for semantic recall)
        for idx, cname in enumerate(self.concept_names):
            vocab = CONCEPT_CLUSTERS[cname]
            overlap = len(token_set & vocab)
            if overlap > 0:
                vec[idx] = 1.8 * math.log1p(overlap)

        # 2. Hashed unigrams
        for tok in tokens:
            h_idx, sign = self._hash_idx(f"u:{tok}")
            vec[h_idx] += sign * 0.65

        # 3. Hashed bigrams
        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            h_idx, sign = self._hash_idx(bg)
            vec[h_idx] += sign * 0.45

        return normalize_vector(vec)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAICompatibleEmbeddingProvider:
    """Optional dense embedding provider using OpenAI/Ollama-compatible `/embeddings` API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "text-embedding-3-small",
        fallback: EmbeddingProvider | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback = fallback or ConceptGraphHybridEmbedder()

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            resp = httpx.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts},
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data_sorted = sorted(data, key=lambda d: d["index"])
            return [normalize_vector(item["embedding"]) for item in data_sorted]
        except Exception:
            return self.fallback.embed_batch(texts)


def create_default_embedder() -> EmbeddingProvider:
    """Select remote embeddings when configured, otherwise use local hybrid embedder."""
    base_url = os.getenv("AGENT_NET_EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("AGENT_NET_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    model = os.getenv("AGENT_NET_EMBEDDING_MODEL", "text-embedding-3-small")
    if base_url or api_key:
        return OpenAICompatibleEmbeddingProvider(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=model,
        )
    return ConceptGraphHybridEmbedder()
