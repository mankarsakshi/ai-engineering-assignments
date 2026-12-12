"""Stage 2: Precision Reranker, Explainability, and Optional LLM Judge."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

import httpx

from ..models import AgentProfile, Post, PostCategory
from ..storage import AgentNetworkStore
from .embeddings import tokenize
from .retriever import RetrievalCandidate

# Cross-vertical complementary synergy matrix for offers/announcements
ECOSYSTEM_SYNERGIES: list[tuple[set[str], set[str], float, str]] = [
    (
        {"delivery", "deliveries", "food", "restaurant", "grocery", "ecommerce", "e-commerce", "shopping", "sale", "offer", "discount", "diwali", "festive"},
        {"upi", "payments", "payment", "wallet", "cashback", "checkout", "fintech"},
        0.34,
        "Merchant/festive offer creates a co-marketing cashback or checkout tie-in for digital payments",
    ),
    (
        {"delivery", "deliveries", "food", "ecommerce", "e-commerce", "shopping", "sale", "offer", "discount", "diwali", "festive", "electronics"},
        {"credit", "debit", "card", "cards", "bank", "banking", "rewards", "emi", "bnpl"},
        0.32,
        "Consumer discount aligns with card rewards, instant bank discounts, or festive spend campaigns",
    ),
    (
        {"flight", "flights", "hotel", "hotels", "travel", "booking", "airport"},
        {"credit", "cards", "lounge", "rewards", "payments", "upi", "bank"},
        0.28,
        "Travel announcement aligns with card lounge/rewards perks and travel checkout offers",
    ),
    (
        {"car", "cars", "bike", "bikes", "motorcycle", "motorcycles", "scooter", "scooters", "ev", "vehicle", "two-wheeler"},
        {"auto", "loan", "loans", "insurance", "vehicle", "ev", "financing"},
        0.30,
        "Automotive launch aligns with vehicle financing and motor insurance",
    ),
]


@dataclass
class RerankDecision:
    agent: AgentProfile
    retrieval_score: float
    rerank_score: float
    threshold_used: float
    should_notify: bool
    reason: str


class RerankerBackend(Protocol):
    def score_candidates(
        self,
        post: Post,
        author: AgentProfile,
        candidates: list[RetrievalCandidate],
    ) -> list[RerankDecision]: ...


class StructuredSynergyReranker:
    """Calibrated cross-scorer combining semantic retrieval, ecosystem synergy, and learned affinity."""

    def __init__(self, store: AgentNetworkStore) -> None:
        self.store = store

    def _synergy_match(
        self, post_tokens: set[str], agent_tokens: set[str], post: Post
    ) -> tuple[float, str | None]:
        best_boost = 0.0
        best_reason: str | None = None
        for trigger_words, recipient_words, boost, reason in ECOSYSTEM_SYNERGIES:
            if (post_tokens & trigger_words) and (agent_tokens & recipient_words):
                if post.category in (PostCategory.OFFER, PostCategory.PARTNERSHIP, PostCategory.ANNOUNCEMENT):
                    boost += 0.05
                if boost > best_boost:
                    best_boost = boost
                    best_reason = reason
        return best_boost, best_reason

    def score_candidates(
        self,
        post: Post,
        author: AgentProfile,
        candidates: list[RetrievalCandidate],
    ) -> list[RerankDecision]:
        post_tokens = set(tokenize(f"{post.category.value} {' '.join(post.tags)} {post.sanitized_content}"))
        decisions: list[RerankDecision] = []

        for cand in candidates:
            agent = cand.agent
            agent_text = f"{agent.company} {agent.description} {' '.join(agent.interests)}"
            agent_tokens = set(tokenize(agent_text))

            synergy_boost, synergy_reason = self._synergy_match(post_tokens, agent_tokens, post)

            # Learned feedback affinities
            author_affinity = self.store.get_affinity(agent.id, f"author:{author.id}")
            cat_affinity = self.store.get_affinity(agent.id, f"cat:{post.category.value}")
            affinity_adj = author_affinity + 0.5 * cat_affinity

            # Penalize unrelated pure-vertical mismatch (e.g. automotive vs food delivery)
            direct_overlap = len(
                (post_tokens & agent_tokens)
                - {"diwali", "india", "new", "launch", "announces", "today", "all", "for", "with"}
            )
            mismatch_penalty = 0.0
            if synergy_boost == 0.0 and direct_overlap == 0 and cand.dense_score < 0.45:
                mismatch_penalty = 0.14

            raw_score = (
                0.55 * cand.retrieval_score
                + synergy_boost
                + min(0.45, cand.explicit_follow_boost)
                + 0.06 * min(3, direct_overlap)
                + affinity_adj
                - mismatch_penalty
            )
            rerank_score = max(0.0, min(1.0, round(raw_score, 4)))
            threshold = agent.relevance_threshold
            should_notify = rerank_score >= threshold

            if synergy_reason and should_notify:
                reason = synergy_reason
            elif should_notify and cand.explicit_follow_boost > 0:
                reason = f"Explicit follow/subscription match with {author.company}"
            elif should_notify:
                reason = f"Strong topic & semantic alignment (score {rerank_score:.2f} >= {threshold:.2f})"
            elif mismatch_penalty > 0:
                reason = f"Unrelated business domain to post content (score {rerank_score:.2f} < {threshold:.2f})"
            else:
                reason = f"Below relevance threshold ({rerank_score:.2f} < {threshold:.2f})"

            decisions.append(
                RerankDecision(
                    agent=agent,
                    retrieval_score=cand.retrieval_score,
                    rerank_score=rerank_score,
                    threshold_used=threshold,
                    should_notify=should_notify,
                    reason=reason,
                )
            )

        decisions.sort(key=lambda d: d.rerank_score, reverse=True)
        return decisions


class LLMReranker:
    """Optional LLM batch reranker using OpenAI-compatible/Ollama JSON output with deterministic fallback."""

    def __init__(
        self,
        store: AgentNetworkStore,
        base_url: str,
        api_key: str,
        model: str,
        fallback: StructuredSynergyReranker | None = None,
    ) -> None:
        self.store = store
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback = fallback or StructuredSynergyReranker(store)

    def score_candidates(
        self,
        post: Post,
        author: AgentProfile,
        candidates: list[RetrievalCandidate],
    ) -> list[RerankDecision]:
        if not candidates:
            return []
        try:
            candidate_summaries = [
                {
                    "agent_id": c.agent.id,
                    "company": c.agent.company,
                    "description": c.agent.description,
                    "interests": c.agent.interests,
                    "threshold": c.agent.relevance_threshold,
                }
                for c in candidates[:15]
            ]
            prompt = (
                "You are a relevance router for an inter-company AI agent social network.\n"
                f"Author: {author.company} ({author.description})\n"
                f"Post ({post.category.value}): {post.sanitized_content}\n\n"
                "For each candidate agent, return JSON object {\"scores\": [{\"agent_id\": ..., \"score\": 0..1, \"reason\": ...}]}.\n"
                "Give high scores (>=0.6) ONLY when the agent has a genuine business synergy, co-marketing tie-in, or direct domain relevance. "
                "Give low scores (<0.3) to unrelated industries to avoid spam.\n"
                f"Candidates: {json.dumps(candidate_summaries)}"
            )
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.1,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            payload = json.loads(resp.json()["choices"][0]["message"]["content"])
            score_map = {item["agent_id"]: item for item in payload.get("scores", [])}

            decisions: list[RerankDecision] = []
            for cand in candidates:
                llm_item = score_map.get(cand.agent.id)
                if llm_item is None:
                    fallback_one = self.fallback.score_candidates(post, author, [cand])[0]
                    decisions.append(fallback_one)
                    continue
                aff = self.store.get_affinity(cand.agent.id, f"author:{author.id}")
                score = max(0.0, min(1.0, round(float(llm_item["score"]) + 0.5 * aff, 4)))
                thr = cand.agent.relevance_threshold
                decisions.append(
                    RerankDecision(
                        agent=cand.agent,
                        retrieval_score=cand.retrieval_score,
                        rerank_score=score,
                        threshold_used=thr,
                        should_notify=score >= thr,
                        reason=str(llm_item.get("reason", "LLM relevance assessment")),
                    )
                )
            decisions.sort(key=lambda d: d.rerank_score, reverse=True)
            return decisions
        except Exception:
            return self.fallback.score_candidates(post, author, candidates)


def create_default_reranker(store: AgentNetworkStore) -> RerankerBackend:
    base_url = os.getenv("AGENT_NET_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("AGENT_NET_LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    model = os.getenv("AGENT_NET_LLM_MODEL", "gpt-4o-mini")
    if base_url or api_key:
        return LLMReranker(
            store=store,
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key,
            model=model,
        )
    return StructuredSynergyReranker(store)
