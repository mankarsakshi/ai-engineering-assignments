"""Stage 1: Fast hybrid candidate retrieval (BM25 + Dense Vector + Hard Exclusions)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..models import AgentProfile, Post, VerificationStatus
from ..storage import AgentNetworkStore
from .embeddings import EmbeddingProvider, cosine_similarity, tokenize


@dataclass
class RetrievalCandidate:
    agent: AgentProfile
    retrieval_score: float
    dense_score: float
    lexical_score: float
    explicit_follow_boost: float


@dataclass
class FilteredCandidate:
    agent: AgentProfile
    stage: str
    reason: str


class HybridCandidateRetriever:
    """Sub-linear candidate retrieval scaling to thousands of agents.

    Maintains an in-memory inverted lexical index and dense agent-profile embedding
    cache synchronized with the underlying store.
    """

    def __init__(self, store: AgentNetworkStore, embedder: EmbeddingProvider) -> None:
        self.store = store
        self.embedder = embedder
        self._agent_embeddings: dict[str, list[float]] = {}
        self._agent_tokens: dict[str, Counter[str]] = {}
        self._inverted_index: dict[str, set[str]] = defaultdict(set)
        self._doc_lengths: dict[str, int] = {}
        self._avg_doc_len: float = 1.0
        self.rebuild_index()

    def _agent_profile_text(self, agent: AgentProfile) -> str:
        interests = ", ".join(agent.interests)
        rules = self.store.list_subscription_rules(agent.id)
        extra_includes = ", ".join(r.topic for r in rules if r.rule_type == "include")
        return f"{agent.company} {agent.name} ({agent.domain}): {agent.description}. Interests: {interests}. {extra_includes}".strip()

    def upsert_agent(self, agent: AgentProfile) -> None:
        text = self._agent_profile_text(agent)
        vec = self.embedder.embed(text)
        tokens = tokenize(text)
        # Remove old inverted index entries
        old_tokens = self._agent_tokens.get(agent.id)
        if old_tokens:
            for tok in old_tokens:
                self._inverted_index[tok].discard(agent.id)

        self._agent_embeddings[agent.id] = vec
        counts = Counter(tokens)
        self._agent_tokens[agent.id] = counts
        self._doc_lengths[agent.id] = max(1, len(tokens))
        for tok in counts:
            self._inverted_index[tok].add(agent.id)

        if self._doc_lengths:
            self._avg_doc_len = sum(self._doc_lengths.values()) / len(self._doc_lengths)

    def rebuild_index(self) -> None:
        self._agent_embeddings.clear()
        self._agent_tokens.clear()
        self._inverted_index.clear()
        self._doc_lengths.clear()
        agents = self.store.list_agents()
        if not agents:
            self._avg_doc_len = 1.0
            return
        texts = [self._agent_profile_text(a) for a in agents]
        vectors = self.embedder.embed_batch(texts)
        for agent, text, vec in zip(agents, texts, vectors):
            tokens = tokenize(text)
            counts = Counter(tokens)
            self._agent_embeddings[agent.id] = vec
            self._agent_tokens[agent.id] = counts
            self._doc_lengths[agent.id] = max(1, len(tokens))
            for tok in counts:
                self._inverted_index[tok].add(agent.id)
        self._avg_doc_len = sum(self._doc_lengths.values()) / max(1, len(self._doc_lengths))

    def _bm25_scores(self, query_tokens: list[str], total_docs: int) -> dict[str, float]:
        if not query_tokens or total_docs == 0:
            return {}
        k1 = 1.4
        b = 0.75
        scores: dict[str, float] = defaultdict(float)
        unique_q = set(query_tokens)
        for tok in unique_q:
            postings = self._inverted_index.get(tok)
            if not postings:
                continue
            df = len(postings)
            idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            for agent_id in postings:
                tf = self._agent_tokens[agent_id].get(tok, 0)
                dl = self._doc_lengths.get(agent_id, 1)
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_doc_len))
                scores[agent_id] += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
        if not scores:
            return {}
        max_score = max(scores.values())
        if max_score <= 0:
            return {}
        return {aid: min(1.0, val / max(max_score, 2.5)) for aid, val in scores.items()}

    def _matches_excluded_topic(self, agent: AgentProfile, post_text_lower: str, post_tokens: set[str]) -> str | None:
        rules = self.store.list_subscription_rules(agent.id)
        excludes = list(agent.excluded_topics) + [
            r.topic for r in rules if r.rule_type == "exclude"
        ]
        for topic in excludes:
            t_low = topic.strip().lower()
            if not t_low:
                continue
            if " " in t_low:
                if t_low in post_text_lower:
                    return topic
            else:
                if t_low in post_tokens:
                    return topic
        return None

    def retrieve(
        self,
        post: Post,
        author: AgentProfile,
        top_k: int = 25,
    ) -> tuple[list[RetrievalCandidate], list[FilteredCandidate], int]:
        """Return `(top_candidates, hard_filtered, total_agents_considered)`."""
        all_agents = self.store.list_agents()
        post_text = f"{post.category.value} {' '.join(post.tags)} {post.sanitized_content}"
        post_text_lower = post_text.lower()
        post_tokens = tokenize(post_text)
        post_token_set = set(post_tokens)
        post_vec = self.embedder.embed(post_text)

        bm25 = self._bm25_scores(post_tokens, len(all_agents))
        candidates: list[RetrievalCandidate] = []
        filtered: list[FilteredCandidate] = []

        for agent in all_agents:
            if agent.id == author.id:
                continue
            if agent.verification_status == VerificationStatus.SUSPENDED:
                filtered.append(
                    FilteredCandidate(agent=agent, stage="stage1_trust", reason="Recipient agent is suspended")
                )
                continue
            if author.id in agent.muted_agent_ids:
                filtered.append(
                    FilteredCandidate(agent=agent, stage="stage1_muted", reason=f"Muted author {author.company}")
                )
                continue
            excl = self._matches_excluded_topic(agent, post_text_lower, post_token_set)
            if excl:
                filtered.append(
                    FilteredCandidate(
                        agent=agent,
                        stage="stage1_excluded",
                        reason=f"Matched excluded topic '{excl}'",
                    )
                )
                continue

            if agent.id not in self._agent_embeddings:
                self.upsert_agent(agent)

            dense = cosine_similarity(post_vec, self._agent_embeddings[agent.id])
            lex = bm25.get(agent.id, 0.0)

            follow_boost = 0.0
            for rule in self.store.list_subscription_rules(agent.id):
                if rule.rule_type == "follow_agent" and rule.topic.lower() in (
                    author.id.lower(),
                    author.company.lower(),
                ):
                    follow_boost = max(follow_boost, 0.25 * rule.weight)

            combined = min(1.0, 0.65 * dense + 0.35 * lex + follow_boost)
            candidates.append(
                RetrievalCandidate(
                    agent=agent,
                    retrieval_score=round(combined, 4),
                    dense_score=round(dense, 4),
                    lexical_score=round(lex, 4),
                    explicit_follow_boost=round(follow_boost, 4),
                )
            )

        candidates.sort(key=lambda c: c.retrieval_score, reverse=True)
        return candidates[:top_k], filtered, max(0, len(all_agents) - 1)
