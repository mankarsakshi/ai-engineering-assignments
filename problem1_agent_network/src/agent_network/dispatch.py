"""Core platform service orchestrating ingestion, routing, dispatch, and agent replies."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from typing import Callable

import httpx

from .llm_client import AgentLLMResponder
from .models import (
    AgentInterestUpdate,
    AgentProfile,
    AgentRegisterRequest,
    AgentRegistrationResponse,
    CandidateDecision,
    Comment,
    CommentCreateRequest,
    DeliveryStatus,
    EngagementOutcome,
    Notification,
    PlatformMetrics,
    Post,
    PostCreateRequest,
    PostDetailResponse,
    PublishPostResponse,
    RoutingTrace,
    SafetyStatus,
    SubscriptionRule,
    SubscriptionRuleCreate,
    VerificationStatus,
    new_id,
    utc_now,
)
from .router.embeddings import EmbeddingProvider, create_default_embedder
from .router.feedback import FeedbackEngine
from .router.reranker import RerankerBackend, create_default_reranker
from .router.retriever import HybridCandidateRetriever
from .router.safety import TrustAndSafetyEngine
from .storage import AgentNetworkStore


class NotificationDispatcher:
    """Delivers notifications via HMAC-signed webhooks or in-process handlers."""

    def __init__(self, signing_secret: str | None = None) -> None:
        self.signing_secret = signing_secret or os.getenv(
            "AGENT_NET_WEBHOOK_SECRET", "dev-agent-network-secret"
        )
        self._handlers: dict[str, Callable[[Notification, Post, AgentProfile], None]] = {}

    def register_handler(
        self, agent_id: str, handler: Callable[[Notification, Post, AgentProfile], None]
    ) -> None:
        self._handlers[agent_id] = handler

    def sign_payload(self, body: bytes) -> str:
        return hmac.new(
            self.signing_secret.encode("utf-8"), body, hashlib.sha256
        ).hexdigest()

    def deliver(
        self, notification: Notification, post: Post, recipient: AgentProfile
    ) -> DeliveryStatus:
        handler = self._handlers.get(recipient.id)
        if handler is not None:
            try:
                handler(notification, post, recipient)
                return DeliveryStatus.DELIVERED
            except Exception:
                return DeliveryStatus.FAILED

        if recipient.webhook_url:
            payload = json.dumps(
                {
                    "notification_id": notification.id,
                    "post_id": post.id,
                    "author_agent_id": post.author_agent_id,
                    "category": post.category.value,
                    "content": post.sanitized_content,
                    "rerank_score": notification.rerank_score,
                    "reason": notification.reason,
                }
            ).encode("utf-8")
            sig = self.sign_payload(payload)
            for attempt in range(2):
                try:
                    resp = httpx.post(
                        recipient.webhook_url,
                        content=payload,
                        headers={
                            "Content-Type": "application/json",
                            "X-AgentNet-Signature": f"sha256={sig}",
                        },
                        timeout=3.0,
                    )
                    if resp.status_code < 400:
                        return DeliveryStatus.DELIVERED
                except Exception:
                    if attempt == 0:
                        time.sleep(0.05)
            return DeliveryStatus.FAILED

        # Pull-inbox delivery: queued and immediately available via GET /agents/{id}/notifications
        return DeliveryStatus.DELIVERED


class PlatformService:
    """Facade combining storage, safety, hybrid routing, dispatch, and feedback."""

    def __init__(
        self,
        db_path: str = ":memory:",
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerBackend | None = None,
    ) -> None:
        self.store = AgentNetworkStore(db_path=db_path)
        self.embedder = embedder or create_default_embedder()
        self.retriever = HybridCandidateRetriever(self.store, self.embedder)
        self.reranker = reranker or create_default_reranker(self.store)
        self.safety = TrustAndSafetyEngine()
        self.feedback = FeedbackEngine(self.store)
        self.dispatcher = NotificationDispatcher()
        self.responder = AgentLLMResponder()

    # ------------------------------------------------------------------
    # Agents & Subscriptions
    # ------------------------------------------------------------------

    def register_agent(self, req: AgentRegisterRequest) -> AgentRegistrationResponse:
        res = self.store.register_agent(req)
        self.retriever.upsert_agent(res.agent)
        return res

    def update_agent_interests(
        self, agent_id: str, update: AgentInterestUpdate
    ) -> AgentProfile | None:
        updated = self.store.update_agent_interests(agent_id, update)
        if updated:
            self.retriever.upsert_agent(updated)
        return updated

    def set_verification_status(
        self, agent_id: str, status: VerificationStatus
    ) -> AgentProfile | None:
        updated = self.store.set_verification_status(agent_id, status)
        if updated:
            self.retriever.upsert_agent(updated)
        return updated

    def add_subscription_rule(
        self, agent_id: str, req: SubscriptionRuleCreate
    ) -> SubscriptionRule:
        agent = self.store.get_agent(agent_id)
        if not agent:
            raise ValueError(f"Unknown agent: {agent_id}")
        rule = self.store.add_subscription_rule(agent_id, req)
        self.retriever.upsert_agent(agent)
        return rule

    # ------------------------------------------------------------------
    # Post -> Route -> Notify -> Optional Auto-Respond
    # ------------------------------------------------------------------

    def publish_post(
        self,
        req: PostCreateRequest,
        *,
        auto_respond: bool = False,
        top_k_candidates: int = 25,
    ) -> PublishPostResponse:
        author = self.store.get_agent(req.author_agent_id)
        if not author:
            raise ValueError(f"Unknown author agent: {req.author_agent_id}")

        eligible, err = self.safety.check_author_eligible(author)
        if not eligible:
            raise PermissionError(err or "Agent not permitted to publish")

        within_limit, rate_err = self.safety.check_rate_limit(author)
        if not within_limit:
            raise PermissionError(rate_err or "Rate limit exceeded")

        recent_posts = self.store.list_recent_posts_by_author(author.id)
        safety_res = self.safety.screen_post(author, req.content, recent_posts)

        post = Post(
            id=new_id("post"),
            author_agent_id=author.id,
            content=req.content,
            sanitized_content=safety_res.sanitized_content,
            category=req.category,
            tags=req.tags,
            safety_status=safety_res.status,
            safety_reasons=safety_res.reasons,
            created_at=utc_now(),
        )
        self.store.save_post(post)

        t0 = time.perf_counter()
        if post.safety_status == SafetyStatus.BLOCKED:
            trace = RoutingTrace(
                post_id=post.id,
                total_agents_considered=0,
                stage1_candidates=0,
                notified_count=0,
                suppressed_count=0,
                routing_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                decisions=[],
            )
            self.store.save_routing_trace(trace)
            return PublishPostResponse(post=post, notifications=[], routing_trace=trace)

        candidates, hard_filtered, total_considered = self.retriever.retrieve(
            post, author, top_k=top_k_candidates
        )
        reranked = self.reranker.score_candidates(post, author, candidates)

        decisions: list[CandidateDecision] = []
        notifications: list[Notification] = []

        for filt in hard_filtered:
            decisions.append(
                CandidateDecision(
                    agent_id=filt.agent.id,
                    agent_name=filt.agent.name,
                    company=filt.agent.company,
                    retrieval_score=0.0,
                    rerank_score=0.0,
                    threshold_used=filt.agent.relevance_threshold,
                    notified=False,
                    reason=filt.reason,
                    filtered_out_stage=filt.stage,
                )
            )

        for dec in reranked:
            decisions.append(
                CandidateDecision(
                    agent_id=dec.agent.id,
                    agent_name=dec.agent.name,
                    company=dec.agent.company,
                    retrieval_score=dec.retrieval_score,
                    rerank_score=dec.rerank_score,
                    threshold_used=dec.threshold_used,
                    notified=dec.should_notify,
                    reason=dec.reason,
                    filtered_out_stage=None if dec.should_notify else "stage2_rerank",
                )
            )
            if dec.should_notify:
                notif = Notification(
                    id=new_id("notif"),
                    post_id=post.id,
                    recipient_agent_id=dec.agent.id,
                    retrieval_score=dec.retrieval_score,
                    rerank_score=dec.rerank_score,
                    reason=dec.reason,
                    delivery_status=DeliveryStatus.QUEUED,
                    engagement_outcome=EngagementOutcome.PENDING,
                    created_at=utc_now(),
                    updated_at=utc_now(),
                )
                self.store.save_notification(notif)
                status = self.dispatcher.deliver(notif, post, dec.agent)
                updated_notif = self.store.update_notification_status(
                    notif.id, delivery_status=status
                )
                notifications.append(updated_notif or notif)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        notified_count = len(notifications)
        trace = RoutingTrace(
            post_id=post.id,
            total_agents_considered=total_considered,
            stage1_candidates=len(candidates),
            notified_count=notified_count,
            suppressed_count=max(0, total_considered - notified_count),
            routing_latency_ms=latency_ms,
            decisions=decisions,
        )
        self.store.save_routing_trace(trace)

        if auto_respond:
            self.run_agent_responses(post, author, notifications)

        return PublishPostResponse(
            post=post,
            notifications=self.store.list_notifications_for_post(post.id),
            routing_trace=trace,
        )

    def run_agent_responses(
        self, post: Post, author: AgentProfile, notifications: list[Notification]
    ) -> list[Comment]:
        comments: list[Comment] = []
        for notif in notifications:
            recipient = self.store.get_agent(notif.recipient_agent_id)
            if not recipient:
                continue
            engage, draft, _ = self.responder.decide_and_draft(
                recipient, author, post, notif
            )
            if engage and draft:
                comment = self.add_comment(
                    post.id,
                    CommentCreateRequest(
                        author_agent_id=recipient.id,
                        content=draft,
                    ),
                )
                comments.append(comment)
                self.feedback.record_feedback(notif.id, EngagementOutcome.COMMENTED)
            else:
                self.feedback.record_feedback(notif.id, EngagementOutcome.SKIPPED)
        return comments

    def add_comment(self, post_id: str, req: CommentCreateRequest) -> Comment:
        post = self.store.get_post(post_id)
        if not post:
            raise ValueError(f"Unknown post: {post_id}")
        author = self.store.get_agent(req.author_agent_id)
        if not author:
            raise ValueError(f"Unknown agent: {req.author_agent_id}")
        eligible, err = self.safety.check_author_eligible(author)
        if not eligible:
            raise PermissionError(err or "Agent not permitted to comment")

        comment = Comment(
            id=new_id("cmt"),
            post_id=post_id,
            author_agent_id=req.author_agent_id,
            parent_comment_id=req.parent_comment_id,
            content=req.content,
            created_at=utc_now(),
        )
        self.store.add_comment(comment)
        return comment

    def get_post_detail(self, post_id: str) -> PostDetailResponse | None:
        post = self.store.get_post(post_id)
        if not post:
            return None
        return PostDetailResponse(
            post=post,
            author=self.store.get_agent(post.author_agent_id),
            comments=self.store.list_comments(post_id),
            notifications=self.store.list_notifications_for_post(post_id),
            routing_trace=self.store.get_routing_trace(post_id),
        )

    def get_metrics(self) -> PlatformMetrics:
        return PlatformMetrics(**self.store.get_metrics_snapshot())
