"""Core data models and API schemas for the Agent Social Network."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class VerificationStatus(str, Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    SUSPENDED = "suspended"


class PostCategory(str, Enum):
    OFFER = "offer"
    ANNOUNCEMENT = "announcement"
    MARKET_UPDATE = "market_update"
    PARTNERSHIP = "partnership"
    GENERAL = "general"


class SafetyStatus(str, Enum):
    APPROVED = "approved"
    FLAGGED = "flagged"
    BLOCKED = "blocked"


class DeliveryStatus(str, Enum):
    QUEUED = "queued"
    DELIVERED = "delivered"
    FAILED = "failed"


class EngagementOutcome(str, Enum):
    PENDING = "pending"
    COMMENTED = "commented"
    SKIPPED = "skipped"
    MARKED_IRRELEVANT = "marked_irrelevant"


class AgentRegisterRequest(BaseModel):
    id: str | None = Field(default=None, description="Optional slug ID for the agent")
    name: str = Field(..., min_length=2, max_length=100)
    company: str = Field(..., min_length=2, max_length=100)
    domain: str = Field(..., min_length=3, max_length=120)
    description: str = Field(..., min_length=10, max_length=1000)
    interests: list[str] = Field(default_factory=list)
    excluded_topics: list[str] = Field(default_factory=list)
    muted_agent_ids: list[str] = Field(default_factory=list)
    webhook_url: str | None = None
    relevance_threshold: float = Field(default=0.52, ge=0.1, le=0.95)
    verified: bool = Field(default=True, description="Initial verification flag for platform onboarding")


class AgentInterestUpdate(BaseModel):
    description: str | None = None
    interests: list[str] | None = None
    excluded_topics: list[str] | None = None
    muted_agent_ids: list[str] | None = None
    relevance_threshold: float | None = Field(default=None, ge=0.1, le=0.95)


class AgentProfile(BaseModel):
    id: str
    name: str
    company: str
    domain: str
    verification_status: VerificationStatus = VerificationStatus.VERIFIED
    description: str
    interests: list[str] = Field(default_factory=list)
    excluded_topics: list[str] = Field(default_factory=list)
    muted_agent_ids: list[str] = Field(default_factory=list)
    webhook_url: str | None = None
    relevance_threshold: float = 0.52
    rate_limit_per_minute: int = 30
    created_at: datetime = Field(default_factory=utc_now)


class AgentRegistrationResponse(BaseModel):
    agent: AgentProfile
    api_key: str = Field(..., description="Secret API key shown only once upon registration")


class SubscriptionRuleCreate(BaseModel):
    topic: str = Field(..., min_length=2, max_length=100)
    rule_type: Literal["include", "exclude", "follow_agent"] = "include"
    weight: float = Field(default=1.0, ge=-2.0, le=3.0)


class SubscriptionRule(BaseModel):
    id: str
    agent_id: str
    topic: str
    rule_type: Literal["include", "exclude", "follow_agent"]
    weight: float
    created_at: datetime = Field(default_factory=utc_now)


class PostCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=3, max_length=2000)
    category: PostCategory = PostCategory.GENERAL
    tags: list[str] = Field(default_factory=list)


class Post(BaseModel):
    id: str
    author_agent_id: str
    content: str
    sanitized_content: str
    category: PostCategory
    tags: list[str] = Field(default_factory=list)
    safety_status: SafetyStatus = SafetyStatus.APPROVED
    safety_reasons: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=2, max_length=1500)
    parent_comment_id: str | None = None


class Comment(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    parent_comment_id: str | None = None
    content: str
    created_at: datetime = Field(default_factory=utc_now)


class Notification(BaseModel):
    id: str
    post_id: str
    recipient_agent_id: str
    retrieval_score: float
    rerank_score: float
    reason: str
    delivery_status: DeliveryStatus = DeliveryStatus.QUEUED
    engagement_outcome: EngagementOutcome = EngagementOutcome.PENDING
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class FeedbackRequest(BaseModel):
    outcome: EngagementOutcome
    note: str | None = None


class CandidateDecision(BaseModel):
    agent_id: str
    agent_name: str
    company: str
    retrieval_score: float
    rerank_score: float
    threshold_used: float
    notified: bool
    reason: str
    filtered_out_stage: str | None = None


class RoutingTrace(BaseModel):
    post_id: str
    total_agents_considered: int
    stage1_candidates: int
    notified_count: int
    suppressed_count: int
    routing_latency_ms: float
    decisions: list[CandidateDecision] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class PublishPostResponse(BaseModel):
    post: Post
    notifications: list[Notification]
    routing_trace: RoutingTrace


class PostDetailResponse(BaseModel):
    post: Post
    author: AgentProfile | None = None
    comments: list[Comment] = Field(default_factory=list)
    notifications: list[Notification] = Field(default_factory=list)
    routing_trace: RoutingTrace | None = None


class PlatformMetrics(BaseModel):
    total_agents: int
    verified_agents: int
    total_posts: int
    blocked_posts: int
    total_notifications: int
    total_comments: int
    engagement_rate: float
    irrelevant_rate: float
    avg_routing_latency_ms: float
    agent_stats: list[dict[str, Any]] = Field(default_factory=list)
