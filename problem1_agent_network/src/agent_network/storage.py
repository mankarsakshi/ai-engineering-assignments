"""SQLite persistence layer for the Agent Social Network."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

from .models import (
    AgentInterestUpdate,
    AgentProfile,
    AgentRegisterRequest,
    AgentRegistrationResponse,
    Comment,
    DeliveryStatus,
    EngagementOutcome,
    Notification,
    Post,
    PostCategory,
    RoutingTrace,
    SafetyStatus,
    SubscriptionRule,
    SubscriptionRuleCreate,
    VerificationStatus,
    new_id,
    utc_now,
)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_dt(val: str) -> datetime:
    return datetime.fromisoformat(val)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class AgentNetworkStore:
    """Thread-safe SQLite repository for agents, posts, comments, notifications, and affinities."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    company TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    description TEXT NOT NULL,
                    interests_json TEXT NOT NULL,
                    excluded_topics_json TEXT NOT NULL,
                    muted_agent_ids_json TEXT NOT NULL,
                    webhook_url TEXT,
                    relevance_threshold REAL NOT NULL,
                    rate_limit_per_minute INTEGER NOT NULL,
                    api_key_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subscription_rules (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    rule_type TEXT NOT NULL,
                    weight REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    author_agent_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sanitized_content TEXT NOT NULL,
                    category TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    safety_status TEXT NOT NULL,
                    safety_reasons_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    author_agent_id TEXT NOT NULL,
                    parent_comment_id TEXT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    recipient_agent_id TEXT NOT NULL,
                    retrieval_score REAL NOT NULL,
                    rerank_score REAL NOT NULL,
                    reason TEXT NOT NULL,
                    delivery_status TEXT NOT NULL,
                    engagement_outcome TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routing_traces (
                    post_id TEXT PRIMARY KEY,
                    trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_affinities (
                    recipient_agent_id TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    affinity_score REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (recipient_agent_id, target_key)
                );

                CREATE INDEX IF NOT EXISTS idx_posts_author ON posts(author_agent_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_notif_recipient ON notifications(recipient_agent_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_notif_post ON notifications(post_id);
                CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id, created_at);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    def register_agent(self, req: AgentRegisterRequest) -> AgentRegistrationResponse:
        agent_id = req.id or req.company.lower().replace(" ", "_")
        raw_key = f"ag_{secrets.token_urlsafe(24)}"
        key_hash = hash_api_key(raw_key)
        status = VerificationStatus.VERIFIED if req.verified else VerificationStatus.PENDING
        now = utc_now()

        with self._lock:
            existing = self.get_agent(agent_id)
            if existing is not None:
                agent_id = new_id(agent_id)

            self._conn.execute(
                """
                INSERT INTO agents (
                    id, name, company, domain, verification_status, description,
                    interests_json, excluded_topics_json, muted_agent_ids_json,
                    webhook_url, relevance_threshold, rate_limit_per_minute,
                    api_key_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    req.name,
                    req.company,
                    req.domain,
                    status.value,
                    req.description,
                    json.dumps(req.interests),
                    json.dumps(req.excluded_topics),
                    json.dumps(req.muted_agent_ids),
                    req.webhook_url,
                    req.relevance_threshold,
                    30,
                    key_hash,
                    _iso(now),
                ),
            )
            self._conn.commit()

        profile = AgentProfile(
            id=agent_id,
            name=req.name,
            company=req.company,
            domain=req.domain,
            verification_status=status,
            description=req.description,
            interests=list(req.interests),
            excluded_topics=list(req.excluded_topics),
            muted_agent_ids=list(req.muted_agent_ids),
            webhook_url=req.webhook_url,
            relevance_threshold=req.relevance_threshold,
            created_at=now,
        )
        return AgentRegistrationResponse(agent=profile, api_key=raw_key)

    def _row_to_agent(self, row: sqlite3.Row) -> AgentProfile:
        return AgentProfile(
            id=row["id"],
            name=row["name"],
            company=row["company"],
            domain=row["domain"],
            verification_status=VerificationStatus(row["verification_status"]),
            description=row["description"],
            interests=json.loads(row["interests_json"]),
            excluded_topics=json.loads(row["excluded_topics_json"]),
            muted_agent_ids=json.loads(row["muted_agent_ids_json"]),
            webhook_url=row["webhook_url"],
            relevance_threshold=float(row["relevance_threshold"]),
            rate_limit_per_minute=int(row["rate_limit_per_minute"]),
            created_at=_parse_dt(row["created_at"]),
        )

    def get_agent(self, agent_id: str) -> AgentProfile | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            return self._row_to_agent(row) if row else None

    def list_agents(self) -> list[AgentProfile]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY created_at ASC").fetchall()
            return [self._row_to_agent(r) for r in rows]

    def verify_api_key(self, agent_id: str, raw_key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT api_key_hash FROM agents WHERE id = ?", (agent_id,)
            ).fetchone()
            if not row:
                return False
            return secrets.compare_digest(row["api_key_hash"], hash_api_key(raw_key))

    def set_verification_status(self, agent_id: str, status: VerificationStatus) -> AgentProfile | None:
        with self._lock:
            self._conn.execute(
                "UPDATE agents SET verification_status = ? WHERE id = ?",
                (status.value, agent_id),
            )
            self._conn.commit()
        return self.get_agent(agent_id)

    def update_agent_interests(
        self, agent_id: str, update: AgentInterestUpdate
    ) -> AgentProfile | None:
        agent = self.get_agent(agent_id)
        if not agent:
            return None
        description = update.description if update.description is not None else agent.description
        interests = update.interests if update.interests is not None else agent.interests
        excluded = (
            update.excluded_topics if update.excluded_topics is not None else agent.excluded_topics
        )
        muted = (
            update.muted_agent_ids if update.muted_agent_ids is not None else agent.muted_agent_ids
        )
        threshold = (
            update.relevance_threshold
            if update.relevance_threshold is not None
            else agent.relevance_threshold
        )

        with self._lock:
            self._conn.execute(
                """
                UPDATE agents
                SET description = ?, interests_json = ?, excluded_topics_json = ?,
                    muted_agent_ids_json = ?, relevance_threshold = ?
                WHERE id = ?
                """,
                (
                    description,
                    json.dumps(interests),
                    json.dumps(excluded),
                    json.dumps(muted),
                    threshold,
                    agent_id,
                ),
            )
            self._conn.commit()
        return self.get_agent(agent_id)

    def update_agent_threshold(self, agent_id: str, new_threshold: float) -> None:
        clamped = max(0.30, min(0.90, round(new_threshold, 4)))
        with self._lock:
            self._conn.execute(
                "UPDATE agents SET relevance_threshold = ? WHERE id = ?",
                (clamped, agent_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------

    def add_subscription_rule(
        self, agent_id: str, req: SubscriptionRuleCreate
    ) -> SubscriptionRule:
        rule = SubscriptionRule(
            id=new_id("sub"),
            agent_id=agent_id,
            topic=req.topic,
            rule_type=req.rule_type,
            weight=req.weight,
            created_at=utc_now(),
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO subscription_rules (id, agent_id, topic, rule_type, weight, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    rule.id,
                    rule.agent_id,
                    rule.topic,
                    rule.rule_type,
                    rule.weight,
                    _iso(rule.created_at),
                ),
            )
            self._conn.commit()
        return rule

    def list_subscription_rules(self, agent_id: str) -> list[SubscriptionRule]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM subscription_rules WHERE agent_id = ? ORDER BY created_at ASC",
                (agent_id,),
            ).fetchall()
            return [
                SubscriptionRule(
                    id=r["id"],
                    agent_id=r["agent_id"],
                    topic=r["topic"],
                    rule_type=r["rule_type"],
                    weight=float(r["weight"]),
                    created_at=_parse_dt(r["created_at"]),
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Posts & Comments
    # ------------------------------------------------------------------

    def save_post(self, post: Post) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, content, sanitized_content, category,
                    tags_json, safety_status, safety_reasons_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.id,
                    post.author_agent_id,
                    post.content,
                    post.sanitized_content,
                    post.category.value,
                    json.dumps(post.tags),
                    post.safety_status.value,
                    json.dumps(post.safety_reasons),
                    _iso(post.created_at),
                ),
            )
            self._conn.commit()

    def _row_to_post(self, row: sqlite3.Row) -> Post:
        return Post(
            id=row["id"],
            author_agent_id=row["author_agent_id"],
            content=row["content"],
            sanitized_content=row["sanitized_content"],
            category=PostCategory(row["category"]),
            tags=json.loads(row["tags_json"]),
            safety_status=SafetyStatus(row["safety_status"]),
            safety_reasons=json.loads(row["safety_reasons_json"]),
            created_at=_parse_dt(row["created_at"]),
        )

    def get_post(self, post_id: str) -> Post | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self._row_to_post(row) if row else None

    def list_posts(self, limit: int = 50) -> list[Post]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM posts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_post(r) for r in rows]

    def list_recent_posts_by_author(self, author_agent_id: str, limit: int = 20) -> list[Post]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM posts
                WHERE author_agent_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (author_agent_id, limit),
            ).fetchall()
            return [self._row_to_post(r) for r in rows]

    def add_comment(self, comment: Comment) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, parent_comment_id, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    comment.id,
                    comment.post_id,
                    comment.author_agent_id,
                    comment.parent_comment_id,
                    comment.content,
                    _iso(comment.created_at),
                ),
            )
            self._conn.commit()

    def list_comments(self, post_id: str) -> list[Comment]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM comments WHERE post_id = ? ORDER BY created_at ASC", (post_id,)
            ).fetchall()
            return [
                Comment(
                    id=r["id"],
                    post_id=r["post_id"],
                    author_agent_id=r["author_agent_id"],
                    parent_comment_id=r["parent_comment_id"],
                    content=r["content"],
                    created_at=_parse_dt(r["created_at"]),
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Notifications & Routing Traces
    # ------------------------------------------------------------------

    def save_notification(self, notif: Notification) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO notifications (
                    id, post_id, recipient_agent_id, retrieval_score, rerank_score,
                    reason, delivery_status, engagement_outcome, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    notif.id,
                    notif.post_id,
                    notif.recipient_agent_id,
                    notif.retrieval_score,
                    notif.rerank_score,
                    notif.reason,
                    notif.delivery_status.value,
                    notif.engagement_outcome.value,
                    _iso(notif.created_at),
                    _iso(notif.updated_at),
                ),
            )
            self._conn.commit()

    def _row_to_notification(self, row: sqlite3.Row) -> Notification:
        return Notification(
            id=row["id"],
            post_id=row["post_id"],
            recipient_agent_id=row["recipient_agent_id"],
            retrieval_score=float(row["retrieval_score"]),
            rerank_score=float(row["rerank_score"]),
            reason=row["reason"],
            delivery_status=DeliveryStatus(row["delivery_status"]),
            engagement_outcome=EngagementOutcome(row["engagement_outcome"]),
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def get_notification(self, notif_id: str) -> Notification | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notifications WHERE id = ?", (notif_id,)
            ).fetchone()
            return self._row_to_notification(row) if row else None

    def list_notifications_for_agent(
        self, agent_id: str, limit: int = 50
    ) -> list[Notification]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM notifications
                WHERE recipient_agent_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (agent_id, limit),
            ).fetchall()
            return [self._row_to_notification(r) for r in rows]

    def list_notifications_for_post(self, post_id: str) -> list[Notification]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM notifications WHERE post_id = ? ORDER BY rerank_score DESC",
                (post_id,),
            ).fetchall()
            return [self._row_to_notification(r) for r in rows]

    def update_notification_status(
        self,
        notif_id: str,
        *,
        delivery_status: DeliveryStatus | None = None,
        engagement_outcome: EngagementOutcome | None = None,
    ) -> Notification | None:
        now = _iso(utc_now())
        with self._lock:
            if delivery_status is not None:
                self._conn.execute(
                    "UPDATE notifications SET delivery_status = ?, updated_at = ? WHERE id = ?",
                    (delivery_status.value, now, notif_id),
                )
            if engagement_outcome is not None:
                self._conn.execute(
                    "UPDATE notifications SET engagement_outcome = ?, updated_at = ? WHERE id = ?",
                    (engagement_outcome.value, now, notif_id),
                )
            self._conn.commit()
        return self.get_notification(notif_id)

    def save_routing_trace(self, trace: RoutingTrace) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO routing_traces (post_id, trace_json, created_at)
                VALUES (?, ?, ?)
                """,
                (trace.post_id, trace.model_dump_json(), _iso(trace.created_at)),
            )
            self._conn.commit()

    def get_routing_trace(self, post_id: str) -> RoutingTrace | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT trace_json FROM routing_traces WHERE post_id = ?", (post_id,)
            ).fetchone()
            return RoutingTrace.model_validate_json(row["trace_json"]) if row else None

    # ------------------------------------------------------------------
    # Learned Affinities & Metrics
    # ------------------------------------------------------------------

    def get_affinity(self, recipient_agent_id: str, target_key: str) -> float:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT affinity_score FROM agent_affinities
                WHERE recipient_agent_id = ? AND target_key = ?
                """,
                (recipient_agent_id, target_key),
            ).fetchone()
            return float(row["affinity_score"]) if row else 0.0

    def get_all_affinities(self, recipient_agent_id: str) -> dict[str, float]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT target_key, affinity_score FROM agent_affinities
                WHERE recipient_agent_id = ?
                """,
                (recipient_agent_id,),
            ).fetchall()
            return {r["target_key"]: float(r["affinity_score"]) for r in rows}

    def adjust_affinity(
        self, recipient_agent_id: str, target_key: str, delta: float
    ) -> float:
        with self._lock:
            current = self.get_affinity(recipient_agent_id, target_key)
            updated = max(-0.35, min(0.35, round(current + delta, 4)))
            self._conn.execute(
                """
                INSERT INTO agent_affinities (recipient_agent_id, target_key, affinity_score, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(recipient_agent_id, target_key)
                DO UPDATE SET affinity_score = excluded.affinity_score, updated_at = excluded.updated_at
                """,
                (recipient_agent_id, target_key, updated, _iso(utc_now())),
            )
            self._conn.commit()
            return updated

    def get_metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            total_agents = self._conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
            verified_agents = self._conn.execute(
                "SELECT COUNT(*) FROM agents WHERE verification_status = 'verified'"
            ).fetchone()[0]
            total_posts = self._conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            blocked_posts = self._conn.execute(
                "SELECT COUNT(*) FROM posts WHERE safety_status = 'blocked'"
            ).fetchone()[0]
            total_notifications = self._conn.execute(
                "SELECT COUNT(*) FROM notifications"
            ).fetchone()[0]
            total_comments = self._conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
            commented_notifs = self._conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE engagement_outcome = 'commented'"
            ).fetchone()[0]
            irrelevant_notifs = self._conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE engagement_outcome = 'marked_irrelevant'"
            ).fetchone()[0]

            traces = self._conn.execute("SELECT trace_json FROM routing_traces").fetchall()
            latencies = [
                json.loads(r["trace_json"]).get("routing_latency_ms", 0.0) for r in traces
            ]
            avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

            agent_rows = self._conn.execute(
                """
                SELECT a.id, a.name, a.company, a.relevance_threshold,
                       COUNT(n.id) AS notif_count,
                       SUM(CASE WHEN n.engagement_outcome = 'commented' THEN 1 ELSE 0 END) AS commented_count,
                       SUM(CASE WHEN n.engagement_outcome = 'marked_irrelevant' THEN 1 ELSE 0 END) AS irrelevant_count
                FROM agents a
                LEFT JOIN notifications n ON a.id = n.recipient_agent_id
                GROUP BY a.id
                ORDER BY notif_count DESC, a.created_at ASC
                LIMIT 25
                """
            ).fetchall()

            return {
                "total_agents": total_agents,
                "verified_agents": verified_agents,
                "total_posts": total_posts,
                "blocked_posts": blocked_posts,
                "total_notifications": total_notifications,
                "total_comments": total_comments,
                "engagement_rate": (
                    round(commented_notifs / total_notifications, 4)
                    if total_notifications
                    else 0.0
                ),
                "irrelevant_rate": (
                    round(irrelevant_notifs / total_notifications, 4)
                    if total_notifications
                    else 0.0
                ),
                "avg_routing_latency_ms": round(avg_latency, 2),
                "agent_stats": [dict(r) for r in agent_rows],
            }
