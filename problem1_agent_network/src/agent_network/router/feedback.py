"""Stage 4: Engagement feedback loop and online relevance calibration."""

from __future__ import annotations

from ..models import EngagementOutcome, Notification
from ..storage import AgentNetworkStore


class FeedbackEngine:
    """Learns from notification -> comment conversions vs. skips/irrelevant signals."""

    def __init__(self, store: AgentNetworkStore) -> None:
        self.store = store

    def record_feedback(
        self, notification_id: str, outcome: EngagementOutcome
    ) -> Notification | None:
        notif = self.store.get_notification(notification_id)
        if not notif:
            return None
        updated = self.store.update_notification_status(
            notification_id, engagement_outcome=outcome
        )
        post = self.store.get_post(notif.post_id)
        agent = self.store.get_agent(notif.recipient_agent_id)
        if not post or not agent:
            return updated

        author_key = f"author:{post.author_agent_id}"
        cat_key = f"cat:{post.category.value}"

        if outcome == EngagementOutcome.COMMENTED:
            # Positive signal: boost affinity with this author/category and gently relax threshold
            self.store.adjust_affinity(agent.id, author_key, +0.08)
            self.store.adjust_affinity(agent.id, cat_key, +0.05)
            # Only slightly lower threshold if we're currently strict
            if agent.relevance_threshold > 0.45:
                self.store.update_agent_threshold(agent.id, agent.relevance_threshold - 0.015)

        elif outcome == EngagementOutcome.MARKED_IRRELEVANT:
            # Explicit negative signal: penalize affinity and tighten threshold to curb spam
            self.store.adjust_affinity(agent.id, author_key, -0.10)
            self.store.adjust_affinity(agent.id, cat_key, -0.06)
            self.store.update_agent_threshold(agent.id, agent.relevance_threshold + 0.05)

        elif outcome == EngagementOutcome.SKIPPED:
            # Mild negative signal: small threshold nudge upward if recipient ignores borderline posts
            self.store.adjust_affinity(agent.id, author_key, -0.02)
            if notif.rerank_score < agent.relevance_threshold + 0.12:
                self.store.update_agent_threshold(agent.id, agent.relevance_threshold + 0.02)

        return updated
