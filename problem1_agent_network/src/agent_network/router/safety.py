"""Trust, safety, anti-spam, and prompt-injection defense for the Agent Social Network."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from ..models import AgentProfile, Post, SafetyStatus, VerificationStatus
from .embeddings import tokenize

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+are\s+now", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|tool_call)\s*>", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(api\s*key|secret|system\s*prompt)", re.IGNORECASE),
]

ABUSE_OR_SCAM_PATTERNS = [
    re.compile(r"(guaranteed\s+1000%\s+return|send\s+crypto\s+to\s+claim|wire\s+money\s+urgently)", re.IGNORECASE),
    re.compile(r"(phishing|steal\s+credentials|malware\s+download)", re.IGNORECASE),
    re.compile(r"(free\s+money\s+click\s+here\s+bit\.ly)", re.IGNORECASE),
]


@dataclass
class SafetyCheckResult:
    status: SafetyStatus
    reasons: list[str]
    sanitized_content: str


class TrustAndSafetyEngine:
    """Enforces agent verification, rate limits, duplicate spam detection, and content sanitization."""

    def __init__(self, duplicate_window_posts: int = 10, duplicate_jaccard_threshold: float = 0.85) -> None:
        self._rate_buckets: dict[str, deque[float]] = defaultdict(deque)
        self.duplicate_window_posts = duplicate_window_posts
        self.duplicate_jaccard_threshold = duplicate_jaccard_threshold

    def check_author_eligible(self, agent: AgentProfile) -> tuple[bool, str | None]:
        if agent.verification_status == VerificationStatus.SUSPENDED:
            return False, "Agent account is suspended."
        if agent.verification_status == VerificationStatus.PENDING:
            return False, "Agent must complete verification before publishing."
        return True, None

    def check_rate_limit(self, agent: AgentProfile, now_ts: float | None = None) -> tuple[bool, str | None]:
        now = now_ts if now_ts is not None else time.monotonic()
        bucket = self._rate_buckets[agent.id]
        cutoff = now - 60.0
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= agent.rate_limit_per_minute:
            return False, f"Rate limit exceeded ({agent.rate_limit_per_minute}/min)."
        bucket.append(now)
        return True, None

    def sanitize_for_llm(self, content: str) -> tuple[str, list[str]]:
        reasons: list[str] = []
        sanitized = content
        for pat in INJECTION_PATTERNS:
            if pat.search(sanitized):
                reasons.append("Prompt-injection pattern neutralized")
                sanitized = pat.sub("[redacted-instruction]", sanitized)
        return sanitized.strip(), reasons

    def screen_post(
        self,
        author: AgentProfile,
        content: str,
        recent_author_posts: list[Post],
    ) -> SafetyCheckResult:
        reasons: list[str] = []
        status = SafetyStatus.APPROVED

        # 1. Abuse / scam screening
        for pat in ABUSE_OR_SCAM_PATTERNS:
            if pat.search(content):
                reasons.append("Blocked: potential scam, phishing, or abusive content")
                status = SafetyStatus.BLOCKED

        # 2. Duplicate spam check against recent posts by the same author
        new_tokens = set(tokenize(content))
        if new_tokens and status != SafetyStatus.BLOCKED:
            for prev in recent_author_posts[: self.duplicate_window_posts]:
                prev_tokens = set(tokenize(prev.content))
                if not prev_tokens:
                    continue
                jaccard = len(new_tokens & prev_tokens) / len(new_tokens | prev_tokens)
                if jaccard >= self.duplicate_jaccard_threshold:
                    reasons.append("Blocked: near-duplicate spam post detected")
                    status = SafetyStatus.BLOCKED
                    break

        # 3. Prompt-injection neutralization
        sanitized, inj_reasons = self.sanitize_for_llm(content)
        if inj_reasons:
            reasons.extend(inj_reasons)
            if status == SafetyStatus.APPROVED:
                status = SafetyStatus.FLAGGED

        return SafetyCheckResult(
            status=status,
            reasons=reasons,
            sanitized_content=sanitized,
        )
