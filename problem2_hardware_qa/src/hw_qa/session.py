"""Conversation session state for multi-turn follow-up hardware Q&A."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationSession:
    messages: list[dict] = field(default_factory=list)
    last_tools_used: list[str] = field(default_factory=list)
    tool_audit_log: list[dict] = field(default_factory=list)

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def record_tool_call(self, tool_name: str, ok: bool, cached: bool = False) -> None:
        self.tool_audit_log.append(
            {"tool_name": tool_name, "ok": ok, "cached": cached}
        )
