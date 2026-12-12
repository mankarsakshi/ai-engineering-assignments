"""Allowlisted tool schemas and session-cached dispatcher for LLM tool-calling."""

from __future__ import annotations

from typing import Callable

from .models import ToolExecutionResult
from .parsers import inspect_cpu, inspect_gpu, inspect_memory, inspect_storage, inspect_system
from .runner import SystemRunner
from .safety import SecurityViolationError, validate_tool_invocation

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_cpu",
            "description": "Inspect CPU model, architecture, physical cores, logical threads, clock speeds, virtualization, and cache.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "description": "Bypass session cache and re-probe."}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_memory",
            "description": "Inspect installed RAM, available memory, swap, DIMM slot usage, and maximum board capacity (via /proc/meminfo and dmidecode).",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "description": "Bypass session cache and re-probe."}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_storage",
            "description": "Inspect disks, SSDs/HDDs, NVMe/SATA transport, capacities, and mountpoints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "description": "Bypass session cache and re-probe."}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_gpu",
            "description": "Inspect integrated and discrete GPUs, PCI IDs, kernel drivers, and VRAM when exposed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "description": "Bypass session cache and re-probe."}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_system",
            "description": "Inspect motherboard vendor/model, laptop product name, BIOS version, kernel release, and Linux distribution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "description": "Bypass session cache and re-probe."}
                },
                "additionalProperties": False,
            },
        },
    },
]


class HardwareToolDispatcher:
    """Executes validated read-only hardware tools with per-session caching."""

    def __init__(self, runner: SystemRunner) -> None:
        self.runner = runner
        self._cache: dict[str, ToolExecutionResult] = {}
        self._handlers: dict[str, Callable[[], object]] = {
            "inspect_cpu": lambda: inspect_cpu(self.runner),
            "inspect_memory": lambda: inspect_memory(self.runner),
            "inspect_storage": lambda: inspect_storage(self.runner),
            "inspect_gpu": lambda: inspect_gpu(self.runner),
            "inspect_system": lambda: inspect_system(self.runner),
        }

    def clear_cache(self) -> None:
        self._cache.clear()

    def execute(self, tool_name: str, args: dict | None = None) -> ToolExecutionResult:
        try:
            clean_args = validate_tool_invocation(tool_name, args)
        except SecurityViolationError as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                data={},
                error=str(exc),
            )

        refresh = bool(clean_args.get("refresh", False))
        if not refresh and tool_name in self._cache:
            return self._cache[tool_name]

        parsed = self._handlers[tool_name]()
        dumped = parsed.model_dump()  # type: ignore[attr-defined]
        prov = getattr(parsed, "provenance", [])
        result = ToolExecutionResult(
            tool_name=tool_name,
            ok=True,
            data=dumped,
            provenance=prov,
        )
        self._cache[tool_name] = result
        return result
