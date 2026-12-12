"""Strict allowlisted command and read-only path safety boundaries.

No shell execution (`shell=True`) and no arbitrary command/path parameters are permitted.
"""

from __future__ import annotations

import fnmatch
import posixpath
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class AllowlistedCommand:
    key: str
    binary: str
    args: tuple[str, ...]
    requires_root: bool = False
    description: str = ""


# Immutable static registry of permitted read-only system inspection commands.
ALLOWLISTED_COMMANDS: dict[str, AllowlistedCommand] = {
    "lscpu_json": AllowlistedCommand(
        key="lscpu_json",
        binary="lscpu",
        args=("-J",),
        description="Read CPU topology and capabilities in JSON format",
    ),
    "lscpu_text": AllowlistedCommand(
        key="lscpu_text",
        binary="lscpu",
        args=(),
        description="Fallback CPU topology output",
    ),
    "lsblk_json": AllowlistedCommand(
        key="lsblk_json",
        binary="lsblk",
        args=("-J", "-b", "-o", "NAME,MODEL,TRAN,TYPE,SIZE,ROTA,MOUNTPOINT"),
        description="Read block storage devices in JSON format",
    ),
    "free_bytes": AllowlistedCommand(
        key="free_bytes",
        binary="free",
        args=("-b",),
        description="Read RAM and swap totals in bytes",
    ),
    "lspci_nnk": AllowlistedCommand(
        key="lspci_nnk",
        binary="lspci",
        args=("-nnk",),
        description="List PCI devices with numeric IDs and kernel drivers",
    ),
    "dmidecode_memory": AllowlistedCommand(
        key="dmidecode_memory",
        binary="dmidecode",
        args=("-t", "16,17"),
        requires_root=True,
        description="Read SMBIOS physical memory array and DIMM slot details",
    ),
    "dmidecode_baseboard": AllowlistedCommand(
        key="dmidecode_baseboard",
        binary="dmidecode",
        args=("-t", "baseboard"),
        requires_root=True,
        description="Read SMBIOS motherboard details",
    ),
    "uname_r": AllowlistedCommand(
        key="uname_r",
        binary="uname",
        args=("-r",),
        description="Read Linux kernel release string",
    ),
}


# Strict allowlisted read-only procfs/sysfs/os-release path patterns.
ALLOWLISTED_PATH_PATTERNS: tuple[str, ...] = (
    "/proc/meminfo",
    "/proc/cpuinfo",
    "/etc/os-release",
    "/sys/devices/virtual/dmi/id/board_vendor",
    "/sys/devices/virtual/dmi/id/board_name",
    "/sys/devices/virtual/dmi/id/product_name",
    "/sys/devices/virtual/dmi/id/bios_version",
    "/sys/block/*/queue/rotational",
    "/sys/block/*/device/transport",
    "/sys/block/*/device/model",
    "/sys/block/*/size",
    "/sys/class/drm/card*/device/vendor",
    "/sys/class/drm/card*/device/device",
    "/sys/class/drm/card*/device/mem_info_vram_total",
)


class SecurityViolationError(PermissionError):
    """Raised when a caller attempts to run a non-allowlisted command or path."""


def validate_command_key(command_key: str) -> AllowlistedCommand:
    if command_key not in ALLOWLISTED_COMMANDS:
        raise SecurityViolationError(
            f"Command key '{command_key}' is not in the static read-only allowlist."
        )
    return ALLOWLISTED_COMMANDS[command_key]


def validate_read_path(path: str) -> str:
    """Validate and normalize a read-only Linux sysfs/procfs path against the allowlist."""
    if not path or "\x00" in path or "\\" in path:
        raise SecurityViolationError(f"Invalid path rejected: {path!r}")
    if not path.startswith("/"):
        raise SecurityViolationError(f"Only absolute Linux paths are allowed: {path!r}")
    normalized = posixpath.normpath(path)
    # Reject any traversal components or escape outside /proc, /sys, /etc/os-release
    if ".." in normalized.split("/"):
        raise SecurityViolationError(f"Path traversal rejected: {path!r}")
    if not any(fnmatch.fnmatchcase(normalized, pat) for pat in ALLOWLISTED_PATH_PATTERNS):
        raise SecurityViolationError(
            f"Path '{normalized}' is outside the read-only hardware inspection allowlist."
        )
    return normalized


AllowedInspectTool = Literal[
    "inspect_cpu",
    "inspect_memory",
    "inspect_storage",
    "inspect_gpu",
    "inspect_system",
]

ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "inspect_cpu",
        "inspect_memory",
        "inspect_storage",
        "inspect_gpu",
        "inspect_system",
    }
)


def validate_tool_invocation(tool_name: str, args: dict | None) -> dict:
    """Reject unknown tools or unexpected arguments (e.g. arbitrary shell strings)."""
    if tool_name not in ALLOWED_TOOL_NAMES:
        raise SecurityViolationError(f"Tool '{tool_name}' is not allowlisted.")
    cleaned = dict(args or {})
    allowed_keys = {"refresh"}
    extra = set(cleaned.keys()) - allowed_keys
    if extra:
        raise SecurityViolationError(
            f"Unexpected arguments {sorted(extra)} rejected for tool '{tool_name}'."
        )
    if "refresh" in cleaned and not isinstance(cleaned["refresh"], bool):
        raise SecurityViolationError("'refresh' must be a boolean.")
    return cleaned
