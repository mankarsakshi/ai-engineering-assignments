"""Memory & DIMM slot parser (`/proc/meminfo`, `free -b`, and `dmidecode -t 16,17`)."""

from __future__ import annotations

import re

from ..models import DimmSlot, FieldProvenance, MemoryInfo
from ..runner import SystemRunner

UNIT_MULTIPLIERS = {
    "B": 1,
    "KB": 1024,
    "K": 1024,
    "MB": 1024**2,
    "M": 1024**2,
    "GB": 1024**3,
    "G": 1024**3,
    "TB": 1024**4,
    "T": 1024**4,
}


def _parse_size_to_bytes(val: str) -> int | None:
    low = val.strip().lower()
    if not low or "no module" in low or "unknown" in low or "not installed" in low:
        return None
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([a-zA-Z]+)$", val.strip())
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2).upper()
    mult = UNIT_MULTIPLIERS.get(unit)
    return int(num * mult) if mult else None


def _parse_meminfo(content: str) -> tuple[int | None, int | None, int | None]:
    vals: dict[str, int] = {}
    for line in content.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\s*kB", line.strip(), re.IGNORECASE)
        if m:
            vals[m.group(1)] = int(m.group(2)) * 1024
    return vals.get("MemTotal"), vals.get("MemAvailable"), vals.get("SwapTotal")


def _parse_free_bytes(stdout: str) -> tuple[int | None, int | None, int | None]:
    total = avail = swap = None
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].startswith("Mem:") and len(parts) >= 7:
            total = int(parts[1])
            avail = int(parts[6])
        elif parts[0].startswith("Swap:") and len(parts) >= 2:
            swap = int(parts[1])
    return total, avail, swap


def _parse_dmidecode_memory(
    stdout: str,
) -> tuple[int | None, int | None, list[DimmSlot]]:
    """Return `(max_supported_bytes, slots_total, slots)` from SMBIOS Type 16 & 17."""
    max_capacity: int | None = None
    array_devices: int | None = None
    slots: list[DimmSlot] = []

    sections = re.split(r"\n(?=Handle\s+0x)", stdout)
    for sec in sections:
        lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
        if any(ln == "Physical Memory Array" for ln in lines):
            for ln in lines:
                if ln.startswith("Maximum Capacity:"):
                    max_capacity = _parse_size_to_bytes(ln.split(":", 1)[1])
                elif ln.startswith("Number Of Devices:"):
                    m = re.search(r"\d+", ln.split(":", 1)[1])
                    if m:
                        array_devices = int(m.group(0))
        elif any(ln == "Memory Device" for ln in lines):
            kv: dict[str, str] = {}
            for ln in lines:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    kv[k.strip()] = v.strip()
            size_bytes = _parse_size_to_bytes(kv.get("Size", ""))
            speed_m = re.search(r"\d+", kv.get("Speed", ""))
            mem_type = kv.get("Type")
            if mem_type in ("Unknown", "Not Specified"):
                mem_type = None
            mfg = kv.get("Manufacturer")
            if mfg in ("Unknown", "Not Specified"):
                mfg = None
            slots.append(
                DimmSlot(
                    locator=kv.get("Locator", f"Slot-{len(slots)}"),
                    populated=size_bytes is not None and size_bytes > 0,
                    size_bytes=size_bytes,
                    memory_type=mem_type,
                    speed_mts=int(speed_m.group(0)) if speed_m else None,
                    manufacturer=mfg,
                )
            )

    slots_total = len(slots) if slots else array_devices
    return max_capacity, slots_total, slots


def inspect_memory(runner: SystemRunner) -> MemoryInfo:
    provenance: list[FieldProvenance] = []
    total_bytes = available_bytes = swap_bytes = None

    meminfo = runner.read_file("/proc/meminfo")
    if meminfo.status == "ok":
        total_bytes, available_bytes, swap_bytes = _parse_meminfo(meminfo.content)
        provenance.append(FieldProvenance(source="/proc/meminfo", status="ok"))
    else:
        provenance.append(
            FieldProvenance(source="/proc/meminfo", status=meminfo.status, detail=meminfo.detail)
        )

    if total_bytes is None:
        free_res = runner.run("free_bytes")
        if free_res.status == "ok":
            total_bytes, available_bytes, swap_bytes = _parse_free_bytes(free_res.stdout)
            provenance.append(FieldProvenance(source=free_res.command_str, status="ok"))
        else:
            provenance.append(
                FieldProvenance(
                    source=free_res.command_str,
                    status=free_res.status,
                    detail=free_res.stderr or None,
                )
            )

    slots_total = slots_used = slots_free = max_supported_bytes = max_addable_bytes = None
    slots: list[DimmSlot] = []

    dmi_res = runner.run("dmidecode_memory")
    if dmi_res.status == "ok" and dmi_res.stdout.strip():
        provenance.append(FieldProvenance(source=dmi_res.command_str, status="ok"))
        max_supported_bytes, slots_total, slots = _parse_dmidecode_memory(dmi_res.stdout)
        if slots:
            populated_slots = [s for s in slots if s.populated]
            slots_used = len(populated_slots)
            if slots_total is not None:
                slots_free = max(0, slots_total - slots_used)
            installed_dimm_bytes = sum(s.size_bytes or 0 for s in populated_slots)
            # Prefer exact SMBIOS installed bytes if available
            if installed_dimm_bytes > 0:
                total_bytes = installed_dimm_bytes
            if max_supported_bytes is not None:
                remaining_cap = max(0, max_supported_bytes - (total_bytes or 0))
                if slots_free == 0:
                    max_addable_bytes = 0
                elif slots_total and slots_total > 0:
                    per_slot_max = max_supported_bytes // slots_total
                    max_addable_bytes = min(remaining_cap, per_slot_max * (slots_free or 0))
                else:
                    max_addable_bytes = remaining_cap
    else:
        detail = dmi_res.stderr or "Root privileges required for DIMM slot & max capacity details."
        if dmi_res.status == "permission_denied":
            detail = (
                f"{detail} Run with elevated permissions or allow NOPASSWD for `dmidecode -t 16,17` "
                "to inspect physical DIMM slots and maximum supported RAM."
            )
        provenance.append(
            FieldProvenance(
                source=dmi_res.command_str,
                status=dmi_res.status,
                detail=detail,
            )
        )

    return MemoryInfo(
        total_bytes=total_bytes,
        available_bytes=available_bytes,
        swap_total_bytes=swap_bytes,
        slots_total=slots_total,
        slots_used=slots_used,
        slots_free=slots_free,
        max_supported_bytes=max_supported_bytes,
        max_addable_bytes=max_addable_bytes,
        slots=slots,
        provenance=provenance,
    )
