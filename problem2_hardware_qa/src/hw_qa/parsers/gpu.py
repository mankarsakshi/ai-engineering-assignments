"""GPU hardware parser (`lspci -nnk` + `/sys/class/drm` VRAM probe)."""

from __future__ import annotations

import re

from ..models import FieldProvenance, GpuDevice, GpuInfo
from ..runner import SystemRunner

GPU_HEADER_RE = re.compile(
    r"^([0-9a-fA-F]{2,4}:[0-9a-fA-F]{2}\.\d)\s+"
    r"(VGA compatible controller|3D controller|Display controller)"
    r"(?:\s+\[[0-9a-fA-F]{4}\])?:\s+(.+?)(?:\s+\[([0-9a-fA-F]{4}:[0-9a-fA-F]{4})\])?(?:\s+\(rev\s+[^)]+\))?$"
)


def _infer_vendor(model: str, pci_id: str | None) -> str | None:
    if pci_id:
        pid = pci_id.lower()
        if pid.startswith("10de:"):
            return "NVIDIA"
        if pid.startswith("1002:"):
            return "AMD"
        if pid.startswith("8086:"):
            return "Intel"
    low = model.lower()
    if re.search(r"\bnvidia\b", low):
        return "NVIDIA"
    if re.search(r"\b(amd|ati|radeon)\b", low):
        return "AMD"
    if re.search(r"\bintel\b", low):
        return "Intel"
    return None


def inspect_gpu(runner: SystemRunner) -> GpuInfo:
    provenance: list[FieldProvenance] = []
    devices: list[GpuDevice] = []

    res = runner.run("lspci_nnk")
    if res.status == "ok" and res.stdout.strip():
        provenance.append(FieldProvenance(source=res.command_str, status="ok"))
        current: GpuDevice | None = None
        for raw_line in res.stdout.splitlines():
            if not raw_line.startswith(("\t", " ")):
                if current is not None:
                    devices.append(current)
                    current = None
                m = GPU_HEADER_RE.match(raw_line.strip())
                if m:
                    slot, _, desc, pci_id = m.groups()
                    current = GpuDevice(
                        pci_slot=slot,
                        vendor=_infer_vendor(desc, pci_id),
                        model=desc.strip(),
                        pci_id=pci_id,
                    )
            elif current is not None:
                stripped = raw_line.strip()
                if stripped.startswith("Kernel driver in use:"):
                    current.driver = stripped.split(":", 1)[1].strip()
        if current is not None:
            devices.append(current)
    else:
        provenance.append(
            FieldProvenance(
                source=res.command_str, status=res.status, detail=res.stderr or None
            )
        )

    # Optional VRAM check from sysfs (typically exposed by amdgpu / some drivers)
    vram_paths = runner.glob_paths("/sys/class/drm/card*/device/mem_info_vram_total")
    for vp in vram_paths:
        vr = runner.read_file(vp)
        if vr.status == "ok" and vr.content.strip().isdigit():
            vram_val = int(vr.content.strip())
            # Attach to discrete GPU first if multiple exist, else first GPU
            discrete = [d for d in devices if d.vendor in ("NVIDIA", "AMD")]
            target = discrete[0] if discrete else (devices[0] if devices else None)
            if target and target.vram_bytes is None:
                target.vram_bytes = vram_val
                provenance.append(FieldProvenance(source=vp, status="ok"))

    return GpuInfo(devices=devices, provenance=provenance)
