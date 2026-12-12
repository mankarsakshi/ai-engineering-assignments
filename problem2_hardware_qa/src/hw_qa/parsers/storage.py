"""Storage device parser (`lsblk -J` with `/sys/block/*` fallback)."""

from __future__ import annotations

import json
import re

from ..models import FieldProvenance, StorageDevice, StorageInfo
from ..runner import SystemRunner


def _collect_mountpoints(node: dict) -> list[str]:
    mounts: list[str] = []
    if node.get("mountpoint"):
        mounts.append(str(node["mountpoint"]))
    for child in node.get("children", []) or []:
        mounts.extend(_collect_mountpoints(child))
    return mounts


def _classify_device(name: str, tran: str | None, rota: bool | None) -> tuple[str, bool, str]:
    transport = (tran or "").strip().lower()
    is_nvme = transport == "nvme" or name.startswith("nvme")
    if is_nvme:
        transport = "nvme"
        return transport, True, "SSD (NVMe)"
    if rota is False:
        return transport or "sata", False, f"SSD ({(transport or 'SATA').upper()})"
    if rota is True:
        return transport or "sata", False, "HDD"
    return transport or "unknown", False, "Unknown"


def inspect_storage(runner: SystemRunner) -> StorageInfo:
    provenance: list[FieldProvenance] = []
    devices: list[StorageDevice] = []

    res = runner.run("lsblk_json")
    if res.status == "ok" and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            provenance.append(FieldProvenance(source=res.command_str, status="ok"))
            for dev in data.get("blockdevices", []):
                if dev.get("type") not in ("disk", None):
                    continue
                name = str(dev.get("name", ""))
                if name.startswith("loop") or name.startswith("ram"):
                    continue
                rota_raw = dev.get("rota")
                rota = bool(rota_raw) if rota_raw is not None else None
                tran, is_nvme, media_type = _classify_device(name, dev.get("tran"), rota)
                size_val = dev.get("size")
                devices.append(
                    StorageDevice(
                        name=name,
                        model=dev.get("model").strip() if isinstance(dev.get("model"), str) else None,
                        size_bytes=int(size_val) if size_val is not None else None,
                        transport=tran,
                        is_nvme=is_nvme,
                        is_rotational=rota,
                        media_type=media_type,
                        mountpoints=_collect_mountpoints(dev),
                    )
                )
            return StorageInfo(devices=devices, provenance=provenance)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            provenance.append(
                FieldProvenance(source=res.command_str, status="error", detail=str(exc))
            )
    else:
        provenance.append(
            FieldProvenance(
                source=res.command_str, status=res.status, detail=res.stderr or None
            )
        )

    # Fallback: `/sys/block/*/queue/rotational`
    rota_paths = runner.glob_paths("/sys/block/*/queue/rotational")
    if rota_paths:
        provenance.append(FieldProvenance(source="/sys/block/*", status="ok"))
    for rp in rota_paths:
        m = re.match(r"^/sys/block/([^/]+)/queue/rotational$", rp)
        if not m:
            continue
        name = m.group(1)
        if name.startswith("loop") or name.startswith("ram"):
            continue
        r_res = runner.read_file(rp)
        rota = r_res.content.strip() == "1" if r_res.status == "ok" else None
        t_res = runner.read_file(f"/sys/block/{name}/device/transport")
        tran_raw = t_res.content.strip() if t_res.status == "ok" else None
        m_res = runner.read_file(f"/sys/block/{name}/device/model")
        model = m_res.content.strip() if m_res.status == "ok" else None
        s_res = runner.read_file(f"/sys/block/{name}/size")
        size_bytes = int(s_res.content.strip()) * 512 if s_res.status == "ok" and s_res.content.strip().isdigit() else None
        tran, is_nvme, media_type = _classify_device(name, tran_raw, rota)
        devices.append(
            StorageDevice(
                name=name,
                model=model,
                size_bytes=size_bytes,
                transport=tran,
                is_nvme=is_nvme,
                is_rotational=rota,
                media_type=media_type,
            )
        )

    return StorageInfo(devices=devices, provenance=provenance)
