"""CPU hardware parser (`lscpu -J` -> `lscpu` -> `/proc/cpuinfo`)."""

from __future__ import annotations

import json
import re

from ..models import CpuInfo, FieldProvenance
from ..runner import SystemRunner


def _to_int(val: str | None) -> int | None:
    if not val:
        return None
    m = re.search(r"\d+", val)
    return int(m.group(0)) if m else None


def _to_float(val: str | None) -> float | None:
    if not val:
        return None
    m = re.search(r"\d+(?:\.\d+)?", val)
    return float(m.group(0)) if m else None


def _parse_kv_lines(text: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip().rstrip(":")] = v.strip()
    return kv


def inspect_cpu(runner: SystemRunner) -> CpuInfo:
    provenance: list[FieldProvenance] = []

    res_json = runner.run("lscpu_json")
    if res_json.status == "ok" and res_json.stdout.strip():
        try:
            raw = json.loads(res_json.stdout)
            entries = {
                item["field"].rstrip(":").strip(): str(item["data"]).strip()
                for item in raw.get("lscpu", [])
                if "field" in item and "data" in item
            }
            provenance.append(FieldProvenance(source=res_json.command_str, status="ok"))
            threads_per_core = _to_int(entries.get("Thread(s) per core")) or 1
            cores_per_socket = _to_int(entries.get("Core(s) per socket"))
            sockets = _to_int(entries.get("Socket(s)")) or 1
            physical = cores_per_socket * sockets if cores_per_socket else None
            logical = _to_int(entries.get("CPU(s)"))
            if physical is None and logical is not None:
                physical = max(1, logical // threads_per_core)
            return CpuInfo(
                model_name=entries.get("Model name"),
                architecture=entries.get("Architecture"),
                vendor=entries.get("Vendor ID"),
                physical_cores=physical,
                logical_threads=logical,
                sockets=sockets,
                min_mhz=_to_float(entries.get("CPU min MHz")),
                max_mhz=_to_float(entries.get("CPU max MHz")),
                virtualization=entries.get("Virtualization"),
                l3_cache=entries.get("L3 cache"),
                provenance=provenance,
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            provenance.append(
                FieldProvenance(source=res_json.command_str, status="error", detail=str(exc))
            )
    else:
        provenance.append(
            FieldProvenance(
                source=res_json.command_str,
                status=res_json.status,
                detail=res_json.stderr or None,
            )
        )

    # Fallback 1: plain text `lscpu`
    res_txt = runner.run("lscpu_text")
    if res_txt.status == "ok" and res_txt.stdout.strip():
        kv = _parse_kv_lines(res_txt.stdout)
        provenance.append(FieldProvenance(source=res_txt.command_str, status="ok"))
        sockets = _to_int(kv.get("Socket(s)")) or 1
        cores_per_sock = _to_int(kv.get("Core(s) per socket"))
        logical = _to_int(kv.get("CPU(s)"))
        physical = cores_per_sock * sockets if cores_per_sock else None
        return CpuInfo(
            model_name=kv.get("Model name"),
            architecture=kv.get("Architecture"),
            vendor=kv.get("Vendor ID"),
            physical_cores=physical,
            logical_threads=logical,
            sockets=sockets,
            min_mhz=_to_float(kv.get("CPU min MHz")),
            max_mhz=_to_float(kv.get("CPU max MHz")),
            virtualization=kv.get("Virtualization"),
            l3_cache=kv.get("L3 cache"),
            provenance=provenance,
        )

    # Fallback 2: `/proc/cpuinfo`
    cpuinfo = runner.read_file("/proc/cpuinfo")
    if cpuinfo.status == "ok":
        provenance.append(FieldProvenance(source="/proc/cpuinfo", status="ok"))
        blocks = [b for b in cpuinfo.content.strip().split("\n\n") if b.strip()]
        first = _parse_kv_lines(blocks[0]) if blocks else {}
        core_ids = set()
        for b in blocks:
            kv = _parse_kv_lines(b)
            if "core id" in kv:
                core_ids.add((kv.get("physical id", "0"), kv["core id"]))
        return CpuInfo(
            model_name=first.get("model name"),
            vendor=first.get("vendor_id"),
            physical_cores=len(core_ids) if core_ids else None,
            logical_threads=len(blocks) if blocks else None,
            provenance=provenance,
        )

    provenance.append(
        FieldProvenance(source="/proc/cpuinfo", status=cpuinfo.status, detail=cpuinfo.detail)
    )
    return CpuInfo(provenance=provenance)
