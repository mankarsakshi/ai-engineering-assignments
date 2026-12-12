"""System, motherboard, BIOS, kernel, and Linux distro parser."""

from __future__ import annotations

from ..models import FieldProvenance, SystemInfo
from ..runner import SystemRunner


def inspect_system(runner: SystemRunner) -> SystemInfo:
    provenance: list[FieldProvenance] = []

    def _read_dmi(name: str) -> str | None:
        path = f"/sys/devices/virtual/dmi/id/{name}"
        res = runner.read_file(path)
        if res.status == "ok":
            provenance.append(FieldProvenance(source=path, status="ok"))
            return res.content.strip() or None
        provenance.append(FieldProvenance(source=path, status=res.status, detail=res.detail))
        return None

    board_vendor = _read_dmi("board_vendor")
    board_name = _read_dmi("board_name")
    product_name = _read_dmi("product_name")
    bios_version = _read_dmi("bios_version")

    kernel_release: str | None = None
    uname_res = runner.run("uname_r")
    if uname_res.status == "ok":
        kernel_release = uname_res.stdout.strip() or None
        provenance.append(FieldProvenance(source=uname_res.command_str, status="ok"))
    else:
        provenance.append(
            FieldProvenance(
                source=uname_res.command_str,
                status=uname_res.status,
                detail=uname_res.stderr or None,
            )
        )

    distro: str | None = None
    os_res = runner.read_file("/etc/os-release")
    if os_res.status == "ok":
        provenance.append(FieldProvenance(source="/etc/os-release", status="ok"))
        for line in os_res.content.splitlines():
            if line.startswith("PRETTY_NAME="):
                distro = line.split("=", 1)[1].strip().strip('"')
                break
    else:
        provenance.append(
            FieldProvenance(source="/etc/os-release", status=os_res.status, detail=os_res.detail)
        )

    return SystemInfo(
        board_vendor=board_vendor,
        board_name=board_name,
        product_name=product_name,
        bios_version=bios_version,
        kernel_release=kernel_release,
        distro=distro,
        provenance=provenance,
    )
