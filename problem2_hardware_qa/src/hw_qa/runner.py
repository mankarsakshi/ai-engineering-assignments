"""Safe read-only system runner and Linux fixture simulator."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Protocol

from .models import ProbeStatus
from .safety import validate_command_key, validate_read_path


@dataclass
class CommandResult:
    command_key: str
    command_str: str
    status: ProbeStatus
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None


@dataclass
class FileReadResult:
    path: str
    status: ProbeStatus
    content: str = ""
    detail: str | None = None


class SystemRunner(Protocol):
    def run(self, command_key: str) -> CommandResult: ...

    def read_file(self, path: str) -> FileReadResult: ...

    def glob_paths(self, pattern: str) -> list[str]: ...


class LocalLinuxRunner:
    """Executes ONLY allowlisted read-only commands (`shell=False`) and jailed sysfs/procfs reads."""

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _is_root(self) -> bool:
        geteuid = getattr(os, "geteuid", None)
        return bool(geteuid is not None and geteuid() == 0)

    def run(self, command_key: str) -> CommandResult:
        spec = validate_command_key(command_key)
        binary_path = shutil.which(spec.binary)
        cmd_str = " ".join([spec.binary, *spec.args])

        if not binary_path:
            return CommandResult(
                command_key=command_key,
                command_str=cmd_str,
                status="tool_missing",
                stderr=f"Binary '{spec.binary}' not found on PATH.",
            )

        argv = [binary_path, *spec.args]
        if spec.requires_root and not self._is_root():
            sudo_path = shutil.which("sudo")
            if not sudo_path:
                return CommandResult(
                    command_key=command_key,
                    command_str=cmd_str,
                    status="permission_denied",
                    stderr=f"Root privileges required for '{cmd_str}' and 'sudo' is unavailable.",
                )
            # Never hang on an interactive password prompt (-n = non-interactive)
            argv = [sudo_path, "-n", binary_path, *spec.args]
            cmd_str = f"sudo -n {cmd_str}"

        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                command_key=command_key,
                command_str=cmd_str,
                status="error",
                stderr=f"Timed out after {self.timeout_seconds}s.",
            )
        except OSError as exc:
            return CommandResult(
                command_key=command_key,
                command_str=cmd_str,
                status="error",
                stderr=str(exc),
            )

        if proc.returncode == 0:
            return CommandResult(
                command_key=command_key,
                command_str=cmd_str,
                status="ok",
                stdout=proc.stdout,
                stderr=proc.stderr,
                returncode=proc.returncode,
            )

        err_low = (proc.stderr or "").lower()
        if (
            "permission denied" in err_low
            or "password is required" in err_low
            or "a password is required" in err_low
            or "/dev/mem" in err_low
            or "operation not permitted" in err_low
        ):
            return CommandResult(
                command_key=command_key,
                command_str=cmd_str,
                status="permission_denied",
                stdout=proc.stdout,
                stderr=proc.stderr.strip() or "Root permission required.",
                returncode=proc.returncode,
            )

        return CommandResult(
            command_key=command_key,
            command_str=cmd_str,
            status="error",
            stdout=proc.stdout,
            stderr=proc.stderr.strip(),
            returncode=proc.returncode,
        )

    def read_file(self, path: str) -> FileReadResult:
        safe_path = validate_read_path(path)
        try:
            real = os.path.realpath(safe_path)
            # Re-verify symlink target stays inside allowed roots
            if not (
                real.startswith("/proc/")
                or real.startswith("/sys/")
                or real == "/etc/os-release"
            ):
                return FileReadResult(
                    path=safe_path,
                    status="permission_denied",
                    detail=f"Symlink target '{real}' escapes allowed roots.",
                )
            with open(real, "r", encoding="utf-8", errors="replace") as f:
                return FileReadResult(path=safe_path, status="ok", content=f.read())
        except PermissionError as exc:
            return FileReadResult(path=safe_path, status="permission_denied", detail=str(exc))
        except FileNotFoundError:
            return FileReadResult(path=safe_path, status="unsupported", detail="Path does not exist")
        except OSError as exc:
            return FileReadResult(path=safe_path, status="error", detail=str(exc))

    def glob_paths(self, pattern: str) -> list[str]:
        matches = sorted(glob.glob(pattern))
        valid: list[str] = []
        for m in matches:
            try:
                valid.append(validate_read_path(m))
            except PermissionError:
                continue
        return valid


class FixtureRunner:
    """In-memory Linux fixture runner for deterministic tests and cross-platform demos."""

    def __init__(
        self,
        commands: dict[str, CommandResult] | None = None,
        files: dict[str, FileReadResult] | None = None,
    ) -> None:
        self.commands = commands or {}
        self.files = files or {}

    def run(self, command_key: str) -> CommandResult:
        spec = validate_command_key(command_key)
        if command_key in self.commands:
            return self.commands[command_key]
        return CommandResult(
            command_key=command_key,
            command_str=" ".join([spec.binary, *spec.args]),
            status="tool_missing",
            stderr=f"Fixture does not include '{command_key}'.",
        )

    def read_file(self, path: str) -> FileReadResult:
        safe_path = validate_read_path(path)
        if safe_path in self.files:
            return self.files[safe_path]
        return FileReadResult(
            path=safe_path,
            status="unsupported",
            detail="Path not present in fixture.",
        )

    def glob_paths(self, pattern: str) -> list[str]:
        import fnmatch

        matched = [p for p in sorted(self.files.keys()) if fnmatch.fnmatchcase(p, pattern)]
        return [validate_read_path(p) for p in matched]


def build_sample_laptop_fixture(*, allow_dmidecode: bool = True) -> FixtureRunner:
    """Realistic captured ThinkPad/Linux laptop fixture matching the assignment examples."""
    lscpu_json = """{
  "lscpu": [
    {"field": "Architecture:", "data": "x86_64"},
    {"field": "Vendor ID:", "data": "GenuineIntel"},
    {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-1360P"},
    {"field": "CPU(s):", "data": "16"},
    {"field": "Thread(s) per core:", "data": "2"},
    {"field": "Core(s) per socket:", "data": "12"},
    {"field": "Socket(s):", "data": "1"},
    {"field": "CPU max MHz:", "data": "5000.0000"},
    {"field": "CPU min MHz:", "data": "400.0000"},
    {"field": "Virtualization:", "data": "VT-x"},
    {"field": "L3 cache:", "data": "18 MiB (1 instance)"}
  ]
}"""

    lsblk_json = """{
  "blockdevices": [
    {
      "name": "nvme0n1",
      "model": "SAMSUNG MZVL21T0HCLR-00BL7",
      "tran": "nvme",
      "type": "disk",
      "size": 1024209543168,
      "rota": false,
      "mountpoint": null,
      "children": [
        {"name": "nvme0n1p1", "model": null, "tran": null, "type": "part", "size": 536870912, "rota": false, "mountpoint": "/boot/efi"},
        {"name": "nvme0n1p2", "model": null, "tran": null, "type": "part", "size": 1023670566912, "rota": false, "mountpoint": "/"}
      ]
    }
  ]
}"""

    free_out = (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:     17179869184  6442450944  4294967296   536870912  6979321856 10737418240\n"
        "Swap:     8589934592           0  8589934592\n"
    )

    dmidecode_mem = """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.5.0 present.

Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tTotal Width: 64 bits
\tData Width: 64 bits
\tSize: 16 GB
\tLocator: Controller0-ChannelA-DIMM0
\tType: DDR5
\tSpeed: 5200 MT/s
\tManufacturer: Samsung

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tTotal Width: Unknown
\tData Width: Unknown
\tSize: No Module Installed
\tLocator: Controller1-ChannelB-DIMM0
\tType: Unknown
\tSpeed: Unknown
\tManufacturer: Not Specified
"""

    lspci_out = """00:00.0 Host bridge [0600]: Intel Corporation Raptor Lake Host Bridge [8086:a707] (rev 01)
00:02.0 VGA compatible controller [0300]: Intel Corporation Raptor Lake-P [Iris Xe Graphics] [8086:a7a0] (rev 04)
\tSubsystem: Lenovo Device [17aa:22f8]
\tKernel driver in use: i915
01:00.0 3D controller [0302]: NVIDIA Corporation GA107M [GeForce RTX 2050 Mobile] [10de:25ad] (rev a1)
\tSubsystem: Lenovo Device [17aa:22f8]
\tKernel driver in use: nvidia
02:00.0 Non-Volatile memory controller [0108]: Samsung Electronics Co Ltd NVMe SSD Controller PM9A1 [144d:a80a]
\tKernel driver in use: nvme
"""

    commands = {
        "lscpu_json": CommandResult("lscpu_json", "lscpu -J", "ok", stdout=lscpu_json, returncode=0),
        "lsblk_json": CommandResult("lsblk_json", "lsblk -J -b -o NAME,MODEL,TRAN,TYPE,SIZE,ROTA,MOUNTPOINT", "ok", stdout=lsblk_json, returncode=0),
        "free_bytes": CommandResult("free_bytes", "free -b", "ok", stdout=free_out, returncode=0),
        "lspci_nnk": CommandResult("lspci_nnk", "lspci -nnk", "ok", stdout=lspci_out, returncode=0),
        "uname_r": CommandResult("uname_r", "uname -r", "ok", stdout="6.8.0-45-generic\n", returncode=0),
        "dmidecode_memory": (
            CommandResult("dmidecode_memory", "dmidecode -t 16,17", "ok", stdout=dmidecode_mem, returncode=0)
            if allow_dmidecode
            else CommandResult(
                "dmidecode_memory",
                "sudo -n dmidecode -t 16,17",
                "permission_denied",
                stderr="sudo: a password is required",
                returncode=1,
            )
        ),
    }

    files = {
        "/proc/meminfo": FileReadResult(
            "/proc/meminfo",
            "ok",
            "MemTotal:       16777216 kB\nMemAvailable:   10485760 kB\nSwapTotal:       8388608 kB\n",
        ),
        "/etc/os-release": FileReadResult(
            "/etc/os-release",
            "ok",
            'PRETTY_NAME="Ubuntu 24.04.1 LTS"\nNAME="Ubuntu"\nVERSION_ID="24.04"\n',
        ),
        "/sys/devices/virtual/dmi/id/board_vendor": FileReadResult("/sys/devices/virtual/dmi/id/board_vendor", "ok", "LENOVO\n"),
        "/sys/devices/virtual/dmi/id/board_name": FileReadResult("/sys/devices/virtual/dmi/id/board_name", "ok", "21HM002GUS\n"),
        "/sys/devices/virtual/dmi/id/product_name": FileReadResult("/sys/devices/virtual/dmi/id/product_name", "ok", "ThinkPad X1 Carbon Gen 11\n"),
        "/sys/devices/virtual/dmi/id/bios_version": FileReadResult("/sys/devices/virtual/dmi/id/bios_version", "ok", "N3XET50W (1.25 )\n"),
        "/sys/class/drm/card1/device/mem_info_vram_total": FileReadResult("/sys/class/drm/card1/device/mem_info_vram_total", "ok", "4294967296\n"),
    }
    return FixtureRunner(commands=commands, files=files)
