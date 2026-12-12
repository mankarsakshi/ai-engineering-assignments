"""Typed hardware models and provenance schemas for zero-hallucination Q&A."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ProbeStatus = Literal["ok", "permission_denied", "tool_missing", "unsupported", "error"]


class FieldProvenance(BaseModel):
    source: str
    status: ProbeStatus
    detail: str | None = None


class CpuInfo(BaseModel):
    model_name: str | None = None
    architecture: str | None = None
    vendor: str | None = None
    physical_cores: int | None = None
    logical_threads: int | None = None
    sockets: int | None = None
    min_mhz: float | None = None
    max_mhz: float | None = None
    virtualization: str | None = None
    l3_cache: str | None = None
    provenance: list[FieldProvenance] = Field(default_factory=list)


class DimmSlot(BaseModel):
    locator: str
    populated: bool
    size_bytes: int | None = None
    memory_type: str | None = None
    speed_mts: int | None = None
    manufacturer: str | None = None


class MemoryInfo(BaseModel):
    total_bytes: int | None = None
    available_bytes: int | None = None
    swap_total_bytes: int | None = None
    slots_total: int | None = None
    slots_used: int | None = None
    slots_free: int | None = None
    max_supported_bytes: int | None = None
    max_addable_bytes: int | None = None
    slots: list[DimmSlot] = Field(default_factory=list)
    provenance: list[FieldProvenance] = Field(default_factory=list)


class StorageDevice(BaseModel):
    name: str
    model: str | None = None
    size_bytes: int | None = None
    transport: str = "unknown"
    is_nvme: bool | None = None
    is_rotational: bool | None = None
    media_type: str = "Unknown"
    mountpoints: list[str] = Field(default_factory=list)


class StorageInfo(BaseModel):
    devices: list[StorageDevice] = Field(default_factory=list)
    provenance: list[FieldProvenance] = Field(default_factory=list)


class GpuDevice(BaseModel):
    pci_slot: str
    vendor: str | None = None
    model: str
    pci_id: str | None = None
    driver: str | None = None
    vram_bytes: int | None = None


class GpuInfo(BaseModel):
    devices: list[GpuDevice] = Field(default_factory=list)
    provenance: list[FieldProvenance] = Field(default_factory=list)


class SystemInfo(BaseModel):
    board_vendor: str | None = None
    board_name: str | None = None
    product_name: str | None = None
    bios_version: str | None = None
    kernel_release: str | None = None
    distro: str | None = None
    provenance: list[FieldProvenance] = Field(default_factory=list)


class ToolExecutionResult(BaseModel):
    tool_name: str
    ok: bool
    data: dict[str, Any]
    provenance: list[FieldProvenance] = Field(default_factory=list)
    error: str | None = None
