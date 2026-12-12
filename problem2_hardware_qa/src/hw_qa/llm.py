"""Privacy-first LLM tool-calling orchestrator and grounded fallback synthesizer."""

from __future__ import annotations

import json
import os
import re

import httpx

from .models import ToolExecutionResult
from .runner import SystemRunner
from .session import ConversationSession
from .tools import TOOL_SCHEMAS, HardwareToolDispatcher

SYSTEM_PROMPT = """You are a local Linux Hardware Q&A Assistant.
Rules you MUST follow strictly:
1. Never guess or invent hardware specifications. Always call the allowlisted inspection tools (`inspect_cpu`, `inspect_memory`, `inspect_storage`, `inspect_gpu`, `inspect_system`) to verify facts.
2. Only state numbers, models, slot counts, capacities, drivers, and capabilities present in tool results.
3. If a field is null, missing, or failed due to `permission_denied` (such as `dmidecode` needing root) or `tool_missing`, explicitly say "I don't know" for that specific detail and state the reason from `provenance`.
4. Keep answers clear, concise, and in plain language. Use tool context from earlier turns for follow-up questions like "and what about the GPU?".
"""


def _fmt_gb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    gb = num_bytes / (1024**3)
    if abs(gb - round(gb)) < 0.05:
        return f"{int(round(gb))} GB"
    return f"{gb:.1f} GB"


def _fmt_tb_or_gb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    tb = num_bytes / (1024**4)
    if tb >= 0.9:
        return f"{tb:.2f} TB" if abs(tb - round(tb)) >= 0.05 else f"{int(round(tb))} TB"
    return _fmt_gb(num_bytes)


class HardwareQAAssistant:
    """Hardware Q&A assistant supporting local Ollama/OpenAI-compatible LLMs + grounded fallback."""

    def __init__(
        self,
        runner: SystemRunner,
        *,
        local_llm_url: str | None = None,
        local_model: str | None = None,
        allow_remote_llm: bool = False,
        remote_llm_url: str | None = None,
        remote_api_key: str | None = None,
        remote_model: str | None = None,
    ) -> None:
        self.dispatcher = HardwareToolDispatcher(runner)
        self.session = ConversationSession()
        self.allow_remote_llm = allow_remote_llm
        self.local_llm_url = local_llm_url or os.getenv("HW_QA_LOCAL_LLM_URL")
        self.local_model = local_model or os.getenv("HW_QA_LOCAL_MODEL", "llama3.1")
        self.remote_llm_url = remote_llm_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.remote_api_key = remote_api_key or os.getenv("OPENAI_API_KEY", "")
        self.remote_model = remote_model or os.getenv("HW_QA_REMOTE_MODEL", "gpt-4o-mini")

    @property
    def privacy_mode(self) -> str:
        if self.allow_remote_llm and self.remote_api_key:
            return "remote-opt-in"
        if self.local_llm_url:
            return "local-llm"
        return "local-deterministic"

    def ask(self, question: str) -> str:
        self.session.add_user_message(question)

        endpoint: tuple[str, str, str] | None = None
        if self.local_llm_url:
            endpoint = (self.local_llm_url, "", self.local_model)
        elif self.allow_remote_llm and self.remote_api_key:
            endpoint = (self.remote_llm_url, self.remote_api_key, self.remote_model)

        if endpoint is not None:
            try:
                answer = self._ask_via_llm(*endpoint)
                self.session.add_assistant_message(answer)
                return answer
            except Exception:
                # Fall back gracefully to deterministic local tool synthesis
                pass

        answer = self._ask_deterministic(question)
        self.session.add_assistant_message(answer)
        return answer

    def _ask_via_llm(self, base_url: str, api_key: str, model: str) -> str:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *self.session.messages]
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        for _ in range(5):
            resp = httpx.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "tools": TOOL_SCHEMAS,
                    "tool_choice": "auto",
                    "temperature": 0.0,
                },
                timeout=25.0,
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return (msg.get("content") or "I don't know.").strip()

            messages.append(msg)
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                result = self.dispatcher.execute(fn_name, parsed_args)
                self.session.record_tool_call(fn_name, result.ok)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result.model_dump_json(),
                    }
                )
        return "I reached the maximum tool-calling steps without producing an answer."

    # ------------------------------------------------------------------
    # Grounded Deterministic Local Tool Router & Synthesizer
    # ------------------------------------------------------------------

    def _select_tools_for_question(self, question: str) -> list[str]:
        q = question.lower()
        selected: list[str] = []

        if any(w in q for w in ("ram", "memory", "dimm", "slot", "swap", "upgrade")):
            selected.append("inspect_memory")
        if any(w in q for w in ("ssd", "nvme", "hdd", "disk", "drive", "storage", "partition")):
            selected.append("inspect_storage")
        if any(w in q for w in ("cpu", "processor", "core", "cores", "thread", "mhz", "ghz", "virtualization")):
            selected.append("inspect_cpu")
        if any(w in q for w in ("gpu", "graphics", "video", "vram", "nvidia", "amd", "intel iris", "radeon")):
            selected.append("inspect_gpu")
        if any(w in q for w in ("motherboard", "board", "bios", "laptop", "model", "distro", "ubuntu", "kernel", "os")):
            selected.append("inspect_system")

        # Follow-up resolution (e.g., "and what about the slots?", "can I add more?", "how many cores?")
        if not selected and self.session.last_tools_used:
            if any(w in q for w in ("add", "more", "upgrade", "capacity", "fast", "speed", "size", "how much", "slots", "which")):
                selected.extend(self.session.last_tools_used)

        return list(dict.fromkeys(selected))

    def _ask_deterministic(self, question: str) -> str:
        q = question.lower().strip()
        tools = self._select_tools_for_question(q)

        # Explicitly catch hardware subsystems we have no allowlisted tool for
        unsupported_topics = ("battery", "cycle count", "webcam", "camera", "bluetooth", "fingerprint", "thunderbolt", "temperature", "fan speed")
        if not tools and any(u in q for u in unsupported_topics):
            return (
                "I don't know — none of my allowlisted read-only hardware tools "
                "inspect that subsystem."
            )

        if not tools:
            if any(w in q for w in ("overview", "summary", "specs", "hardware", "all", "tell me about my laptop")):
                tools = ["inspect_system", "inspect_cpu", "inspect_memory", "inspect_storage", "inspect_gpu"]
            else:
                return (
                    "I don't know based on my available hardware inspection tools "
                    "(CPU, RAM/slots, storage/NVMe, GPU, and system/board info)."
                )

        self.session.last_tools_used = tools
        results: dict[str, ToolExecutionResult] = {}
        for t in tools:
            res = self.dispatcher.execute(t, {})
            self.session.record_tool_call(t, res.ok)
            results[t] = res

        parts: list[str] = []
        if "inspect_memory" in results:
            parts.append(self._format_memory_answer(q, results["inspect_memory"].data))
        if "inspect_storage" in results:
            parts.append(self._format_storage_answer(q, results["inspect_storage"].data))
        if "inspect_cpu" in results:
            parts.append(self._format_cpu_answer(results["inspect_cpu"].data))
        if "inspect_gpu" in results:
            parts.append(self._format_gpu_answer(q, results["inspect_gpu"].data))
        if "inspect_system" in results:
            parts.append(self._format_system_answer(results["inspect_system"].data))

        return "\n".join(p for p in parts if p)

    def _format_memory_answer(self, q: str, data: dict) -> str:
        total = _fmt_gb(data.get("total_bytes"))
        slots_used = data.get("slots_used")
        slots_total = data.get("slots_total")
        slots_free = data.get("slots_free")
        max_sup = data.get("max_supported_bytes")
        max_add = data.get("max_addable_bytes")
        prov = data.get("provenance", [])

        dmi_denied = any(
            "dmidecode" in p.get("source", "") and p.get("status") == "permission_denied"
            for p in prov
        )
        dmi_missing = any(
            "dmidecode" in p.get("source", "") and p.get("status") == "tool_missing"
            for p in prov
        )

        asking_upgrade = any(w in q for w in ("add", "more", "upgrade", "slot", "max", "support"))
        if asking_upgrade:
            if slots_used is not None and slots_total is not None and max_sup is not None:
                if slots_free == 0:
                    return (
                        f"You have {total} installed across {slots_used} of {slots_total} slots "
                        f"(all slots are occupied). The board supports up to {_fmt_gb(max_sup)}."
                    )
                add_str = _fmt_gb(max_add) if max_add is not None else _fmt_gb(max_sup - (data.get("total_bytes") or 0))
                return (
                    f"You have {total} in {slots_used} of {slots_total} slots. "
                    f"The board supports up to {_fmt_gb(max_sup)}, so you can add a stick of up to {add_str}."
                )
            reason = (
                "dmidecode requires root permissions"
                if dmi_denied
                else ("dmidecode is not installed" if dmi_missing else "slot/SMBIOS data is unavailable")
            )
            return (
                f"You currently have {total} of installed RAM, but I don't know how many DIMM slots "
                f"are free or the maximum board capacity because {reason}."
            )

        avail = _fmt_gb(data.get("available_bytes"))
        base = f"You have {total} of RAM"
        if data.get("available_bytes") is not None:
            base += f" ({avail} currently available)"
        if slots_used is not None and slots_total is not None:
            base += f", occupying {slots_used} of {slots_total} DIMM slots"
        populated = [s for s in data.get("slots", []) if s.get("populated")]
        dimm_specs = [
            " ".join(
                x
                for x in (
                    s.get("memory_type"),
                    f"{s['speed_mts']} MT/s" if s.get("speed_mts") else None,
                )
                if x
            )
            for s in populated
        ]
        dimm_specs = [d for d in dimm_specs if d]
        if dimm_specs:
            base += f" ({', '.join(dimm_specs)})"
        return base + "."

    def _format_storage_answer(self, q: str, data: dict) -> str:
        devices = data.get("devices", [])
        if not devices:
            return "I don't know — no disk devices could be read from the storage tools."
        lines: list[str] = []
        for dev in devices:
            size_str = _fmt_tb_or_gb(dev.get("size_bytes"))
            model = dev.get("model") or dev.get("name")
            media = dev.get("media_type", "Unknown")
            if "nvme" in q:
                verdict = "Yes, it is an NVMe SSD" if dev.get("is_nvme") else f"No, it is {media}"
                lines.append(f"{verdict}: `{dev['name']}` ({model}, {size_str}).")
            else:
                lines.append(f"Disk `{dev['name']}`: {model} — {size_str} {media}.")
        return " ".join(lines)

    def _format_cpu_answer(self, data: dict) -> str:
        model = data.get("model_name")
        if not model and data.get("physical_cores") is None:
            return "I don't know — CPU details were unavailable from lscpu and /proc/cpuinfo."
        parts = [f"CPU: {model or 'Unknown model'}"]
        if data.get("architecture"):
            parts.append(f"({data['architecture']})")
        cores = data.get("physical_cores")
        threads = data.get("logical_threads")
        if cores is not None and threads is not None:
            parts.append(f"with {cores} physical cores and {threads} logical threads")
        elif threads is not None:
            parts.append(f"with {threads} logical threads")
        if data.get("max_mhz"):
            parts.append(f"up to {data['max_mhz']:.0f} MHz")
        return " ".join(parts) + "."

    def _format_gpu_answer(self, q: str, data: dict) -> str:
        devices = data.get("devices", [])
        if not devices:
            return "I don't know — no GPU devices were returned by lspci."
        asking_vram = "vram" in q
        descs: list[str] = []
        for d in devices:
            item = d["model"]
            if d.get("driver"):
                item += f" (driver: {d['driver']})"
            if d.get("vram_bytes") is not None:
                item += f" [{_fmt_gb(d['vram_bytes'])} VRAM]"
            elif asking_vram:
                item += " [VRAM unknown — not exposed in sysfs]"
            descs.append(item)
        return "Detected GPU(s): " + "; ".join(descs) + "."

    def _format_system_answer(self, data: dict) -> str:
        bits: list[str] = []
        if data.get("board_vendor") or data.get("product_name"):
            bits.append(
                f"Machine: {' '.join(x for x in [data.get('board_vendor'), data.get('product_name')] if x)}"
            )
        if data.get("distro"):
            bits.append(f"OS: {data['distro']}")
        if data.get("kernel_release"):
            bits.append(f"Kernel: {data['kernel_release']}")
        if not bits:
            return "I don't know — system DMI/OS metadata could not be read."
        return ", ".join(bits) + "."
