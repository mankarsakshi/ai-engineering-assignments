"""Interactive CLI chat interface for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import argparse
import platform
import sys

from .llm import HardwareQAAssistant
from .runner import LocalLinuxRunner, SystemRunner, build_sample_laptop_fixture


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Linux Hardware Q&A Assistant")
    parser.add_argument(
        "--demo-fixture",
        action="store_true",
        help="Run against a captured ThinkPad Linux laptop fixture (useful on non-Linux hosts).",
    )
    parser.add_argument(
        "--no-root-dmidecode",
        action="store_true",
        help="Simulate permission_denied on dmidecode when using --demo-fixture.",
    )
    parser.add_argument(
        "--local-llm-url",
        default=None,
        help="Local OpenAI-compatible endpoint (e.g., http://localhost:11434/v1 for Ollama).",
    )
    parser.add_argument("--local-model", default="llama3.1", help="Local LLM model name.")
    parser.add_argument(
        "--allow-remote-llm",
        action="store_true",
        help="Explicitly opt in to sending hardware tool output to a remote LLM API.",
    )
    args = parser.parse_args()

    use_fixture = args.demo_fixture
    if not use_fixture and platform.system().lower() != "linux":
        print(
            "[Notice] Non-Linux host detected (" + platform.system() + "). "
            "Pass --demo-fixture to test with captured Linux hardware data, or run natively on Linux."
        )
        return

    runner: SystemRunner = (
        build_sample_laptop_fixture(allow_dmidecode=not args.no_root_dmidecode)
        if use_fixture
        else LocalLinuxRunner()
    )

    assistant = HardwareQAAssistant(
        runner,
        local_llm_url=args.local_llm_url,
        local_model=args.local_model,
        allow_remote_llm=args.allow_remote_llm,
    )

    print("Linux Hardware Q&A Assistant")
    print(f"Privacy mode: {assistant.privacy_mode} | Commands: /tools, /refresh, /quit\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input in ("/quit", "/exit"):
            break
        if user_input == "/refresh":
            assistant.dispatcher.clear_cache()
            print("Assistant> Cleared cached hardware probes.\n")
            continue
        if user_input == "/tools":
            print(f"Assistant> Audit log: {assistant.session.tool_audit_log}\n")
            continue

        reply = assistant.ask(user_input)
        print(f"Assistant> {reply}\n")


if __name__ == "__main__":
    main()
