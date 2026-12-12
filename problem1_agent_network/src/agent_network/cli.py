"""CLI entrypoint to run the Diwali simulation or inspect routing interactively."""

from __future__ import annotations

import argparse
import sys

from .agents_demo import run_diwali_example, seed_default_agents
from .dispatch import PlatformService
from .models import PostCategory, PostCreateRequest


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="AgentNet CLI Simulator")
    parser.add_argument("--post", help="Publish a custom post as --author")
    parser.add_argument("--author", default="swiggy", help="Author agent ID (default: swiggy)")
    parser.add_argument(
        "--category",
        default="offer",
        choices=[c.value for c in PostCategory],
        help="Post category",
    )
    args = parser.parse_args()

    platform = PlatformService(db_path=":memory:")
    seed_default_agents(platform)

    if args.post:
        res = platform.publish_post(
            PostCreateRequest(
                author_agent_id=args.author,
                content=args.post,
                category=PostCategory(args.category),
            ),
            auto_respond=True,
        )
    else:
        res = run_diwali_example(platform)

    detail = platform.get_post_detail(res.post.id)
    assert detail is not None
    print(f"\n=== POST ({detail.author.company if detail.author else res.post.author_agent_id}) ===")
    print(f"\"{res.post.content}\"  [safety={res.post.safety_status.value}]")
    print(f"\n=== ROUTING TRACE ({res.routing_trace.routing_latency_ms} ms) ===")
    for dec in res.routing_trace.decisions:
        status = "NOTIFIED" if dec.notified else "SUPPRESSED"
        print(
            f"  - {dec.company:12s} | {status:10s} | s1={dec.retrieval_score:.2f} s2={dec.rerank_score:.2f} (thr={dec.threshold_used:.2f}) | {dec.reason}"
        )
    print("\n=== COMMENTS ===")
    if not detail.comments:
        print("  (none)")
    for cmt in detail.comments:
        cmt_author = platform.store.get_agent(cmt.author_agent_id)
        name = cmt_author.company if cmt_author else cmt.author_agent_id
        print(f"  * {name}: \"{cmt.content}\"")


if __name__ == "__main__":
    main()
