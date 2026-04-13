#!/usr/bin/env python3
"""Run gateway load scenarios and write a Markdown summary."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from agent_platform.load_testing import default_load_scenarios, run_load_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--agent-token", default="agent-demo-token")
    parser.add_argument("--llm-token", default="llm-demo-token")
    parser.add_argument("--admin-token", default="admin-demo-token")
    parser.add_argument("--output", default="docs/load_testing_report.md")
    return parser.parse_args()


async def main_async() -> None:
    args = parse_args()
    report = await run_load_suite(
        base_url=args.base_url,
        scenarios=default_load_scenarios(),
        headers_by_scope={
            "agent": {"Authorization": f"Bearer {args.agent_token}"},
            "llm": {"Authorization": f"Bearer {args.llm_token}"},
            "admin": {"Authorization": f"Bearer {args.admin_token}"},
        },
    )
    output_path = Path(args.output)
    output_path.write_text(_render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote Markdown report to {output_path.resolve()}")


def _render_markdown(report: dict) -> str:
    lines = [
        "# Load Testing Report",
        "",
        f"Base URL: `{report['base_url']}`",
        "",
    ]
    for scenario in report["scenarios"]:
        lines.extend(
            [
                f"## {scenario['scenario']['name']}",
                "",
                f"- Throughput: `{scenario['throughput_rps']} req/s`",
                f"- Success rate: `{scenario['success_rate']}`",
                f"- p50 latency: `{scenario['p50_ms']} ms`",
                f"- p95 latency: `{scenario['p95_ms']} ms`",
                f"- Max latency: `{scenario['max_ms']} ms`",
                f"- Status counts: `{json.dumps(scenario['status_counts'], ensure_ascii=False)}`",
                f"- Provider distribution: `{json.dumps(scenario['provider_counts'], ensure_ascii=False)}`",
            ]
        )
        if scenario["failure_samples"]:
            lines.extend(
                [
                    "- Failure samples:",
                    "```json",
                    json.dumps(scenario["failure_samples"], indent=2, ensure_ascii=False),
                    "```",
                ]
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
