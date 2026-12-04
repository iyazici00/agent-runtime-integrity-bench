"""Core report/verdict plumbing for agent-runtime-integrity-bench.

Stdlib only. Every check produces a Finding with a verdict:

  held            - the invariant held under fault injection
  violated        - the invariant was violated (found-and-reported; this is the
                    benchmark doing its job, not the benchmark failing)
  error           - the harness itself failed (never conflate with 'violated')
  not_applicable  - the runtime offers no such contract to test (e.g. a store
                    with no close()). Recorded, never silently dropped, and
                    never counted as either a pass or a defect: asserting an
                    invariant a library never claimed is how a benchmark
                    manufactures findings.

Exit codes of run_bench.py follow the same discipline:
  0 = all invariants held, 1 = >=1 violation found and reported,
  4 = harness crashed. Codes are never overloaded: a dead harness must not
  look like a clean run (see README, "why exit codes matter").
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import platform
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Awaitable, Callable

from bench import __version__

REPORT_SCHEMA = 2
DEFAULT_CHECK_TIMEOUT_S = 30.0

VERDICT_HELD = "held"
VERDICT_VIOLATED = "violated"
VERDICT_ERROR = "error"
VERDICT_NA = "not_applicable"


@dataclasses.dataclass
class Finding:
    id: str                      # e.g. ARIB-CONC-002
    scenario: str                # s2 | s3
    adapter: str                 # sqlite | async-sqlite | advanced-sqlite | sqlalchemy
    invariant: str               # human-readable invariant statement
    fault: str                   # what fault was injected
    verdict: str                 # held | violated | error
    evidence: dict[str, Any]     # counts, exception types, traces
    trials: int = 1
    violations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def run_check(fn: Callable[[], Finding], *, check_name: str, scenario: str,
              adapter: str) -> Finding:
    """Crash-guard around one check: a harness/adapter bug must surface as an
    'error' finding for THAT check, without discarding the other findings."""
    try:
        return fn()
    except BaseException:  # noqa: BLE001 - deliberate: capture check death
        return Finding(
            id=check_name,
            scenario=scenario,
            adapter=adapter,
            invariant="(check did not complete)",
            fault="(check did not complete)",
            verdict=VERDICT_ERROR,
            evidence={"harness_traceback": traceback.format_exc()},
        )


def run_async_check(
    coro_fn: Callable[[], Awaitable[Finding]],
    *,
    check_name: str,
    scenario: str,
    adapter: str,
    timeout: float = DEFAULT_CHECK_TIMEOUT_S,
) -> Finding:
    """Run an async check under a wall-clock timeout and crash-guard.

    Covers async coroutines blocked on awaits (locks, events, network I/O).
    Does NOT cancel a synchronous call blocked inside ``asyncio.to_thread``
    (for example a hung ``SQLiteSession.close()``), because Python worker
    threads cannot be forcibly cancelled.
    """
    async def _bounded() -> Finding:
        return await asyncio.wait_for(coro_fn(), timeout=timeout)

    def _run() -> Finding:
        try:
            return asyncio.run(_bounded())
        except (asyncio.TimeoutError, TimeoutError):
            return Finding(
                id=check_name,
                scenario=scenario,
                adapter=adapter,
                invariant="(check did not complete)",
                fault="(check did not complete)",
                verdict=VERDICT_ERROR,
                evidence={"harness_error": f"check exceeded {timeout:g}s wall clock"},
            )

    return run_check(_run, check_name=check_name, scenario=scenario, adapter=adapter)


def environment() -> dict[str, str]:
    import importlib.metadata as md

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("openai-agents", "aiosqlite", "sqlalchemy"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env[pkg] = "not installed"
    return env


def _git_commit() -> str:
    """Short git commit hash for the harness tree, or 'unknown' if unavailable."""
    repo_root = Path(__file__).resolve().parent.parent
    if not (repo_root / ".git").exists():
        return "unknown"
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else "unknown"


def emit(findings: list[Finding], json_path: str | None, run_date: str,
         skipped_adapters: list[str] | None = None) -> int:
    # zero findings = the harness did no work; a disabled/empty run must never
    # look like a clean one (CI would count exit 0 as "all invariants held").
    # Same for a run whose every finding is not_applicable: nothing was
    # actually measured.
    if not findings:
        print("ERROR: no checks ran (empty scenario/adapter selection?)", file=sys.stderr)
        return 4
    if all(f.verdict == VERDICT_NA for f in findings):
        print("ERROR: every check was not_applicable — nothing was measured", file=sys.stderr)
        return 4
    report = {
        "bench": "agent-runtime-integrity-bench",
        "schema_version": REPORT_SCHEMA,
        "harness_version": __version__,
        "harness_commit": _git_commit(),
        "run_date": run_date,
        "environment": environment(),
        # what did NOT run belongs in the report too: an omitted adapter and a
        # passing adapter look identical to anything reading only findings[]
        "skipped_adapters": list(skipped_adapters or []),
        "findings": [f.to_dict() for f in findings],
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text, flush=True)
    if json_path:
        with open(json_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")

    print("\n== summary ==", file=sys.stderr)
    for name in report["skipped_adapters"]:
        print(f"SKIP {name:<18} adapter unavailable — NOT measured", file=sys.stderr)
    worst = 0
    for f in findings:
        mark = {"held": "OK  ", "violated": "VIOL", "error": "ERR ",
                "not_applicable": "N/A "}[f.verdict]
        print(f"{mark} {f.id:<18} [{f.adapter}] {f.invariant}", file=sys.stderr)
        if f.verdict == VERDICT_VIOLATED:
            worst = max(worst, 1)
        elif f.verdict == VERDICT_ERROR:
            worst = 4
    return worst
