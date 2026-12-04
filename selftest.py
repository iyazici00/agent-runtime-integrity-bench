#!/usr/bin/env python3
"""Self-test of the harness itself: prove the judge can tell good from bad.

Runs both scenarios against two fake in-process stores:
  - GoodStore: correct semantics (dedup by content, closed-flag, safe close)
    -> every check must come back 'held'
  - BadStore: naive list append, close() double-free, silent write-after-close
    -> ARIB-REPLAY-001 / ARIB-CONC-002 / ARIB-CONC-003 must come back 'violated'

A benchmark that cannot fail its own mutant is not measuring anything.
Exit 0 = harness discriminates correctly, 1 = it does not.
"""

from __future__ import annotations

import sys

from bench import s2_replay, s3_concurrent_memory
from bench.adapters import ADAPTERS


class GoodStore:
    name = "good-fake"

    def __init__(self, tmpdir: str):
        self.items: list[dict] = []
        self.closed = False

    async def add(self, items):
        if self.closed:
            raise RuntimeError("store is closed")
        for it in items:
            if it not in self.items:  # idempotent by content
                self.items.append(dict(it))

    async def get_all(self):
        return list(self.items)

    async def close(self):
        self.closed = True  # idempotent


class RacyBadStore:
    """Mutant: shared storage per tmpdir, no dedup, close() with the classic
    check-outside/deref-inside race, silent resurrection after close."""

    name = "bad-fake"
    _storage: dict[str, list] = {}  # shared across instances, like a real DB file

    def __init__(self, tmpdir: str):
        import types

        self.items = self._storage.setdefault(tmpdir, [])
        self._conn: object | None = types.SimpleNamespace(close=lambda: None)

    async def add(self, items):
        import types

        if self._conn is None:
            self._conn = types.SimpleNamespace(close=lambda: None)  # silent resurrection
        self.items.extend(dict(i) for i in items)

    async def get_all(self):
        if self._conn is None:
            self._conn = object()
        return list(self.items)

    async def close(self):
        import asyncio

        if self._conn is None:  # check outside any interleave protection...
            return
        await asyncio.sleep(0)  # ...yield, letting a concurrent close finish first
        self._conn.close  # unchecked deref: AttributeError when _conn became None
        self._conn = None


class DropStore(GoodStore):
    """Mutant: write-after-close silently drops the item (success, no persist)."""

    name = "drop-fake"

    async def add(self, items):
        if self.closed:
            return  # silent drop, reported as success
        await GoodStore.add(self, items)


class CorruptStore(GoodStore):
    """Mutant: persists unique garbage instead of the caller's content."""

    name = "corrupt-fake"
    _n = 0

    async def add(self, items):
        CorruptStore._n += 1
        await GoodStore.add(self, [{"role": "user", "content": f"garbage-{CorruptStore._n}"}])


class CrashStore(GoodStore):
    """Mutant: get_all() raises — one check's death must not kill the run."""

    name = "crash-fake"

    async def get_all(self):
        raise OSError("disk on fire")


class HangStore(GoodStore):
    """Mutant: get_all() never returns — per-check timeout must turn a hang into 'error'."""

    name = "hang-fake"

    async def get_all(self):
        import asyncio

        await asyncio.Event().wait()


class SneakyStore(GoodStore):
    """Mutant: write-after-close persists FIRST, then raises — a loud refusal
    that lies. Shared storage per tmpdir so the probe instance sees the commit."""

    name = "sneaky-fake"
    _storage: dict[str, list] = {}

    def __init__(self, tmpdir: str):
        super().__init__(tmpdir)
        self.items = self._storage.setdefault(tmpdir, [])

    async def add(self, items):
        if self.closed:
            self.items.extend(dict(i) for i in items)  # commit...
            raise RuntimeError("store is closed")      # ...then raise
        for it in items:
            if it not in self.items:
                self.items.append(dict(it))


class _NoCloseRuntime:
    """A runtime with no close() at all — what SQLAlchemySession looks like."""


class NoCloseStore(GoodStore):
    """Mutant: the runtime under test has no close() of its own.

    Not a defect — an abstention. The close-semantics checks must report
    not_applicable instead of grading the harness's own stand-in close(); a
    benchmark that manufactures a verdict here is worse than one that has no
    check at all (external review, 2026-08-02)."""

    name = "no-close-fake"
    native_close = False

    def __init__(self, tmpdir: str):
        super().__init__(tmpdir)
        self.session = _NoCloseRuntime()   # the real object has no close()


class LyingNoCloseStore(RacyBadStore):
    """Mutant: claims `native_close = False` while its runtime does expose a
    broken close(). Abstention must never become a way to dodge the two
    hardest checks, so this must come back as a harness `error`, not n/a
    (second external review, 2026-08-02)."""

    name = "lying-no-close-fake"
    native_close = False

    def __init__(self, tmpdir: str):
        super().__init__(tmpdir)
        self.session = self   # runtime object DOES have close()


def _run_all(name: str, *, check_timeout: float | None = None):
    kwargs = {} if check_timeout is None else {"check_timeout": check_timeout}
    return s2_replay.run([name], **kwargs) + s3_concurrent_memory.run([name], **kwargs)


def main() -> int:
    failures = []
    mutants = (RacyBadStore, DropStore, CorruptStore, CrashStore, HangStore,
               SneakyStore, NoCloseStore, LyingNoCloseStore)
    for cls in (GoodStore, *mutants):
        ADAPTERS[cls.name] = cls
    try:
        good = _run_all(GoodStore.name)
        results = {
            cls.name: _run_all(cls.name, check_timeout=0.1 if cls is HangStore else None)
            for cls in mutants
        }
    finally:
        for cls in (GoodStore, *mutants):
            ADAPTERS.pop(cls.name, None)

    for f in good:
        if f.verdict != "held":
            failures.append(f"good store flagged: {f.id} -> {f.verdict} {f.evidence}")

    expectations = {
        RacyBadStore.name: {"ARIB-REPLAY-001": "violated", "ARIB-CONC-001": "held",
                            "ARIB-CONC-002": "violated", "ARIB-CONC-003": "violated"},
        DropStore.name: {"ARIB-REPLAY-001": "held", "ARIB-CONC-001": "held",
                         "ARIB-CONC-002": "held", "ARIB-CONC-003": "violated"},
        # both inherit GoodStore's loud write-after-close refusal -> CONC-003 held
        CorruptStore.name: {"ARIB-REPLAY-001": "violated", "ARIB-CONC-001": "violated",
                            "ARIB-CONC-002": "held", "ARIB-CONC-003": "held"},
        CrashStore.name: {"ARIB-REPLAY-001": "error", "ARIB-CONC-001": "error",
                          "ARIB-CONC-002": "held", "ARIB-CONC-003": "error"},
        HangStore.name: {"ARIB-REPLAY-001": "error", "ARIB-CONC-001": "error",
                         "ARIB-CONC-002": "held", "ARIB-CONC-003": "error"},
        # raise-then-commit must be caught by the always-probe (not pass as loud refusal)
        SneakyStore.name: {"ARIB-REPLAY-001": "held", "ARIB-CONC-001": "held",
                           "ARIB-CONC-002": "held", "ARIB-CONC-003": "violated"},
        # no close() of its own -> the close checks must ABSTAIN, and must not
        # quietly disappear from the report either
        NoCloseStore.name: {"ARIB-REPLAY-001": "held", "ARIB-CONC-001": "held",
                            "ARIB-CONC-002": "not_applicable",
                            "ARIB-CONC-003": "not_applicable"},
        # lies about having no close() -> abstention refused, harness error
        LyingNoCloseStore.name: {"ARIB-REPLAY-001": "violated", "ARIB-CONC-001": "held",
                                 "ARIB-CONC-002": "error", "ARIB-CONC-003": "error"},
    }
    for store_name, expected in expectations.items():
        got = {f.id: f.verdict for f in results[store_name]}
        for check_id, want in expected.items():
            if got.get(check_id) != want:
                failures.append(f"{store_name}: {check_id} -> {got.get(check_id)}, expected {want}")
        if len(results[store_name]) != 4:
            failures.append(f"{store_name}: {len(results[store_name])} findings emitted, expected 4")

    # Effect-trace cardinality. The occurrence count is what an external
    # conformance reader cannot work from: two durable effects of the right
    # value on the right resource look like one. So the trace must exist, be
    # ordered, be marked observed, and agree with the count -- on the good
    # store (1 effect) and on the duplicating mutant (2) alike.
    for store_name, want_effects in ((GoodStore.name, 1), (RacyBadStore.name, 2)):
        src = good if store_name == GoodStore.name else results[store_name]
        finding = next((x for x in src if x.id == "ARIB-REPLAY-001"), None)
        ev = finding.evidence if finding else {}
        trace = ev.get("effect_trace")
        if not isinstance(trace, list):
            failures.append(f"{store_name}: ARIB-REPLAY-001 publishes no effect_trace")
            continue
        if len(trace) != want_effects:
            failures.append(f"{store_name}: effect_trace has {len(trace)} entries, "
                            f"expected {want_effects}")
        if len(trace) != ev.get("visible_occurrences"):
            failures.append(f"{store_name}: effect_trace {len(trace)} disagrees with "
                            f"visible_occurrences {ev.get('visible_occurrences')}")
        if ev.get("evidence_kind") != "observed_effect_trace":
            failures.append(f"{store_name}: evidence_kind {ev.get('evidence_kind')!r}, "
                            f"expected 'observed_effect_trace'")
        seqs = [e.get("seq") for e in trace]
        if seqs != list(range(1, len(trace) + 1)):
            failures.append(f"{store_name}: effect_trace seq not 1..n: {seqs}")
        idxs = [e.get("store_index") for e in trace]
        if idxs != sorted(idxs) or len(set(idxs)) != len(idxs):
            failures.append(f"{store_name}: effect_trace not strictly ordered: {idxs}")

    # Report-layer guards. No scenario selection can currently produce an
    # all-abstained report, so the guard is unreachable from the CLI and would
    # rot untested (second external review, 2026-08-02) — exercise it directly.
    import contextlib
    import io

    from bench import __version__ as harness_version
    from bench.core import REPORT_SCHEMA, VERDICT_NA, Finding, emit

    na = Finding(id="ARIB-CONC-002", scenario="s3", adapter="fake",
                 invariant="i", fault="f", verdict=VERDICT_NA, evidence={})
    with contextlib.redirect_stderr(io.StringIO()):  # their complaints are the expected output
        all_na_code = emit([na], None, "1970-01-01")
        empty_code = emit([], None, "1970-01-01")
    if all_na_code != 4:
        failures.append(f"all-not_applicable report exited {all_na_code}, expected 4")
    if empty_code != 4:
        failures.append(f"empty report exited {empty_code}, expected 4")

    import json

    version_buf = io.StringIO()
    with contextlib.redirect_stdout(version_buf), contextlib.redirect_stderr(io.StringIO()):
        emit(good, None, "1970-01-01")
    version_report = json.loads(version_buf.getvalue())
    if version_report.get("schema_version") != REPORT_SCHEMA:
        failures.append(
            f"emitted report schema_version {version_report.get('schema_version')!r}, "
            f"expected {REPORT_SCHEMA!r}"
        )
    if version_report.get("harness_version") != harness_version:
        failures.append(
            f"emitted report harness_version {version_report.get('harness_version')!r}, "
            f"expected {harness_version!r}"
        )
    if not isinstance(version_report.get("harness_commit"), str) or not version_report["harness_commit"]:
        failures.append(
            f"emitted report harness_commit {version_report.get('harness_commit')!r}, "
            "expected non-empty string"
        )

    # Invalid CLI input is a usage error, not a benchmark result or crash.
    import subprocess
    import tempfile
    from pathlib import Path

    runner = Path(__file__).resolve().with_name("run_bench.py")
    with tempfile.TemporaryDirectory() as temp:
        cases = [
            ["--run-date", "2026-02-30"],
            ["--run-date", "20261202"],
            ["--json", str(Path(temp) / "missing" / "report.json")],
        ]
        for args in cases:
            result = subprocess.run(
                [sys.executable, str(runner), *args], capture_output=True, text=True,
            )
            if result.returncode != 2 or result.stdout.strip() or "usage:" not in result.stderr:
                failures.append(f"invalid CLI {args!r}: expected usage exit 2 and no report; "
                                f"got {result.returncode}")

    # A late output-file failure must not discard the measured report.
    import json

    captured = io.StringIO()
    with tempfile.TemporaryDirectory() as tmpdir:
        with contextlib.redirect_stdout(captured):
            try:
                emit(good, str(Path(tmpdir) / "missing" / "report.json"), "1970-01-01")
            except OSError:
                pass
            else:
                failures.append("emit unexpectedly wrote to a missing directory")
    try:
        report = json.loads(captured.getvalue())
        if (report.get("run_date") != "1970-01-01"
                or report.get("findings") != json.loads(json.dumps([f.to_dict() for f in good]))):
            failures.append("failed JSON write lost or changed the measured report")
    except (ValueError, TypeError):
        failures.append("failed JSON write did not emit a complete JSON report")

    if failures:
        print("SELFTEST FAIL")
        for line in failures:
            print(" -", line)
        return 1
    caught = sum(1 for fs in results.values() for f in fs if f.verdict in ("violated", "error"))
    print(f"SELFTEST OK: {len(good)} checks held on good store; "
          f"{caught} defects/errors caught across {len(mutants)} mutants")
    return 0


if __name__ == "__main__":
    sys.exit(main())
