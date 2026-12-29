"""Human review: cases, decisions and summary numbers, all read from and written to the evidence ledger.

A violation is only a suggestion until a person approves it. Each decision is appended to the run's
ledger (never edited in place), so who decided what, and every change of mind, is in the audit trail.
"""
from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .ledger import Ledger, sha256_file
from .plates import clean, plate_problem

DECISIONS = ("approved", "rejected", "reopened")
REJECT_REASONS = ("No violation happened", "Wrong vehicle or rider", "Evidence unclear", "Emergency vehicle",
                  "Duplicate case", "Other (see note)")


class ReviewError(ValueError):
    """The decision can't be recorded; the message says why."""


@dataclass
class Case:
    run: Path
    entry: dict  # the violation's ledger entry
    history: list[dict] = field(default_factory=list)  # review entries, oldest first

    @property
    def id(self) -> str:
        return self.entry["hash"]

    @property
    def rec(self) -> dict:
        return self.entry["record"]

    @property
    def type(self) -> str:
        return self.rec["type"]

    @property
    def status(self) -> str:
        last = self.history[-1]["record"]["decision"] if self.history else "reopened"
        return "pending" if last == "reopened" else last

    @property
    def suggested(self) -> bool:
        """True if only the vision model raised this case; the rules did not."""
        return self.rec.get("details", {}).get("source") == "second_opinion"

    @property
    def version(self) -> int:
        return len(self.history)

    @property
    def auto_plate(self) -> str | None:
        return self.rec.get("details", {}).get("plate")

    @property
    def plate(self) -> str | None:
        """The plate a reviewer confirmed, or the automatic reading while the case is pending."""
        return self.history[-1]["record"].get("plate") if self.status != "pending" else self.auto_plate

    def file(self, name: str) -> Path | None:
        root = self.run.resolve()
        for rel in self.entry.get("files", {}):
            p = (root / rel).resolve()
            if p.name == name and p.is_relative_to(root) and p.is_file():
                return p
        return None

    def altered_files(self) -> list[str]:
        """Evidence files that are missing, outside the run folder, or no longer match their hash."""
        root, bad = self.run.resolve(), []
        for rel, h in self.entry.get("files", {}).items():
            p = (root / rel).resolve()
            if not p.is_relative_to(root) or not p.is_file() or sha256_file(p) != h:
                bad.append(rel)
        return bad


def find_runs(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted({p.parent for p in root.rglob("ledger.jsonl")}) if root.is_dir() else []


def load_cases(run: str | Path) -> list[Case]:
    run, cases = Path(run), {}
    for line in (run / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e["record"].get("type") == "review":
            c = cases.get(e["record"]["case"])
            if c:
                c.history.append(e)
        else:
            cases[e["hash"]] = Case(run, e)
    return list(cases.values())


def decide(case: Case, decision: str, reviewer: str, plate: str | None = None, no_plate: bool = False,
           reason: str | None = None, note: str = "") -> dict:
    """Record a decision. Approval needs intact evidence and either a valid plate or an explicit 'no plate'."""
    reviewer, note = reviewer.strip(), note.strip()
    if decision not in DECISIONS:
        raise ReviewError(f"unknown decision {decision!r}")
    if not reviewer:
        raise ReviewError("Enter your name first: every decision is signed off by a person.")
    rec = {"type": "review", "case": case.id, "case_seq": case.entry["seq"], "decision": decision,
           "reviewer": reviewer, "note": note}
    if decision == "approved":
        bad = case.altered_files()
        if bad:
            raise ReviewError("Evidence was altered or is missing, so this case can't be approved: " + ", ".join(bad))
        plate = clean(plate or "")
        if no_plate and plate:
            raise ReviewError("Either enter a plate or tick 'plate not readable', not both.")
        if not no_plate:
            if not plate:
                raise ReviewError("Enter the plate, or tick 'plate not readable'.")
            why = plate_problem(plate)
            if why:
                raise ReviewError(f"Plate {plate}: {why}.")
        rec["plate"] = None if no_plate else plate
        rec["plate_source"] = "none" if no_plate else "automatic" if plate == case.auto_plate else "reviewer"
    elif decision == "rejected":
        if reason not in REJECT_REASONS:
            raise ReviewError("Pick a reason for rejecting.")
        if reason.startswith("Other") and not note:
            raise ReviewError("Add a note explaining the reason.")
        rec["reason"] = reason

    def unchanged():
        now = next((c for c in load_cases(case.run) if c.id == case.id), None)
        if now is None or now.version != case.version:
            raise ReviewError("Someone else decided this case in the meantime. Reload and check again.")

    return Ledger(case.run).append(rec, check=unchanged)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; behaves with small n, unlike k/n +- z*se."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def summary(cases: list[Case]) -> dict:
    by_type = {}
    for t in sorted({c.type for c in cases}):
        st = Counter(c.status for c in cases if c.type == t)
        n = st["approved"] + st["rejected"]
        by_type[t] = {"cases": sum(st.values()), "approved": st["approved"], "rejected": st["rejected"],
                      "pending": st["pending"], "precision": st["approved"] / n if n else None,
                      "ci": wilson(st["approved"], n) if n else None}
    # how often a reviewer kept the automatic plate, among approved cases that had one
    read = [c for c in cases if c.status == "approved" and c.auto_plate]
    return {"cases": len(cases), **{s: sum(c.status == s for c in cases) for s in ("pending", "approved", "rejected")},
            "by_type": by_type, "reject_reasons": dict(Counter(
                c.history[-1]["record"]["reason"] for c in cases if c.status == "rejected").most_common()),
            "auto_plates_checked": len(read), "auto_plates_kept": sum(c.plate == c.auto_plate for c in read)}


def _cell(v) -> str:
    """Spreadsheets run cells that start like a formula; notes are typed by people, so defuse them."""
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def to_csv(cases: list[Case]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["run", "case", "violation", "video", "time_s", "confidence", "status", "plate", "automatic_plate",
                "reviewer", "decided_utc", "reason", "note", "case_hash"])
    for c in cases:
        last = c.history[-1] if c.history else None
        r = last["record"] if last else {}
        w.writerow([_cell(x) for x in (
            c.run.name, c.entry["seq"], c.type, c.rec.get("source", {}).get("name"), c.rec["t"], c.rec["confidence"],
            c.status, c.plate if c.status == "approved" else None, c.auto_plate, r.get("reviewer"),
            last["time_utc"] if last else None, r.get("reason"), r.get("note"), c.id)])
    return buf.getvalue()
