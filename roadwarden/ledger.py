"""Tamper-evident evidence ledger: an append-only, SHA-256 hash-chained JSONL file.

Every entry records a violation plus the SHA-256 of each evidence file, and the hash of the
previous entry. Editing, deleting or reordering any entry, or changing any evidence file, breaks
the chain at that point, and `roadwarden verify <dir>` says exactly where.

A hash chain alone can be rebuilt from scratch by someone who rewrites everything. Two guards:
- publish or share the head hash (`verify` prints it): a rebuilt chain has a different head;
- set ROADWARDEN_LEDGER_KEY: each entry also carries an HMAC-SHA256 that can't be forged without it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64
KEY_ENV = "ROADWARDEN_LEDGER_KEY"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _key(key: str | bytes | None) -> bytes | None:
    key = key if key is not None else os.environ.get(KEY_ENV)
    return key.encode() if isinstance(key, str) else key


def _seal(body: dict, key: bytes | None) -> dict:
    entry = dict(body)
    entry["hash"] = hashlib.sha256(canonical(body)).hexdigest()
    if key:
        entry["hmac"] = hmac.new(key, entry["hash"].encode(), hashlib.sha256).hexdigest()
    return entry


class Ledger:
    """Append-only ledger in `dir/ledger.jsonl`; evidence file paths are stored relative to `dir`."""

    def __init__(self, root: str | Path, key: str | bytes | None = None):
        self.root = Path(root)
        self.path = self.root / "ledger.jsonl"
        self.key = _key(key)
        self._sync()

    def _sync(self) -> dict | None:
        """Read the current end of the chain (another process may have appended). Returns the last entry."""
        self.seq, self.head, last = 0, GENESIS, None
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    last = json.loads(line)
                    self.seq, self.head = last["seq"], last["hash"]
        return last

    @contextmanager
    def _lock(self, timeout_s: float = 10.0):
        """One writer at a time, across processes: two writers would fork the chain."""
        lock = self.root / "ledger.lock"
        t0 = time.monotonic()
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except FileExistsError:
                if time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f"{lock} is held; if no RoadWarden process is running, delete it") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)

    def append(self, record: dict, files: list[str | Path] = (), check=None) -> dict:
        """Add an entry. `check()` runs under the lock, before writing, and may raise to refuse it."""
        with self._lock():
            last = self._sync()
            if last and "hmac" in last and not self.key:
                raise PermissionError(f"this ledger is signed: set {KEY_ENV} to add to it")
            if check:
                check()
            return self._append(record, files)

    def _append(self, record: dict, files) -> dict:
        hashes = {}
        root = self.root.resolve()
        for f in files:
            p = Path(f)
            p = p.resolve() if p.is_absolute() or p.exists() else (root / p).resolve()
            hashes[p.relative_to(root).as_posix()] = sha256_file(p)
        body = {"seq": self.seq + 1, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "prev": self.head, "record": record, "files": hashes}
        entry = _seal(body, self.key)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.seq, self.head = entry["seq"], entry["hash"]
        return entry


def verify(root: str | Path, key: str | bytes | None = None) -> dict:
    """Recompute the chain and every file hash. Returns {ok, entries, head, problems}."""
    root = Path(root)
    path = root / "ledger.jsonl"
    key = _key(key)
    problems: list[str] = []
    if not path.exists():
        return {"ok": False, "entries": 0, "head": None, "problems": [f"no ledger at {path}"], "missing": True,
                "signed": bool(key)}
    prev, n = GENESIS, 0
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {ln}: not valid JSON")
            break
        n += 1
        body = {k: v for k, v in e.items() if k not in ("hash", "hmac")}
        if e.get("seq") != n:
            problems.append(f"entry {n}: sequence number is {e.get('seq')} (entry missing or reordered)")
        if e.get("prev") != prev:
            problems.append(f"entry {n}: does not link to the entry before it (chain broken)")
        if hashlib.sha256(canonical(body)).hexdigest() != e.get("hash"):
            problems.append(f"entry {n}: contents were changed after it was written")
        if key:
            want = hmac.new(key, str(e.get("hash")).encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(want, str(e.get("hmac", ""))):
                problems.append(f"entry {n}: HMAC signature missing or wrong")
        for rel, h in (e.get("files") or {}).items():
            f = root / rel
            if not f.exists():
                problems.append(f"entry {n}: evidence file {rel} is missing")
            elif sha256_file(f) != h:
                problems.append(f"entry {n}: evidence file {rel} was modified")
        prev = e.get("hash")
    return {"ok": not problems, "entries": n, "head": prev if n else None, "problems": problems,
            "signed": bool(key)}
