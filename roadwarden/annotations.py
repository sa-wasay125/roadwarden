"""Ground-truth labels for real clips (one YAML per video) and their validation.

Format: see docs/templates/annotation_example.yaml and docs/RECORDING_GUIDE.md §5.
Validating labels as they are written catches mistakes weeks before the benchmark.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

EVENT_TYPES = {"red_light", "wrong_way", "triple_riding", "no_helmet", "illegal_parking", "overspeed",
               "speed_reference"}
VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle", "auto_rickshaw"}
CONDITIONS = {"time_of_day": {"day", "dusk", "night"}, "weather": {"clear", "overcast", "rain"},
              "crowd": {"low", "medium", "high"}}
# Standard Indian plates (e.g. TS09EA1234, DL3CAB1234) and Bharat series (e.g. 22BH1234AB)
PLATE_RE = re.compile(r"^([A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-Z]{1,2})$")


@dataclass
class Event:
    type: str
    t: float
    where: tuple[float, float] | None = None
    vehicle: str | None = None
    plate: str | None = None
    speed_gps_kmh: float | None = None
    window: tuple[float, float] | None = None
    notes: str = ""


@dataclass
class ClipLabels:
    path: Path
    clip: str
    duration_s: float
    complete: bool
    events: list[Event] = field(default_factory=list)
    conditions: dict = field(default_factory=dict)
    scene: str | None = None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate(d: dict) -> list[str]:
    """Return a list of human-readable problems (empty = valid)."""
    errs = []
    if not isinstance(d, dict):
        return ["file is not a YAML mapping"]
    for k in ("clip", "duration_s", "complete", "events"):
        if k not in d:
            errs.append(f"missing top-level field '{k}'")
    dur = d.get("duration_s")
    if "duration_s" in d and (not _num(dur) or dur <= 0):
        errs.append("duration_s must be a positive number of seconds")
        dur = None
    if "complete" in d and not isinstance(d["complete"], bool):
        errs.append("complete must be true or false")
    for k, v in (d.get("conditions") or {}).items():
        if k in CONDITIONS and v not in CONDITIONS[k]:
            errs.append(f"conditions.{k}: '{v}' is not one of {sorted(CONDITIONS[k])}")
    events = d.get("events") or []
    if not isinstance(events, list):
        return errs + ["events must be a list"]
    for i, e in enumerate(events, 1):
        p = f"event {i}"
        if not isinstance(e, dict):
            errs.append(f"{p}: not a mapping")
            continue
        typ = e.get("type")
        if typ not in EVENT_TYPES:
            errs.append(f"{p}: type '{typ}' is not one of {sorted(EVENT_TYPES)}")
        t = e.get("t")
        if not _num(t) or t < 0:
            errs.append(f"{p}: t must be seconds >= 0")
        elif dur and t > dur:
            errs.append(f"{p}: t={t} is after the end of the clip ({dur} s)")
        w = e.get("where")
        if w is not None and not (isinstance(w, list) and len(w) == 2 and all(_num(x) and 0 <= x <= 1 for x in w)):
            errs.append(f"{p}: where must be [x, y] fractions between 0 and 1")
        if e.get("vehicle") is not None and e["vehicle"] not in VEHICLES:
            errs.append(f"{p}: vehicle '{e['vehicle']}' is not one of {sorted(VEHICLES)}")
        plate = e.get("plate")
        if plate is not None:
            from .plates import plate_problem

            why = plate_problem(str(plate))
            if why:
                errs.append(f"{p}: plate '{plate}' {why}; omit it if unsure")
        win = e.get("window")
        if win is not None:
            if not (isinstance(win, list) and len(win) == 2 and all(_num(x) for x in win) and win[0] <= win[1]):
                errs.append(f"{p}: window must be [start, end] seconds")
            elif _num(t) and not win[0] <= t <= win[1]:
                errs.append(f"{p}: t={t} is outside its window {win}")
        if typ == "speed_reference" and not _num(e.get("speed_gps_kmh")):
            errs.append(f"{p}: speed_reference needs speed_gps_kmh (from a GPS speedometer)")
        if typ in ("no_helmet", "triple_riding") and e.get("vehicle") not in (None, "motorcycle", "bicycle"):
            errs.append(f"{p}: {typ} should be on a motorcycle")
    return errs


def load(path: str | Path) -> ClipLabels:
    path = Path(path)
    d = yaml.safe_load(path.read_text())
    errs = validate(d)
    if errs:
        raise ValueError(f"{path}: " + "; ".join(errs))
    evs = []
    for e in d["events"] or []:
        evs.append(Event(e["type"], float(e["t"]), tuple(e["where"]) if e.get("where") else None,
                         e.get("vehicle"), str(e["plate"]).replace(" ", "").upper() if e.get("plate") else None,
                         e.get("speed_gps_kmh"), tuple(e["window"]) if e.get("window") else None, e.get("notes", "")))
    return ClipLabels(path, d["clip"], float(d["duration_s"]), d["complete"], evs, d.get("conditions") or {},
                      d.get("scene"))


def check_dir(root: str | Path) -> tuple[int, dict[Path, list[str]]]:
    """Validate every *.yaml label file under root. Returns (n_files, {path: errors})."""
    files = sorted(p for p in Path(root).rglob("*.yaml") if not p.name.startswith("scene"))
    problems = {}
    for p in files:
        try:
            errs = validate(yaml.safe_load(p.read_text()))
        except yaml.YAMLError as e:
            errs = [f"YAML syntax error: {e}"]
        if errs:
            problems[p] = errs
    return len(files), problems
