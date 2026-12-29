"""RoadWarden control room (Streamlit). Start it with `roadwarden review --runs runs`.

Screens only: every rule about what may be decided lives in review.py."""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from roadwarden.evidence import LABELS
from roadwarden.ledger import verify
from roadwarden.review import (REJECT_REASONS, ReviewError, decide, find_runs, load_cases, summary, to_csv)

BLUE = "#257de0"
ICON = {"pending": "🟡", "approved": "✅", "rejected": "🚫"}


def name(t: str) -> str:
    return LABELS.get(t, t.replace("_", " ")).capitalize()


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def queue(cases):
    st.title("Review queue")
    a, b, c = st.columns([1, 1, 2])
    status = a.selectbox("Status", ["pending", "approved", "rejected"], format_func=str.capitalize, key="f_status")
    kind = b.selectbox("Violation", ["all"] + sorted({x.type for x in cases}), key="f_type",
                       format_func=lambda t: "All" if t == "all" else name(t))
    todo = [x for x in cases if x.status == status and kind in ("all", x.type)]
    if msg := st.session_state.pop("flash", None):
        st.toast(msg)
    if not todo:
        st.success("Nothing waiting for review." if status == "pending" else f"No {status} cases.")
        return
    ids = [x.id for x in todo]
    by_id = {x.id: x for x in todo}
    if st.session_state.get("case") not in ids:
        st.session_state["case"] = ids[0]
    cid = c.selectbox(f"Case ({len(todo)} {status})", ids, key="case", format_func=lambda i: (
        f"{by_id[i].run.name} · #{by_id[i].entry['seq']} · {name(by_id[i].type)} · {by_id[i].rec['t']:.1f} s"))
    case = by_id[cid]
    left, right = st.columns([3, 2], gap="large")
    with left:
        clip, snap = case.file("clip.mp4"), case.file("snapshot.jpg")
        if clip:
            st.video(str(clip), autoplay=True, muted=True, loop=True)
        if snap:
            try:
                st.image(str(snap), caption="The violation moment")
            except OSError:
                st.warning("The snapshot is damaged and can't be shown.")
        if not clip and not snap:
            st.warning("No evidence files found for this case.")
    with right:
        facts(case)
        if status == "pending":
            decision_form(case)
        else:
            closed(case)


def facts(case):
    r, d = case.rec, case.rec.get("details", {})
    st.subheader(name(case.type))
    a, b = st.columns(2)
    a.metric("Confidence", ">99%" if r["confidence"] > 0.99 else pct(r["confidence"]), help="How sure the system is. It can still be wrong: check the clip.")
    b.metric("Plate", case.plate or "Unread", help=d.get("plate_reason") or None)
    if not case.auto_plate and d.get("plate_reason"):
        st.caption(f"Not read automatically: {d['plate_reason']}")
    if op := d.get("second_opinion"):
        said = {"violation": "🔎 The vision model **agrees**", "no violation": "⚠️ The vision model **disagrees**: look closely",
                "unsure": "🔎 The vision model is **unsure**"}.get(op["verdict"], "The vision model was not asked")
        if d.get("source") == "second_opinion":
            st.info("🔎 **Suggested by the vision model.** The rules did not flag this. Check it carefully.")
        else:
            st.caption(said)
    bad = case.altered_files()
    if bad:
        st.error("Evidence altered or missing. This case can't be approved.\n\n" + "\n".join(f"- `{b}`" for b in bad))
    else:
        st.caption("✅ Evidence files match the ledger")
    with st.expander("Case details"):
        st.json({"video": r.get("source"), "privacy": r.get("privacy"), "measurements": d, "case hash": case.id},
                expanded=2)


def submit(case, decision, **kw):
    try:
        decide(case, decision, st.session_state.get("reviewer", ""), **kw)
    except (ReviewError, PermissionError, TimeoutError) as e:
        st.error(str(e))
        return
    st.session_state["flash"] = f"Case {decision}. Recorded in the ledger."
    st.session_state.pop("case", None)
    st.rerun()


def decision_form(case):
    k = f"{case.id}:{case.version}"  # fresh fields for every case
    approve, reject = st.tabs(["Approve", "Reject"])
    with approve, st.form(f"ok:{k}"):
        plate = st.text_input("Plate (check it against the clip)", value=case.auto_plate or "",
                              placeholder="TS09EA1234", key=f"plate:{k}")
        none = st.checkbox("Plate not readable", key=f"none:{k}")
        note = st.text_input("Note (optional)", key=f"okn:{k}")
        if st.form_submit_button("Approve violation", type="primary", width="stretch"):
            submit(case, "approved", plate=plate, no_plate=none, note=note)
    with reject, st.form(f"no:{k}"):
        reason = st.selectbox("Reason", REJECT_REASONS, index=None, placeholder="Pick a reason", key=f"why:{k}")
        note = st.text_input("Note (optional)", key=f"non:{k}")
        if st.form_submit_button("Reject case", width="stretch"):
            submit(case, "rejected", reason=reason, note=note)


def closed(case):
    last = case.history[-1]
    r = last["record"]
    st.markdown(f"{ICON[case.status]} **{case.status.capitalize()}**")
    st.text(f"By {r['reviewer']}, {last['time_utc'][:16].replace('T', ' ')} UTC"
            + (f"\nReason: {r['reason']}" if r.get("reason") else "") + (f"\nNote: {r['note']}" if r.get("note") else ""))
    if st.button("Reopen case", key=f"re:{case.id}:{case.version}"):
        submit(case, "reopened")


def analytics(cases):
    st.title("Analytics")
    s = summary(cases)
    for col, (label, v) in zip(st.columns(4), [("Cases", s["cases"]), ("Waiting", s["pending"]),
                                               ("Approved", s["approved"]), ("Rejected", s["rejected"])]):
        col.metric(label, v, border=True)
    st.subheader("Cases by violation")
    df = pd.DataFrame([{"Violation": name(t), "Cases": v["cases"], "Approved": v["approved"], "Rejected": v["rejected"],
                        "Waiting": v["pending"]} for t, v in s["by_type"].items()])
    base = alt.Chart(df).encode(y=alt.Y("Violation:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)),
                                x=alt.X("Cases:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
                                tooltip=list(df.columns))
    st.altair_chart((base.mark_bar(color=BLUE, size=20, cornerRadiusEnd=4)
                     + base.mark_text(align="left", dx=6).encode(text="Cases:Q")).properties(height=44 * len(df) + 40))
    st.subheader("How often reviewers agree")
    st.caption("The share of decided cases that a person approved. The range is a 95% interval: it is wide when few "
               "cases have been decided. It says nothing about violations the system missed.")
    st.dataframe(pd.DataFrame([{
        "Violation": name(t), "Decided": v["approved"] + v["rejected"], "Approved": v["approved"],
        "Agreement": pct(v["precision"]) if v["ci"] else "–",
        "95% range": f"{pct(v['ci'][0])} to {pct(v['ci'][1])}" if v["ci"] else "–"}
        for t, v in s["by_type"].items()]), hide_index=True, width="stretch")
    if s["auto_plates_checked"]:
        st.write(f"Automatic plates kept by the reviewer: **{s['auto_plates_kept']} of {s['auto_plates_checked']}**")
    if s["reject_reasons"]:
        st.subheader("Why cases were rejected")
        st.dataframe(pd.DataFrame(s["reject_reasons"].items(), columns=["Reason", "Cases"]), hide_index=True)
    st.download_button("Download cases (CSV)", to_csv(cases).encode("utf-8-sig"), "roadwarden_cases.csv", "text/csv",
                       help="Contains plate numbers and reviewer names. Share it carefully.")


def audit(runs):
    st.title("Audit")
    st.write("Re-checks every ledger entry and evidence file against its recorded hash.")
    if st.button("Check all evidence", type="primary"):
        st.session_state["audit"] = {str(r): verify(r) for r in runs}
    for path, rep in st.session_state.get("audit", {}).items():
        if rep["ok"]:
            st.success(f"{Path(path).name}: intact, {rep['entries']} entries" + ("" if rep["signed"] else " (unsigned)"))
            st.code(rep["head"], language=None)
        else:
            st.error(f"{Path(path).name}: {len(rep['problems'])} problem(s)\n\n"
                     + "\n".join(f"- {p}" for p in rep["problems"]))
    if st.session_state.get("audit"):
        st.caption("Keep a copy of these final hashes somewhere else: they show if a whole ledger was ever rebuilt.")
    st.subheader("Decision history")
    rows = [{"When (UTC)": h["time_utc"][:19].replace("T", " "), "Reviewer": h["record"]["reviewer"], "Run": c.run.name,
             "Case": c.entry["seq"], "Violation": name(c.type), "Decision": h["record"]["decision"].capitalize(),
             "Plate": h["record"].get("plate") or "", "Reason": h["record"].get("reason") or "",
             "Note": h["record"].get("note", "")}
            for r in runs for c in load_cases(r) for h in c.history]
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("When (UTC)", ascending=False), hide_index=True, width="stretch")
    else:
        st.info("No decisions yet.")


def main():
    st.set_page_config("RoadWarden control room", "🚦", layout="wide")
    root = sys.argv[sys.argv.index("--runs") + 1] if "--runs" in sys.argv else "runs"
    runs = find_runs(root)
    with st.sidebar:
        st.header("🚦 RoadWarden")
        page = st.radio("Page", ["Review queue", "Analytics", "Audit"], label_visibility="collapsed")
        st.text_input("Your name", key="reviewer", help="Recorded with every decision. This is not a login.")
        if runs:
            pick = st.multiselect("Runs", runs, format_func=lambda p: p.name, placeholder="All runs")
            runs = pick or runs
    if not runs:
        st.title("No cases yet")
        st.write(f"No ledger found in `{root}`. Run `roadwarden run` on a video first, or try simulated cases:")
        st.code("python scripts/make_demo_run.py\nroadwarden review --runs runs/demo", language="bash")
        return
    if page == "Audit":  # before loading cases, so a damaged ledger can still be inspected
        try:
            audit(runs)
        except (ValueError, KeyError) as e:
            st.error(f"A ledger can't be read ({e}). Use the check above to find the damage.")
        return
    try:
        cases = [c for r in runs for c in load_cases(r)]
    except (ValueError, KeyError):
        st.error("A ledger is damaged and can't be read. Open the Audit page to see where.")
        return
    queue(cases) if page == "Review queue" else analytics(cases)


main()
