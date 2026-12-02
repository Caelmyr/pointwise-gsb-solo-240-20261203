"""Equilibrium recovery, schedule design and acceptance adjudication.

Physics (sweep card): B(t+dt)-S = (B(t)-S) exp(-dt/tau), tau in [1.96, 2.04] s,
state in [-16,16] mT. A single late read at hold time t is bounded by the worst
possible 32 mT initial separation: |r-S| <= 32 exp(-t/tau).
Two reads of the SAME constant-field hold separated by dt give
S = (r2 - q r1)/(1-q), q=exp(-dt/tau).
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

sys.path.insert(0, "/workspace")
from fluxgarnet.native import parse_capture
from fluxgarnet.layers import explain

TAU_MIN, TAU_MAX = 1.96, 2.04
INNER = (24, 32)
OUTER = (63, 32)
DATA = Path("/workspace/data/kinetic-sweep-inputs")


def trace_audit(log):
    trace = log["trace"]
    continuous = all(abs(a["stop_s"] - b["start_s"]) < 1e-9 and
                     abs(a["stop_mT"] - b["start_mT"]) < 1e-9
                     for a, b in zip(trace, trace[1:]))
    # Segment-wise motion sign (each segment's own start->stop).
    seg_signs = []
    turn_at = None
    for seg in trace:
        d = seg["stop_mT"] - seg["start_mT"]
        if abs(d) > 1e-9:
            s = 1 if d > 0 else -1
            if seg_signs and s != seg_signs[-1][0]:
                turn_at = seg["start_mT"]
            seg_signs.append((s, seg))
    changes = sum(1 for i in range(1, len(seg_signs))
                  if seg_signs[i][0] != seg_signs[i - 1][0])
    # monotone legs: every up segment +, every down segment -, in order
    up = [s for s, _ in seg_signs if s == 1]
    down = [s for s, _ in seg_signs if s == -1]
    ordered = all(s == 1 for s, _ in seg_signs[:len(up)]) and \
        all(s == -1 for s, _ in seg_signs[len(up):])
    speed_ok = all(abs((g["stop_mT"] - g["start_mT"]) / (g["stop_s"] - g["start_s"])) <= 6.0001
                   for g in trace if abs(g["stop_mT"] - g["start_mT"]) > 1e-9)
    return {"continuous": continuous, "direction_changes": changes,
            "turn_at_mT": turn_at, "single_positive_turn": changes == 1 and turn_at == 16.0,
            "legs_monotone_in_order": ordered, "speed_ok": speed_ok,
            "start_mT": trace[0]["start_mT"], "end_mT": trace[-1]["stop_mT"]}


def holds_of(log):
    return [(g["start_mT"], g["start_s"], g["stop_s"]) for g in log["trace"]
            if g["start_mT"] == g["stop_mT"]]


def wait_at(field, second, holds):
    waits = [second - t0 for f, t0, t1 in holds
             if f == field and t0 - 1e-9 <= second <= t1 + 1e-9]
    return min(waits) if waits else None


def two_time_bracket(lo1, hi1, lo2, hi2, dt):
    corners = []
    for a in (lo1, hi1):
        for b in (lo2, hi2):
            for tau in (TAU_MIN, TAU_MAX):
                q = math.exp(-dt / tau)
                corners.append((b - q * a) / (1 - q))
    return min(corners), max(corners)


def single_envelope(lo, hi, t):
    lo_out, hi_out = math.inf, -math.inf
    for r in (lo, hi):
        for tau in (TAU_MIN, TAU_MAX):
            q = math.exp(-t / tau)
            lo_out = min(lo_out, r - 32.0 * q)
            hi_out = max(hi_out, r + 32.0 * q)
    return lo_out, hi_out


def sign_of(lo, hi):
    if lo > 0:
        return "POS"
    if hi < 0:
        return "NEG"
    return "UNRESOLVED"


def main():
    readings = json.loads(Path("/workspace/work/out/case_readings.json").read_text())
    report = {}
    for tag, info in readings.items():
        log = json.loads((DATA / f"{tag}-logged-path.json").read_text())
        cap = parse_capture((DATA / f"{tag}-native.zip").read_bytes())
        from fluxgarnet.magnetic import PhysicalImage
        optics = PhysicalImage(cap, {})
        audit = trace_audit(log)
        holds = holds_of(log)
        rows = info["rows"]
        by_id = {r["id"]: r for r in rows}
        # clock cross-check restricted to sweep/snapshot events
        clock = log["matched_camera_clock"]
        clock_bad = []
        for cid, ev in clock.items():
            pair = cap.pairs.get(cid)
            if pair is None:
                clock_bad.append(f"{cid}: missing originals")
                continue
            if abs(pair.second - ev["seconds"]) > 1e-6 or \
               abs(pair.external_mT - ev["applied_mT"]) > 1e-9 or \
               pair.branch != ev["direction"]:
                clock_bad.append(f"{cid}: clock/manifest mismatch")
        # same-hold pairs: consecutive equal-field, equal-branch events in one hold
        pair_evidence = []
        events = [r for r in rows if r["purpose"] in ("sweep", "snapshot")]
        used = set()
        for earlier, later in zip(events, events[1:]):
            if earlier["id"] in used or later["id"] in used:
                continue
            if earlier["H"] == later["H"] and earlier["branch"] == later["branch"]:
                w0 = earlier["hold_s"]
                w1 = later["hold_s"]
                if w0 is not None and w1 is not None and w1 > w0:
                    dt = later["t"] - earlier["t"]
                    rec = {"field": earlier["H"], "branch": earlier["branch"],
                           "e0": earlier["id"], "e1": later["id"],
                           "wait0": w0, "wait1": w1, "dt": dt, "zones": {}}
                    for zone in ("inner", "outer"):
                        f0 = earlier[f"{zone}_flag"]
                        f1 = later[f"{zone}_flag"]
                        if f0 == 0 and f1 == 0:
                            lo, hi = two_time_bracket(
                                earlier[f"{zone}_lo"], earlier[f"{zone}_hi"],
                                later[f"{zone}_lo"], later[f"{zone}_hi"], dt)
                            rec["zones"][zone] = {"lo": lo, "hi": hi, "sign": sign_of(lo, hi)}
                        else:
                            reasons = sorted(set(explain(f0) + explain(f1)))
                            rec["zones"][zone] = {"lo": None, "hi": None,
                                                  "sign": "ABSENT", "why": reasons}
                    pair_evidence.append(rec)
                    used.update((earlier["id"], later["id"]))
        # single late-read envelopes for every held event
        singles = []
        for r in events:
            if r["hold_s"] is None or r["id"] in used:
                continue
            rec = {"id": r["id"], "field": r["H"], "branch": r["branch"],
                   "wait": r["hold_s"], "zones": {}}
            for zone in ("inner", "outer"):
                if r[f"{zone}_flag"] == 0:
                    lo, hi = single_envelope(r[f"{zone}_lo"], r[f"{zone}_hi"], r["hold_s"])
                    rec["zones"][zone] = {"lo": lo, "hi": hi, "sign": sign_of(lo, hi)}
                else:
                    rec["zones"][zone] = {"lo": None, "hi": None, "sign": "ABSENT",
                                          "why": explain(r[f"{zone}_flag"])}
            singles.append(rec)
        report[tag] = {"audit": audit, "clock_bad": clock_bad,
                       "same_hold_pairs": pair_evidence, "single_envelopes": singles}
    Path("/workspace/work/out/equilibrium.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False))
    for tag, rep in report.items():
        print("=" * 110)
        print(tag, "| audit:", rep["audit"], "| clock_bad:", rep["clock_bad"] or "none")
        print("  SAME-HOLD two-time equilibrium brackets:")
        for p in rep["same_hold_pairs"]:
            for zone, z in p["zones"].items():
                if z["lo"] is None:
                    print(f"    {zone:5s} H={p['field']:+5.1f} {p['branch']:10s} "
                          f"dt={p['dt']:.3f}  ABSENT {z['why']}")
                else:
                    print(f"    {zone:5s} H={p['field']:+5.1f} {p['branch']:10s} "
                          f"dt={p['dt']:.3f}  S in [{z['lo']:+8.3f},{z['hi']:+8.3f}] "
                          f"width={z['hi']-z['lo']:.3f} -> {z['sign']}")
        print("  SINGLE late-read worst-case envelopes:")
        for s in rep["single_envelopes"]:
            for zone, z in s["zones"].items():
                if z["lo"] is None:
                    print(f"    {zone:5s} {s['id']:10s} H={s['field']:+5.1f} "
                          f"t={s['wait']:5.2f}  ABSENT {z['why']}")
                else:
                    print(f"    {zone:5s} {s['id']:10s} H={s['field']:+5.1f} "
                          f"t={s['wait']:5.2f}  S in [{z['lo']:+8.3f},{z['hi']:+8.3f}] "
                          f"width={z['hi']-z['lo']:.3f} -> {z['sign']}")


if __name__ == "__main__":
    main()
