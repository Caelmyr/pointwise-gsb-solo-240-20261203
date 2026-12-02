"""Kinetic-sweep evidence analysis on the FluxGarnet native cases.

For every S3x case:
  * parse the native ZIP through the workbench pipeline (own calibration),
  * cross-check the manifest clock against the independent logged path,
  * verify a single positive-end turn, strict monotone legs and no reverse,
  * read signed Bz intervals at the two sweep-card spots,
  * measure each camera time against the constant-field hold in the trace,
  * recover long-hold equilibrium S via (a) same-hold two-time bracketing and
    (b) the single late-exposure worst-initial-state 32 mT envelope.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

sys.path.insert(0, "/workspace")
from fluxgarnet.native import parse_capture

TAU_MIN, TAU_MAX = 1.96, 2.04
STATE_MIN, STATE_MAX = -16.0, 16.0
INNER = (24, 32)
OUTER = (63, 32)
DATA = Path("/workspace/data/kinetic-sweep-inputs")


def load_case(tag):
    cap = parse_capture((DATA / f"{tag}-native.zip").read_bytes())
    log = json.loads((DATA / f"{tag}-logged-path.json").read_text())
    return cap, log


def trace_holds(log):
    """Return constant-field hold intervals (field, start_s, stop_s)."""
    holds = []
    for seg in log["trace"]:
        if seg["start_mT"] == seg["stop_mT"]:
            holds.append((seg["start_mT"], seg["start_s"], seg["stop_s"]))
    return holds


def hold_time_for(field, second, direction, holds):
    """Continuous time already spent at this field when the shutter fires."""
    best = None
    for h_field, t0, t1 in holds:
        if h_field == field and t0 - 1e-9 <= second <= t1 + 1e-9:
            wait = second - t0
            if best is None or wait < best:
                best = wait
    return best


def check_trace(log):
    trace = log["trace"]
    # continuity
    continuous = all(abs(a["stop_s"] - b["start_s"]) < 1e-9 and
                     abs(a["stop_mT"] - b["start_mT"]) < 1e-9
                     for a, b in zip(trace, trace[1:]))
    fields = [seg["start_mT"] for seg in trace] + [trace[-1]["stop_mT"]]
    times = [seg["start_s"] for seg in trace] + [trace[-1]["stop_s"]]
    direction_changes = 0
    turn_value = None
    for a, b in zip(trace, trace[1:]):
        d = b["start_mT"] - a["stop_mT"]
        if d > 1e-9:
            step = "up"
        elif d < -1e-9:
            step = "down"
        else:
            step = "hold"
    # sign of motion segments only
    motions = [(b["start_mT"] - a["stop_mT"], a["stop_s"])
               for a, b in zip(trace, trace[1:]) if abs(b["start_mT"] - a["stop_mT"]) > 1e-9]
    signs = [1 if m > 0 else -1 for m, _ in motions]
    turns = [i for i in range(1, len(signs)) if signs[i] != signs[i - 1]]
    if len(turns) == 1:
        turn_value = trace[turns[0] + 1]["start_mT"]
    speed_ok = all(abs((b["stop_mT"] - b["start_mT"]) / (b["stop_s"] - b["start_s"])) <= 6.0001
                   for b in trace if abs(b["stop_mT"] - b["start_mT"]) > 1e-9)
    return {
        "continuous": continuous,
        "motion_sign_changes": len(turns),
        "turn_at_mT": turn_value,
        "starts_at": fields[0], "ends_at": fields[-1],
        "speed_within_6mT_s": speed_ok,
        "t_min": times[0], "t_max": times[-1],
    }


def equilibrium_two_reads(r1, lo1, hi1, r2, lo2, hi2, dt):
    """Same constant-field hold, two reads separated by dt. S=(r2-q r1)/(1-q)."""
    corners = []
    for a in (lo1, hi1):
        for b in (lo2, hi2):
            for tau in (TAU_MIN, TAU_MAX):
                q = math.exp(-dt / tau)
                corners.append((b - q * a) / (1 - q))
    return min(corners), max(corners)


def equilibrium_single_read(lo, hi, hold_seconds):
    """Worst-initial-state envelope: |r - S| <= 32 exp(-t/tau)."""
    out_lo, out_hi = math.inf, -math.inf
    for r in (lo, hi):
        for tau in (TAU_MIN, TAU_MAX):
            q = math.exp(-hold_seconds / tau)
            out_lo = min(out_lo, r - 32.0 * q)
            out_hi = max(out_hi, r + 32.0 * q)
    return out_lo, out_hi


def main():
    tags = [f"S{n}" for n in range(31, 39)]
    summary = {}
    for tag in tags:
        cap, log = load_case(tag)
        trace_info = check_trace(log)
        holds = trace_holds(log)
        optics_holder = {}
        from fluxgarnet.magnetic import PhysicalImage
        optics = PhysicalImage(cap, {})
        cal_ok = optics.calibration.accepted
        rows = []
        clock = log["matched_camera_clock"]
        # manifest-vs-log cross check
        mismatches = []
        for pair in cap.pairs.values():
            hit = clock.get(pair.id)
            if hit is None:
                mismatches.append(f"{pair.id}: not in clock")
                continue
            if abs(hit["seconds"] - pair.second) > 1e-6 or \
               abs(hit["applied_mT"] - pair.external_mT) > 1e-9 or \
               hit["direction"] != pair.branch:
                mismatches.append(f"{pair.id}: clock/manifest disagreement")
        for cid in clock:
            if cid not in cap.pairs:
                mismatches.append(f"{cid}: clock event missing originals")
        for pair in sorted(cap.pairs.values(), key=lambda p: p.second):
            if pair.purpose == "reference":
                continue
            res = optics.field(pair)
            wait = hold_time_for(pair.external_mT, pair.second, pair.branch, holds)
            row = {"id": pair.id, "purpose": pair.purpose, "branch": pair.branch,
                   "H": pair.external_mT, "t": pair.second, "hold_s": wait}
            for name, (x, y) in (("inner", INNER), ("outer", OUTER)):
                flag = int(res.flags[y, x])
                row[f"{name}_flag"] = flag
                if flag == 0:
                    row[f"{name}_B"] = float(res.field[y, x])
                    row[f"{name}_lo"] = float(res.low[y, x])
                    row[f"{name}_hi"] = float(res.high[y, x])
                else:
                    row[f"{name}_B"] = row[f"{name}_lo"] = row[f"{name}_hi"] = None
            rows.append(row)
        summary[tag] = {"trace": trace_info, "calibration": cal_ok,
                        "mismatches": mismatches, "rows": rows,
                        "grid": cap.grid_id, "sensor": cap.sensor_id,
                        "specimen": cap.specimen_id,
                        "input_hash": cap.input_hash}
    out = Path("/workspace/work/out/case_readings.json")
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    for tag, info in summary.items():
        print("=" * 100)
        print(tag, "| cal accepted:", info["calibration"], "| trace:", info["trace"],
              "| mismatches:", info["mismatches"] or "none")
        print(f"{'id':10s} {'pur':8s} {'branch':10s} {'H':6s} {'t':>9s} {'hold':>5s} |"
              f" {'inner B':>8s} [{'lo':>7s},{'hi':>7s}] fl |"
              f" {'outer B':>8s} [{'lo':>7s},{'hi':>7s}] fl")
        for r in info["rows"]:
            def cell(name):
                if r[f"{name}_B"] is None:
                    return f"{'--':>8s} [{'--':>7s},{'--':>7s}] {r[f'{name}_flag']:4d}"
                return (f"{r[f'{name}_B']:8.3f} [{r[f'{name}_lo']:7.3f},"
                        f"{r[f'{name}_hi']:7.3f}] {r[f'{name}_flag']:4d}")
            hold = "  -- " if r["hold_s"] is None else f"{r['hold_s']:5.3f}"
            print(f"{r['id']:10s} {r['purpose']:8s} {r['branch']:10s} {r['H']:6.1f} "
                  f"{r['t']:9.4f} {hold} | {cell('inner')} | {cell('outer')}")


if __name__ == "__main__":
    main()
