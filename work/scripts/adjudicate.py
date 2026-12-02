"""Formal adjudication ledger.

The four applied-field endpoints that must carry a definite long-hold sign are
the inner-zone bracketing pair on each leg and the outer-zone sign pair. The
work order requires the inner pair to be resolved within 1 mT; outer pair needs
a definite sign with its own bracket, while retaining spare originals.

Admission rules (sweep card + request):
  * trace: one positive-end (+16 mT) turn, monotone legs, no reverse/reset;
  * clock/manifest agree and every signing pair belongs to one constant hold;
  * a sign may only come from a two-time same-hold bracket or the single
    late-read worst-case envelope - never from lagged zero crossings,
    interpolations or same-named fields;
  * acceptance run must re-sign every endpoint with the same guarantee.
"""
import json
from pathlib import Path

EQ = json.loads(Path("/workspace/work/out/equilibrium.json").read_text())

# Endpoint ledger: (label, branch, zone, field)
ENDPOINTS = [
    ("inner ascending low", "ascending", "inner", 3.0),
    ("inner ascending high", "ascending", "inner", 4.0),
    ("inner descending high", "descending", "inner", -3.0),
    ("inner descending low", "descending", "inner", -4.0),
    ("outer ascending", "ascending", "outer", None),
    ("outer descending", "descending", "outer", None),
]


def find_two_time(rep, branch, zone, field):
    for p in rep["same_hold_pairs"]:
        if p["branch"] == branch and p["field"] == field:
            return p["zones"][zone]
    return None


def find_outer_sign(rep, branch, zone):
    """Outer leg sign: nearest signable bracket, two-time preferred."""
    candidates = []
    for p in rep["same_hold_pairs"]:
        if p["branch"] == branch:
            z = p["zones"][zone]
            if z["lo"] is not None:
                candidates.append(("two-time", p["field"], z))
    for s in rep["single_envelopes"]:
        if s["branch"] == branch and s["id"] not in ("up-start", "dn-start", "up-end"):
            z = s["zones"][zone]
            if z["lo"] is not None and z["sign"] != "UNRESOLVED":
                candidates.append(("single", s["field"], z))
    return candidates


def main():
    ledger = {}
    for tag, rep in EQ.items():
        legal = rep["audit"]["single_positive_turn"] and rep["audit"]["legs_monotone_in_order"] \
            and rep["audit"]["continuous"] and rep["audit"]["speed_ok"] and not rep["clock_bad"]
        entry = {"trace_legal": legal, "endpoints": {}, "inner_widths_mT": [],
                 "all_signed": False, "inner_within_1mT": False}
        for label, branch, zone, field in ENDPOINTS:
            if zone == "inner":
                z = find_two_time(rep, branch, zone, field)
                if z is None:
                    entry["endpoints"][label] = {"sign": "ABSENT", "width": None}
                else:
                    width = z["hi"] - z["lo"] if z["lo"] is not None else None
                    entry["endpoints"][label] = {"sign": z["sign"], "width": width,
                                                  "lo": z["lo"], "hi": z["hi"]}
                    if width is not None:
                        entry["inner_widths_mT"].append(width)
            else:
                cands = find_outer_sign(rep, branch, zone)
                resolved = [c for c in cands if c[2]["sign"] in ("POS", "NEG")]
                if not resolved:
                    entry["endpoints"][label] = {"sign": "UNRESOLVED", "width": None,
                                                 "evidence": []}
                else:
                    # tightest resolved bracket
                    best = min(resolved, key=lambda c: c[2]["hi"] - c[2]["lo"])
                    entry["endpoints"][label] = {
                        "sign": best[2]["sign"], "width": best[2]["hi"] - best[2]["lo"],
                        "lo": best[2]["lo"], "hi": best[2]["hi"],
                        "evidence": [{"kind": c[0], "field": c[1], "sign": c[2]["sign"]}
                                     for c in resolved]}
        signs = [v["sign"] for v in entry["endpoints"].values()]
        entry["all_signed"] = all(s in ("POS", "NEG") for s in signs)
        entry["inner_within_1mT"] = bool(entry["inner_widths_mT"]) and \
            all(w <= 1.0 for w in entry["inner_widths_mT"])
        ledger[tag] = entry
    Path("/workspace/work/out/adjudication.json").write_text(
        json.dumps(ledger, indent=1, ensure_ascii=False))
    header = f"{'case':4s} {'legal':5s} | " + " | ".join(f"{lab[:18]:18s}" for lab, *_ in ENDPOINTS) + \
        " | inner<=1mT | all signed"
    print(header)
    for tag, e in ledger.items():
        cells = []
        for label, *_ in ENDPOINTS:
            v = e["endpoints"][label]
            width = f"{v['width']:.2f}" if v["width"] is not None else "  -- "
            cells.append(f"{v['sign']:10s} {width:>6s}")
        print(f"{tag:4s} {str(e['trace_legal']):5s} | " + " | ".join(cells) +
              f" | {str(e['inner_within_1mT']):10s} | {e['all_signed']}")
    print()
    # reference target signs from S31
    target = {lab: ledger["S31"]["endpoints"][lab]["sign"] for lab, *_ in ENDPOINTS}
    print("S31 reference target signs:", target)
    print()
    for tag in ledger:
        e = ledger[tag]
        if not e["trace_legal"]:
            verdict = "REJECT (illegal trace: backtrack/reset/multiple turns)"
        elif not e["all_signed"]:
            verdict = "PENDING (missing or unresolved originals -> cannot sign every endpoint)"
        else:
            same = all(e["endpoints"][lab]["sign"] == target[lab] for lab, *_ in ENDPOINTS)
            if not same:
                verdict = "REJECT (signs the opposite endpoint vs the signed work order)"
            elif e["inner_within_1mT"]:
                verdict = "ACCEPT (same guarantee, inner <=1 mT, all endpoints re-signed)"
            else:
                verdict = "PARTIAL (signs agree but inner 1 mT guarantee not met)"
        print(f"{tag}: {verdict}")


if __name__ == "__main__":
    main()
