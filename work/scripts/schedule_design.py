"""Design two legal new-sweep schedules under the sweep-card resource limits
and compute the equilibrium brackets each schedule would produce, using the
measured S31 optical intervals as the numerical prototype (same coupon).

Limits per leg: <=6 optional analyzer pairs, <=17 optional hold seconds.
Fixed captures (terminal start, zero, terminal end) do not draw the budget.
Every off-zero hold must stay inside [0,10] s after arrival; motion <=6 mT/s.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")

TAU_MIN, TAU_MAX = 1.96, 2.04
OPT_PAIR_CAP = 6
HOLD_CAP = 17.0


def two_time_width(r_halfwidth, dt):
    """Worst-case equilibrium bracket half-width from two same-hold reads.

    Each read has interval r +/- e. S corner spread is e*(1+q)/(1-q) half-width
    plus the central-estimator corner span; the full width is
    2*e*(1+q)/(1-q) across the four optical corners and two taus."""
    widths = []
    for tau in (TAU_MIN, TAU_MAX):
        q = math.exp(-dt / tau)
        widths.append(2 * r_halfwidth * (1 + q) / (1 - q))
    return max(widths)


def single_width(r_halfwidth, t):
    """Full envelope width for one late read: optical 2e plus 2*32q."""
    out = -math.inf
    for tau in (TAU_MIN, TAU_MAX):
        q = math.exp(-t / tau)
        out = max(out, 2 * r_halfwidth + 64.0 * q)
    return out


def required_dt_for_width(r_halfwidth, target_full_width):
    lo, hi = 0.05, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if two_time_width(r_halfwidth, mid) > target_full_width:
            lo = mid
        else:
            hi = mid
    return hi


def required_t_for_width(r_halfwidth, target_full_width):
    lo, hi = 0.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if single_width(r_halfwidth, mid) > target_full_width:
            lo = mid
        else:
            hi = mid
    return hi


def main():
    # Optical interval half-widths at the two spots from S31 (calibrated Bz).
    proto = json.loads(Path("/workspace/work/out/case_readings.json").read_text())["S31"]["rows"]
    by_id = {r["id"]: r for r in proto}
    e = {}
    for name, spot in (("inner", "inner"), ("outer", "outer")):
        for eid in ("up-04-0", "up-04-1", "up-03-0", "up-03-1",
                    "up-06-0", "up-09-0", "dn-04-0", "dn-04-1"):
            r = by_id[eid]
            e[(spot, eid)] = (r[f"{spot}_hi"] - r[f"{spot}_lo"]) / 2
    e_inner_early = e[("inner", "up-04-0")]
    e_outer_early = e[("outer", "up-04-0")]
    print("Optical Bz interval half-widths (mT):")
    print(f"  inner early/late ~= {e_inner_early:.4f}")
    print(f"  outer early/late ~= {e_outer_early:.4f}")
    print()
    print("Two-time full bracket width vs dt (inner, e=%.4f):" % e_inner_early)
    for dt in (1.75, 2.0, 2.3, 2.5, 2.75, 3.0):
        print(f"  dt={dt:4.2f}s -> inner width {two_time_width(e_inner_early,dt):6.3f} mT, "
              f"outer width {two_time_width(e_outer_early,dt):6.3f} mT")
    print()
    print("Single late-read full envelope width vs hold t:")
    for t in (5.0, 5.5, 7.0, 8.0, 8.5, 9.0, 10.0):
        print(f"  t={t:4.1f}s -> inner width {single_width(e_inner_early,t):6.3f} mT, "
              f"outer width {single_width(e_outer_early,t):6.3f} mT")
    print()
    print("Minimum dt for inner two-time full width <=1.0 mT: %.3f s"
          % required_dt_for_width(e_inner_early, 1.0))
    print("Minimum hold t for inner single-read full width <=1.0 mT: %.3f s"
          % required_t_for_width(e_inner_early, 1.0))

    # ---- Schedule A: four two-time holds per leg (both zones, tight) ----
    # Ascending holds at +3 (inner cross low side) and +4 (inner cross high side);
    # those same holds cover outer near signs. Far outer signs use the +6/+9
    # single long holds present in the fixed timeline; but to keep the envelope
    # signable within budget, Schedule A places two-time pairs at +3 and +4 only
    # and uses the remaining budget on outer far holds at +6/+9.
    schedule_a_up = [
        # (field, first wait, second wait)
        (3.0, 0.0, 3.00),
        (4.0, 0.0, 2.75),
        (6.0, 0.0, 5.00),
        (9.0, 0.0, 5.50),
    ]
    # resource use: pairs = 2 per two-time field * 2 fields + 1 each far field
    pairs_a = 2 * 2 + 2
    holds_a = sum(w1 + w2 for _, w1, w2 in schedule_a_up[:2]) + \
        sum(w2 for _, w1, w2 in schedule_a_up[2:])
    print()
    print("SCHEDULE A (per leg):", schedule_a_up)
    print(f"  optional pairs={pairs_a} (cap {OPT_PAIR_CAP}), "
          f"optional hold seconds={holds_a:.2f} (cap {HOLD_CAP})")
    # widths produced
    print("  inner two-time widths: +3 %.3f mT, +4 %.3f mT"
          % (two_time_width(e_inner_early, 3.0), two_time_width(e_inner_early, 2.75)))
    print("  outer two-time widths: +3 %.3f mT, +4 %.3f mT"
          % (two_time_width(e_outer_early, 3.0), two_time_width(e_outer_early, 2.75)))
    print("  outer single envelopes: +6 %.3f mT, +9 %.3f mT"
          % (single_width(e_outer_early, 5.0), single_width(e_outer_early, 5.5)))

    # ---- Schedule B: two long single holds per leg (inner 1 mT, spare pairs) ----
    schedule_b_up = [(3.0, 8.50), (4.0, 8.00)]
    pairs_b = 2
    holds_b = sum(w for _, w in schedule_b_up)
    print()
    print("SCHEDULE B (per leg):", schedule_b_up)
    print(f"  optional pairs={pairs_b} (cap {OPT_PAIR_CAP}, spare {OPT_PAIR_CAP-pairs_b}), "
          f"optional hold seconds={holds_b:.2f} (cap {HOLD_CAP}, spare {HOLD_CAP-holds_b:.2f})")
    print("  inner single widths: +3 %.3f mT, +4 %.3f mT"
          % (single_width(e_inner_early, 8.5), single_width(e_inner_early, 8.0)))
    # Can any outer far single hold fit with remaining seconds?
    spare_t = HOLD_CAP - holds_b
    print("  remaining hold seconds after inner: %.2f -> longest legal outer add %.2f s"
          % (spare_t, min(spare_t, 10.0)))
    if spare_t > 0:
        print("  outer single envelope at that add: %.3f mT"
              % single_width(e_outer_early, min(spare_t, 10.0)))


if __name__ == "__main__":
    main()
