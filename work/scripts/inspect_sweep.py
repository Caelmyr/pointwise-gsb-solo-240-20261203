"""Import a native kinetic-sweep ZIP through the FluxGarnet pipeline and read
signed Bz intervals at the two sweep-card original spots for every pair."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")

import numpy as np

sys.path.insert(0, "/workspace")

from fluxgarnet.native import parse_capture
from fluxgarnet.magnetic import PhysicalImage

INNER = (24, 32)   # (column, row)
OUTER = (63, 32)


def main(zip_path):
    with open(zip_path, "rb") as handle:
        capture = parse_capture(handle.read())
    print("capture:", capture.title)
    print("grid:", capture.grid_id, capture.sensor_id, capture.shape,
          "pitch", capture.spacing_mm)
    optics = PhysicalImage(capture, {})
    cal = optics.calibration
    print("calibration accepted:", cal.accepted)
    print("calibrated range mT:", cal.field[0], "to", cal.field[-1],
          "fit uncertainty rad:", cal.fit_uncertainty)
    print("witness count:", len(cal.witnessed))
    rows = []
    for pair in sorted(capture.pairs.values(), key=lambda p: p.second):
        result = optics.field(pair)
        record = {"id": pair.id, "purpose": pair.purpose, "branch": pair.branch,
                  "H": pair.external_mT, "t": pair.second}
        for name, (x, y) in (("inner", INNER), ("outer", OUTER)):
            flag = int(result.flags[y, x])
            record[f"{name}_flag"] = flag
            if flag == 0:
                record[f"{name}_B"] = float(result.field[y, x])
                record[f"{name}_lo"] = float(result.low[y, x])
                record[f"{name}_hi"] = float(result.high[y, x])
            else:
                record[f"{name}_B"] = None
                record[f"{name}_lo"] = None
                record[f"{name}_hi"] = None
        rows.append(record)
    header = f"{'id':12s} {'purpose':9s} {'branch':10s} {'H':6s} {'t':>8s} | " \
             f"{'inner B':>9s} {'lo':>8s} {'hi':>8s} fl | {'outer B':>9s} {'lo':>8s} {'hi':>8s} fl"
    print(header)
    for r in rows:
        def fmt(key):
            return f"{r[key]:9.3f}" if r[key] is not None else f"{'--':>9s}"
        print(f"{r['id']:12s} {r['purpose']:9s} {r['branch']:10s} {r['H']:6.1f} "
              f"{r['t']:8.3f} | {fmt('inner_B')} {fmt('inner_lo'):>8s} {fmt('inner_hi'):>8s} "
              f"{r['inner_flag']:2d} | {fmt('outer_B')} {fmt('outer_lo'):>8s} "
              f"{fmt('outer_hi'):>8s} {r['outer_flag']:2d}")
    return capture, optics, rows


if __name__ == "__main__":
    main(sys.argv[1])
