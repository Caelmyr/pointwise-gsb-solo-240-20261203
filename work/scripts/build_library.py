"""Import S31 and S36 into a FluxGarnet Library, run the workbench operations
that bind the exact originals, and Save the findings through storage.Library.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")

sys.path.insert(0, "/workspace")
from fluxgarnet.native import parse_capture
from fluxgarnet.storage import Library
from fluxgarnet.operations import measure

DATA = Path("/workspace/data/kinetic-sweep-inputs")
LIB_ROOT = "/workspace/work/fluxgarnet-library"
INNER_ROI = [24, 32, 25, 33]   # single native cell (col 24, row 32)
OUTER_ROI = [63, 32, 64, 33]   # single native cell (col 63, row 32)
BOTH_ROI = [24, 32, 64, 33]


def add(library, tag):
    raw = (DATA / f"{tag}-native.zip").read_bytes()
    capture = parse_capture(raw)
    meta, was_new = library.add_capture(raw)
    return capture, meta["id"], was_new


def run_and_save(library, cap, cap_id, operation, options, label, notes):
    result = measure(operation, cap, options)
    preview = library.add_preview(result, (cap_id,))
    saved = library.save(preview["id"], label, notes)
    return result, saved


def main():
    library = Library(LIB_ROOT)
    caps = {}
    for tag in ("S31", "S36"):
        cap, cap_id, was_new = add(library, tag)
        caps[tag] = (cap, cap_id)
        print(f"{tag}: capture {cap_id} new={was_new}")

    saved_records = []
    plan = [
        ("S31", "film-calibration", {},
         "S31 measured indicator-film calibration (own standards, held-out witnesses)"),
        ("S31", "coercive-crossing", {"roi": BOTH_ROI, "maximum_interpolated_step_mT": 10},
         "S31 local zero-crossing and branch separation at inner+outer spots"),
        ("S31", "zero-remanence", {"roi": BOTH_ROI},
         "S31 zero applied field with branch history (both branch zero events)"),
        ("S36", "film-calibration", {},
         "S36 acceptance-run calibration from its own originals and standards"),
        ("S36", "coercive-crossing", {"roi": BOTH_ROI, "maximum_interpolated_step_mT": 10},
         "S36 acceptance-run local zero-crossing and separation"),
        ("S36", "zero-remanence", {"roi": BOTH_ROI},
         "S36 acceptance-run zero applied field with branch history"),
    ]
    for tag, op, opts, label in plan:
        cap, cap_id = caps[tag]
        result, saved = run_and_save(library, cap, cap_id, op, opts, label,
                                     "Kinetic sweep work order; signed equilibrium endpoints.")
        saved_records.append({"tag": tag, "operation": op, "run_id": saved["id"],
                              "label": label, "options": opts,
                              "capture_id": cap_id, "sha256": saved["sha256"]})
        print(f"saved {tag} {op}: {saved['id']}")

    # independent repeat operation binding both captures at a matched condition
    cap31, id31 = caps["S31"]
    cap36, id36 = caps["S36"]
    repeat_opts = {"event": "up-04-1", "repeat_event": "up-04-1", "roi": INNER_ROI,
                   "applied_field_tolerance_mT": 0.05, "field_tolerance_mT": 80.0,
                   "required_common_fraction": 0.9}
    rep = measure("repeat", cap31, repeat_opts, cap36)
    preview = library.add_preview(rep, (id31, id36))
    saved = library.save(preview["id"],
                         "S31 vs S36 independent same-condition return at +4 mT ascending",
                         "Both are independent visits of the same coupon, sensor and grid.")
    saved_records.append({"tag": "S31+S36", "operation": "repeat", "run_id": saved["id"],
                          "label": "S31 vs S36 same-condition return", "options": repeat_opts,
                          "capture_id": id31, "repeat_capture_id": id36, "sha256": saved["sha256"]})
    print("saved repeat:", saved["id"])

    Path("/workspace/work/out/saved_records.json").write_text(
        json.dumps(saved_records, indent=1, ensure_ascii=False))
    catalog = library.catalog()
    print("\nSaved findings now in library:", len(catalog["saved"]))
    for row in catalog["saved"]:
        print(" ", row["id"], row["operation"], "|", row["label"])


if __name__ == "__main__":
    main()
