"""Re-run coercive-crossing with explicit focus on the two sweep-card spots."""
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


def main():
    library = Library(LIB_ROOT)
    records = json.loads(Path("/workspace/work/out/saved_records.json").read_text())
    spots = {"inner": [24, 32], "outer": [63, 32]}
    for tag in ("S31", "S36"):
        cap = parse_capture((DATA / f"{tag}-native.zip").read_bytes())
        meta = library.catalog()
        cap_id = next(c["id"] for c in meta["captures"] if tag in c["title"])
        for zone, focus in spots.items():
            opts = {"focus": focus, "maximum_interpolated_step_mT": 10}
            result = measure("coercive-crossing", cap, opts)
            preview = library.add_preview(result, (cap_id,))
            label = f"{tag} local zero-crossing and separation at {zone} spot {tuple(focus)}"
            saved = library.save(preview["id"], label,
                                 "Built-in interpolated crossing map; equilibrium sign is "
                                 "established separately from same-hold evidence.")
            records.append({"tag": tag, "operation": "coercive-crossing", "run_id": saved["id"],
                            "label": label, "options": opts, "capture_id": cap_id,
                            "sha256": saved["sha256"]})
            info = result.summary["branch_crossings"]
            print("=" * 90)
            print(label, saved["id"])
            for row in info:
                sel = row["selected_original_site"]
                print(f"  {row['branch']:10s} center={sel['estimated_crossing_mT']} "
                      f"bracket=[{sel['confidence_low_mT']},{sel['confidence_high_mT']}]")
                if sel.get("brackets"):
                    for b in sel["brackets"]:
                        print("      via", b["id"], b["external_mT"], "mT t=", round(b["second"], 3))
    Path("/workspace/work/out/saved_records.json").write_text(
        json.dumps(records, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
