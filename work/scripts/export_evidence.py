"""Assemble the signed work-order package: schedule, equilibrium intervals,
per-case adjudication, evidence dependencies, and export saved evidence zips.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")
from fluxgarnet.storage import Library
from fluxgarnet import exchange

OUT = Path("/workspace/work/out")
LIB_ROOT = "/workspace/work/fluxgarnet-library"
eq = json.loads((OUT / "equilibrium.json").read_text())
adj = json.loads((OUT / "adjudication.json").read_text())
readings = json.loads((OUT / "case_readings.json").read_text())
records = json.loads((OUT / "saved_records.json").read_text())


def main():
    library = Library(LIB_ROOT)
    evidence_dir = OUT / "evidence"
    evidence_dir.mkdir(exist_ok=True)
    exported = []
    for rec in records:
        meta, analysis, packet = library.result(rec["run_id"])
        refs = [rec["capture_id"]]
        if rec.get("repeat_capture_id"):
            refs.append(rec["repeat_capture_id"])
        originals = tuple(library.capture(one)[2] for one in refs)
        payload = exchange.package(meta, analysis, packet, originals)
        name = f"{rec['tag']}-{rec['operation']}-{rec['run_id']}.zip"
        path = evidence_dir / name
        path.write_bytes(payload)
        exported.append({"file": name, "bytes": len(payload),
                         "sha256": exchange.digest(payload), "run_id": rec["run_id"]})
    (OUT / "evidence_exports.json").write_text(json.dumps(exported, indent=1))
    print("exported", len(exported), "evidence zips to", evidence_dir)
    for e in exported:
        print(" ", e["file"], e["bytes"], "bytes", e["sha256"][:16])


if __name__ == "__main__":
    main()
