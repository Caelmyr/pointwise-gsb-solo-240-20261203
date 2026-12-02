"""Single-turn series-opposed pickup winding from measured indicator flux.

Two post-board lobes are wound with fixed series opposition:
    U = (dPhi_left - dPhi_right) / elapsed
with positive terminal polarity defined by the work card. Every enclosed
native cell must carry a calibrated Bz interval at BOTH endpoint photos
(up-n12 at 34 s, up-p12 at 50 s); masked or out-of-range cells invalidate the
lobe rather than being treated as zero. The R27 return carries an independent
terminal meter whose own zero/positive references calibrate the electrical
reading without any indicator-film conversion.
"""

from dataclasses import dataclass

import numpy as np

from . import jig
from .geometry import Box
from .jig import BOARDS, ELAPSED_SECONDS, LEFT_BOARD, RIGHT_BOARD, METER_QUANTIZATION_CODE
from .layers import Layer, Reason, explain, mark
from .magnetic import PhysicalImage
from .native import InputError, float_value, int_value
from .polarization import display_flags

BEFORE_EVENT = "up-n12"
AFTER_EVENT = "up-p12"
METER_FRAME = "terminal-meter"
DESIGN_MODES = frozenset({"max-guaranteed", "equal-area", "custom"})


@dataclass(frozen=True)
class FaceFlux:
    index: tuple[int, int]
    roi: tuple[int, int, int, int]
    fully_supported: bool
    unsupported_reasons: tuple
    dphi_nWb: float | None
    dphi_lo_nWb: float | None
    dphi_hi_nWb: float | None


def _face_flux(board, face_i, face_j, before, after, spacing):
    roi = board.face_roi(face_i, face_j)
    left, top, right, bottom = roi
    valid = before.valid[top:bottom, left:right] & after.valid[top:bottom, left:right]
    cell_area = spacing ** 2
    if not np.all(valid):
        reasons = set()
        for field in (before, after):
            rr, cc = np.where(~field.valid[top:bottom, left:right])
            for y, x in zip(rr, cc):
                reasons.update(explain(int(field.flags[top + y, left + x])))
        return FaceFlux((face_i, face_j), roi, False, tuple(sorted(reasons)), None, None, None)
    delta = after.field[top:bottom, left:right] - before.field[top:bottom, left:right]
    delta_lo = after.low[top:bottom, left:right] - before.high[top:bottom, left:right]
    delta_hi = after.high[top:bottom, left:right] - before.low[top:bottom, left:right]
    return FaceFlux(
        (face_i, face_j), roi, True, (),
        float((delta * cell_area).sum()),
        float((delta_lo * cell_area).sum()),
        float((delta_hi * cell_area).sum()),
    )


def face_table(capture, before, after):
    """Per-face flux change and support for both boards, keyed by board name."""
    table = {}
    for board in BOARDS:
        faces = {}
        for j in jig.FACE_INDICES:
            for i in jig.FACE_INDICES:
                faces[(i, j)] = _face_flux(board, i, j, before, after, capture.spacing_mm)
        table[board.name] = faces
    return table


def _sum_lobe(faces, chosen):
    dphi = sum(faces[cell].dphi_nWb for cell in chosen)
    dlo = sum(faces[cell].dphi_lo_nWb for cell in chosen)
    dhi = sum(faces[cell].dphi_hi_nWb for cell in chosen)
    return dphi, dlo, dhi


def _supported_faces(faces):
    return [cell for cell, flux in faces.items() if flux.fully_supported]


def _design_candidates(faces, board):
    return jig.enumerate_supported_lobes(_supported_faces(faces), board.feed)


def choose_design(table, mode):
    """Pick the left/right face sets for max-guaranteed or equal-area mode."""
    if mode not in DESIGN_MODES:
        raise InputError("Choose max-guaranteed, equal-area or custom winding design.")
    options = {}
    for board in BOARDS:
        options[board.name] = [
            (cells, *_sum_lobe(table[board.name], cells), len(cells))
            for cells in _design_candidates(table[board.name], board)
        ]
    pairs = []
    for left, dl, ll, hl, nl in options["left"]:
        for right, dr, lr, hr, nr in options["right"]:
            u_lo = (ll - hr) / ELAPSED_SECONDS
            pairs.append((u_lo, left, right, nl, nr, ll, hl, lr, hr))
    if mode == "max-guaranteed":
        chosen = max(pairs, key=lambda row: row[0])
    else:
        balanced = [row for row in pairs if row[3] == row[4]]
        if not balanced:
            raise InputError("No realizable equal-area pair exists on this fixture.")
        chosen = max(balanced, key=lambda row: row[0])
    _, left, right, *_ = chosen
    return sorted(left), sorted(right)


def read_custom(options):
    raw = options.get("winding")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise InputError("A custom winding needs left_faces and right_faces lists.")
    parsed = {}
    for side in ("left_faces", "right_faces"):
        cells = raw.get(side)
        if not isinstance(cells, list) or not 1 <= len(cells) <= 9:
            raise InputError(f"The custom winding {side} must list one to nine faces.")
        parsed[side] = cells
    return parsed


def winding_geometry(board, chosen_faces, capture):
    """Ordered CCW post cycle in native half-cell and physical mm coordinates."""
    cycle_indices = jig.boundary_cycle(chosen_faces, board.feed)
    spacing = capture.spacing_mm
    origin_x, origin_y = capture.origin_mm
    posts = []
    for i, j in cycle_indices:
        col_half, row_half = board.post_native(i, j)
        posts.append({
            "post_index": [i, j],
            "native_half_cell": [col_half, row_half],
            "x_mm": origin_x + spacing * col_half,
            "y_mm": origin_y + spacing * row_half,
            "is_feed": (i, j) == board.feed,
        })
    return posts


def _enclosed_mask(shape, board, faces):
    mask = np.zeros(shape, dtype=bool)
    for i, j in faces:
        left, top, right, bottom = board.face_roi(i, j)
        mask[top:bottom, left:right] = True
    return mask


def pickup_result(capture, options):
    mode = options.get("design", "max-guaranteed")
    if mode not in DESIGN_MODES:
        raise InputError("Choose max-guaranteed, equal-area or custom winding design.")
    optics = PhysicalImage(capture, options)
    before_event = capture.pair(BEFORE_EVENT)
    after_event = capture.pair(AFTER_EVENT)
    before, after = optics.field(before_event), optics.field(after_event)
    table = face_table(capture, before, after)

    custom = read_custom(options)
    if mode == "custom":
        if custom is None:
            raise InputError("A custom design needs the winding face lists.")
        left_faces = jig.validate_face_set(custom["left_faces"], LEFT_BOARD, _supported_faces(table["left"]))
        right_faces = jig.validate_face_set(custom["right_faces"], RIGHT_BOARD, _supported_faces(table["right"]))
        left_faces, right_faces = sorted(left_faces), sorted(right_faces)
    else:
        left_faces, right_faces = choose_design(table, mode)

    spacing = capture.spacing_mm
    face_area = (jig.STEP_NATIVE * spacing) ** 2
    dl, ll, hl = _sum_lobe(table["left"], left_faces)
    dr, lr, hr = _sum_lobe(table["right"], right_faces)
    u = (dl - dr) / ELAPSED_SECONDS
    u_lo = (ll - hr) / ELAPSED_SECONDS
    u_hi = (hl - lr) / ELAPSED_SECONDS
    area_l, area_r = len(left_faces) * face_area, len(right_faces) * face_area

    left_cycle = winding_geometry(LEFT_BOARD, left_faces, capture)
    right_cycle = winding_geometry(RIGHT_BOARD, right_faces, capture)

    # Image layers on the native grid: enclosed footprint, measured change, support.
    enclosed = (_enclosed_mask(capture.shape, LEFT_BOARD, left_faces)
                | _enclosed_mask(capture.shape, RIGHT_BOARD, right_faces))
    delta = after.field - before.field
    delta_lo = after.low - before.high
    delta_hi = after.high - before.low
    layer_flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(layer_flags, ~enclosed, Reason.OUTSIDE_REGION)
    both_valid = before.valid & after.valid
    mark(layer_flags, enclosed & ~both_valid, Reason.UNRESOLVED_FIELD)
    radius = float(np.nanmax(np.abs(delta[both_valid]))) * 1.05
    layers = (
        Layer.build("pickup-delta-bz", "Measured Bz change enclosed by the pickup lobes", "mT",
                    "diverging", delta, layer_flags, (-radius, radius)),
        Layer.build("pickup-delta-low", "Lower bound of enclosed Bz change", "mT",
                    "diverging", delta_lo, layer_flags, (-radius, radius)),
        Layer.build("pickup-delta-high", "Upper bound of enclosed Bz change", "mT",
                    "diverging", delta_hi, layer_flags, (-radius, radius)),
        Layer.build("pickup-footprint", "Wound lobe footprint over native support", "class",
                    "zones", enclosed.astype(float),
                    display_flags(np.zeros(capture.shape, dtype=np.uint16),
                                  Box(0, 0, capture.shape[1], capture.shape[0])), (0, 1)),
    )

    unavailable = []
    for board, faces in ((LEFT_BOARD, left_faces), (RIGHT_BOARD, right_faces)):
        for i, j in faces:
            flux = table[board.name][(i, j)]
            if not flux.fully_supported:
                unavailable.append({"board": board.name, "face": [i, j], "reasons": list(flux.unsupported_reasons)})

    # Excluded faces (never enclosed) with their reason, for the drawing record.
    excluded = []
    for board in BOARDS:
        for cell, flux in table[board.name].items():
            if cell in (left_faces if board.name == "left" else right_faces):
                continue
            excluded.append({
                "board": board.name, "face": list(cell),
                "usable": flux.fully_supported,
                "unavailable_reasons": list(flux.unsupported_reasons),
            })

    summary = {
        "title": "Series-opposed two-lobe pickup winding",
        "decision": "guaranteed-positive" if u_lo > 0 else ("guaranteed-negative" if u_hi < 0 else "sign-not-guaranteed"),
        "design_mode": mode,
        "events": {"before": before_event.public(), "after": after_event.public(),
                   "elapsed_seconds": ELAPSED_SECONDS},
        "terminal_voltage_nV": {"central": u, "lower": u_lo, "upper": u_hi, "unit": "nV"},
        "lobe_flux_change_nWb": {
            "left": {"central": dl, "lower": ll, "upper": hl, "faces": [list(c) for c in left_faces],
                     "area_mm2": area_l,
                     "winding_polarity": "CCW physical sense (x right, y up); its feed cut is the positive terminal"},
            "right": {"central": dr, "lower": lr, "upper": hr, "faces": [list(c) for c in right_faces],
                      "area_mm2": area_r,
                      "winding_polarity": "CCW physical sense (x right, y up); its feed cut is the negative terminal"},
        },
        "common_mode": {
            "area_left_minus_right_mm2": area_l - area_r,
            "uniform_ramp_pickup_nV_per_mT_per_s": abs(area_l - area_r),
            "balanced": abs(area_l - area_r) < 1e-15,
            "note": "A spatially uniform +1 mT/s ramp drives Ucommon=(Aleft-Aright) nV through the same opposition.",
        },
        "winding": {
            "left_feed_post": list(LEFT_BOARD.feed), "right_feed_post": list(RIGHT_BOARD.feed),
            "left_post_cycle": left_cycle, "right_post_cycle": right_cycle,
            "series_join": "Fixed paired insulated bridge joins the two feed cuts; its signed pickup area is calibrated zero.",
            "terminal_convention": "Positive U=(dPhi_left-dPhi_right)/16 s; left feed is the positive terminal, right feed negative.",
            "native_pitch_mm": spacing, "post_face_native_cells": jig.STEP_NATIVE,
            "post_face_area_mm2": face_area,
        },
        "support": {
            "enclosed_native_cells": int(np.count_nonzero(enclosed)),
            "enclosed_cells_measured_both_events": int(np.count_nonzero(enclosed & both_valid)),
            "enclosed_unmeasured_cells": int(np.count_nonzero(enclosed & ~both_valid)),
            "unusable_enclosed_faces": unavailable,
            "excluded_faces": excluded,
            "rule": "Only fully supported faces are wound. Masked or out-of-range cells at either endpoint are unknown and never zero-filled.",
        },
        "material_calibration": optics.calibration.public(),
        "notes": ("Flux integrates every enclosed native cell area, not only cells the wire crosses. "
                  "Bounds propagate each cell's measured Bz interval through Faraday's law over the actual "
                  "34-50 s endpoints; no linear evolution between photos is assumed."),
    }
    return layers, summary


# ---------------------------------------------------------------------------
# Independent R27 terminal-meter verification
# ---------------------------------------------------------------------------

def _meter_point(capture, column, row, label):
    frame = capture.frame(METER_FRAME, {"registration"})
    if not frame.present[row, column]:
        raise InputError(f"The meter {label} at ({column},{row}) is not supported by its original frame.")
    return int(frame.raw[row, column])


def meter_return(base_capture, return_capture, options, winding_summary):
    """Calibrate the R27 terminal meter from its own references and compare."""
    if METER_FRAME not in return_capture.exposures:
        raise InputError("The independent return archive must contain the terminal-meter original.")
    if return_capture.input_hash == base_capture.input_hash:
        raise InputError("Use the separate R27 return archive for the independent meter check.")
    for event_id in (BEFORE_EVENT, AFTER_EVENT):
        if event_id not in return_capture.pairs:
            raise InputError(f"The return archive is missing the {event_id} field event.")

    zero_col, zero_row = int_value(options.get("zero_column", 8), "Meter zero column", 0,
                                   return_capture.shape[1] - 1), int_value(
        options.get("zero_row", 8), "Meter zero row", 0, return_capture.shape[0] - 1)
    pos_col, pos_row = int_value(options.get("positive_column", 16), "Meter reference column", 0,
                                 return_capture.shape[1] - 1), int_value(
        options.get("positive_row", 8), "Meter reference row", 0, return_capture.shape[0] - 1)
    term_col, term_row = int_value(options.get("terminal_column", 24), "Terminal column", 0,
                                   return_capture.shape[1] - 1), int_value(
        options.get("terminal_row", 8), "Terminal row", 0, return_capture.shape[0] - 1)
    known_positive = float_value(options.get("positive_reference_nV", 0.2),
                                 "Positive meter reference, nV", 1e-9, 1e6)

    zero_code = _meter_point(return_capture, zero_col, zero_row, "zero reference")
    pos_code = _meter_point(return_capture, pos_col, pos_row, "positive reference")
    term_code = _meter_point(return_capture, term_col, term_row, "assembly terminal")
    separation = pos_code - zero_code
    if separation <= 0:
        raise InputError("The positive meter reference must read above the zero reference; the sign cannot be established.")
    slope = known_positive / separation

    def interval(code):
        center = slope * (code - zero_code)
        half = slope * METER_QUANTIZATION_CODE
        return center, center - half, center + half

    zero_u, zero_lo, zero_hi = interval(zero_code)
    pos_u, pos_lo, pos_hi = interval(pos_code)
    term_u, term_lo, term_hi = interval(term_code)

    predicted = winding_summary["terminal_voltage_nV"]
    overlaps = not (term_hi < predicted["lower"] or term_lo > predicted["upper"])
    decision = "terminal-agrees" if overlaps else "physical-mismatch"

    # R27 is independently recalibrated as a film visit too (same grid/specimen).
    optics = PhysicalImage(return_capture, options)
    before = optics.field(return_capture.pair(BEFORE_EVENT))
    after = optics.field(return_capture.pair(AFTER_EVENT))
    return_table = face_table(return_capture, before, after)
    film_check = []
    for board, face_key in ((LEFT_BOARD, "left"), (RIGHT_BOARD, "right")):
        chosen = [tuple(c) for c in winding_summary["lobe_flux_change_nWb"][face_key]["faces"]]
        for cell in chosen:
            flux = return_table[board.name][cell]
            film_check.append({
                "board": board.name, "face": list(cell),
                "return_face_fully_supported": flux.fully_supported,
                "return_dphi_nWb": flux.dphi_nWb,
                "return_dphi_interval_nWb": None if not flux.fully_supported else [flux.dphi_lo_nWb, flux.dphi_hi_nWb],
            })

    layers = (
        Layer.build("meter-return", "Independent terminal meter decision", "class", "zones",
                    np.full(return_capture.shape, 1.0 if overlaps else 2.0),
                    display_flags(np.zeros(return_capture.shape, dtype=np.uint16),
                                  Box(0, 0, return_capture.shape[1], return_capture.shape[0])), (0, 2)),
    )
    summary = {
        "title": "Independent same-condition field return with terminal meter",
        "decision": decision,
        "meter_calibration": {
            "frame": METER_FRAME,
            "zero_reference": {"column": zero_col, "row": zero_row, "adu": zero_code,
                               "voltage_nV_interval": [zero_lo, zero_hi]},
            "positive_reference": {"column": pos_col, "row": pos_row, "adu": pos_code,
                                   "known_average_nV": known_positive,
                                   "voltage_nV_interval": [pos_lo, pos_hi]},
            "slope_nV_per_adu": slope, "quantization_half_code_nV": slope * METER_QUANTIZATION_CODE,
            "note": "The meter is a registration frame read electrically; it is never converted with film calibration.",
        },
        "assembly_terminal": {"column": term_col, "row": term_row, "adu": term_code,
                              "observed_voltage_nV": {"central": term_u, "lower": term_lo, "upper": term_hi}},
        "predicted_from_adopted_winding_nV": predicted,
        "interval_comparison": {
            "observed_interval_nV": [term_lo, term_hi],
            "predicted_interval_nV": [predicted["lower"], predicted["upper"]],
            "overlap": overlaps,
            "interpretation": ("Disjoint intervals are a physical mismatch of the fabricated assembly, "
                               "not a difference between optical images."),
        },
        "return_film_support": film_check,
        "notes": ("The meter uses its own independent zero and positive references with +/-0.5 code "
                  "quantization carried into every voltage interval. Field-map similarity cannot replace "
                  "terminal-voltage agreement."),
    }
    return layers, summary
