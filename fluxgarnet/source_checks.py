"""Reference-image checks share the standard mask, contour, scale and alignment primitives."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, mark
from .native import InputError, float_value, key_value, object_value
from .radiometry import build_radiometry
from .source_tools import contours, cover, lineaments, optical_quality, quality, registration, scale, texture, transects
from .source_tools.values import InputError as SharedInputError


@dataclass(frozen=True)
class Gate:
    name: str
    function: object
    quantity: str
    unit: str
    palette: str
    bounds: tuple[float, float] | None
    other: bool = False


GATES = MappingProxyType({
    "flat-reference":Gate("Reference uniformity",quality.flatness_grid,"Fractional departure","fraction",
                          "diverging",(-.15,.15)),
    "edge-spread":Gate("Slanted-edge sharpness",optical_quality.inspect_edge,"Detector fraction","fraction",
                       "sequential",(0,1)),
    "focus-tiles":Gate("Local edge sharpness",quality.focus_grid,"Relative sharpness","ratio","sequential",(0,.5)),
    "paired-contrast":Gate("Four-direction contrast",quality.symmetry_check,"Contrast difference","fraction",
                           "sequential",(0,.2)),
    "holes":Gate("Mask clearance",cover.survey_gap,"Distance to unmeasured neighbor","mm","sequential",None),
    "contours":Gate("Detector response contours",contours.draw_contours,"Smoothed detector response","fraction",
                    "sequential",(0,1)),
    "strength":Gate("Detector edge density",texture.edge_density,"Relative edge strength","fraction",
                    "magnitude",(0,.1)),
    "framework":Gate("Connected fiducial edges",lineaments.measured_edge_network,"Edge strength","fraction",
                     "magnitude",(0,.15)),
    "landmarks":Gate("Fiducial positions",lineaments.survey_distinctness,"Corner strength","fraction",
                     "magnitude",(0,.15)),
    "texture":Gate("Detector pattern strength",texture.surface_roughness,"Local response scatter","fraction",
                   "magnitude",(0,.08)),
    "banding-orient":Gate("Directional readout structure",texture.surface_direction,"Native response direction","degrees",
                          "phase",(0,180)),
    "banding-spectrum":Gate("Periodic detector structure",texture.ripple_spectrum,"Windowed observed detector response",
                            "fraction","sequential",(0,1)),
    "scale-line":Gate("Independent ruler length",scale.scale_crosscheck,"Detector fraction","fraction","sequential",(0,1)),
    "scale-area":Gate("Known target area",scale.polygon_scale,"Detector fraction","fraction","sequential",(0,1)),
    "track":Gate("Readable ruler path",scale.distance_read,"Detector fraction","fraction","sequential",(0,1)),
    "source-strip":Gate("Detector response strip",transects.transect,"Detector fraction","fraction",
                        "sequential",(0,1)),
    "repeat-edge":Gate("Repeat edge location",transects.boundary_difference,"Detector fraction","fraction",
                        "sequential",(0,1),True),
    "source-register":Gate("Test calibration frame placement",registration.registration_report,
                            "Reprojected detector fraction","fraction","sequential",(0,1),True),
    "registered-delta":Gate("Registered response difference",registration.paired_light,"Relative detector change",
                             "fraction","diverging",(-.14,.14),True),
    "registered-overlay":Gate("Possible calibration placement",registration.overlay_payload,
                               "Comparison detector fraction","fraction","sequential",(0,1),True),
})


@dataclass(frozen=True)
class Pitch:
    mm_per_pixel: float


@dataclass(frozen=True)
class NativePlane:
    plane: np.ndarray
    valid: np.ndarray
    metadata: Pitch

    @property
    def shape(self):
        return self.plane.shape


def public_choices():
    return [{"id":key,"title":item.name,"second_required":item.other} for key,item in GATES.items()]


def _original(capture, identifier, reference):
    if identifier:
        return capture.frame(identifier)
    chart = capture.role("registration")
    if chart:
        return chart[0]
    return reference.open.frames and capture.frame(reference.open.frames[0])


def _adjusted_frame(reference, frame):
    adjusted, flags = reference.normalized(frame)
    return NativePlane(adjusted,flags==0,Pitch(reference.capture.spacing_mm))


def _vertices(box):
    lo,top = box.left,box.top
    hi,bottom = box.right-1,box.bottom-1
    if hi-lo < 1 or bottom-top < 1:
        raise InputError("Select an image region at least two pixels wide and high.")
    return [[lo,top],[hi,top],[hi,bottom],[lo,bottom]]


def _strip(controls,points):
    if controls.get("points") is not None:
        return
    (left,top),(right,bottom) = points[0],points[2]
    y = (top+bottom)/2
    if right-left < 2:
        raise InputError("The cross-section needs at least three native columns.")
    controls["points"] = [[left,y],[right,y]]


def _prepare_controls(capture, frame, gate_id, settings):
    box = Box.parse(settings.get("roi"),capture.shape)
    controls = object_value(settings.get("diagnostic_settings",{}),"Detailed reference options").copy()
    ring = _vertices(box)
    if gate_id in {"source-strip","repeat-edge","track"}:
        _strip(controls,ring)
    else:
        controls.setdefault("points",ring)
    teaching_target = (capture.specimen_id == "vellum-cell" and frame.spec.id in {"edge-target","edge-check"}
                       and capture.shape == (122,178) and capture.spacing_mm == .18)
    if gate_id == "edge-spread":
        marks = settings.get("edge_points")
        if marks is None and teaching_target:
            offset = 2 if frame.spec.id == "edge-check" else 0
            marks = [[81+offset,26],[67+offset,102]]
        if marks is None:
            raise InputError("Mark two native pixels on the same sharp calibration edge.")
        controls["markers"] = marks
    if gate_id == "scale-area":
        if "known_area_mm2" not in settings:
            raise InputError("Enter a known physical area corresponding to the marked polygon.")
        controls["reference_area_mm2"] = float_value(settings["known_area_mm2"],"Known area",.00001,5e7)
    if gate_id == "scale-line":
        proof = settings.get("ruler")
        if proof is None:
            raise InputError("Enter the two calibrated ruler endpoints and their known separation.")
        proof = object_value(proof,"Independent ruler proof")
        controls["references"] = [proof]
    if gate_id in {"source-register","registered-delta","registered-overlay","repeat-edge"}:
        dx = float_value(settings.get("shift_x",0),"Hypothesized shift X",-384,384)
        dy = float_value(settings.get("shift_y",0),"Hypothesized shift Y",-384,384)
        controls.update(shift_x=dx,shift_y=dy,second_shift_x=dx,second_shift_y=dy)
    return controls


def _flag_layer(shape, support, frame, flags):
    result = np.zeros(shape,dtype=np.uint16)
    mark(result,~support,Reason.PARTNER_MISSING)
    mark(result,~support & ~frame.present,Reason.MISSING_FRAME)
    mark(result,~support & (flags != 0),Reason.OUTSIDE_LINEAR)
    return result


def _main_layers(capture, frame, station_flags, gate, derived):
    primary = derived["main"]
    good = derived["support"].astype(bool) & np.isfinite(primary)
    flags = _flag_layer(capture.shape,good,frame,station_flags)
    bound = gate.bounds
    if bound is None:
        finite = primary[good]
        high = float(np.quantile(finite,.98)) if finite.size else capture.spacing_mm
        bound = (0,max(capture.spacing_mm,high))
    layers = [Layer.build("source-check",gate.quantity,gate.unit,gate.palette,primary,flags,bound)]
    activity = [
        (name,data) for name,data in derived.items()
        if isinstance(data,np.ndarray) and data.shape == capture.shape and data.dtype == bool
        and name != "support"
    ]
    for name,image in activity[:4]:
        label = name.replace("_"," ").capitalize()
        identity = name.replace("_","-")
        base_flags = np.zeros(capture.shape,dtype=np.uint16)
        layers.append(Layer.build(f"check-{identity}",label,"selection","zones",
                                  image,base_flags,(0,1)))
    return tuple(layers)


def inspect_source(capture, settings):
    check_id = key_value(settings.get("check_id","flat-reference"),"Reference check")
    try:
        gate = GATES[check_id]
    except KeyError as exc:
        raise InputError("Choose one reference image check.") from exc
    radio = build_radiometry(capture,settings.get("minimum_span_adu",96),settings.get("guard_adu",3))
    frame = _original(capture,settings.get("frame_id"),radio)
    plane = _adjusted_frame(radio,frame)
    inputs = [frame.spec.id]
    controls = _prepare_controls(capture,frame,check_id,settings)
    selected = [plane]
    if gate.other:
        chosen = settings.get("second_frame_id")
        if chosen is None:
            alternate = [item for item in capture.role("registration") if item.spec.id != frame.spec.id]
            if not alternate:
                raise InputError("Choose a separate native reference image.")
            chosen = alternate[0].spec.id
        other = capture.frame(chosen)
        if other.spec.id == frame.spec.id:
            raise InputError("Choose two different native images.")
        selected.append(_adjusted_frame(radio,other))
        inputs.append(other.spec.id)
    try:
        details, raster = gate.function(*selected,controls)
    except SharedInputError as exc:
        raise InputError(str(exc)) from exc
    native_flags = radio.normalized(frame)[1]
    readout = {"title":gate.name,"check_id":check_id,"input_frame_ids":inputs,
               "method":"Reference image diagnostics use normalized detector fractions with the preserved native masks.",
               "native_reference_image":frame.spec.public(),"detail":details}
    for label,value in details.get("statistics",{}).items():
        if not isinstance(value,(dict,list)):
            readout[label] = value.item() if isinstance(value,np.generic) else value
    return _main_layers(capture,frame,native_flags,gate,raster),readout
