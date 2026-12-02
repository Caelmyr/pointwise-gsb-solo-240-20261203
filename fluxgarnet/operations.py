"""Connect the ordinary magnetic measurement operations to their bound native cases."""

from . import controls, cycles, diagnostics, domains, film, magnetic, observations, pickup, polarization, repeat, source_checks
from .layers import Analysis
from .native import InputError, object_value


ENGINE="paired-faraday-induction/1.0"


OPERATIONS={
    "acquisition-audit":{"title":"Paired analyzer acquisition audit","group":"Capture","requirement":"one","core":True},
    "film-calibration":{"title":"Measured indicator-film calibration","group":"Capture","requirement":"one","core":True},
    "induction-map":{"title":"Signed perpendicular induction","group":"Read field","requirement":"one","core":True},
    "saturation-map":{"title":"Camera versus film range","group":"Read field","requirement":"one","core":True},
    "flux-ledger":{"title":"Signed magnetic flux","group":"Read field","requirement":"one","core":True},
    "polarity-regions":{"title":"Polarity patches and witnessed reversal","group":"Read field","requirement":"one","core":True},
    "field-loop":{"title":"Ascending and descending field loop","group":"Cycle","requirement":"one","core":True},
    "coercive-crossing":{"title":"Local zero-crossing and separation","group":"Cycle","requirement":"one","core":True},
    "zero-remanence":{"title":"Zero applied field and branch history","group":"Cycle","requirement":"one","core":True},
    "pickup-winding":{"title":"Series-opposed pickup winding","group":"Pickup coil","requirement":"one","core":True},
    "meter-return":{"title":"Independent terminal-meter return check","group":"Pickup coil","requirement":"two","core":True},
    "repeat":{"title":"Independent same-condition field return","group":"Verify","requirement":"two","core":True},
    "native-pair-line":{"title":"Original analyzer transect","group":"Sources","requirement":"one","core":False},
    "native-field-line":{"title":"Native induction cross-section","group":"Sources","requirement":"one","core":False},
    "native-activity":{"title":"Field activity across consecutive originals","group":"Cycle","requirement":"one","core":False},
    "height-read":{"title":"Known indicator stand-offs","group":"Verify","requirement":"one","core":False},
    "modulation-read":{"title":"Clocked modulation response","group":"Verify","requirement":"one","core":False},
    "blank-witness":{"title":"Zero-field blank indicator stability","group":"Verify","requirement":"one","core":False},
    "capture-source":{"title":"Original detector reading","group":"Sources","requirement":"one","core":False},
    "original-coverage":{"title":"Common source coverage","group":"Sources","requirement":"one","core":False},
    "source-check":{"title":"Detector geometry and optical inspection","group":"Sources","requirement":"one","core":False},
}


def detector_source(capture,options):
    event=polarization.choose_pair(capture,options)
    frame=capture.frame(options.get("frame_id",event.plus))
    return observations.read_original(capture,frame,options)


def common_originals(capture,options):
    event=polarization.choose_pair(capture,options)
    selected=options.get("frame_ids",[event.plus,event.minus])
    return observations.capture_intersection(capture,selected,options)


DISPATCH={
    "acquisition-audit":polarization.acquisition_audit,
    "film-calibration":film.calibration_result,
    "induction-map":magnetic.perpendicular_map,
    "saturation-map":magnetic.saturation_map,
    "flux-ledger":magnetic.flux_ledger,
    "polarity-regions":domains.domain_result,
    "field-loop":cycles.loop_result,
    "coercive-crossing":cycles.switching_result,
    "zero-remanence":cycles.zero_remanence,
    "native-pair-line":polarization.paired_profile,
    "native-field-line":magnetic.field_profile,
    "native-activity":domains.activity_trace,
    "height-read":diagnostics.height_compare,
    "modulation-read":diagnostics.modulation_result,
    "blank-witness":controls.blank_stability,
    "pickup-winding":pickup.pickup_result,
    "capture-source":detector_source,
    "original-coverage":common_originals,
    "source-check":source_checks.inspect_source,
}


def measure(operation,capture,options,repeat_capture=None):
    if operation not in OPERATIONS:
        raise InputError("Choose a registered induction measurement.")
    chosen=dict(object_value(options,"Measurement settings"))
    inputs=[capture.input_hash]
    if operation=="repeat":
        if repeat_capture is None:
            raise InputError("Choose a separate return archive for independent verification.")
        inputs.append(repeat_capture.input_hash)
        layers,summary=repeat.repeat_result(capture,chosen,repeat_capture)
    elif operation=="meter-return":
        if repeat_capture is None:
            raise InputError("Choose the independent R27 return archive with the terminal meter.")
        inputs.append(repeat_capture.input_hash)
        layers,winding=pickup.pickup_result(capture,chosen)
        meter_layers,meter_summary=pickup.meter_return(capture,repeat_capture,chosen,winding)
        layers=(*layers,*meter_layers)
        summary={"winding":winding,"meter_return":meter_summary,
                 "title":meter_summary["title"],"decision":meter_summary["decision"],
                 "notes":meter_summary["notes"]}
    else:
        layers,summary=DISPATCH[operation](capture,chosen)
    recipe={"operation":operation,"parameters":chosen,"input_sha256":inputs}
    provenance=[capture.source_label]
    if repeat_capture is not None:
        provenance.append(repeat_capture.source_label)
    return Analysis(operation,ENGINE,tuple(inputs),chosen,summary|{"recipe":recipe,"acquisition_provenance":provenance},tuple(layers))
