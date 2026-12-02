"""Signed Faraday contrast from opposed, independently masked analyzer images."""

from dataclasses import dataclass

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value
from .radiometry import build_radiometry


@dataclass(frozen=True)
class DetectorSettings:
    minimum_span: float
    guard: int
    minimum_sum: float
    maximum_sum: float
    maximum_relative_imbalance: float
    adu_error: float

    @classmethod
    def read(cls, options):
        default_max = float_value(options.get("pair_sum_upper",1.16),"Maximum pair sum, fraction of open",.2,1.8)
        low = float_value(options.get("pair_sum_lower",.16),"Minimum pair sum, fraction of open",.015,.9)
        if default_max <= low:
            raise InputError("The maximum pair signal must exceed its minimum.")
        return cls(
            float_value(options.get("minimum_span_adu",640),"Minimum independent open span, ADU",10,60000),
            options.get("guard_adu",22),low,default_max,
            float_value(options.get("maximum_detector_imbalance",.995),"Maximum opposed contrast",.2,.99999),
            float_value(options.get("detector_uncertainty_adu",8),"Original reading uncertainty, ADU",.05,500),
        )

    def radiometry(self,capture):
        return build_radiometry(capture,self.minimum_span,self.guard)


@dataclass(frozen=True)
class Reading:
    event: object
    positive: np.ndarray
    negative: np.ndarray
    combined: np.ndarray
    contrast: np.ndarray
    phase: np.ndarray
    phase_lo: np.ndarray
    phase_hi: np.ndarray
    flags: np.ndarray
    plus_flags: np.ndarray
    minus_flags: np.ndarray

    @property
    def valid(self):
        return self.flags==0

    def inside(self, box):
        area=box.mask(self.flags.shape)
        return area & self.valid

    def public(self, region):
        measured=self.inside(region)
        area=region.mask(self.flags.shape)
        plus_missing=area & (self.plus_flags!=0)
        minus_missing=area & (self.minus_flags!=0)
        return self.event.public() | {
            "pixels_requested":region.pixel_count,
            "shared_supported":int(np.count_nonzero(measured)),
            "acquisition_coverage":float(np.count_nonzero(measured)/region.pixel_count),
            "positive_unusable":int(np.count_nonzero(plus_missing)),
            "negative_unusable":int(np.count_nonzero(minus_missing)),
            "both_unusable":int(np.count_nonzero(plus_missing & minus_missing)),
            "camera_floor_or_ceiling":int(np.count_nonzero(area & ((self.flags & int(Reason.CODE_AT_FLOOR|Reason.CODE_AT_CEILING))!=0))),
            "pair_physical_inconsistency":int(np.count_nonzero(area & ((self.flags & int(Reason.INCONSISTENT_PAIR))!=0))),
            "mean_pair_signal_fraction":float(np.mean(self.combined[measured])) if np.any(measured) else None,
            "measured_median_balanced_contrast":float(np.median(self.contrast[measured])) if np.any(measured) else None,
            "phase_uncertainty_p95_rad":float(np.quantile((self.phase_hi-self.phase_lo)[measured]/2,.95)) if np.any(measured) else None,
        }


def _ratio(plus, minus):
    combined=plus+minus
    return np.divide(plus-minus,combined,out=np.zeros_like(plus),where=combined>1e-12)


def _phase(contrast):
    return np.arcsin(np.clip(contrast,-.999999,.999999))


def paired_reading(radiometry, event, settings):
    positive=radiometry.capture.frame(event.plus,{"analyzer"})
    negative=radiometry.capture.frame(event.minus,{"analyzer"})
    a,aflags=radiometry.normalized(positive)
    b,bflags=radiometry.normalized(negative)
    flags=aflags | bflags
    mark(flags,(aflags==0) ^ (bflags==0),Reason.PARTNER_MISSING)
    combined=a+b
    ratio=_ratio(a,b)
    invalid=(combined<settings.minimum_sum) | (combined>settings.maximum_sum) | (a<=0) | (b<=0)
    mark(flags,(flags==0) & (invalid | (np.abs(ratio)>settings.maximum_relative_imbalance)),Reason.INCONSISTENT_PAIR)
    perturbation=np.divide(settings.adu_error,radiometry.span,out=np.zeros_like(a),where=radiometry.span>0)
    lower=_ratio(np.maximum(0,a-perturbation),b+perturbation)
    upper=_ratio(a+perturbation,np.maximum(0,b-perturbation))
    return Reading(event,a,b,combined,ratio,_phase(ratio),_phase(lower),_phase(upper),flags,aflags,bflags)


def order_audit(capture):
    sequence=sorted(capture.pairs.values(),key=lambda x:x.second)
    by_cycle={}
    for event in sequence:
        if event.purpose=="sweep":
            by_cycle.setdefault(event.cycle,[]).append(event)
    report=[]
    for cycle, events in sorted(by_cycle.items()):
        for branch in ("ascending","descending"):
            branch_rows=[item for item in events if item.branch==branch]
            labels=[item.external_mT for item in branch_rows]
            differences=np.diff(labels)
            nonzero=(differences>0 if branch=="ascending" else differences<0)
            valid=len(labels)>=2 and bool(np.all(nonzero))
            report.append({
                "cycle":cycle,"branch":branch,"count":len(labels),
                "first_event":branch_rows[0].id if labels else None,
                "last_event":branch_rows[-1].id if labels else None,
                "minimum_applied_mT":float(min(labels)) if labels else None,
                "maximum_applied_mT":float(max(labels)) if labels else None,
                "strict_clock_order":valid,
            })
    return report


def choose_pair(capture, options, *, key="event", purposes=None):
    name=options.get(key)
    available=[record for record in capture.pairs.values() if purposes is None or record.purpose in purposes]
    if not available:
        raise InputError("This study has no matched analyzer pairs for that optical purpose.")
    if name is None:
        return min(available,key=lambda pair:(pair.purpose not in {"snapshot","return"},abs(pair.external_mT),pair.second))
    return capture.pair(name,purposes)


def display_flags(flags, region):
    local=flags.copy()
    mark(local,~region.mask(flags.shape),Reason.OUTSIDE_REGION)
    return local


def polarization_layers(reading, region):
    flags=display_flags(reading.flags,region)
    return (
        Layer.build("faraday-contrast","Balanced analyzer contrast","fraction","diverging",reading.contrast,flags,(-.30,.30)),
        Layer.build("analyzer-total","Observed total analyzer light","fraction","sequential",reading.combined,flags,(0,1.2)),
        Layer.build("contrast-width","Uncertainty of phase signal","mrad","sequential",
                    1000*(reading.phase_hi-reading.phase_lo)/2,flags,(0,1)),
    )


def acquisition_audit(capture,options):
    settings=DetectorSettings.read(options)
    radio=settings.radiometry(capture)
    roi=Box.parse(options.get("roi"),capture.shape)
    selected=choose_pair(capture,options)
    requested=options.get("scope","all")
    if requested not in {"all","selected","references","sweep"}:
        raise InputError("Choose the whole archive, selection, references or sweep acquisitions.")
    events=[item for item in sorted(capture.pairs.values(),key=lambda row:row.second)
            if requested=="all" or requested=="selected" and item==selected
            or requested=="references" and item.purpose=="reference" or requested=="sweep" and item.purpose=="sweep"]
    if not events:
        raise InputError("There are no originals of the requested purpose.")
    reports=[paired_reading(radio,event,settings).public(roi) for event in events]
    current=paired_reading(radio,selected,settings)
    chronology=order_audit(capture)
    return polarization_layers(current,roi),{
        "title":"Paired analyzer acquisition audit",
        "source_basics":capture.public() | {"frames":None,"optical_pairs":None},
        "statistics":{
            "frames_in_archive":len(capture.exposures),"pairs_in_scope":len(events),
            "pair_never_observed":sum(record["shared_supported"]==0 for record in reports),
            "ordered_sweep_branches":sum(row["strict_clock_order"] for row in chronology),
            "selected_pair_coverage":current.public(roi)["acquisition_coverage"],
            "original_reference":radio.report(),
        },
        "selected_event":selected.public(),
        "exposure_pairs":reports,
        "chronology":chronology,
        "notes":"Dark and open references are independent camera frames. Pair loss and camera clipping remain traceable in the original grid.",
    }


def paired_profile(capture,options):
    """Report camera imbalance and independent references at physically selected original points."""
    from .geometry import PixelLine
    settings=DetectorSettings.read(options)
    radio=settings.radiometry(capture)
    event=choose_pair(capture,options)
    reading=paired_reading(radio,event,settings)
    line=PixelLine.from_options(options.get("start"),options.get("end"),capture.shape)
    positive,negative=(capture.frame(tag) for tag in (event.plus,event.minus))
    rows=[]
    for (x,y),mm in zip(line.cells(),line.distances(capture.spacing_mm),strict=True):
        flag=reading.flags[y,x]
        rows.append({
            "native_column":x,"native_row":y,"distance_mm":mm,
            "plus_absolute_adu":int(positive.raw[y,x]) if positive.present[y,x] else None,
            "minus_absolute_adu":int(negative.raw[y,x]) if negative.present[y,x] else None,
            "combined":float(reading.combined[y,x]) if not flag else None,
            "signed_contrast":float(reading.contrast[y,x]) if not flag else None,
            "usable":not bool(flag),
        })
    valid=[item["signed_contrast"] for item in rows if item["usable"]]
    full=Box.parse(None,capture.shape)
    return polarization_layers(reading,full),{
        "title":"Original analyzer transect","event":event.public(),"camera_line":rows,
        "statistics":{"samples":len(rows),"span_mm":line.length_mm(capture.spacing_mm),
                      "balance":finite_stats(np.asarray(valid)),"supported":len(valid)},
    }
