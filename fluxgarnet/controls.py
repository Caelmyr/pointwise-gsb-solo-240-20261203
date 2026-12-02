"""Independently observed blank-indicator stability at zero external field."""

from dataclasses import dataclass

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .magnetic import PhysicalImage
from .native import InputError, float_value
from .polarization import display_flags


@dataclass(frozen=True)
class BlankControls:
    before: object
    after: object
    native_roi: Box
    tolerance: float
    minimum_coverage: float

    @classmethod
    def read(cls,capture,options):
        blank=sorted([row for row in capture.pairs.values() if row.purpose=="blank" and row.external_mT==0],
                     key=lambda row:row.second)
        if len(blank)<2:
            raise InputError("Supply two distinct, independently acquired blank pairs at zero applied field.")
        first=capture.pair(options["blank_before"],{"blank"}) if "blank_before" in options else blank[0]
        later=capture.pair(options["blank_after"],{"blank"}) if "blank_after" in options else blank[-1]
        if first.second>=later.second or first.external_mT!=0 or later.external_mT!=0:
            raise InputError("The two blank controls must be separate zero-field settings in time order.")
        if first.height_um!=later.height_um:
            raise InputError("The blank film changed stand-off. The zero signal cannot be compared directly.")
        return cls(first,later,Box.parse(options.get("roi"),capture.shape),
                   float_value(options.get("blank_tolerance_mT",.75),"Indicator blank stability tolerance, mT",.03,100),
                   float_value(options.get("blank_coverage_required",.85),"Required observed blank area fraction",.1,1))


def _measured_tilt(value, support, pitch):
    y,x=np.where(support)
    if len(x)<6:
        return {"horizontal_signed_mT_per_mm":None,"vertical_signed_mT_per_mm":None,"fit_residual_mT":None}
    local_x,local_y=pitch*(x-x.mean()),pitch*(y-y.mean())
    matrix=np.column_stack((np.ones(len(x)),local_x,local_y))
    estimate,_,rank,_=np.linalg.lstsq(matrix,value[support],rcond=None)
    if rank<3:
        return {"horizontal_signed_mT_per_mm":None,"vertical_signed_mT_per_mm":None,"fit_residual_mT":None}
    residual=matrix@estimate-value[support]
    return {"horizontal_signed_mT_per_mm":float(estimate[1]),"vertical_signed_mT_per_mm":float(estimate[2]),
            "fit_residual_mT":float(np.sqrt(np.mean(np.square(residual))))}


def blank_stability(capture,options):
    settings=BlankControls.read(capture,options)
    instrument=PhysicalImage(capture,options)
    first=instrument.field(settings.before)
    later=instrument.field(settings.after)
    control_area=settings.native_roi.mask(capture.shape)
    shared=first.valid & later.valid & control_area
    delta=later.field-first.field
    estimate_low=later.low-first.high
    estimate_high=later.high-first.low
    positive=shared & (estimate_low>settings.tolerance)
    negative=shared & (estimate_high<-settings.tolerance)
    interior=shared & (estimate_low>=-settings.tolerance) & (estimate_high<=settings.tolerance)
    ambiguous=shared & ~(positive|negative|interior)
    measured=int(np.count_nonzero(shared))
    amount=measured/settings.native_roi.pixel_count
    class_map=np.zeros(capture.shape,dtype=np.float64)
    for index,condition in enumerate((interior,positive,negative,ambiguous),1):
        class_map[condition]=index
    flags=display_flags(first.flags|later.flags,settings.native_roi)
    limit=max(settings.tolerance*3,.03)
    views=(
        Layer.build("blank-change","Difference between independent zero-field blank observations",
                    "mT","diverging",delta,flags,(-limit,limit)),
        Layer.build("blank-disposition","Blank comparison classes","class","zones",class_map,
                    display_flags(np.zeros(capture.shape,dtype=np.uint16),settings.native_roi),(0,4)),
    )
    if np.any(positive|negative):
        disposition="indicator-shift-observed"
    elif amount<settings.minimum_coverage or np.any(ambiguous):
        disposition="blank-needs-evidence"
    else:
        disposition="blank-consistent"
    return views,{
        "title":"Zero-field blank indicator stability",
        "before_blank":settings.before.public(),"later_blank":settings.after.public(),
        "inspection_window":settings.native_roi.as_list(),
        "statistics":{
            "actual_blank_observed_sites":measured,"shared_fraction":amount,
            "resolved_positive_offset_sites":int(np.count_nonzero(positive)),
            "resolved_negative_offset_sites":int(np.count_nonzero(negative)),
            "overlap_with_tolerance_sites":int(np.count_nonzero(ambiguous)),
            "independent_blank_shift_mT":finite_stats(delta[shared]),
            "elapsed_seconds":settings.after.second-settings.before.second,
        },
        "measured_optical_background_gradient":_measured_tilt(delta,shared,capture.spacing_mm),
        "decision":disposition,
        "legend":{"0":"Unavailable","1":"Reported stable","2":"Positive offset","3":"Negative offset","4":"Unresolved"},
        "notes":"Independent paired blank readings show sensor or reference stability on the visited physical plane. They do not, by themselves, separate the specimen's remanence from the instrument.",
    }
