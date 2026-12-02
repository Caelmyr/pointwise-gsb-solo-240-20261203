"""Measure the indicator response against independently known perpendicular fields."""

from dataclasses import dataclass

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value
from .polarization import DetectorSettings, display_flags, paired_reading


@dataclass(frozen=True)
class CalibrationOptions:
    minimum_coverage: float
    monotone_step: float
    witness_error_mT: float
    witness_fraction: float
    max_gauge_disagreement_rad: float

    @classmethod
    def read(cls, options):
        return cls(
            float_value(options.get("minimum_reference_coverage",.80),"Reference coverage",.1,1),
            float_value(options.get("minimum_phase_step_rad",.0011),"Distinct film response increment, rad",.00008,.08),
            float_value(options.get("witness_tolerance_mT",.20),"Independent field witness tolerance, mT",.01,25),
            float_value(options.get("witness_fraction_required",.93),"Independent field witness agreement fraction",.1,1),
            float_value(options.get("maximum_reference_spread_rad",.008),"Maximum robust phase scatter, rad",.0002,.15),
        )


@dataclass(frozen=True)
class MeasuredReference:
    event: object
    observed: np.ndarray
    support: np.ndarray
    local_uncertainty: np.ndarray
    roi: Box
    median: float | None
    q10: float | None
    q90: float | None
    accepted_sample: bool

    @classmethod
    def read(cls, current, zero, roi, limits):
        correction=current.phase-zero.phase
        valid=current.valid & zero.valid
        uncertainty=(current.phase_hi-current.phase_lo+zero.phase_hi-zero.phase_lo)/2
        chosen=valid & roi.mask(valid.shape)
        values=correction[chosen]
        if len(values):
            lo,mid,hi=map(float,np.quantile(values,[.1,.5,.9]))
        else:
            lo,mid,hi=None,None,None
        usable=len(values)>=4 and len(values)/roi.pixel_count>=limits.minimum_coverage
        usable=bool(usable and hi-lo<=limits.max_gauge_disagreement_rad)
        return cls(current.event,correction,valid,uncertainty,roi,mid,lo,hi,usable)

    def row(self):
        use=self.support & self.roi.mask(self.support.shape)
        n=int(np.count_nonzero(use))
        return self.event.public() | {
            "phase_after_local_zero_rad":self.median,"phase_q10_rad":self.q10,"phase_q90_rad":self.q90,
            "observed_reference_sites":n,"reference_coverage":n/self.roi.pixel_count,
            "passes_capture_support":self.accepted_sample,
        }


@dataclass(frozen=True)
class FilmCurve:
    field: np.ndarray
    phase: np.ndarray
    minus_saturation: float | None
    plus_saturation: float | None
    zero: object
    fit_uncertainty: float
    accepted: bool
    row_data: list
    witnessed: list

    def inverse(self, angle):
        return np.interp(angle,self.phase,self.field,left=np.nan,right=np.nan)

    def field_interval(self, central, minimum, maximum):
        """Avoid extending even one detector-error bound outside the fitted response."""
        beyond=(minimum-self.fit_uncertainty < self.phase[0]) | (maximum+self.fit_uncertainty > self.phase[-1])
        estimate=self.inverse(central)
        lo=self.inverse(minimum-self.fit_uncertainty)
        hi=self.inverse(maximum+self.fit_uncertainty)
        return estimate,lo,hi,beyond

    @property
    def radius(self):
        return float(np.max(np.abs(self.field)))

    def saturation_flags(self, phase):
        output=np.zeros(phase.shape,dtype=np.int8)
        if self.minus_saturation is not None:
            output[phase<=self.minus_saturation] = -1
        if self.plus_saturation is not None:
            output[phase>=self.plus_saturation] = 1
        return output

    def public(self):
        return {
            "accepted":self.accepted,
            "calibrated_min_mT":float(self.field[0]),
            "calibrated_max_mT":float(self.field[-1]),
            "min_phase_rad":float(self.phase[0]),
            "max_phase_rad":float(self.phase[-1]),
            "independent_negative_plateau_rad":self.minus_saturation,
            "independent_positive_plateau_rad":self.plus_saturation,
            "extra_reference_uncertainty_rad":self.fit_uncertainty,
            "reference_zero_pair":self.zero.event.id,
            "fitted_knots":len(self.field),
            "independent_witness_count":len(self.witnessed),
        }


def _side_sequence(reference, middle, direction, minimum_step):
    selected=[middle]
    plateau=None
    stopped_at=None
    outside=range(middle+direction,len(reference) if direction>0 else -1,direction)
    for idx in outside:
        prior=reference[selected[-1]]
        sample=reference[idx]
        rise=direction*(sample.median-prior.median)
        if rise< -minimum_step:
            raise InputError("Opposed analyzer contrast reverses with known field. Check the film or analyzer assignment.")
        if rise<=minimum_step:
            plateau=float(.5*(sample.median+prior.median))
            stopped_at=idx
            # The first endpoint on a repeated plateau is not a unique field observation.
            if len(selected)>1:
                selected.pop()
            break
        selected.append(idx)
    if len(selected)<2:
        name="negative" if direction<0 else "positive"
        raise InputError(f"There is no invertible {name} field interval between zero and the first film plateau.")
    return selected,plateau,stopped_at


def _witness_report(row, curve_args, limits):
    fields,phases,gauge,roi=curve_args
    common=row.support & roi.mask(row.support.shape)
    inside=(row.observed-gauge>=phases[0]) & (row.observed+gauge<=phases[-1])
    support=common & inside
    approximated=np.interp(row.observed[support],phases,fields)
    residual=approximated-row.event.known_mT
    within=np.abs(residual)<=limits.witness_error_mT
    count=int(len(residual))
    match=int(np.count_nonzero(within))
    eligible=row.accepted_sample and bool(count) and count/roi.pixel_count>=limits.minimum_coverage
    satisfied=bool(eligible and match/count>=limits.witness_fraction)
    return row.row() | {
        "occupied_invertible_sites":count,"sites_within_declared_mT":match,"witness_passed":satisfied,
        "mean_field_mT":float(np.mean(approximated)) if count else None,
        "residual_mT":finite_stats(residual),"allowed_mT":limits.witness_error_mT,
        "required_witness_fraction":limits.witness_fraction,
    }


def fit_film(capture,radio,detector,options):
    roi=Box.parse(options.get("reference_roi"),capture.shape)
    limits=CalibrationOptions.read(options)
    observed=[paired_reading(radio,row,detector) for row in capture.pairs.values() if row.purpose=="reference"]
    zero=[item for item in observed if item.event.known_mT==0 and not item.event.held_out]
    if len(zero)!=1:
        raise InputError("The material model needs one measured and unwithheld zero-field pair.")
    zero=zero[0]
    readings=[MeasuredReference.read(current,zero,roi,limits) for current in observed]
    usable=[r for r in readings if not r.event.held_out and r.accepted_sample]
    usable.sort(key=lambda q:q.event.known_mT)
    key=[row.event.known_mT for row in usable]
    if len(key)<5 or 0 not in key or len(set(key))!=len(key):
        raise InputError("Supply distinct field standards with actual support, including two on either side of zero.")
    middle=key.index(0)
    sides=[_side_sequence(usable,middle,axis,limits.monotone_step) for axis in (-1,1)]
    low,lsat,loidx=sides[0]
    high,hsat,hiidx=sides[1]
    chosen=list(reversed(low))+high[1:]
    if len(chosen)<5:
        raise InputError("The measured film has too few separated standards inside its invertible interval.")
    fields=np.asarray([usable[i].event.known_mT for i in chosen])
    phases=np.asarray([usable[i].median for i in chosen])
    if np.any(np.diff(phases)<=0):
        raise InputError("The measured film cannot be inverted uniquely inside the declared range.")
    sizes=[.5*(usable[i].q90-usable[i].q10) for i in chosen]
    gauge=max(float(np.median(sizes)),.000035)
    anchors={id(usable[i]) for i in chosen}
    lower_saturated={id(r) for r in usable[:loidx+2]}-anchors if loidx is not None else set()
    upper_saturated={id(r) for r in usable[hiidx-1:]}-anchors if hiidx is not None else set()
    row_data=[]
    withheld=[]
    for item in sorted(readings,key=lambda row:row.event.known_mT):
        if item.event.held_out:
            withheld.append(_witness_report(item,(fields,phases,gauge,roi),limits))
            code="independent control"
        elif id(item) in anchors:
            code="inverted standard"
        elif id(item) in (lower_saturated|upper_saturated):
            code="plateau evidence"
        elif item.accepted_sample:
            code="outside the calibrated response"
        else:
            code="insufficient original support or inconsistent patch"
        row_data.append(item.row() | {"chosen_use":code})
    accepted=bool(withheld and all(record["witness_passed"] for record in withheld))
    return FilmCurve(fields,phases,lsat,hsat,zero,gauge,accepted,row_data,withheld)


def calibration_result(capture,options):
    detector=DetectorSettings.read(options)
    radio=detector.radiometry(capture)
    curves=fit_film(capture,radio,detector,options)
    shown=Box.parse(options.get("reference_roi"),capture.shape)
    bounds=(-.04,.04)
    zero=curves.zero
    map_flags=display_flags(zero.flags,shown)
    layers=(
        Layer.build("zero-phase","Recorded optical offset at zero field","rad","diverging",zero.phase,map_flags,bounds),
        Layer.build("zero-balance","Independent zero-field light sum","fraction","sequential",zero.combined,map_flags,(0,1.2)),
    )
    return layers,{
        "title":"Measured indicator-film calibration",
        "statistics":curves.public(),"measured_standards":curves.row_data,"independent_field_witnesses":curves.witnessed,
        "decision":"field-range-accepted" if curves.accepted else "independent-reference-needs-review",
        "notes":"The phase is derived from the balanced ±45° analyzer images. Zero shift is corrected in the native detector. Reference Bz values are independent; intervals outside the measured unsaturated region are unavailable.",
    }
