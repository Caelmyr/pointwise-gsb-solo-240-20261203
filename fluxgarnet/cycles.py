"""Native field cycles, bracketed switching and independently observed zero-field maps."""

from dataclasses import dataclass

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .magnetic import PhysicalImage, flux_statistics
from .native import InputError, float_value, key_value, points
from .polarization import display_flags


@dataclass(frozen=True)
class Branch:
    name: str
    events: tuple
    fields: np.ndarray

    @classmethod
    def read(cls, timeline, side):
        ordered=[up for up in timeline if up.branch==side]
        physical=np.asarray([up.external_mT for up in ordered])
        sign=1 if side=="ascending" else -1
        if len(ordered)<3 or not np.all(np.diff(physical)*sign>0):
            raise InputError(f"The {side} branch needs three or more distinct applied fields in true clock order.")
        if sign<0:
            return cls(side,tuple(reversed(ordered)),physical[::-1])
        return cls(side,tuple(ordered),physical)

    def stacked(self, optics):
        frames=[optics.field(event) for event in self.events]
        fields, lows, highs, flags = (
            np.stack([getattr(record,key) for record in frames]) for key in ("field","low","high","flags")
        )
        return Stack(self,fields,lows,highs,flags)

    def zero(self):
        zero=[row for row in self.events if row.external_mT==0]
        if len(zero)!=1:
            raise InputError(f"The {self.name} branch needs its own actually recorded zero-field event.")
        return zero[0]


@dataclass(frozen=True)
class Cycle:
    identity: str
    up: Branch
    down: Branch
    true_clock_sequences: tuple[str, ...]

    @classmethod
    def read(cls,capture,options):
        events=[exposure for exposure in capture.pairs.values() if exposure.purpose=="sweep"]
        cycles={event.cycle for event in events}
        configured=options.get("cycle")
        selection=key_value(configured,"Magnetic cycle") if configured is not None else min(cycles,default=None)
        if selection is None or selection not in cycles:
            raise InputError("Select one physically recorded magnetic field loop.")
        timeline=sorted([event for event in events if event.cycle==selection],key=lambda event:event.second)
        names=tuple(row.branch for row in timeline)
        transitions=[flag for index,flag in enumerate(names) if index==0 or names[index-1]!=flag]
        if len(transitions)!=2:
            raise InputError("The two branch histories overlap or restart. Split the acquisitions into separate physical cycles.")
        return cls(selection,Branch.read(timeline,"ascending"),Branch.read(timeline,"descending"),names)

    def metadata(self):
        return {
            "cycle_id":self.identity,"initial_clock_branch":self.true_clock_sequences[0],
            "ascending_physical_samples":len(self.up.events),"descending_physical_samples":len(self.down.events),
            "original_ascending_physical_fields_mT":self.up.fields.tolist(),
            "original_descending_clock_fields_mT":self.down.fields[::-1].tolist(),
        }


@dataclass(frozen=True)
class Stack:
    branch: Branch
    field: np.ndarray
    low: np.ndarray
    high: np.ndarray
    flags: np.ndarray

    def by_field(self,new_fields,maximum_gap):
        """Use only the observed bracketing acquisitions, with no missing-frame bridge."""
        actual=self.branch.fields
        values=[]
        for field in new_fields:
            pos=int(np.searchsorted(actual,field,side="left"))
            if pos<len(actual) and field==actual[pos]:
                values.append((self.field[pos],self.low[pos],self.high[pos],self.flags[pos]))
                continue
            if pos==0 or pos==len(actual) or actual[pos]-actual[pos-1]>maximum_gap:
                invalid=np.full(self.field.shape[1:],np.nan)
                masked=np.full(self.flags.shape[1:],int(Reason.INCOMPLETE_REPEAT),dtype=np.uint16)
                values.append((invalid,invalid,invalid,masked))
                continue
            fraction=(field-actual[pos-1])/(actual[pos]-actual[pos-1])
            lookup=[plane[pos-1]*(1-fraction)+plane[pos]*fraction for plane in (self.field,self.low,self.high)]
            flags=self.flags[pos-1] | self.flags[pos]
            values.append((*lookup,flags))
        return tuple(np.stack(group) for group in zip(*values,strict=True))

    def report_rows(self,area):
        cells=int(np.count_nonzero(area))
        records=[]
        for index, event in enumerate(self.branch.events):
            valid=area & (self.flags[index]==0)
            observed=self.field[index][valid]
            row={
                "branch":self.branch.name,"event_id":event.id,"applied_mT":event.external_mT,"seconds":event.second,
                "original_positive":event.plus,"original_negative":event.minus,
                "observed_cells":len(observed),"area_coverage":len(observed)/cells,
                "mean_bz_mT":float(np.mean(observed)) if len(observed) else None,
                "mean_lower_mT":float(np.mean(self.low[index][valid])) if len(observed) else None,
                "mean_upper_mT":float(np.mean(self.high[index][valid])) if len(observed) else None,
            }
            records.append(row)
        return records


def common_axis(cycle):
    limit_min=max(cycle.up.fields[0],cycle.down.fields[0])
    limit_max=min(cycle.up.fields[-1],cycle.down.fields[-1])
    if limit_max<=limit_min:
        raise InputError("The two branches have no shared applied field interval.")
    axis=np.unique(np.r_[cycle.up.fields,cycle.down.fields,limit_min,limit_max])
    return axis[(axis>=limit_min)&(axis<=limit_max)]


def loop_result(capture,options):
    optics=PhysicalImage(capture,options)
    selected=Cycle.read(capture,options)
    from .diagnostics import volume_guard
    volume_guard(capture.shape,len(selected.up.events)+len(selected.down.events))
    ascending,descending=(branch.stacked(optics) for branch in (selected.up,selected.down))
    common=common_axis(selected)
    max_step=float_value(options.get("maximum_interpolated_step_mT",10),"Maximum witnessed adjacent field interval, mT",.1,500)
    enclosed=float_value(options.get("loop_closure_mT",2),"Maximum entrance and exit branch difference, mT",.02,250)
    up,up_low,up_high,up_flags=ascending.by_field(common,max_step)
    down,down_low,down_high,down_flags=descending.by_field(common,max_step)
    missing=(up_flags | down_flags)!=0
    supported=~np.any(missing,axis=0)
    entrance=np.maximum(np.abs(up_low[0]-down_high[0]),np.abs(up_high[0]-down_low[0]))
    exit=np.maximum(np.abs(up_low[-1]-down_high[-1]),np.abs(up_high[-1]-down_low[-1]))
    upper_worst=np.maximum(entrance,exit)
    closed=supported & (upper_worst<=enclosed)
    delta=down-up
    signed=np.trapezoid(delta,x=common,axis=0)
    low_area=np.trapezoid(down_low-up_high,x=common,axis=0)
    high_area=np.trapezoid(down_high-up_low,x=common,axis=0)
    area_flags=np.zeros(capture.shape,dtype=np.uint16)
    mark(area_flags,~supported,Reason.INCOMPLETE_REPEAT)
    mark(area_flags,supported & ~closed,Reason.UNRESOLVED_FIELD)
    roi=Box.parse(options.get("roi"),capture.shape)
    in_roi=roi.mask(capture.shape)
    area_flags=display_flags(area_flags,roi)
    available=closed & in_roi
    radius=float(np.max(np.abs(common)))*optics.calibration.radius*4
    layers=[
        Layer.build("signed-loop-area","Closed branch area in the common field interval","mT²","diverging",signed,area_flags,(-radius,radius)),
        Layer.build("loop-floor","Lower loop area over common field interval","mT²","diverging",low_area,area_flags,(-radius,radius)),
        Layer.build("loop-ceil","Upper loop area over common field interval","mT²","diverging",high_area,area_flags,(-radius,radius)),
        Layer.build("endpoint-mismatch","Largest branch separation at a common endpoint","mT","sequential",upper_worst,
                    display_flags(np.where(supported,0,int(Reason.INCOMPLETE_REPEAT)).astype(np.uint16),roi),(0,max(enclosed*2,1.))),
    ]
    return layers,{
        "title":"Native ascending and descending field loop","cycle":selected.metadata(),"roi":roi.as_list(),
        "statistics":{
            "closed_native_cells":int(np.count_nonzero(available)),
            "otherwise_witnessed_but_open":int(np.count_nonzero(supported & ~closed & in_roi)),
            "missing_entire_loop_sites":int(np.count_nonzero(~supported & in_roi)),
            "common_field_mT":[float(common[0]),float(common[-1])],"common_field_points":len(common),
            "endpoint_tolerance_mT":enclosed,"allowed_adjacent_field_step_mT":max_step,
            "signed_loop_integrals_mT2":finite_stats(signed[available]),
        },
        "trace_samples":ascending.report_rows(in_roi)+descending.report_rows(in_roi),
        "notes":"Integrates descending minus ascending induction against applied μ₀H over common supported fields. It is an indicator-plane loop integral, with units mT² and no energy or magnetization conversion.",
    }


@dataclass(frozen=True)
class Crossing:
    center: np.ndarray
    low: np.ndarray
    high: np.ndarray
    counts_confirmed: np.ndarray
    counts_possible: np.ndarray
    flags: np.ndarray
    lower_event: np.ndarray
    upper_event: np.ndarray

    @property
    def valid(self):
        return self.flags==0



def _cross(a,b,left,right):
    return np.divide((right-left)*(-a),b-a,out=np.zeros_like(a),where=abs(b-a)>1e-9)+left


def crossing_images(stack,maximum_step):
    shape=stack.flags.shape[1:]
    count=np.zeros(shape,dtype=np.int16)
    possible=np.zeros(shape,dtype=np.int16)
    estimate=np.full(shape,np.nan)
    interval_low=np.full(shape,np.nan)
    interval_high=np.full(shape,np.nan)
    lower=np.full(shape,-1,dtype=np.int16)
    upper=lower.copy()
    source=stack.branch.fields
    inaccessible=np.any(stack.flags!=0,axis=0)
    for index,(a,b) in enumerate(zip(source,source[1:])):
        current=index+1
        valid=(stack.flags[index]==0)&(stack.flags[current]==0)&(b-a<=maximum_step)
        first_floor,first_ceil = stack.low[index],stack.high[index]
        last_floor,last_ceil = stack.low[current],stack.high[current]
        plausible=((first_floor<=0)&(last_ceil>=0))|((first_ceil>=0)&(last_floor<=0))
        covers=((first_ceil<0)&(last_floor>0))|((first_floor>0)&(last_ceil<0))
        usable=valid & covers
        count+=usable
        possible+=valid & plausible
        estimate[usable]=_cross(stack.field[index][usable],stack.field[current][usable],a,b)
        endings=np.stack([_cross(p[usable],q[usable],a,b)
                           for p in (first_floor,first_ceil) for q in (last_floor,last_ceil)])
        interval_low[usable]=endings.min(axis=0)
        interval_high[usable]=endings.max(axis=0)
        lower[usable]=index
        upper[usable]=current
    flags=np.zeros(shape,dtype=np.uint16)
    mark(flags,inaccessible,Reason.INCOMPLETE_REPEAT)
    mark(flags,(count!=1)|(possible!=1),Reason.UNRESOLVED_FIELD)
    if max(np.diff(source))>maximum_step:
        mark(flags,flags==0,Reason.UNRESOLVED_FIELD)
    return Crossing(estimate,interval_low,interval_high,count,possible,flags,lower,upper)


def summarize_crossing(capture,original,measurement,roi,focus):
    keep=roi.mask(capture.shape)
    known=keep & measurement.valid
    x,y=focus
    numeric=bool(measurement.valid[y,x])
    bracket=None
    if numeric:
        indices=(int(measurement.lower_event[y,x]),int(measurement.upper_event[y,x]))
        bracket=[original.events[part].public() for part in indices]
    return {
        "branch":original.name,"unique_witnessed_crossings":int(np.count_nonzero(known)),
        "observed_multiple_changes":int(np.count_nonzero(keep & (measurement.counts_confirmed>1))),
        "insufficient_or_ambiguous_sites":int(np.count_nonzero(keep & ~measurement.valid)),
        "centerline_fields_mT":finite_stats(measurement.center[known]),
        "width_of_crossing_brackets_mT":finite_stats((measurement.high-measurement.low)[known]),
        "selected_original_site":{"column":x,"row":y,"estimated_crossing_mT":float(measurement.center[y,x]) if numeric else None,
                                  "confidence_low_mT":float(measurement.low[y,x]) if numeric else None,
                                  "confidence_high_mT":float(measurement.high[y,x]) if numeric else None,"brackets":bracket},
    }


def switching_result(capture,options):
    case=PhysicalImage(capture,options)
    cycle=Cycle.read(capture,options)
    from .diagnostics import volume_guard
    volume_guard(capture.shape,len(cycle.up.events)+len(cycle.down.events))
    roi=Box.parse(options.get("roi"),capture.shape)
    width,height=capture.shape[1],capture.shape[0]
    focus=points(options.get("focus",[width//3,height//2]),capture.shape)
    step=float_value(options.get("maximum_interpolated_step_mT",10),"Maximum consecutive crossing step, mT",.1,500)
    layers=[]
    info=[]
    joined=[]
    nominal=max(np.max(np.abs(cycle.up.fields)),np.max(np.abs(cycle.down.fields)),1)
    radius=float(nominal)
    for branch in (cycle.up,cycle.down):
        readings=crossing_images(branch.stacked(case),step)
        joined.append(readings)
        info.append(summarize_crossing(capture,branch,readings,roi,focus))
        marks=display_flags(readings.flags,roi)
        suffix="up" if branch.name=="ascending" else "down"
        for label,title,values in (
            ("crossing","Estimated zero-induction setting",readings.center),
            ("minimum","Earliest compatible setting",readings.low),
            ("maximum","Latest compatible setting",readings.high),
        ):
            layers.append(Layer.build(f"{label}-{suffix}",f"{title}, {branch.name}","mT","diverging",values,marks,(-radius,radius)))
    first,second=joined
    shared=display_flags(first.flags | second.flags,roi)
    split=(first.center-second.center)/2
    layers.append(Layer.build("half-separation","Half separation of the two witnessed crosses","mT",
                              "diverging",split,shared,(-radius,radius)))
    return layers,{
        "title":"Local zero-crossing and coercive separation","cycle":cycle.metadata(),"region":roi.as_list(),
        "statistics":{"both_branches_resolved":int(np.count_nonzero(shared==0)),
                      "half_crossing_separation_mT":finite_stats(split[shared==0]),"maximum_crossing_step_mT":step},
        "branch_crossings":info,
        "notes":"A sign-changing pair uses adjacent continuously supported field measurements. Crossing locations refer to the applied field at which indicated Bz crosses zero. This map does not recover intrinsic coercivity from a stray-field image.",
    }


def zero_remanence(capture,options):
    case=PhysicalImage(capture,options)
    cycle=Cycle.read(capture,options)
    asc,desc=(case.field(branch.zero()) for branch in (cycle.up,cycle.down))
    roi=Box.parse(options.get("roi"),capture.shape)
    weights=roi.mask(capture.shape).astype(float)*capture.spacing_mm**2
    common=asc.valid & desc.valid & (weights>0)
    same_opposite=common & (((asc.low>0)&(desc.high<0)) | ((asc.high<0)&(desc.low>0)))
    switches=float_value(options.get("minimum_remanence_change_mT",.3),"Minimum meaningful residual shift, mT",.01,500)
    field=desc.field-asc.field
    bounds_low=desc.low-asc.high
    bounds_high=desc.high-asc.low
    certain_shift=common & ((bounds_low>switches)|(bounds_high<-switches))
    area_quantities=[
        {"branch":field.reading.event.branch,"original":field.reading.event.public()}|
        flux_statistics(field.field,field.low,field.high,weights,field.valid,(0,0,0))
        for field in (asc,desc)
    ]
    cap=case.calibration.radius
    layers=[]
    for name,title,record in (("up","Zero-field after the negative-side approach",asc),("down","Zero-field after the positive-side approach",desc)):
        layers.append(Layer.build(f"remanence-{name}",title,"mT","diverging",record.field,display_flags(record.flags,roi),(-cap,cap)))
    layers.append(Layer.build("zero-change","Descending minus ascending residual field","mT","diverging",
                              field,display_flags(asc.flags | desc.flags,roi),(-2*cap,2*cap)))
    return layers,{
        "title":"Zero applied field, retained branch history","cycle":cycle.metadata(),"region":roi.as_list(),
        "statistics":{"measured_in_both_zero_frames":int(np.count_nonzero(common)),
                      "opposite_supported_signs":int(np.count_nonzero(same_opposite)),
                      "witnessed_change_sites":int(np.count_nonzero(certain_shift)),
                      "change_threshold_mT":switches,"remanent_change_mT":finite_stats(field[common])},
        "zero_field_observations":area_quantities,
        "notes":"Reopens the two independently captured zero-applied-field image pairs. The output is residual flux observed at the film, with the direction of approach retained.",
    }
