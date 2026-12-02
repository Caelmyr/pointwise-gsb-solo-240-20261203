"""Planar regions, boundary evidence and polarity activity at the indicator."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .magnetic import PhysicalImage
from .native import InputError, float_value, int_value
from .polarization import choose_pair, display_flags


FOUR=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=bool)


@dataclass(frozen=True)
class Polarity:
    states: np.ndarray
    valid: np.ndarray
    probability_boundary: np.ndarray
    components: tuple

    @classmethod
    def classify(cls,reading,roi,margin,size,spacing):
        area=roi.mask(reading.field.shape)
        valid=area & reading.valid
        signs=np.zeros(valid.shape,dtype=np.int8)
        signs[valid & (reading.low>margin)]=1
        signs[valid & (reading.high<-margin)]=-1
        uncertain=valid & (signs==0) & ((reading.low<-margin)|(reading.high>margin))
        identified=[]
        for polarity in (-1,1):
            connected,n=label(signs==polarity,FOUR)
            counts=np.bincount(connected.ravel(),minlength=n+1)
            locations=find_objects(connected)
            for index,local in enumerate(locations,1):
                if counts[index]<size:
                    signs[local][connected[local]==index]=0
                    continue
                footprint=connected[local]==index
                ys,xs=np.where(footprint)
                origin_y,origin_x=local[0].start,local[1].start
                extent=boundary_measure(connected,index,local,valid,area)
                cx=float(np.mean(xs+origin_x))
                cy=float(np.mean(ys+origin_y))
                datum={
                    "native_component_id":f"{'pos' if polarity>0 else 'neg'}-{index}","polarity":polarity,
                    "observed_detector_cells":int(counts[index]),"area_mm2":float(counts[index]*spacing**2),
                    "center_column":cx,"center_row":cy,
                    "bbox_exclusive":[origin_x,origin_y,local[1].stop,local[0].stop],
                    "observed_boundary_mm":extent["known_edges"]*spacing,
                    "boundary_with_unknown_neighbor_mm":extent["unknown_edges"]*spacing,
                    "boundary_on_roi_or_camera_edge_mm":extent["unmeasured_beyond_roi_edges"]*spacing,
                    "fully_witnessed_boundary":extent["unknown_edges"]==0 and extent["unmeasured_beyond_roi_edges"]==0,
                }
                identified.append(datum)
        return cls(signs,valid,uncertain,tuple(identified))


def boundary_measure(array,identity,local,valid,area):
    selected=np.pad(array,(1,1),constant_values=0)
    from_world=np.pad(area,(1,1),constant_values=False)
    seen=np.pad(valid,(1,1),constant_values=False)
    rows,cols=np.where(array[local]==identity)
    rows=rows+local[0].start+1
    cols=cols+local[1].start+1
    background=0
    beyond=0
    holes=0
    for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
        y,x=rows+dy,cols+dx
        off=selected[y,x]!=identity
        proven=seen[y,x]
        inside=from_world[y,x]
        background+=int(np.count_nonzero(off & proven))
        holes+=int(np.count_nonzero(off & inside & ~proven))
        beyond+=int(np.count_nonzero(off & ~inside))
    return {"known_edges":background,"unknown_edges":holes,"unmeasured_beyond_roi_edges":beyond}


def choose_domain_pair(capture,options):
    after=options.get("compare_event")
    if after is not None:
        return capture.pair(after)
    first=choose_pair(capture,options)
    same_cycle=[row for row in capture.pairs.values() if row.id!=first.id
                and row.cycle==first.cycle and row.branch!=first.branch
                and row.external_mT==first.external_mT]
    if same_cycle:
        return min(same_cycle,key=lambda item:item.second)
    return first


def domain_result(capture,options):
    case=PhysicalImage(capture,options)
    first=choose_pair(capture,options)
    last=choose_domain_pair(capture,options)
    roi=Box.parse(options.get("roi"),capture.shape)
    sign_min=float_value(options.get("minimum_domain_field_mT",1.0),"Minimum definite regional induction, mT",.03,300)
    n=int_value(options.get("minimum_domain_cells",4),"Minimum connected detector cells",1,2400)
    left=Polarity.classify(case.field(first),roi,sign_min,n,capture.spacing_mm)
    right=Polarity.classify(case.field(last),roi,sign_min,n,capture.spacing_mm)
    valid=left.valid & right.valid
    gap=valid & (left.probability_boundary | right.probability_boundary)
    stable=valid & ~gap & (left.states==right.states)
    counted_up=valid & ~gap & (left.states==-1) & (right.states==1)
    counted_down=valid & ~gap & (left.states==1) & (right.states==-1)
    started=valid & ~gap & (left.states==0) & (right.states!=0)
    vanished=valid & ~gap & (left.states!=0) & (right.states==0)
    classes=np.zeros(capture.shape,dtype=float)
    for code,mask in enumerate((stable,counted_up,counted_down,started,vanished,gap),1):
        classes[mask]=code
    f1=display_flags(np.where(left.valid,0,int(Reason.UNRESOLVED_FIELD)).astype(np.uint16),roi)
    f2=display_flags(np.where(right.valid,0,int(Reason.UNRESOLVED_FIELD)).astype(np.uint16),roi)
    both=f1 | f2
    layers=(
        Layer.build("first-polarity","Definite polarity in the first observation","state","diverging",left.states,f1,(-1,1)),
        Layer.build("second-polarity","Definite polarity in the second observation","state","diverging",right.states,f2,(-1,1)),
        Layer.build("activity-class","Witnessed regional polarity activity","class","zones",classes,both,(0,6)),
    )
    return layers,{
        "title":"Native polarity patches and witnessed reversal","initial":first.public(),"comparison":last.public(),
        "region":roi.as_list(),"statistics":{
            "first_signed_patches":len(left.components),"second_signed_patches":len(right.components),
            "measured_in_both":int(np.count_nonzero(valid)),"negative_to_positive_sites":int(np.count_nonzero(counted_up)),
            "positive_to_negative_sites":int(np.count_nonzero(counted_down)),"small_or_unmeasured_boundary":int(np.count_nonzero(gap)),
            "entered_observed_polarity":int(np.count_nonzero(started)),"left_observed_polarity":int(np.count_nonzero(vanished)),
            "minimum_absolute_polarity_mT":sign_min,"minimum_connected_cells":n,
        },
        "first_observed_regions":list(left.components),"second_observed_regions":list(right.components),
        "legend":{"1":"Stable class","2":"Negative to positive","3":"Positive to negative","4":"Enters polarity",
                  "5":"Leaves polarity","6":"Unresolved near class threshold"},
        "notes":"Connected positive and negative induction is an indicator-plane footprint. Borders touching masks or the field of view remain open. A pair of observations does not establish the identity of a buried magnetic domain.",
    }


def activity_trace(capture,options):
    from .cycles import Cycle
    cycle=Cycle.read(capture,options)
    branch=options.get("branch","ascending")
    if branch not in ("ascending","descending"):
        raise InputError("Choose the actually recorded ascending or descending branch.")
    ordered=cycle.up.events if branch=="ascending" else tuple(reversed(cycle.down.events))
    optics=PhysicalImage(capture,options)
    roi=Box.parse(options.get("roi"),capture.shape)
    threshold=float_value(options.get("minimum_field_step_change_mT",.6),"Minimum witnessed local step change, mT",.001,60)
    count=np.zeros(capture.shape,dtype=np.int16)
    observed=np.zeros(capture.shape,dtype=np.int16)
    peak=np.zeros(capture.shape,dtype=float)
    old=optics.field(ordered[0])
    steps=[]
    region=roi.mask(capture.shape)
    for e in ordered[1:]:
        current=optics.field(e)
        available=old.valid & current.valid & region
        low=current.low-old.high
        high=current.high-old.low
        changed=available & ((low>threshold)|(high<-threshold))
        centered=np.abs(current.field-old.field)
        observed+=available
        count+=changed
        peak=np.where(available,np.maximum(peak,centered),peak)
        steps.append({
            "prior_pair":old.reading.event.id,"next_pair":e.id,"applied_mT":e.external_mT,"second":e.second,
            "shared_sites":int(np.count_nonzero(available)),"definite_changed_sites":int(np.count_nonzero(changed)),
            "largest_supported_change_mT":float(np.max(centered[available])) if np.any(available) else None,
        })
        old=current
    flags=display_flags(np.where(observed>0,0,int(Reason.INCOMPLETE_REPEAT)).astype(np.uint16),roi)
    return (
        Layer.build("change-hits","Confirmed changes across observed adjacent pairs","adjacent steps","sequential",
                    count,flags,(0,len(ordered)-1)),
        Layer.build("largest-change","Largest accompanied local field change","mT","sequential",peak,flags,(0,2*optics.calibration.radius)),
    ),{
        "title":"Native field activity across one known branch","cycle":cycle.metadata(),"branch":branch,
        "statistics":{"pairs_of_original_conditions":len(steps),"ever_observed_sites":int(np.count_nonzero(observed)),
                      "change_events_by_site":finite_stats(count[observed>0]),"minimum_witnessed_change_mT":threshold},
        "adjacent_activity":steps,
        "notes":"Intervals use adjacent, actually supported analyzer pairs on the same timeline. Missing acquisitions are never used as apparent reversals.",
    }
