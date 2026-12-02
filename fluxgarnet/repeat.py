"""Compare independent magnetic film visits at the same native physical condition."""

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats
from .magnetic import PhysicalImage
from .native import InputError, float_value
from .polarization import choose_pair, display_flags


def validate_visits(base,later,pick,new,options):
    if base.input_hash==later.input_hash:
        raise InputError("Use a separate recorded original study for a repeat.")
    if base.specimen_id!=later.specimen_id or base.sensor_id!=later.sensor_id or not base.compatible_grid(later):
        raise InputError("The repeat must address the same specimen, indicator and calibrated physical grid.")
    if new.branch!=pick.branch:
        raise InputError("The two physical states have a different direction of approach.")
    tolerance=float_value(options.get("applied_field_tolerance_mT",.05),"Allowed difference in applied field, mT",0,50)
    if abs(new.external_mT-pick.external_mT)>tolerance:
        raise InputError("The independently recorded applied fields do not match the permitted difference.")
    height_error=float_value(options.get("height_tolerance_um",2),"Allowed change in indicator stand-off, µm",0,300)
    if pick.height_um is not None and new.height_um is not None and abs(new.height_um-pick.height_um)>height_error:
        raise InputError("The indicated planes differ in stand-off. Use the height comparison before signing a direct repeat.")
    a,b=base.frame(pick.plus),later.frame(new.plus)
    c,d=base.frame(pick.minus),later.frame(new.minus)
    if a.spec.raw_hash==b.spec.raw_hash or c.spec.raw_hash==d.spec.raw_hash:
        raise InputError("The selected return reuses an analyzer photo byte-for-byte. Choose independently acquired originals.")
    return {"allowed_applied_difference_mT":tolerance,"allowed_sensor_height_difference_um":height_error,
            "traceable_sensor_id":base.sensor_id,"traceable_grid_id":base.grid_id}


def repeat_result(base,options,later):
    before=choose_pair(base,options)
    after=choose_pair(later,options,key="repeat_event")
    fits=validate_visits(base,later,before,after,options)
    first=PhysicalImage(base,options).field(before)
    last=PhysicalImage(later,options).field(after)
    box=Box.parse(options.get("roi"),base.shape)
    region=box.mask(base.shape)
    tolerance=float_value(options.get("field_tolerance_mT",.75),"Allowed repeat variation, mT",.01,80)
    required=float_value(options.get("required_common_fraction",.90),"Required shared original fraction",.1,1)
    support=region & first.valid & last.valid
    delta=last.field-first.field
    lower=last.low-first.high
    upper=last.high-first.low
    certain=support & (lower>=-tolerance) & (upper<=tolerance)
    fails=support & ((lower>tolerance)|(upper<-tolerance))
    indefinite=support & ~certain & ~fails
    share=float(np.count_nonzero(support)/box.pixel_count)
    code=np.zeros(base.shape,dtype=float)
    code[region & first.valid & ~last.valid]=1
    code[region & last.valid & ~first.valid]=2
    code[certain]=3
    code[fails]=4
    code[indefinite]=5
    outcome="different" if np.any(fails) else "needs-evidence" if share<required or np.any(indefinite) else "within-limits"
    radius=max(first.sensor.radius,last.sensor.radius)
    checked=display_flags(first.flags | last.flags,box)
    layers=(
        Layer.build("repeat-status","Independent same-condition field return","class","zones",code,
                    display_flags(np.zeros(base.shape,dtype=np.uint16),box),(0,5)),
        Layer.build("repeat-difference","Returned minus prior induction","mT","diverging",delta,checked,(-radius,radius)),
        Layer.build("repeat-low","Lower independent difference bound","mT","diverging",lower,checked,(-radius,radius)),
        Layer.build("repeat-high","Upper independent difference bound","mT","diverging",upper,checked,(-radius,radius)),
    )
    return layers,{
        "title":"Repeat the same magnetic field condition","initial_original":before.public(),"later_original":after.public(),
        "region":box.as_list(),"decision":outcome,"match_conditions":fits,
        "statistics":{
            "eligible_common_sites":int(np.count_nonzero(support)),"common_share":share,
            "certain_within_tolerance":int(np.count_nonzero(certain)),"certain_outside_tolerance":int(np.count_nonzero(fails)),
            "crossing_tolerance_uncertainty":int(np.count_nonzero(indefinite)),
            "missing_same_condition_sites":int(np.count_nonzero(region & ~support)),
            "allowed_field_change_mT":tolerance,"required_common_share":required,
            "return_minus_prior_mT":finite_stats(delta[support]),
        },
        "legend":{"0":"Neither supported","1":"Previously observed only","2":"Later observed only","3":"Within observed limits",
                  "4":"Measured disagreement","5":"Could be within or beyond the limits"},
        "notes":"Each visit uses its own original dark, open, zero and field witness. Signed difference bounds keep camera gaps and calibration exhaustion separate from field change.",
    }
