"""Map bounded perpendicular induction and integrate signed measured film flux."""

from dataclasses import dataclass

import numpy as np

from .film import fit_film
from .geometry import Box, PixelLine
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value
from .polarization import DetectorSettings, choose_pair, display_flags, paired_reading


@dataclass(frozen=True)
class Field:
    reading: object
    sensor: object
    phase: np.ndarray
    field: np.ndarray
    low: np.ndarray
    high: np.ndarray
    flags: np.ndarray
    film_edges: np.ndarray
    unsupported_range: np.ndarray

    @property
    def valid(self):
        return self.flags==0

    def roi_summary(self, region):
        area=region.mask(self.flags.shape)
        observed=area & self.valid
        widths=(self.high-self.low)[observed]
        return {
            "requested_native_sites":region.pixel_count,
            "measured_field_sites":int(np.count_nonzero(observed)),
            "positive_bound_certain_sites":int(np.count_nonzero(observed & (self.low>0))),
            "negative_bound_certain_sites":int(np.count_nonzero(observed & (self.high<0))),
            "zero_within_field_uncertainty_sites":int(np.count_nonzero(observed & (self.low<=0) & (self.high>=0))),
            "remaining_support":float(np.count_nonzero(observed)/region.pixel_count),
            "saturation_positive_bracket_sites":int(np.count_nonzero(area & (self.film_edges>0))),
            "saturation_negative_bracket_sites":int(np.count_nonzero(area & (self.film_edges<0))),
            "beyond_calibrated_without_plateau_sites":int(np.count_nonzero(area & self.unsupported_range & (self.film_edges==0))),
            "image_pair_missing_or_outside_camera":int(np.count_nonzero(area & ~self.reading.valid)),
            "estimated_bz_mT":finite_stats(self.field[observed]),
            "interval_width_mT":finite_stats(widths),
        }


class PhysicalImage:
    """Shared immutable calibration for the field images of one original case."""

    def __init__(self,capture,options,*,basis=None):
        self.capture=capture
        self.settings=DetectorSettings.read(options)
        self.radio=self.settings.radiometry(capture)
        if basis is None:
            self.calibration=fit_film(capture,self.radio,self.settings,options)
        else:
            if basis.calibration.zero.flags.shape!=capture.shape:
                raise InputError("The prior locally zeroed film has a different grid.")
            self.calibration=basis.calibration
        if not self.calibration.accepted:
            raise InputError("Reopen a material reference study with an accepted independent field witness.")
        self._derived={}

    def field(self,event):
        if event.id in self._derived:
            return self._derived[event.id]
        recorded=paired_reading(self.radio,event,self.settings)
        known=self.calibration
        flags=recorded.flags | known.zero.flags
        phase=recorded.phase-known.zero.phase
        minimum=recorded.phase_lo-known.zero.phase_hi
        maximum=recorded.phase_hi-known.zero.phase_lo
        value,lo,hi,outside=known.field_interval(phase,minimum,maximum)
        at_plateau=known.saturation_flags(phase)
        margin=(maximum-minimum)/2
        if known.minus_saturation is not None:
            at_plateau[phase < known.minus_saturation + margin] = -1
        if known.plus_saturation is not None:
            at_plateau[phase > known.plus_saturation - margin] = 1
        at_plateau=np.where(flags==0,at_plateau,0)
        unsupported=(flags==0) & outside
        mark(flags,at_plateau!=0,Reason.FILM_SATURATED)
        mark(flags,unsupported & (at_plateau==0),Reason.CALIBRATION_LIMIT)
        calculated=Field(recorded,known,phase,value,lo,hi,flags,at_plateau,unsupported)
        self._derived[event.id]=calculated
        return calculated


def field_layers(field,roi):
    flags=display_flags(field.flags,roi)
    radius=max(field.sensor.radius,.01)
    return (
        Layer.build("bz-mt","Perpendicular induction at the film","mT","diverging",field.field,flags,(-radius,radius)),
        Layer.build("lower-bz","Lower measured induction bound","mT","diverging",field.low,flags,(-radius,radius)),
        Layer.build("upper-bz","Upper measured induction bound","mT","diverging",field.high,flags,(-radius,radius)),
        Layer.build("width-bz","Interval length in Bz","mT","sequential",field.high-field.low,flags,(0,min(3,2*radius))),
    )


def perpendicular_map(capture,options):
    assembly=PhysicalImage(capture,options)
    event=choose_pair(capture,options)
    selection=Box.parse(options.get("roi"),capture.shape)
    result=assembly.field(event)
    return field_layers(result,selection),{
        "title":"Signed perpendicular induction",
        "event":event.public(),"region":selection.as_list(),
        "statistics":result.roi_summary(selection),
        "material_calibration":assembly.calibration.public(),
        "notes":"Positive Bz follows the sign of the traceable perpendicular reference. Pixels retain the intersection of analyzer, camera, zero-reference and invertible film support.",
    }


def saturation_map(capture,options):
    operation=PhysicalImage(capture,options)
    event=choose_pair(capture,options)
    field=operation.field(event)
    selection=Box.parse(options.get("roi"),capture.shape)
    valid=field.valid
    has_camera=(field.reading.flags & int(Reason.CODE_AT_FLOOR|Reason.CODE_AT_CEILING))!=0
    phases=field.film_edges
    use=~valid & (phases==0) & ~field.unsupported_range & ~has_camera
    codes=np.ones(capture.shape,dtype=float)
    codes[phases>0]=2
    codes[phases<0]=3
    codes[field.unsupported_range & (phases==0)]=4
    codes[has_camera]=5
    codes[use]=6
    included=selection.mask(capture.shape)
    table=[]
    names={
        1:"Finite calibrated Bz",2:"Positive film plateau bracket",3:"Negative film plateau bracket",
        4:"Beyond calibrated range",5:"Detector code at floor or ceiling",6:"Original reference or analyzer not available",
    }
    for code,name in names.items():
        rows,cols=np.where(included & (codes==code))
        points=[{"column":int(x),"row":int(y)} for x,y in list(zip(cols,rows,strict=True))[:12]]
        table.append({"class":code,"reason":name,"native_sites":len(rows),"witness_positions":points})
    classified=Layer.build("support-class","Detector and film saturation classes","observed class","zones",codes,
                           display_flags(np.zeros(capture.shape,dtype=np.uint16),selection),(0,6))
    return (classified,*field_layers(field,selection)[:1]),{
        "title":"Camera versus film range",
        "event":event.public(),"region":selection.as_list(),"statistics":field.roi_summary(selection),
        "classes":table,"legend":{str(i):name for i,name in names.items()},
        "notes":"A film plateau with original detector support is censored magnetic evidence. It is separate from clipped camera codes and missing analyzer pixels.",
    }


def flux_statistics(values,lower,upper,weights,chosen,bg):
    selected=(weights>0)&chosen
    field=values[selected]-bg[0]
    lo=lower[selected]-bg[2]
    hi=upper[selected]-bg[1]
    area=weights[selected]
    actual=field*area
    return {
        "measured_area_mm2":float(area.sum()),
        "requested_area_mm2":float(weights.sum()),
        "observed_negative_flux_nWb":float(actual[actual<0].sum()),
        "observed_positive_flux_nWb":float(actual[actual>0].sum()),
        "observed_net_flux_nWb":float(actual.sum()),
        "lower_net_bound_on_measured_area_nWb":float(np.sum(lo*area)),
        "upper_net_bound_on_measured_area_nWb":float(np.sum(hi*area)),
        "observed_mean_field_mT":float(np.average(field,weights=area)) if len(area) else None,
        "unsupported_area_mm2":float(weights.sum()-area.sum()),
        "net_flux_full_footprint_measured":bool(np.all(chosen[weights>0])),
    }


def flux_regions(capture,options,default):
    items=options.get("flux_regions")
    if items is None:
        return [("observation",default)]
    if not isinstance(items,list) or not 1<=len(items)<=30:
        raise InputError("Choose one to thirty named magnetic footprint windows.")
    selected=[]
    used=set()
    from .native import object_value, string_value
    for raw in items:
        row=object_value(raw,"Magnetic footprint window")
        name=string_value(row.get("label"),"Footprint name",56)
        if name in used:
            raise InputError("Use a distinct name for each flux footprint.")
        used.add(name)
        selected.append((name,Box.parse(row.get("roi"),capture.shape)))
    return selected


def read_background(capture,result,options):
    anchor=options.get("background_roi")
    known=options.get("reference_background_mT")
    if anchor is not None and known is not None:
        raise InputError("Choose a measured background window or an independently measured field value.")
    if anchor is None:
        if known is None:
            return (0,0,0),"absolute observed Bz"
        point=float_value(known,"Independent background field, mT",-300,300)
        error=float_value(options.get("background_tolerance_mT",.05),"Background field tolerance, mT",0,50)
        return (point,point-error,point+error),"independently entered field"
    anchor=Box.parse(anchor,capture.shape)
    eligible=anchor.mask(capture.shape)&result.valid
    if np.count_nonzero(eligible)<max(4,anchor.pixel_count*.90):
        raise InputError("A magnetic background window needs at least 90% original calibrated support.")
    return tuple(float(np.mean(plane[eligible])) for plane in (result.field,result.low,result.high)),"same original background window"


def flux_ledger(capture,options):
    optics=PhysicalImage(capture,options)
    event=choose_pair(capture,options)
    result=optics.field(event)
    base=Box.parse(options.get("roi"),capture.shape)
    areas=flux_regions(capture,options,base)
    data=[]
    exposed=np.zeros(capture.shape,dtype=bool)
    background,mode=read_background(capture,result,options)
    for name,box in areas:
        region=box.mask(capture.shape)
        exposed |= region
        weights=region.astype(float)*capture.spacing_mm**2
        summary=flux_statistics(result.field,result.low,result.high,weights,result.valid,background)
        data.append({"label":name,"native_roi":box.as_list()}|summary)
    radius=optics.calibration.radius+abs(background[0])
    flags=result.flags.copy()
    mark(flags,~exposed,Reason.OUTSIDE_REGION)
    lines=(
        Layer.build("relative-bz","Induction in the reported flux windows","mT","diverging",
                    result.field-background[0],flags,(-radius,radius)),
        Layer.build("flux-by-site","Observed contribution of each detector cell","nWb","diverging",
                    (result.field-background[0])*capture.spacing_mm**2,flags,
                    (-radius*capture.spacing_mm**2,radius*capture.spacing_mm**2)),
    )
    return lines,{
        "title":"Signed magnetic flux over a native footprint","event":event.public(),"flux_windows":data,
        "statistics":data[0],"background_mode":mode,"background_bounds_mT":list(background),
        "geometry":{"native_pixel_spacing_mm":capture.spacing_mm,"each_detector_area_mm2":capture.spacing_mm**2},
        "notes":"Every valid native cell contributes one physical detector area. Bounds apply to measured support only, outside areas are kept separate. No zero flux is imputed for an uncovered cell.",
    }


def field_profile(capture,options):
    case=PhysicalImage(capture,options)
    event=choose_pair(capture,options)
    result=case.field(event)
    stroke=PixelLine.from_options(options.get("start"),options.get("end"),capture.shape)
    profile=[]
    for (x,y),distance in zip(stroke.cells(),stroke.distances(capture.spacing_mm),strict=True):
        supported=bool(result.valid[y,x])
        values=[float(data[y,x]) if supported else None for data in (result.field,result.low,result.high)]
        profile.append({"native_column":x,"native_row":y,"distance_mm":distance,"bz_mT":values[0],
                        "min_mT":values[1],"max_mT":values[2],"source_flags":int(result.flags[y,x])})
    flags=display_flags(result.flags,Box.parse(options.get("roi"),capture.shape))
    field=result.field
    return (Layer.build("profile-bz","Native induction transect","mT","diverging",field,flags,
                        (-case.calibration.radius,case.calibration.radius)),),{
        "title":"Native induction cross-section","event":event.public(),
        "induction_profile":profile,"statistics":{"length_mm":stroke.length_mm(capture.spacing_mm),
                                                  "native_cells":len(profile),"valid_profile_samples":sum(row["bz_mT"] is not None for row in profile)},
    }
