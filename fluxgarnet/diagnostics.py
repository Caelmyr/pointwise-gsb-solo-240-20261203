"""Field characterizations from registered height observations and timed field inputs."""

from dataclasses import dataclass

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .magnetic import PhysicalImage
from .native import InputError, float_value, int_value, key_value
from .polarization import display_flags


MAX_EVALUATION_VOLUME=2_450_000


def volume_guard(shape, count):
    if int(np.prod(shape))*count>MAX_EVALUATION_VOLUME:
        raise InputError("The study's field stack exceeds 2.45 million native time cells. Use a smaller detector or fewer original conditions.")


def available_events(capture,purpose,options):
    events=sorted([item for item in capture.pairs.values() if item.purpose==purpose],key=lambda item:item.second)
    group=options.get("sequence_id")
    if group is not None:
        group=key_value(group,"Measured field sequence")
    elif events:
        group=events[0].cycle
    scoped=[item for item in events if item.cycle==group]
    if not scoped:
        raise InputError(f"Select an actually acquired {purpose} sequence in the original archive.")
    return scoped


@dataclass(frozen=True)
class RealMode:
    dc: float
    cosine: float
    sine: float
    amplitude: float
    error_bound: float
    origin_error: float

    @classmethod
    def from_field(cls, field, low, high, along, wavelength):
        angle=2*np.pi*along/wavelength
        design=np.column_stack((np.ones(len(along)),np.cos(angle),np.sin(angle)))
        inverse=np.linalg.pinv(design)
        if len(along)<8 or np.linalg.cond(design)>120:
            raise InputError("The measured footprint cannot independently resolve the proposed spatial mode.")
        typical,horizontal,vertical=(inverse@field)
        interval=np.abs(inverse)@np.maximum(np.abs(field-low),np.abs(high-field))
        radius=float(np.hypot(*interval[1:]))
        centre=float(np.hypot(horizontal,vertical))
        return cls(float(typical),float(horizontal),float(vertical),centre,radius,float(interval[0]))

    def row(self):
        return {
            "mean_field_mT":self.dc,"cosine_field_mT":self.cosine,"sine_field_mT":self.sine,
            "amplitude_mT":self.amplitude,"min_amplitude_mT":max(0,self.amplitude-self.error_bound),
            "max_amplitude_mT":self.amplitude+self.error_bound,
            "coefficient_error_radius_mT":self.error_bound,"local_origin_error_mT":self.origin_error,
            "phase_rad":float(np.arctan2(self.sine,self.cosine)),
        }


def height_compare(capture,options):
    events=available_events(capture,"height",options)
    if not 2<=len(events)<=12 or any(e.height_um is None for e in events):
        raise InputError("Height evidence needs two to twelve original known indicator stand-offs.")
    if len({e.height_um for e in events})!=len(events) or len({(e.external_mT,e.branch) for e in events})!=1:
        raise InputError("Each physical plane needs its own height and the same applied field and branch.")
    volume_guard(capture.shape,len(events))
    events.sort(key=lambda row:row.height_um)
    calculation=PhysicalImage(capture,options)
    views=[calculation.field(e) for e in events]
    box=Box.parse(options.get("roi"),capture.shape)
    area=box.mask(capture.shape)
    support=np.logical_and.reduce([state.valid for state in views]) & area
    chosen=options.get("profile_axis","column")
    if chosen not in ("column","row"):
        raise InputError("Select the actual native column or row direction of the recorded specimen.")
    wave=float_value(options.get("wavelength_mm",.24),"Spatial test period, mm",capture.spacing_mm*2.2,40)
    y,x=np.where(support)
    position=(x if chosen=="column" else y)*capture.spacing_mm
    if len(y)<12 or np.ptp(position)<wave*.5:
        raise InputError("A common physical support region with at least half a period is required.")
    profile_records=[]
    first_amp=None
    for item in views:
        model=RealMode.from_field(item.field[support],item.low[support],item.high[support],position,wave)
        initial=item.reading.event.height_um
        if first_amp is None:
            first_amp=model.amplitude
        projected=first_amp*np.exp(-2*np.pi*((initial-events[0].height_um)/1000)/wave)
        profile_records.append({
            "pair":item.reading.event.id,"height_um":initial,
            "predicted_reduction_for_single_mode_mT":float(projected),"common_observed_sites":len(y),
        }|model.row())
    limit=max(calculation.calibration.radius,.1)
    flags=display_flags(views[0].flags|views[-1].flags,box)
    layers=(
        Layer.build("near-field","Nearest recorded sensor plane","mT","diverging",views[0].field,flags,(-limit,limit)),
        Layer.build("far-field","Farthest recorded sensor plane","mT","diverging",views[-1].field,flags,(-limit,limit)),
        Layer.build("height-signal-change","Actual far plane minus near plane","mT","diverging",
                    views[-1].field-views[0].field,flags,(-limit,limit)),
    )
    return layers,{
        "title":"Independent known height observations",
        "statistics":{"number_of_recorded_planes":len(events),"common_pixel_support":len(y),
                      "declared_physical_period_mm":wave,"detector_direction":chosen,
                      "near_and_far_height_um":[events[0].height_um,events[-1].height_um]},
        "height_profile":profile_records,
        "notes":"Measures the same nominated spatial mode on common original support. Expected reduction is exp(−kΔz) for a single mode in a source-free gap. This result does not extrapolate a field or certify absence beneath the film.",
    }


def harmonic_design(clock,frequency,harmonics):
    translated=clock-clock[0]
    components=[np.ones(len(clock))]
    angle=2*np.pi*translated*frequency
    for group in range(1,harmonics+1):
        components.extend((np.cos(group*angle),np.sin(group*angle)))
    table=np.column_stack(components)
    if len(clock)<table.shape[1]+2 or np.linalg.cond(table)>1000:
        raise InputError("The timestamps do not resolve all declared phase readings and harmonics.")
    return table


def modulation_result(capture,options):
    observed=available_events(capture,"modulation",options)
    volume_guard(capture.shape,len(observed))
    sample_count=int_value(options.get("harmonics",3),"Number of retained harmonics",1,3)
    rate=float_value(options.get("frequency_hz",1),"Recorded excitation frequency, Hz",.001,50)
    times=np.asarray([row.second for row in observed])
    if times[-1]-times[0]<.80/rate:
        raise InputError("At least 80% of one recorded modulation period is necessary.")
    basis=harmonic_design(times,rate,sample_count)
    inverse=np.linalg.pinv(basis)
    drive=inverse@np.asarray([row.external_mT for row in observed])
    forcing=complex(drive[1],-drive[2])
    if abs(forcing)<.05:
        raise InputError("The independently recorded drive does not resolve a nonzero applied first harmonic.")
    case=PhysicalImage(capture,options)
    calculated=[case.field(row) for row in observed]
    box=Box.parse(options.get("roi"),capture.shape)
    support=np.logical_and.reduce([row.valid for row in calculated]) & box.mask(capture.shape)
    fields=np.stack([record.field for record in calculated])
    matrix=np.einsum("ij,jkl->ikl",inverse,fields)
    uncertainty=np.einsum("ij,jkl->ikl",np.abs(inverse),np.stack([
        np.maximum(record.high-record.field,record.field-record.low) for record in calculated
    ]))
    first=matrix[1]-1j*matrix[2]
    coefficient=first/forcing
    modeled=np.einsum("ij,jkl->ikl",basis,matrix)
    residual=np.sqrt(np.mean(np.square(fields-modeled),axis=0))
    flags=display_flags(np.where(support,0,int(Reason.INCOMPLETE_REPEAT)).astype(np.uint16),box)
    cap=case.calibration.radius/abs(forcing)
    phases=np.degrees(np.angle(coefficient))
    measurements={
        "jointly_observed_pixels":int(np.count_nonzero(support)),
        "input_drive_phase_deg":float(np.degrees(np.angle(forcing))),
        "input_drive_first_amplitude_mT":float(abs(forcing)),"measured_harmonic_count":sample_count,
        "response_gain":finite_stats(np.abs(coefficient[support])),
        "signed_response_phase_deg":finite_stats(phases[support]),
        "mean_residual_mT":float(np.mean(residual[support])) if np.any(support) else None,
    }
    collected=[
        Layer.build("static-field","Observed unmodulated component","mT","diverging",matrix[0],flags,(-case.calibration.radius,case.calibration.radius)),
        Layer.build("inphase-response","Induction gain in phase with the measured drive","mT/mT","diverging",coefficient.real,flags,(-cap,cap)),
        Layer.build("lagging-response","Induction response quadrature","mT/mT","diverging",coefficient.imag,flags,(-cap,cap)),
        Layer.build("phase-response","First harmonic phase relative to measured drive","deg","phase",phases,flags,(-180,180)),
    ]
    if sample_count==3:
        collected.append(Layer.build("third-harmonic","Measured absolute third harmonic","mT","sequential",
                                    np.hypot(matrix[5],matrix[6]),flags,(0,case.calibration.radius)))
    bound=np.hypot(uncertainty[1],uncertainty[2])/abs(forcing)
    collected.append(Layer.build("response-radius","Bound on first harmonic error radius","mT/mT","sequential",bound,flags,(0,max(.01,cap))))
    track=[{"event":row.id,"second":row.second,"external_mT":row.external_mT,"source":[row.plus,row.minus]} for row in observed]
    return collected,{
        "title":"Field response along a timed modulation series","statistics":measurements,
        "amplitude_ledger":track,"resolved_frequency_hz":rate,
        "notes":"Fit the clocked Bz observations, divide the first complex harmonic by the original applied drive, and retain observable higher harmonics. It describes the local field transfer at this configuration.",
    }
