"""Deterministic synthetic Faraday workshop originals and independent support."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .native import build_capture


SHAPE=(64,88)
ROW,COL=np.indices(SHAPE)
PITCH=.009
ORIGIN=[-.396,-.288]
MAX_FILM_PHASE=np.deg2rad(10)
FILM_PLATEAU=42.
APPROACH=(-18,-12,-8,-5,-2,0,2,5,8,12,18)


@dataclass(frozen=True)
class Scene:
    revision: str
    label: str
    focus: str
    bias: float
    tone: float


SCENES=(
    Scene("initial","Garnet A · Initial synthetic field cycle","cycle",123.,1.0),
    Scene("repeat","Garnet A · Independent synthetic return","repeat",156.,.94),
    Scene("changed","Garnet A · Synthetic changed return","changed",163.,.97),
    Scene("heights","Garnet A · Synthetic stand-off scan","height",130.,1.02),
    Scene("modulation","Garnet A · Synthetic small-signal series","modulation",122.,1.0),
    Scene("domains","Garnet A · Synthetic polarity patterns","domains",128.,.99),
)


def support(index,source):
    observed=np.ones(SHAPE,dtype=bool)
    observed[:1,:]=False
    observed[-1:,:]=False
    observed[:,0]=False
    observed[:,-1]=False
    if index%7==4 and source not in {"dark","open"}:
        offx=12+((index*4)%53)
        offy=12+((index*7)%31)
        observed[(COL-offx)**2+(ROW-offy)**2<8]=False
    return observed


def noise(index,increment):
    return np.rint(.55*np.sin(COL*(.41+.002*index)+ROW*.78+increment))


def spot(x,y,width,height):
    return np.exp(-.5*((COL-x)/width)**2 - .5*((ROW-y)/height)**2)


def fields(applied,branch):
    sign=1 if branch=="ascending" else -1
    near=spot(25,33,12,11)
    far=spot(63,32,12,13)
    return_halo=spot(45,31,29,15)
    result=.19*applied + 17*(near-.33*return_halo)*np.tanh((applied-sign*(3.3+.68*near))/1.38)
    result+=11*(.63*far+.08*near)*np.tanh((applied-sign*(6.1+.55*far))/.98)
    result-=4.4*spot(33,20,11,4)*np.tanh((applied-sign*6.1)/1.7)
    return result


def observation_set(scene):
    controls=[]
    events=[]
    clock=0
    black=scene.bias+4*np.cos(COL/23)+3*np.sin(ROW/13)
    opened=black+scene.tone*52000*(.89+.075*np.cos(COL/29)+.025*np.cos(ROW/21))
    zero=.011*np.sin(COL/13)+.007*np.cos(ROW/11)
    def frame(key,label,role,data,*,angle=None,index=0,mask_override=None):
        metadata={"id":key,"label":label,"role":role}
        if angle is not None:
            metadata["analyzer_deg"]=angle
        mask=support(index,role) if mask_override is None else mask_override
        controls.append((metadata,np.rint(data).clip(0,65535).astype(np.uint16),mask))
    frame("dark","Independent covered detector","dark",black)
    frame("open","Independent open reference","open",opened)
    fixture=np.broadcast_to(opened*.24,SHAPE).copy()
    sheet=((ROW>9)&(ROW<55)&(COL>12)&(COL<76))
    fixture[sheet]=opened[sheet]*.66
    cross=((COL==44)&(ROW>15)&(ROW<49))|((ROW==32)&(COL>18)&(COL<70))
    fixture[cross]=opened[cross]*.90
    frame("registration","Same-grid field holder registration plate","registration",fixture)
    def add(key,label,kind,external,value,*,known=None,held=False,branch="none",cycle=None,height=4.,physical_time=None):
        nonlocal clock
        phase=zero + MAX_FILM_PHASE*np.clip(value/FILM_PLATEAU,-1,1)
        contrast=np.sin(phase)
        throughput=(opened-black)*(.82+.027*np.sin(COL/9)*np.cos(ROW/14))
        baseline=black+.5*throughput
        plus=baseline+.5*throughput*contrast+noise(clock,0.)
        minus=baseline-.5*throughput*contrast+noise(clock,1.7)
        cover=None
        if key=="snapshot-range":
            camera=((COL-70)**2+(ROW-44)**2<9)
            plus=np.where(camera,65535,plus)
            cover=support(clock,"analyzer")
            cover[9:14,39:46]=False
        frame(key+"-p",label+" (+45°)","analyzer",plus,angle=45,index=clock,mask_override=cover)
        frame(key+"-m",label+" (−45°)","analyzer",minus,angle=-45,index=clock+1)
        check={"id":key,"label":label,"purpose":kind,"plus":key+"-p","minus":key+"-m",
               "external_mT":round(float(external),10),"branch":branch,"cycle":cycle,
               "held_out":held,"second":clock*2 if physical_time is None else physical_time,"height_um":height}
        if known is not None:
            check["known_mT"]=known
        events.append(check)
        clock+=1
    for value in (-56,-46,-32,-24,-16,-12,-8,0,8,12,16,24,32,46,56):
        prefix="p" if value>=0 else "n"
        add(f"reference-{prefix}{abs(value):02}",f"Recorded standard Bz {value:+g} mT","reference",
            value,np.full(SHAPE,float(value)),known=value,held=abs(value)==12)
    if scene.focus=="cycle":
        add("blank-start","Early independent zero-field blank","blank",0,np.zeros(SHAPE))
        for branch in ("ascending","descending"):
            values=APPROACH if branch=="ascending" else APPROACH[::-1]
            suffix="up" if branch=="ascending" else "down"
            for level in values:
                prefix="p" if level>=0 else "n"
                label=f"{branch.capitalize()} {level:+g} mT"
                add(f"{suffix}-{prefix}{abs(level):02}",label,"sweep",level,fields(level,branch),
                    branch=branch,cycle="main-cycle")
        add("snapshot-zero","Descending zero-field observation","snapshot",0,fields(0,"descending"),
            branch="descending",cycle="main-cycle")
        far_field=53*spot(25,30,9,9)-56*spot(54,34,9,8)
        add("snapshot-range","Indicator plateau and detector clip","snapshot",0,far_field)
        add("blank-end","Late independent zero-field blank","blank",0,.06+.05*np.cos(COL/12))
    if scene.focus in {"repeat","changed"}:
        extra=.10 if scene.focus=="repeat" else .10+1.80*spot(24,31,6,6)
        add("arrival-zero","Independently observed descending zero","return",0,
            fields(0,"descending")+extra,branch="descending",cycle="repeat-cycle")
    if scene.focus=="height":
        for height in (5,17,38):
            arm=(21*np.cos(2*np.pi*COL/32)*np.exp(-2*np.pi*height/(32*PITCH*1000))
                 +8*np.cos(2*np.pi*COL/8)*np.exp(-2*np.pi*height/(8*PITCH*1000))
                 +3*np.sin(2*np.pi*ROW/64))
            add(f"height-{height:02}",f"Original sensor plane at {height} µm","height",0,arm,
                cycle="distance-series",height=height)
    if scene.focus=="modulation":
        origin=80.
        for group,strength in (("weak",1.1),("strong",3.6)):
            for index in range(14):
                instant=origin+index/14
                phase=2*np.pi*index/14
                response=(4*spot(23,34,13,11)-.7+strength*(.085+.22*spot(23,34,16,11))*np.cos(phase-.33)
                          +(.24 if group=="strong" else .0)*spot(60,34,12,12)*np.cos(3*phase+.09))
                add(f"ac-{group}-{index:02}",f"Timed {group} drive {index+1:02}","modulation",
                    strength*np.cos(phase),response,cycle=f"ac-{group}",physical_time=instant)
            origin+=4
    if scene.focus=="domains":
        for index in range(4):
            shift=index if index<3 else 0
            left=((COL-(24+shift*4))/15)**2+((ROW-31)/14)**2<=1
            right=((COL-(65-shift*4))/15)**2+((ROW-32)/14)**2<=1
            neck=(COL>32)&(COL<52)&(ROW>27)&(ROW<38)&(index==2)
            separate=((COL-47)/8)**2+((ROW-11)/6)**2<=1 if index==3 else False
            local=np.where(left|right|neck|separate,12,-5)
            add(f"domain-{index}","Polarity workshop state "+str(index+1),"snapshot",
                float(index)*.5,local,cycle="native-activity")
    return controls,events


@lru_cache(maxsize=6)
def capture_bytes(revision):
    choice=next((row for row in SCENES if row.revision==revision),None)
    if choice is None:
        raise ValueError("Unknown teaching study.")
    images,events=observation_set(choice)
    data={
        "title":choice.label,"specimen_id":"garnet-a","revision":choice.revision,
        "source_kind":"synthetic","source":"Software-generated Faraday analyzer originals with independent masks.",
        "width":SHAPE[1],"height":SHAPE[0],"spacing_mm":PITCH,"origin_mm":ORIGIN,
        "code_min":0,"code_max":65535,"sensor_id":"indicator-a","grid_id":"garnet-a-plane",
        "optical_pairs":events,
    }
    return build_capture(data,images)
