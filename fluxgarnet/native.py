"""The native 16-bit image and independently encoded support-mask format."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from types import MappingProxyType
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo
from zlib import error as ZipDataError

import numpy as np
from PIL import Image, UnidentifiedImageError

VERSION = "fluxgarnet-capture/1"
MAX_ZIP = 28 * 1024**2
MAX_EXPANDED = 44 * 1024**2
MAX_EXPOSURES = 128
MAX_PIXELS = 80_000
RAW_MODES = frozenset({"I", "I;16", "I;16B", "I;16L"})
ROLES = frozenset({"dark", "open", "analyzer", "registration", "transmission"})
PURPOSES = ("reference", "sweep", "snapshot", "return", "height", "modulation", "blank")
BRANCHES = ("ascending", "descending", "none")
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def boolean_value(value, label):
    if type(value) is not bool:
        raise InputError(f"{label} must be true or false.")
    return value


def digest(data):
    return sha256(data).hexdigest()


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def _read_image(data, *, mask, shape, label):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise InputError(f"{label} must contain PNG bytes.")
    # IHDR records native precision even when Pillow decodes as a generic I image.
    if len(data) < 29 or data[12:16] != b"IHDR":
        raise InputError(f"{label} has an invalid PNG header.")
    expected_bit_depth = 8 if mask else 16
    if data[24] != expected_bit_depth or data[25] != 0:
        variant = "8-bit grayscale" if mask else "16-bit grayscale"
        raise InputError(f"{label} must use {variant}, without an alpha channel.")
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.size != (shape[1], shape[0]):
                raise InputError(f"{label} dimensions disagree with the declared grid.")
            if (mask and image.mode != "L") or (not mask and image.mode not in RAW_MODES):
                raise InputError(f"{label} has an incompatible grayscale encoding.")
            array = np.asarray(image).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise InputError(f"{label} could not be decoded.") from exc
    if mask:
        if np.any((array != 0) & (array != 255)):
            raise InputError(f"{label} must contain only 0 and 255.")
        result = array != 0
    else:
        result = array.astype(np.uint16, copy=False)
    result.flags.writeable = False
    return result


def png_native(array):
    buffer = BytesIO()
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    image = Image.fromarray(array)
    image.save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


@dataclass(frozen=True)
class FrameSpec:
    id: str
    role: str
    label: str
    analyzer_deg: float | None
    raw_hash: str
    support_hash: str

    @classmethod
    def parse(cls, data):
        row = object_value(data, "Frame metadata")
        identity = key_value(row.get("id"), "Frame ID")
        role = string_value(row.get("role"), "Frame role")
        if role not in ROLES:
            raise InputError(f"{identity} has an unsupported frame role.")
        label = string_value(row.get("label"), "Frame name")
        angle = None
        if role == "analyzer":
            angle = float_value(row.get("analyzer_deg"), "Analyzer offset, degrees", -45, 45)
            if abs(abs(angle)-45) > .04:
                raise InputError("Supply matched analyzer ports at −45° and +45°.")
        raw_hash = string_value(row.get("raw_sha256"), "Original frame digest", 64)
        support_hash = string_value(row.get("support_sha256"), "Original mask digest", 64)
        if any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in (raw_hash, support_hash)):
            raise InputError(f"{identity} has an invalid SHA-256 digest.")
        return cls(identity, role, label, angle, raw_hash, support_hash)

    @property
    def raw_path(self):
        return f"frames/{self.id}.png"

    @property
    def support_path(self):
        return f"masks/{self.id}.png"

    def public(self):
        return {"id": self.id, "role": self.role, "label": self.label,
                "analyzer_deg": self.analyzer_deg, "raw_sha256": self.raw_hash,
                "support_sha256": self.support_hash}


@dataclass(frozen=True)
class Frame:
    spec: FrameSpec
    raw: np.ndarray
    present: np.ndarray
    raw_png: bytes
    support_png: bytes

    def observation(self, col, row):
        present = bool(self.present[row, col])
        return {"column": col, "row": row, "present": present,
                "adu": int(self.raw[row, col]) if present else None,
                "frame_id": self.spec.id}


@dataclass(frozen=True)
class ExposurePair:
    """Two physical analyzer originals of one declared condition."""

    id: str
    label: str
    purpose: str
    plus: str
    minus: str
    external_mT: float
    known_mT: float | None
    held_out: bool
    branch: str
    cycle: str | None
    second: float
    height_um: float | None

    @classmethod
    def read(cls, row, frames):
        data = object_value(row, "Optical pair")
        name = key_value(data.get("id"), "Event identifier")
        plus = key_value(data.get("plus"), "Positive analyzer original")
        minus = key_value(data.get("minus"), "Negative analyzer original")
        if plus not in frames or minus not in frames:
            raise InputError(f"Event {name} references an analyzer original outside this archive.")
        a,b = frames[plus].spec,frames[minus].spec
        if a.role != "analyzer" or b.role != "analyzer" or a.analyzer_deg <= 0 or b.analyzer_deg >= 0:
            raise InputError(f"Event {name} needs a true +45° original and a true −45° original.")
        purpose=data.get("purpose")
        if purpose not in PURPOSES:
            raise InputError(f"Choose a supported acquisition purpose for {name}.")
        branch=data.get("branch", "none")
        cycle=data.get("cycle")
        if branch not in BRANCHES or (purpose=="sweep" and (branch=="none" or cycle is None)):
            raise InputError(f"Record the real sweep branch and cycle for {name}.")
        if purpose!="sweep" and branch!="none" and cycle is None:
            raise InputError(f"Branch-sensitive event {name} needs a physical cycle identity.")
        if cycle is not None:
            cycle=key_value(cycle, "Optical field cycle")
        known = data.get("known_mT")
        held = boolean_value(data.get("held_out",False), "Independent field witness")
        if (known is None) != (purpose != "reference") or (held and purpose != "reference"):
            raise InputError("Traceable known Bz and held-out flags belong only to reference pairs.")
        height = data.get("height_um")
        return cls(
            name, string_value(data.get("label"),"Pair label",110), purpose,plus,minus,
            float_value(data.get("external_mT"),"Applied magnetic field μ₀H, mT",-2000,2000),
            float_value(known,"Known perpendicular induction, mT",-2000,2000) if known is not None else None,
            held, branch, cycle,
            float_value(data.get("second"),"Acquisition clock, seconds",0,1e8),
            float_value(height,"Sample-to-indicator stand-off, µm",0,3000) if height is not None else None,
        )

    def public(self):
        return {
            "id":self.id,"label":self.label,"purpose":self.purpose,"plus":self.plus,"minus":self.minus,
            "external_mT":self.external_mT,"known_mT":self.known_mT,"held_out":self.held_out,"branch":self.branch,
            "cycle":self.cycle,"second":self.second,"height_um":self.height_um,
        }


def read_pairs(header, frames):
    rows=header.get("optical_pairs")
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_EXPOSURES//2:
        raise InputError("Record a nonempty list of physical optical pairs.")
    groups={}
    originals=set()
    timing=set()
    for row in rows:
        item=ExposurePair.read(row,frames)
        if item.id in groups or originals.intersection((item.plus,item.minus)) or item.second in timing:
            raise InputError("Each pair, capture clock entry and analyzer original must be unique.")
        groups[item.id]=item
        originals.update((item.plus,item.minus))
        timing.add(item.second)
    attached={key for key,frame in frames.items() if frame.spec.role=="analyzer"}
    if originals!=attached:
        raise InputError("Every analyzer original must belong to exactly one physical observation.")
    return MappingProxyType(groups)


@dataclass(frozen=True)
class Capture:
    title: str
    specimen_id: str
    source: str
    revision: str
    shape: tuple[int, int]
    spacing_mm: float
    origin_mm: tuple[float, float]
    code_min: int
    code_max: int
    grid_id: str
    sensor_id: str
    pairs: MappingProxyType
    exposures: MappingProxyType
    input_hash: str
    source_label: str

    def frame(self, identity, roles=None):
        identity = key_value(identity, "Frame ID")
        frame = self.exposures.get(identity)
        if frame is None:
            raise InputError(f"The capture has no original named {identity}.")
        if roles is not None and frame.spec.role not in roles:
            allowed = ", ".join(sorted(roles))
            raise InputError(f"{identity} cannot be used here. Choose a {allowed} frame.")
        return frame

    def role(self, role):
        return tuple(frame for frame in self.exposures.values() if frame.spec.role == role)

    def public(self):
        return {
            "title": self.title, "specimen_id": self.specimen_id, "revision": self.revision,
            "input_sha256": self.input_hash, "source": self.source, "source_label": self.source_label,
            "width": self.shape[1], "height": self.shape[0], "spacing_mm": self.spacing_mm,
            "origin_mm": list(self.origin_mm), "code_min": self.code_min,
            "code_max": self.code_max, "grid_id": self.grid_id, "sensor_id": self.sensor_id,
            "optical_pairs":[row.public() for row in sorted(self.pairs.values(),key=lambda row:row.second)],
            "frames": [frame.spec.public() | {
                "present": int(frame.present.sum()),
                "holes": int(frame.present.size - frame.present.sum()),
            } for frame in self.exposures.values()],
        }

    def pair(self, identity, purposes=None):
        identity=key_value(identity, "Optical pair")
        row=self.pairs.get(identity)
        if row is None or purposes is not None and row.purpose not in purposes:
            raise InputError(f"Choose an acquired optical pair in this study. {identity!r} is unavailable.")
        return row

    def compatible_grid(self, other):
        return (self.shape == other.shape and self.spacing_mm == other.spacing_mm
                and self.origin_mm == other.origin_mm and self.grid_id == other.grid_id)


def _frame_from_package(archive, spec, shape):
    raw_bytes = archive.read(spec.raw_path)
    mask_bytes = archive.read(spec.support_path)
    if digest(raw_bytes) != spec.raw_hash:
        raise InputError(f"Original bytes do not match the recorded hash for {spec.id}.")
    if digest(mask_bytes) != spec.support_hash:
        raise InputError(f"The independent mask bytes do not match the recorded hash for {spec.id}.")
    raw = _read_image(raw_bytes, mask=False, shape=shape, label=f"Original {spec.id}")
    mask = _read_image(mask_bytes, mask=True, shape=shape, label=f"Support for {spec.id}")
    return Frame(spec, raw, mask, raw_bytes, mask_bytes)


def _safe_members(archive):
    infos = archive.infolist()
    if len(infos) > 2 * MAX_EXPOSURES + 1:
        raise InputError("The archive contains too many records.")
    if sum(member.file_size for member in infos) > MAX_EXPANDED:
        raise InputError("Uncompressed capture exceeds the size limit.")
    names = {member.filename for member in infos}
    if len(names) != len(infos) or any(member.is_dir() for member in infos):
        raise InputError("The archive contains duplicate files or directory entries.")
    if "manifest.json" not in names or archive.getinfo("manifest.json").file_size > 96_000:
        raise InputError("A capture needs a concise manifest.json.")
    if any(member.flag_bits & 0x1 for member in infos):
        raise InputError("Encrypted entries are unsupported.")
    return names


def _parse_manifest(archive, names, source_bytes):
    header = object_value(read_json(archive.read("manifest.json")), "Capture manifest")
    if header.get("version") != VERSION:
        raise InputError(f"Unknown capture version. Expected {VERSION}.")
    width = int_value(header.get("width"), "Image width", 8, 384)
    height = int_value(header.get("height"), "Image height", 8, 384)
    if width * height > MAX_PIXELS:
        raise InputError("The teaching workbench accepts up to 80,000 pixels per original.")
    pitch = float_value(header.get("spacing_mm"), "Pixel spacing in millimeters", .001, 100)
    origin = header.get("origin_mm")
    if not isinstance(origin, list) or len(origin) != 2:
        raise InputError("Origin needs exactly two millimeter coordinates.")
    origin = tuple(float_value(value, "Origin coordinate", -2000, 2000) for value in origin)
    code_min = int_value(header.get("code_min"), "Minimum recorded code", 0, 65528)
    code_max = int_value(header.get("code_max"), "Maximum recorded code", code_min + 6, 65535)
    title = string_value(header.get("title"), "Capture title", 110)
    specimen = key_value(header.get("specimen_id"), "Specimen identity")
    revision = key_value(header.get("revision"), "Acquisition revision")
    grid = key_value(header.get("grid_id"), "Native detector grid identity")
    sensor = key_value(header.get("sensor_id"),"Indicator film identity")
    source = string_value(header.get("source"),"Acquisition source",220)
    kind=header.get("source_kind")
    if kind not in {"synthetic","recorded"}:
        raise InputError("Declare the source as synthetic or recorded.")
    rows = header.get("frames")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_EXPOSURES:
        raise InputError(f"Declare between 1 and {MAX_EXPOSURES} frames.")
    specs = [FrameSpec.parse(row) for row in rows]
    if len({spec.id for spec in specs}) != len(specs):
        raise InputError("Frame IDs must be unique within a capture.")
    if not {"dark", "open"}.issubset({spec.role for spec in specs}):
        raise InputError("The capture needs independent dark and open-reference images.")
    expected = {"manifest.json"} | {path for spec in specs for path in (spec.raw_path, spec.support_path)}
    if names != expected:
        raise InputError("The archive must contain exactly the raw and mask files identified in the manifest.")
    shape = (height, width)
    frames = {}
    for spec in specs:
        frame = _frame_from_package(archive, spec, shape)
        if np.any((frame.raw[frame.present] < code_min) | (frame.raw[frame.present] > code_max)):
            raise InputError(f"An observed code in {spec.id} is outside the native ADC interval.")
        frames[spec.id] = frame
    return Capture(title,specimen,source,revision,shape,pitch,origin,code_min,code_max,grid,sensor,read_pairs(header,frames),
                   MappingProxyType(frames),digest(source_bytes),"SYNTHETIC DATA" if kind=="synthetic" else "RECORDED ORIGINALS")


def parse_capture(data):
    if not data or len(data) > MAX_ZIP:
        raise InputError("Choose a capture ZIP of at most 28 MiB.")
    try:
        with ZipFile(BytesIO(data), mode="r") as archive:
            return _parse_manifest(archive, _safe_members(archive), data)
    except (BadZipFile, RuntimeError, EOFError, OSError, NotImplementedError, ZipDataError) as exc:
        raise InputError("The capture ZIP could not be read.") from exc


def build_capture(header, frames):
    """Encode sensor and cover separately, then hash both streams into the synthetic manifest."""
    members = {}
    descriptions = []
    for frame, original, valid in frames:
        identity = frame["id"]
        native_bytes = png_native(original)
        mask_bytes = png_native(valid)
        members[f"frames/{identity}.png"] = native_bytes
        members[f"masks/{identity}.png"] = mask_bytes
        spec = FrameSpec.parse(frame | {"raw_sha256":digest(native_bytes),"support_sha256":digest(mask_bytes)})
        descriptions.append({key:value for key,value in spec.public().items() if value is not None})
    members["manifest.json"] = compact_json(header | {"version": VERSION, "frames": descriptions})
    return zip_bytes(members)
