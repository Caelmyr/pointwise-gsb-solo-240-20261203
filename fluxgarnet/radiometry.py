"""Dark/empty-cell radiometry in native ADU before polarized imaging."""

from dataclasses import dataclass

import numpy as np

from .layers import Reason, finite_stats, mark
from .native import InputError, float_value


@dataclass(frozen=True)
class Reference:
    level: np.ndarray
    independent_count: np.ndarray
    frames: tuple[str, ...]

    @property
    def support(self):
        return self.independent_count > 0


@dataclass(frozen=True)
class Radiometry:
    capture: object
    dark: Reference
    open: Reference
    span: np.ndarray
    base_flags: np.ndarray
    minimum_open_span: float
    adc_guard: int

    def normalized(self, frame):
        raw = frame.raw.astype(np.float64)
        shape_flags = self.base_flags.copy()
        mark(shape_flags, ~frame.present, Reason.MISSING_FRAME)
        at_floor = raw <= self.capture.code_min + self.adc_guard
        at_ceiling = raw >= self.capture.code_max - self.adc_guard
        mark(shape_flags, frame.present & at_floor, Reason.CODE_AT_FLOOR)
        mark(shape_flags, frame.present & at_ceiling, Reason.CODE_AT_CEILING)
        normalized = np.zeros(raw.shape, dtype=np.float64)
        ok = shape_flags == 0
        np.divide(raw - self.dark.level, self.span, out=normalized, where=ok)
        return normalized, shape_flags

    def report(self):
        return {"dark_frame_ids": list(self.dark.frames), "open_frame_ids": list(self.open.frames),
                "fully_referenced_pixels": int(np.count_nonzero(self.base_flags == 0)),
                "span_adu": finite_stats(self.span[self.base_flags == 0]),
                "minimum_span_adu": self.minimum_open_span, "adc_guard_adu": self.adc_guard,
                "method":"Per-pixel median of supported independent originals in native detector code."}


def _reference(frames, floor, ceiling, lower_exempt=False):
    values = np.stack([frame.raw for frame in frames]).astype(np.float64)
    supports = np.stack([frame.present for frame in frames])
    admissible = values < ceiling
    if not lower_exempt:
        admissible &= values > floor
    supports &= admissible
    count = supports.sum(axis=0, dtype=np.int16)
    values[~supports] = np.inf
    ranked = np.sort(values, axis=0)
    lo_index = np.maximum(count - 1, 0) // 2
    hi_index = count // 2
    lower = np.take_along_axis(ranked, lo_index[None, ...], axis=0)[0]
    upper = np.take_along_axis(ranked, hi_index[None, ...], axis=0)[0]
    median = np.zeros(count.shape, dtype=np.float64)
    good = count > 0
    median[good] = .5 * (lower[good] + upper[good])
    return Reference(median, count, tuple(frame.spec.id for frame in frames))


def build_radiometry(capture, minimum_open_span=96, adc_guard=3):
    minimum_open_span = float_value(minimum_open_span, "Minimum empty-cell signal span", 2, 40000)
    if type(adc_guard) is not int or not 0 <= adc_guard <= 40:
        raise InputError("ADC guard needs an integer from 0 to 40 ADU.")
    if 2*adc_guard + 4 >= capture.code_max - capture.code_min:
        raise InputError("The ADC guard leaves no usable native code interval.")
    dark = _reference(capture.role("dark"), capture.code_min, capture.code_max-adc_guard,
                      lower_exempt=True)
    opened = _reference(capture.role("open"), capture.code_min+adc_guard, capture.code_max-adc_guard)
    span = opened.level - dark.level
    flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(flags, ~dark.support, Reason.MISSING_DARK)
    mark(flags, ~opened.support, Reason.MISSING_OPEN)
    mark(flags, dark.support & opened.support & (span < minimum_open_span), Reason.LOW_OPEN_SIGNAL)
    return Radiometry(capture, dark, opened, span, flags, minimum_open_span, adc_guard)
