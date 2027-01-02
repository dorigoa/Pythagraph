"""Pure slider arithmetic (phase 13c): no widget, no Qt.

Both panels use these functions so the handle position, the step rounding
and the printed decimals are the same everywhere:

- the handle lives on an integer track of ``divisions`` steps, linear
  between ``spec.min`` and ``spec.max``;
- a step makes the track finer (``travel / step`` divisions), which is how
  values are rounded to the step: the track simply cannot land between
  two steps;
- ``suggest_decimals`` picks how many decimals the limits and the value
  show, so the text never lies about the precision.
"""

from __future__ import annotations

import math

from .document import SliderSpec

#: Track of a slider without a step (matches the old QSlider range).
FREE_DIVISIONS = 1000
#: The track never grows beyond this many divisions.
MAX_DIVISIONS = 100_000


def travel(spec: SliderSpec) -> float:
    """Width of the slider travel, never zero."""
    return max(spec.max - spec.min, 1e-12)


def divisions(spec: SliderSpec) -> int:
    """Number of track steps: the step size, or :data:`FREE_DIVISIONS`."""
    if spec.step and spec.step > 0.0:
        return max(1, min(MAX_DIVISIONS, int(round(travel(spec) / spec.step))))
    return FREE_DIVISIONS


def suggest_decimals(run: float, step: float | None) -> int:
    """Digits meaningful for the slider travel."""
    unit = step if step and step > 0.0 else run / 1000.0
    if unit <= 0.0 or not math.isfinite(unit):
        return 4
    return max(0, min(10, int(math.ceil(-math.log10(unit)))))


def value_to_pos(value: float, spec: SliderSpec, track: int) -> int:
    """Handle position (0..``track``) of a world value, clamped."""
    frac = (value - spec.min) / travel(spec)
    return int(round(min(max(frac, 0.0), 1.0) * track))


def pos_to_value(pos: int, spec: SliderSpec, track: int) -> float:
    """World value of a handle position (the step rounding is built in:
    the track only lands on multiples of ``travel / track``)."""
    maximum = max(track, 1)
    return spec.min + pos / maximum * travel(spec)


def fmt(value: float, decimals: int) -> str:
    """Short text of a slider number: at most ``decimals`` places."""
    if abs(value) >= 1e6 or (value != 0.0 and abs(value) < 1e-6):
        return f"{value:.4g}"
    text = f"{value:.{decimals}f}"
    if "." in text:  # without decimals the zeros are digits: 10 is not 1
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def parse_number(text: str) -> tuple[float, bool]:
    """A number typed by the user: the decimal comma is accepted."""
    try:
        return float(text.replace(",", ".")), True
    except ValueError:
        return 0.0, False


def edit_limits(
    spec: SliderSpec, field: str, text: str, decimals: int
) -> tuple[bool, str]:
    """Apply an edited limits field to ``spec`` (the document object).

    ``field`` is ``"min"``, ``"max"`` or ``"step"``.  Returns
    ``(accepted, echo)``: *echo* is the text the widget must show again
    (the canonical value, or the restored one when the input was wrong).
    A step may be empty (no step); min and max must keep ``min < max``."""
    value, ok = parse_number(text)
    if field == "step":
        if text.strip() == "":
            spec.step = None
            return True, ""
        if ok and value > 0.0:
            spec.step = value
            return True, fmt(value, decimals)
        return False, "" if spec.step is None else fmt(spec.step, decimals)
    # min and max keep the old behaviour: a wrong number is ignored and
    # the canonical value comes back, but the limits were still "edited"
    # (the text panel emits the signal either way).
    if field == "min":
        if ok and value < spec.max:
            spec.min = value
        return True, fmt(spec.min, decimals)
    if field == "max":
        if ok and value > spec.min:
            spec.max = value
        return True, fmt(spec.max, decimals)
    raise ValueError(f"unknown slider field: {field}")