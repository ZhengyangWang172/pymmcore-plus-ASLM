"""
Overall, it's an attempt to translate calibration module from labview to python.
The output is ordinary NumPy arrays that can be tested offline.

The requested frame period already includes the flyback interval:

    frame period = forward scan + flyback

For example, at 10 kHz with a 24 ms flyback:
    1 fps -> 10000 total samples = 9760 scan + 240 flyback
    5 fps ->  2000 total samples = 1760 scan + 240 flyback

---------------------
The forward scan is traditionally a cubic polynomial:
    V(x) = ax^3 + bx^2 + cx + d
evaluated over an explicit ``polynomial_domain``.

The default software voltage limit is 0.985 V.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_FLYBACK_MS = 24.0
DEFAULT_MAX_ABS_VOLTAGE = 0.985


class WaveformError(ValueError):
    pass


class WaveformValidationError(WaveformError):
    pass


@dataclass(frozen=True, slots=True)
class CalibrationTiming:
    sample_rate_hz: float
    fps: float
    flyback_ms: float
    total_samples: int
    scan_samples: int
    flyback_samples: int

    @property
    def frame_period_s(self) -> float:
        return self.total_samples / self.sample_rate_hz

    @property
    def scan_duration_s(self) -> float:
        return self.scan_samples / self.sample_rate_hz

    @property
    def flyback_duration_s(self) -> float:
        return self.flyback_samples / self.sample_rate_hz

    @property
    def derived_fps(self) -> float:
        return self.sample_rate_hz / self.total_samples


@dataclass(frozen=True, slots=True)
class WaveformValidationResult:
    valid: bool
    errors: tuple[str, ...]
    num_samples: int
    min_voltage: float | None
    max_voltage: float | None

    def require_valid(self) -> None:
        if not self.valid:
            raise WaveformValidationError("; ".join(self.errors))


def calculate_calibration_timing(
    fps: float,
    sample_rate_hz: float,
    flyback_ms: float = DEFAULT_FLYBACK_MS,
) -> CalibrationTiming:
    fps = float(fps)
    sample_rate_hz = float(sample_rate_hz)
    flyback_ms = float(flyback_ms)

    if fps <= 0 or sample_rate_hz <= 0 or flyback_ms < 0:
        raise WaveformError("Invalid calibration timing parameters.")

    total_samples = int(round(sample_rate_hz / fps))
    flyback_samples = int(round(sample_rate_hz * flyback_ms / 1000.0))
    scan_samples = total_samples - flyback_samples

    if total_samples < 1 or scan_samples < 1:
        raise WaveformError("Frame period is too short for the requested flyback.")
    if flyback_ms > 0 and flyback_samples < 1:
        raise WaveformError("Flyback duration rounds to zero samples.")

    return CalibrationTiming(
        sample_rate_hz=sample_rate_hz,
        fps=fps,
        flyback_ms=flyback_ms,
        total_samples=total_samples,
        scan_samples=scan_samples,
        flyback_samples=flyback_samples,
    )


def generate_linear_flyback(
    start_voltage: float,
    end_voltage: float,
    num_samples: int,
) -> NDArray[np.float64]:

    #    Generate a linear flyback by wave stitching.

    if num_samples <= 0:
        return np.empty(0, dtype=np.float64)
    return np.linspace(
        start_voltage,
        end_voltage,
        int(num_samples) + 1,
        endpoint=True,
        dtype=np.float64,
    )[1:]


def generate_cubic_calibration_waveform(
    coefficients: Sequence[float],
    fps: float,
    sample_rate_hz: float,
    flyback_ms: float = DEFAULT_FLYBACK_MS,
    polynomial_domain: tuple[float, float] = (0.0, 1.0),
    *,
    validate: bool = True,
    max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
) -> NDArray[np.float64]:
    coeffs = np.asarray(coefficients, dtype=np.float64)
    if coeffs.shape != (4,) or not np.all(np.isfinite(coeffs)):
        raise WaveformError("Cubic coefficients must contain four finite values.")

    domain_start, domain_end = polynomial_domain
    if domain_end <= domain_start:
        raise WaveformError("polynomial_domain must be increasing.")

    timing = calculate_calibration_timing(
        fps=fps,
        sample_rate_hz=sample_rate_hz,
        flyback_ms=flyback_ms,
    )

    x = np.linspace(
        domain_start,
        domain_end,
        timing.scan_samples,
        endpoint=False,
        dtype=np.float64,
    )

    p0, p1, p2, p3 = coeffs
    forward = ((p3 * x + p2) * x + p1) * x + p0

    flyback = generate_linear_flyback(
        float(forward[-1]),
        float(forward[0]),
        timing.flyback_samples,
    )
    waveform = np.concatenate((forward, flyback))

    if validate:
        validate_waveform(
            waveform,
            expected_samples=timing.total_samples,
            max_abs_voltage=max_abs_voltage,
        ).require_valid()

    return waveform


def generate_sawtooth(
    amplitude: float,
    offset: float,
    frequency_hz: float,
    sample_rate_hz: float,
    duration_s: float = 1.0,
    phase_deg: float = 180.0,
    *,
    validate: bool = True,
    max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
) -> NDArray[np.float64]:
    amplitude = float(amplitude)
    frequency_hz = float(frequency_hz)
    sample_rate_hz = float(sample_rate_hz)
    duration_s = float(duration_s)

    if amplitude < 0 or frequency_hz <= 0 or sample_rate_hz <= 0 or duration_s <= 0:
        raise WaveformError("Invalid sawtooth parameters.")

    num_samples = int(round(sample_rate_hz * duration_s))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate_hz
    cycle_position = np.mod(frequency_hz * t + phase_deg / 360.0, 1.0)
    waveform = float(offset) + amplitude * (2.0 * cycle_position - 1.0)

    if validate:
        validate_waveform(
            waveform,
            expected_samples=num_samples,
            max_abs_voltage=max_abs_voltage,
        ).require_valid()

    return waveform


def validate_waveform(
    waveform: ArrayLike,
    *,
    expected_samples: int | None = None,
    max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
) -> WaveformValidationResult:
    arr = np.asarray(waveform, dtype=np.float64)
    errors: list[str] = []

    if arr.ndim != 1:
        errors.append(f"waveform must be 1D; got shape {arr.shape}.")

    num_samples = int(arr.size)
    if num_samples == 0:
        errors.append("waveform must not be empty.")
    if expected_samples is not None and num_samples != int(expected_samples):
        errors.append(
            f"waveform has {num_samples} samples; expected {int(expected_samples)}."
        )

    finite = np.isfinite(arr)
    if not np.all(finite):
        errors.append("waveform contains NaN or Inf values.")

    finite_values = arr[finite]
    if finite_values.size:
        min_voltage = float(np.min(finite_values))
        max_voltage = float(np.max(finite_values))
        if max(abs(min_voltage), abs(max_voltage)) > max_abs_voltage:
            errors.append(
                f"waveform exceeds the absolute voltage limit of {max_abs_voltage:g} V."
            )
    else:
        min_voltage = None
        max_voltage = None

    return WaveformValidationResult(
        valid=not errors,
        errors=tuple(errors),
        num_samples=num_samples,
        min_voltage=min_voltage,
        max_voltage=max_voltage,
    )
