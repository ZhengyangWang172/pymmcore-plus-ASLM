from __future__ import annotations

from pathlib import Path

from .calibration_io import save_calibration_file
from .config import DEFAULT_WAVEFORM_CONFIG
from .waveform import generate_cubic_calibration_waveform


def create_calibration_file(
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    *,
    fps: float,
    sample_rate_hz: float,
    output_path: str | Path,
    overwrite: bool = False,
) -> Path:
    """Generate and save a calibration waveform from cubic coefficients."""
    waveform = generate_cubic_calibration_waveform(
        coefficients=(p0, p1, p2, p3),
        fps=fps,
        sample_rate_hz=sample_rate_hz,
        flyback_ms=DEFAULT_WAVEFORM_CONFIG.flyback_ms,
        polynomial_domain=DEFAULT_WAVEFORM_CONFIG.polynomial_domain,
        max_abs_voltage=DEFAULT_WAVEFORM_CONFIG.max_abs_voltage,
    )
    return save_calibration_file(
        output_path,
        waveform,
        max_abs_voltage=DEFAULT_WAVEFORM_CONFIG.max_abs_voltage,
        overwrite=overwrite,
    )
