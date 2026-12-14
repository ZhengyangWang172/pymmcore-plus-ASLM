"""
This module is responsible for reading, inspecting, validating, and
saving calibration waveform files.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .waveform import DEFAULT_MAX_ABS_VOLTAGE, validate_waveform

PathLike: TypeAlias = str | os.PathLike[str]


class CalibrationFileError(ValueError):
    pass


class CalibrationFileValidationError(CalibrationFileError):
    pass


@dataclass(frozen=True, slots=True)
class CalibrationFileInfo:
    path: Path
    num_samples: int
    duration_s: float
    derived_fps: float
    min_voltage: float | None
    max_voltage: float | None
    valid: bool
    validation_errors: tuple[str, ...]

    def require_valid(self) -> None:
        if not self.valid:
            raise CalibrationFileValidationError("; ".join(self.validation_errors))


def _read_numeric_text_file(path: Path) -> NDArray[np.float64]:
    try:
        return np.asarray(np.loadtxt(path, dtype=np.float64), dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise CalibrationFileError(str(exc)) from exc


def load_calibration_file(
    path: PathLike,
    *,
    expected_samples: int | None = None,
    max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
) -> NDArray[np.float64]:
    waveform = _read_numeric_text_file(Path(path))
    result = validate_waveform(
        waveform,
        expected_samples=expected_samples,
        max_abs_voltage=max_abs_voltage,
    )
    if not result.valid:
        raise CalibrationFileValidationError("; ".join(result.errors))
    return waveform


def inspect_calibration_file(
    path: PathLike,
    *,
    sample_rate_hz: float,
    expected_samples: int | None = None,
    max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
) -> CalibrationFileInfo:
    file_path = Path(path)
    waveform = _read_numeric_text_file(file_path)
    result = validate_waveform(
        waveform,
        expected_samples=expected_samples,
        max_abs_voltage=max_abs_voltage,
    )
    duration_s = result.num_samples / sample_rate_hz if result.num_samples else 0.0
    derived_fps = sample_rate_hz / result.num_samples if result.num_samples else float("nan")

    return CalibrationFileInfo(
        path=file_path,
        num_samples=result.num_samples,
        duration_s=float(duration_s),
        derived_fps=float(derived_fps),
        min_voltage=result.min_voltage,
        max_voltage=result.max_voltage,
        valid=result.valid,
        validation_errors=result.errors,
    )


def save_calibration_file(
    path: PathLike,
    waveform: NDArray[np.float64],
    *,
    expected_samples: int | None = None,
    max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
    overwrite: bool = False,
    fmt: str = "%.18e",
) -> Path:
    file_path = Path(path)
    arr = np.asarray(waveform, dtype=np.float64)
    result = validate_waveform(
        arr,
        expected_samples=expected_samples,
        max_abs_voltage=max_abs_voltage,
    )
    if not result.valid:
        raise CalibrationFileValidationError("; ".join(result.errors))
    if file_path.exists() and not overwrite:
        raise CalibrationFileError(f"File already exists: {file_path}")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{file_path.name}.",
            suffix=".tmp",
            dir=file_path.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            np.savetxt(temp_file, arr, fmt=fmt)
        os.replace(temp_path, file_path)
        temp_path = None
    except (OSError, ValueError, TypeError) as exc:
        raise CalibrationFileError(str(exc)) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return file_path
