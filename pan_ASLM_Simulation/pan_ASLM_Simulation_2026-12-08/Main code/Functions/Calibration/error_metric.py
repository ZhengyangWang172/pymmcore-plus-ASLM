'''
Error function of the automatic voice coil calibration.

One camera image of the calibration scan line (spherical lens instead of the cylindrical lens, rolling shutter on)
becomes one number, the objective error. A small error means a thin line over the whole FOV,
which means the focus follows the rolling shutter.

The steps are:
    1. Average every bin_rows rows along the scan line (the LabVIEW decimation, x16 -> 200 bins for 3200 rows).
       Across the line the full camera resolution is kept.
    2. Find the line from the column projection of the whole binned image. The line may be left or right of
       the image center, and the brightest pixels are clipped first, so a hot pixel cannot move the window.
    3. Fit a Gaussian to the profile of every bin and calculate the FWHM.
    4. Bins without a measurable line (failed fit or SNR below min_snr) get the largest FWHM the window can show,
       because a line that cannot be seen is far out of focus.
    5. A median filter along the line removes single outliers (hot pixels, one bad fit) and keeps real broadening,
       which always covers many bins.
    6. The objective is the RMS of the filtered FWHM. RMS punishes a broad section of the FOV harder than the mean.

The other results (FWHM statistics, centerline, SNR and R^2) are diagnostics.

NB:
The median filter removes structures shorter than about median_filter_size * bin_rows rows (80 rows by default).
This is fine for the cubic calibration, where the synchronization error changes slowly over the FOV.
Check it again before this metric is used for an advanced (damped oscillation) calibration.

This descriptive text is last edited 12-02-2026.
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

FWHM_FROM_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
DEFAULT_FAILURE_PENALTY = 1_000_000.0

# Widest Gaussian the fit may return, as a fraction of the profile width.
# It also sets the FWHM of the bins where no line can be measured.
MAX_SIGMA_FRACTION = 0.35


class ErrorMetricError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CropBounds:
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int


@dataclass(frozen=True, slots=True)
class GaussianFitResult:
    success: bool
    fwhm: float
    sigma: float
    r_squared: float
    snr: float
    center: float


@dataclass(frozen=True, slots=True)
class ErrorMetricResult:
    # The number used by the optimizer
    objective_error: float

    # FWHM statistics over the reliable bins
    rms_fwhm: float
    mean_fwhm: float
    standard_deviation_fwhm: float
    p90_fwhm: float
    cv_fwhm: float
    valid_fraction: float

    # Centerline of the scan line, in image pixels
    mean_center: float
    centerline_slope: float
    centerline_residual_rms: float

    # Fit reliability
    median_snr: float
    p10_snr: float
    peak_snr: float
    median_r_squared: float
    p10_r_squared: float

    # One value per bin of bin_rows rows
    row_positions: NDArray[np.float64]
    fwhm_across_fov: NDArray[np.float64]
    filtered_fwhm_across_fov: NDArray[np.float64]
    center_across_fov: NDArray[np.float64]
    snr_across_fov: NDArray[np.float64]
    r_squared_across_fov: NDArray[np.float64]
    fit_success_mask: NDArray[np.bool_]

    cropped_image: NDArray[np.float64]
    averaged_profile: NDArray[np.float64]
    crop_bounds: CropBounds
    bin_rows: int


def _moving_window_start(signal: NDArray[np.float64], width: int) -> int:
    # Start of the window of `width` samples with the largest sum
    cumulative = np.concatenate(([0.0], np.cumsum(signal, dtype=np.float64)))
    return int(np.argmax(cumulative[width:] - cumulative[:-width]))


def bin_along_scan_line(image: ArrayLike, bin_rows: int = 16) -> NDArray[np.float64]:
    '''
    Average every bin_rows rows of the image into one row (the LabVIEW "Decimate (single shot)" along the line).
    The last bin averages the remaining rows, so every row of the FOV is used.
    '''
    arr = np.asarray(image, dtype=np.float64)
    starts = np.arange(0, arr.shape[0], int(bin_rows))
    counts = np.diff(np.append(starts, arr.shape[0]))
    return np.add.reduceat(arr, starts, axis=0) / counts[:, None]


def locate_full_fov_scan_line(
    image: ArrayLike,
    *,
    profile_width: int = 31,
    background_percentile: float = 10.0,
    projection_clip_percentile: float = 99.5,
) -> tuple[NDArray[np.float64], CropBounds]:
    '''
    Find the scan line across the image and keep every row of the FOV.
    The window is placed where the column projection of the whole image is largest.
    The brightest pixels are clipped before the projection, so a few hot pixels cannot pull the window away.
    '''
    arr = np.asarray(image, dtype=np.float64)
    rows, cols = arr.shape
    width = min(int(profile_width), cols)
    width -= 1 - width % 2      # odd width, so the window has a center pixel

    signal = np.clip(arr - np.percentile(arr, background_percentile), 0.0, None)
    positive = signal[signal > 0.0]
    if positive.size == 0:
        raise ErrorMetricError("No scan-line signal was detected in the FOV.")
    signal = np.minimum(signal, np.percentile(positive, projection_clip_percentile))

    col_start = _moving_window_start(signal.sum(axis=0), width)
    return arr[:, col_start:col_start + width], CropBounds(0, rows, col_start, col_start + width)


def _robust_noise_sigma(profile: NDArray[np.float64]) -> float:
    # Noise from the median absolute deviation of the pixel-to-pixel differences
    diffs = np.diff(profile)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    floor = max(np.finfo(np.float64).eps, 1e-9 * max(1.0, float(np.max(np.abs(profile)))))
    return max(1.4826 * mad / np.sqrt(2.0), floor)


def _initial_gaussian_parameters(profile: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    n = profile.size
    x = np.arange(n, dtype=np.float64)
    edge_count = max(2, n // 5)
    baseline = float(np.median(np.concatenate((profile[:edge_count], profile[-edge_count:]))))
    signal = np.clip(profile - baseline, 0.0, None)
    amplitude = float(np.max(signal))
    weight_sum = float(np.sum(signal))

    if weight_sum > 0.0:
        center = float(np.sum(x * signal) / weight_sum)
        sigma = float(np.sqrt(max(np.sum(((x - center) ** 2) * signal) / weight_sum, 0.25)))
    else:
        center = float(np.argmax(profile))
        sigma = max(0.5, n / 6.0)
        amplitude = float(np.ptp(profile))

    sigma = float(np.clip(sigma, 0.5, max(0.75, n / 2.0)))
    amplitude = max(amplitude, np.finfo(np.float64).eps)
    return np.array([baseline, amplitude, center, sigma]), _robust_noise_sigma(profile)


def _gaussian_model(x: NDArray[np.float64], params: Sequence[float]) -> NDArray[np.float64]:
    baseline, amplitude, center, sigma = params
    return baseline + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def fit_gaussian_profile(
    profile: ArrayLike,
    *,
    min_snr: float = 2.5,
    min_r_squared: float = 0.6,
    min_sigma_px: float = 0.35,
    max_sigma_fraction: float = MAX_SIGMA_FRACTION,
    min_center_margin_px: float = 2.0,
    max_nfev: int = 80,
) -> GaussianFitResult:
    '''
    Fit baseline + amplitude * Gaussian to one line profile (soft_l1 loss, so one hot pixel does not ruin the fit).

    success is True when the fit converged, the peak is positive, the center is not at the edge of the window,
    and the SNR and R^2 reach the given limits.
    '''
    y = np.asarray(profile, dtype=np.float64)
    n = y.size
    x = np.arange(n, dtype=np.float64)
    p0, noise_sigma = _initial_gaussian_parameters(y)

    data_range = max(float(np.ptp(y)), noise_sigma)
    lower = np.array([y.min() - 2.0 * data_range, 0.0, -0.5, min_sigma_px])
    upper = np.array([y.max() + 2.0 * data_range, 4.0 * data_range, n - 0.5, max(min_sigma_px * 1.01, max_sigma_fraction * n)])
    p0 = np.clip(p0, lower + 1e-12, upper - 1e-12)

    def residuals(params):
        return (_gaussian_model(x, params) - y) / noise_sigma

    def jacobian(params):
        _, amplitude, center, sigma = params
        dx = x - center
        exponent = np.exp(-0.5 * (dx / sigma) ** 2)
        jac = np.empty((n, 4), dtype=np.float64)
        jac[:, 0] = 1.0
        jac[:, 1] = exponent
        jac[:, 2] = amplitude * exponent * dx / sigma**2
        jac[:, 3] = amplitude * exponent * dx**2 / sigma**3
        return jac / noise_sigma

    try:
        fit = least_squares(residuals, p0, jac=jacobian, bounds=(lower, upper), method="trf",
                            loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=max_nfev)
    except (ValueError, FloatingPointError):
        return GaussianFitResult(False, np.nan, np.nan, np.nan, np.nan, np.nan)

    _, amplitude, center, sigma = (float(v) for v in fit.x)
    sse = float(np.sum((y - _gaussian_model(x, fit.x)) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - sse / sst if sst > np.finfo(np.float64).eps else float("-inf")
    snr = amplitude / noise_sigma
    fwhm = FWHM_FROM_SIGMA * sigma

    success = bool(
        fit.success
        and amplitude > 0.0
        and min_center_margin_px <= center <= n - 1.0 - min_center_margin_px
        and snr >= min_snr
        and r_squared >= min_r_squared
    )
    return GaussianFitResult(success, fwhm, sigma, r_squared, snr, center)


def _percentile_or_nan(values: NDArray[np.float64], q: float) -> float:
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if values.size else float("nan")


def evaluate_calibration_image(
    image: ArrayLike,
    *,
    bin_rows: int = 16,
    profile_width: int = 31,
    median_filter_size: int = 5,
    transpose: bool = False,
    background_percentile: float = 10.0,
    projection_clip_percentile: float = 99.5,
    min_snr: float = 2.5,
    min_r_squared: float = 0.6,
    max_nfev: int = 80,
) -> ErrorMetricResult:
    '''
    The error function of the automatic calibration. The steps are explained at the top of this module.

    The scan line is expected along the image rows (a vertical line), as the image comes from mmc.
    Use transpose=True for a horizontal line.
    min_snr decides if a bin counts as "line measured"; min_r_squared is only used for the diagnostics.
    '''
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ErrorMetricError(f"Calibration image must be 2D; got {arr.shape}.")
    if transpose:
        arr = arr.T

    # First we bin the image along the scan line and find the line in the binned image
    binned = bin_along_scan_line(arr, bin_rows)
    cropped, bounds = locate_full_fov_scan_line(
        binned,
        profile_width=profile_width,
        background_percentile=background_percentile,
        projection_clip_percentile=projection_clip_percentile,
    )
    bounds = CropBounds(0, arr.shape[0], bounds.col_start, bounds.col_stop)   # in image rows, not bins
    width = cropped.shape[1]
    count = cropped.shape[0]

    # Center row of every bin in image rows
    starts = np.arange(0, arr.shape[0], int(bin_rows), dtype=np.float64)
    row_positions = (starts + np.minimum(starts + int(bin_rows), arr.shape[0]) - 1.0) / 2.0

    # Then every bin is fitted. R^2 does not decide if the line is measured (it drops at low signal even for a good fit).
    fwhm = np.full(count, np.nan)
    centers = np.full(count, np.nan)
    snr = np.full(count, np.nan)
    r_squared = np.full(count, np.nan)
    measured = np.zeros(count, dtype=bool)
    for index, profile in enumerate(cropped):
        fit = fit_gaussian_profile(profile, min_snr=min_snr, min_r_squared=-np.inf, max_nfev=max_nfev)
        snr[index] = fit.snr
        r_squared[index] = fit.r_squared
        measured[index] = fit.success
        if fit.success:
            fwhm[index] = fit.fwhm
            centers[index] = bounds.col_start + fit.center

    # Objective: unmeasured bins get the widest FWHM the window can show, then median filter, then RMS
    censored_fwhm = FWHM_FROM_SIGMA * MAX_SIGMA_FRACTION * width
    censored = np.where(measured, np.minimum(fwhm, censored_fwhm), censored_fwhm)
    filtered = median_filter(censored, size=int(median_filter_size), mode="nearest")
    objective_error = float(np.sqrt(np.mean(filtered**2)))

    # Diagnostics from the reliable bins (line measured and R^2 high enough)
    reliable = measured & (r_squared >= min_r_squared)
    valid_fraction = float(np.count_nonzero(reliable)) / count
    if np.any(reliable):
        valid_fwhm = fwhm[reliable]
        rms_fwhm = float(np.sqrt(np.mean(valid_fwhm**2)))
        mean_fwhm = float(np.mean(valid_fwhm))
        std_fwhm = float(np.std(valid_fwhm))
        p90_fwhm = float(np.percentile(valid_fwhm, 90.0))
        cv_fwhm = std_fwhm / mean_fwhm
        mean_center = float(np.mean(centers[reliable]))
    else:
        rms_fwhm = mean_fwhm = std_fwhm = p90_fwhm = cv_fwhm = mean_center = float("nan")

    # Centerline x = a + b * y: the slope shows if the line is vertical, the residual if it is bent
    if np.count_nonzero(reliable) >= 3:
        y = row_positions[reliable]
        x = centers[reliable]
        slope, intercept = np.polyfit(y, x, 1)
        centerline_slope = float(slope)
        centerline_residual_rms = float(np.sqrt(np.mean((x - (intercept + slope * y)) ** 2)))
    else:
        centerline_slope = centerline_residual_rms = float("nan")

    return ErrorMetricResult(
        objective_error=objective_error,
        rms_fwhm=rms_fwhm,
        mean_fwhm=mean_fwhm,
        standard_deviation_fwhm=std_fwhm,
        p90_fwhm=p90_fwhm,
        cv_fwhm=cv_fwhm,
        valid_fraction=valid_fraction,
        mean_center=mean_center,
        centerline_slope=centerline_slope,
        centerline_residual_rms=centerline_residual_rms,
        median_snr=_percentile_or_nan(snr, 50.0),
        p10_snr=_percentile_or_nan(snr, 10.0),
        peak_snr=_percentile_or_nan(snr, 90.0),
        median_r_squared=_percentile_or_nan(r_squared, 50.0),
        p10_r_squared=_percentile_or_nan(r_squared, 10.0),
        row_positions=row_positions,
        fwhm_across_fov=fwhm,
        filtered_fwhm_across_fov=filtered,
        center_across_fov=centers,
        snr_across_fov=snr,
        r_squared_across_fov=r_squared,
        fit_success_mask=reliable,
        cropped_image=cropped,
        averaged_profile=np.mean(cropped, axis=0),
        crop_bounds=bounds,
        bin_rows=int(bin_rows),
    )


def calibration_objective(image: ArrayLike, **kwargs: object) -> float:
    return float(evaluate_calibration_image(image, **kwargs).objective_error)
