'''
Automatic voice coil calibration for the pan-ASLM.

This is the Python version of the LabVIEW calibration (optimization2.vi -> opt_function_test2.vi).
The loop is the same as in LabVIEW:

    OUTPUT NEW PARAMETERS -> ACQUIRE IMAGE -> CALCULATE ERROR -> OPTIMIZE

    1. Differential Evolution proposes 4 coefficients (p0, p1, p2, p3).
    2. The coefficients become a waveform: cubic forward scan + 24 ms linear flyback (waveform.py).
    3. The waveform is played with 1 warm-up cycle and the last image is used (triggered_acquisition.py).
    4. The image becomes one error number (error_metric.py).
    5. Differential Evolution uses the error to propose the next coefficients.

All 110 candidates are run (population 10 + 10 iterations, like LabVIEW). It can be ended early:
    job.stop()   - finish the current candidate, then save the best waveform so far.
    job.cancel() - abort as soon as possible, no calibration file is saved (the candidate log is kept).

The best waveform is saved as a calibration file (plain numbers, the same format as before), with:
    <name>_log.csv     - one line per candidate (coefficients, error, diagnostics), written while it runs.
    <name>_report.txt  - timing, camera state, optimizer settings and the best result.

Use from the console (after Setup in the GUI with Saving off; the laser is turned on by hand):

    from Functions.Calibration.automatic_calibration import start_automatic_calibration
    job = start_automatic_calibration(DAQ, MDA, acquisition_time_ms=976.0, coefficient_bounds=bounds)
    print(job.evaluations, job.max_evaluations, job.best_error)
    result = job.wait()

NB:
acquisition_time_ms is the forward scan time, not the camera exposure. Frame period = acquisition_time_ms + 24 ms.
Click Setup again before a normal acquisition.
'''

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import threading
import time

import numpy as np
from scipy.optimize import differential_evolution

from .calibration_io import save_calibration_file
from .config import DEFAULT_DE_CONFIG, DEFAULT_ERROR_METRIC_CONFIG, DEFAULT_WAVEFORM_CONFIG
from .error_metric import DEFAULT_FAILURE_PENALTY, ErrorMetricError, evaluate_calibration_image
from .triggered_acquisition import CalibrationCancelled, TriggeredCalibrationAcquisition
from .waveform import WaveformValidationError, calculate_calibration_timing, generate_cubic_calibration_waveform

# The first image gets a warning below this peak SNR. In simulations the ranking became unreliable below about 10.
SIGNAL_WARNING_SNR = 10.0

# Columns of <name>_log.csv. The columns after objective_error are fields of ErrorMetricResult.
LOG_COLUMNS = (
    "evaluation", "time_s", "p0", "p1", "p2", "p3", "objective_error",
    "rms_fwhm", "mean_fwhm", "p90_fwhm", "cv_fwhm", "valid_fraction",
    "mean_center", "centerline_slope", "centerline_residual_rms",
    "median_snr", "p10_snr", "peak_snr", "median_r_squared", "p10_r_squared",
)


class CalibrationStopRequested(Exception):
    '''Raised inside the optimizer when the user asks to stop.'''


@dataclass(frozen=True, slots=True)
class AutomaticCalibrationResult:
    coefficients: np.ndarray
    objective_error: float
    evaluations: int
    waveform: np.ndarray
    file_path: Path
    frame_rate_hz: float
    preconditioning_cycles: int
    optimizer_message: str
    stopped_early: bool
    best_evaluation: int
    log_path: Path
    report_path: Path


def _calibration_timing(acquisition_time_ms: float, sample_rate_hz: float):
    # Frame period = forward scan + flyback (LabVIEW). The sample count is rounded first and the frame rate
    # is calculated back from it, so the counter and the AO waveform have exactly the same period.
    flyback_ms = DEFAULT_WAVEFORM_CONFIG.flyback_ms
    return calculate_calibration_timing(
        fps=1000.0 / (float(acquisition_time_ms) + flyback_ms),
        sample_rate_hz=sample_rate_hz,
        flyback_ms=flyback_ms,
    )


def _cubic_waveform(coefficients, timing) -> np.ndarray:
    return generate_cubic_calibration_waveform(
        coefficients=coefficients,
        fps=timing.derived_fps,
        sample_rate_hz=timing.sample_rate_hz,
        flyback_ms=DEFAULT_WAVEFORM_CONFIG.flyback_ms,
        polynomial_domain=DEFAULT_WAVEFORM_CONFIG.polynomial_domain,
        max_abs_voltage=DEFAULT_WAVEFORM_CONFIG.max_abs_voltage,
    )


def _check_camera_timing(acquisition, forward_ms: float, log) -> float:
    '''
    Compare the time the rolling shutter needs to cross the image with the forward scan time.
    In Scan Width mode the line time is exposure / scan width, so the shutter needs
        exposure * image height / scan width
    to cross the image. Example: 1.22 ms * 3200 / 4 = 976 ms, the 1 fps forward scan.
    If the two times are very different, the shutter and the scan do not move together, so a warning is logged.
    Returns the shutter sweep time in ms.
    '''
    exposure = acquisition.camera_exposure_ms
    sweep = exposure * acquisition.image_height / acquisition.camera_scan_width
    log(
        f"Camera: exposure {exposure:g} ms, scan width {acquisition.camera_scan_width}, "
        f"{acquisition.image_height} rows -> shutter sweep {sweep:.1f} ms. Forward scan: {forward_ms:g} ms."
    )
    if abs(sweep - forward_ms) > 0.05 * forward_ms:
        log(
            "WARNING: the rolling shutter sweep time and the forward scan time differ by more than 5%. "
            "Check the camera exposure set in the GUI (Setup) for this frame rate."
        )
    return sweep


class AutomaticCalibrator:
    '''
    Hardware-in-the-loop optimizer for the pan-ASLM voice coil waveform (Standard, cubic calibration).

    The inputs are:
        daq, mda: the DAQ and Acquisition objects of the main GUI.
        acquisition_time_ms: forward scan time in ms (LabVIEW "Image acquisition time"). 976 ms -> 1 fps.
        coefficient_bounds: four (min, max) pairs in the order p0, p1, p2, p3, for example around a good calibration.
        output_path: calibration file to write. Default: next to DAQ.cali_path with a time stamp.
        preconditioning_cycles: warm-up cycles before the evaluated image. 1 = LabVIEW.
        log: function that receives every message (default print). The GUI passes its own.

    The progress (evaluations, best_error, current_error, errors, last_image) can be read while it runs.
    The laser is turned on by hand.

    This descriptive text is last edited 12-03-2026.
    '''

    def __init__(
        self,
        daq,
        mda,
        acquisition_time_ms: float,
        coefficient_bounds,
        output_path: str | Path | None = None,
        seed: int | None = None,
        preconditioning_cycles: int = 1,
        log=print,
    ):
        self.daq = daq
        self.mda = mda
        self.acquisition_time_ms = float(acquisition_time_ms)
        self.bounds = np.asarray(coefficient_bounds, dtype=np.float64)
        if self.bounds.shape != (4, 2) or not np.all(self.bounds[:, 1] > self.bounds[:, 0]):
            raise ValueError("coefficient_bounds must be four (min, max) pairs in p0, p1, p2, p3 order, with max > min.")
        self.output_path = Path(output_path) if output_path is not None else None
        self.seed = seed
        self.preconditioning_cycles = int(preconditioning_cycles)
        self.log = log

        # The sample-quantized frame rate is used for both the AO waveform and the counter
        self.timing = _calibration_timing(self.acquisition_time_ms, daq.sample_rate)
        self.frame_rate_hz = self.timing.derived_fps

        # Progress and best result, updated after every candidate
        self.max_evaluations = DEFAULT_DE_CONFIG.max_attempts
        self.evaluations = 0
        self.current_error = float("nan")
        self.best_error = float("inf")
        self.best_coefficients: np.ndarray | None = None
        self.best_metric = None
        self.best_evaluation: int | None = None
        self.shutter_sweep_ms: float | None = None
        self.errors: list[float] = []   # error of every candidate, evaluation 0 first
        self.last_image = None          # last camera image, for the GUI
        self._t_start = 0.0

    def run(
        self,
        cancel_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
    ) -> AutomaticCalibrationResult:
        '''
        This is the main function. AutomaticCalibrationJob runs it in a background thread;
        called from the console it blocks until it is done.

        The order is:
            First the file names are checked, before any hardware is touched.
            Then the hardware is taken over from Setup, and the camera timing and the first image are checked.
            Then Differential Evolution runs. Every candidate is written to the log.
            Lastly the best waveform and the report are saved, and the hardware is given back.

        cancel_event: abort, no calibration file is saved.
        stop_event: stop after the current candidate and save the best waveform so far.
        '''
        cancel_event = cancel_event or threading.Event()
        stop_event = stop_event or threading.Event()

        output_path = self.output_path or self._default_output_path()
        log_path = output_path.with_name(output_path.stem + "_log.csv")
        report_path = output_path.with_name(output_path.stem + "_report.txt")
        if not output_path.parent.is_dir():
            raise FileNotFoundError(f"Save directory does not exist: {output_path.parent}")
        for path in (output_path, log_path, report_path):
            if path.exists():
                raise FileExistsError(f"File already exists: {path}")

        acquisition = TriggeredCalibrationAcquisition(
            self.daq,
            self.mda,
            frame_rate_hz=self.frame_rate_hz,
            expected_samples=self.timing.total_samples,
            max_abs_voltage=DEFAULT_WAVEFORM_CONFIG.max_abs_voltage,
            preconditioning_cycles=self.preconditioning_cycles,
        )

        # The initial population is drawn uniformly inside the bounds, like LabVIEW
        population = np.random.default_rng(self.seed).uniform(
            self.bounds[:, 0], self.bounds[:, 1], size=(DEFAULT_DE_CONFIG.population_size, 4)
        )

        primary_error: BaseException | None = None
        try:
            acquisition.prepare()
            self._t_start = time.perf_counter()
            self.shutter_sweep_ms = _check_camera_timing(acquisition, self.acquisition_time_ms, self.log)

            with open(log_path, "x", encoding="utf-8", newline="\n") as log_file:
                log_file.write(",".join(LOG_COLUMNS) + "\n")
                self._check_signal(acquisition, log_file, cancel_event)

                def objective(coefficients: np.ndarray) -> float:
                    if cancel_event.is_set():
                        raise CalibrationCancelled("Automatic calibration cancelled.")
                    if stop_event.is_set():
                        raise CalibrationStopRequested()
                    self.evaluations += 1
                    error, _ = self._measure(acquisition, coefficients, self.evaluations, log_file, cancel_event)
                    self.log(
                        f"Calibration {self.evaluations}/{self.max_evaluations} | "
                        f"error={error:.6g} | best={self.best_error:.6g}"
                    )
                    return error

                try:
                    optimizer = differential_evolution(
                        objective,
                        bounds=self.bounds,
                        strategy=DEFAULT_DE_CONFIG.strategy,
                        mutation=DEFAULT_DE_CONFIG.mutation,
                        recombination=DEFAULT_DE_CONFIG.recombination,
                        init=population,
                        maxiter=DEFAULT_DE_CONFIG.max_iterations,
                        tol=DEFAULT_DE_CONFIG.tol,
                        workers=DEFAULT_DE_CONFIG.workers,
                        polish=DEFAULT_DE_CONFIG.polish,
                        updating="immediate",
                        seed=self.seed,
                    )
                    stopped_early = False
                    message = str(optimizer.message)
                except CalibrationStopRequested:
                    stopped_early = True
                    message = f"Stopped by the user after {self.evaluations} of {self.max_evaluations} candidates."
                    self.log(message)

            # A cancel during the last candidate lets the optimizer end normally
            if cancel_event.is_set():
                raise CalibrationCancelled("Automatic calibration cancelled.")
            if self.best_error >= DEFAULT_FAILURE_PENALTY:
                raise RuntimeError(
                    "No valid calibration candidate was found. No calibration file has been saved. "
                    "Check the image signal and the coefficient bounds."
                )

            # Lastly the best waveform of all measured candidates is saved
            waveform = self._waveform(self.best_coefficients)
            saved_path = save_calibration_file(
                output_path,
                waveform,
                expected_samples=self.timing.total_samples,
                max_abs_voltage=DEFAULT_WAVEFORM_CONFIG.max_abs_voltage,
            )
            final = AutomaticCalibrationResult(
                coefficients=self.best_coefficients.copy(),
                objective_error=float(self.best_error),
                evaluations=self.evaluations,
                waveform=waveform,
                file_path=saved_path,
                frame_rate_hz=self.frame_rate_hz,
                preconditioning_cycles=self.preconditioning_cycles,
                optimizer_message=message,
                stopped_early=stopped_early,
                best_evaluation=int(self.best_evaluation),
                log_path=log_path,
                report_path=report_path,
            )
            self._write_report(final, acquisition)
            self._print_result(final)
            return final
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            # A cleanup error is raised, unless an earlier error is already being raised
            try:
                acquisition.close()
            except Exception as cleanup_error:
                if primary_error is None:
                    raise
                self.log(f"Calibration cleanup failed after {primary_error}: {cleanup_error}")

    def _measure(self, acquisition, coefficients, evaluation, log_file, cancel_event):
        '''
        This is an instance function.
        Play one candidate, calculate its error, write it to the log, and keep it if it is the best so far.
        A waveform beyond the voltage limit is not played, and an image without a line cannot be measured:
        both get the failure penalty. Hardware errors stop the calibration.
        Returns (error, metric); metric is None for the penalty.
        '''
        metric = None
        try:
            image = acquisition.acquire(self._waveform(coefficients), cancel_event=cancel_event)
            self.last_image = image
            metric = evaluate_calibration_image(image, **asdict(DEFAULT_ERROR_METRIC_CONFIG))
            error = float(metric.objective_error)
        except (WaveformValidationError, ErrorMetricError):
            error = DEFAULT_FAILURE_PENALTY

        self.current_error = error
        self.errors.append(error)
        if error < self.best_error:
            self.best_error = error
            self.best_coefficients = np.array(coefficients, dtype=np.float64)
            self.best_metric = metric
            self.best_evaluation = evaluation
        self._write_log_row(log_file, evaluation, coefficients, error, metric)
        return error, metric

    def _check_signal(self, acquisition, log_file, cancel_event) -> None:
        '''
        This is an instance function.
        The first image uses the center of the bounds (the starting waveform). It is logged as evaluation 0
        and can be the best waveform like any other candidate.
        A warning is logged when its line looks unusable: no line, measured in less than half of the FOV,
        or peak SNR (90th percentile over the bins) below SIGNAL_WARNING_SNR.
        One image can be spoiled by a bubble, so the calibration goes on. Cancel it if the warning is real.
        '''
        error, metric = self._measure(acquisition, self.bounds.mean(axis=1), 0, log_file, cancel_event)
        if metric is None:
            self.log(
                "WARNING: no scan line was found in the first image, or the center of the bounds is beyond "
                "the voltage limit. Cancel the calibration if the illumination or the bounds are wrong."
            )
            return
        self.log(
            f"Signal check: line at column {metric.mean_center:.1f}, "
            f"measured in {metric.valid_fraction:.0%} of the FOV, "
            f"peak SNR {metric.peak_snr:.1f}, error {error:.4g} px"
        )
        if not (metric.valid_fraction >= 0.5 and metric.peak_snr >= SIGNAL_WARNING_SNR):
            self.log(
                f"WARNING: the first image looks poor (line measured in {metric.valid_fraction:.0%} of the FOV, "
                f"peak SNR {metric.peak_snr:.1f}; expected at least 50 % and {SIGNAL_WARNING_SNR:g}). "
                "The calibration goes on. A bubble can cause this; if it is the illumination, the alignment "
                "or the bounds, cancel it."
            )

    def _write_log_row(self, log_file, evaluation, coefficients, error, metric) -> None:
        diagnostics = [getattr(metric, name, float("nan")) for name in LOG_COLUMNS[7:]]
        values = [*np.asarray(coefficients, dtype=np.float64), error, *diagnostics]
        elapsed = time.perf_counter() - self._t_start
        log_file.write(f"{evaluation},{elapsed:.3f}," + ",".join(f"{value:.9g}" for value in values) + "\n")
        log_file.flush()

    def _write_report(self, result: AutomaticCalibrationResult, acquisition) -> None:
        '''
        This is an instance function.
        Write a short text report next to the calibration file. The calibration file keeps the plain-number
        format, so everything else (timing, camera, optimizer, best result) goes here.
        '''
        p0, p1, p2, p3 = result.coefficients
        m = self.best_metric
        lines = [
            "pan-ASLM Automatic Calibration report (Standard, cubic)",
            f"Created: {datetime.now():%Y-%m-%d %H:%M:%S}",
            f"Calibration file: {result.file_path}",
            f"Candidate log: {result.log_path}",
            "",
            "Timing",
            f"  Forward scan (acquisition) time (ms): {self.acquisition_time_ms:g}",
            f"  Flyback time (ms): {DEFAULT_WAVEFORM_CONFIG.flyback_ms:g}",
            f"  Effective frame rate (fps): {self.frame_rate_hz:.9g}",
            f"  DAQ sample rate (Hz): {self.timing.sample_rate_hz:g}",
            f"  Samples per frame: {self.timing.total_samples} "
            f"({self.timing.scan_samples} scan + {self.timing.flyback_samples} flyback)",
            "",
            "Camera (read back)",
            f"  Exposure (ms): {acquisition.camera_exposure_ms}",
            f"  Scan width (rows): {acquisition.camera_scan_width}",
            f"  Image height (rows): {acquisition.image_height}",
            f"  Rolling shutter sweep (ms): {self.shutter_sweep_ms}",
            "",
            f"Channel (Setup): {', '.join(map(str, self.mda.channels))}",
            f"Warm-up cycles per candidate: {self.preconditioning_cycles}",
            "",
            "Optimizer (Differential Evolution)",
            f"  Population {DEFAULT_DE_CONFIG.population_size}, mutation {DEFAULT_DE_CONFIG.mutation}, "
            f"recombination {DEFAULT_DE_CONFIG.recombination}, strategy {DEFAULT_DE_CONFIG.strategy}",
            f"  Candidates run: {result.evaluations} of {self.max_evaluations}",
            f"  Stopped early by the user: {result.stopped_early}",
            f"  Status: {result.optimizer_message}",
            f"  Bounds p0..p3: {self.bounds.tolist()}",
            "",
            f"Best candidate (evaluation {result.best_evaluation}; 0 = signal check)",
            f"  Coefficients (p0, p1, p2, p3): {p0:.9g}, {p1:.9g}, {p2:.9g}, {p3:.9g}",
            f"  V(x) = {p0:.9g} + {p1:.9g}*x + {p2:.9g}*x^2 + {p3:.9g}*x^3,  x in [0, 1) over the forward scan",
            f"  Objective error (filtered RMS FWHM, px): {result.objective_error:.6g}",
            f"  Mean / P90 FWHM (px): {m.mean_fwhm:.4g} / {m.p90_fwhm:.4g}",
            f"  CV FWHM: {m.cv_fwhm:.4g}",
            f"  Valid fraction: {m.valid_fraction:.3f}",
            f"  Centerline: mean column {m.mean_center:.2f} px, slope {m.centerline_slope * 1000:.3f} px per 1000 rows, "
            f"residual RMS {m.centerline_residual_rms:.3f} px",
            f"  SNR median / P10 / peak: {m.median_snr:.1f} / {m.p10_snr:.1f} / {m.peak_snr:.1f}",
            f"  R^2 median / P10: {m.median_r_squared:.3f} / {m.p10_r_squared:.3f}",
            "",
            "Error metric settings",
            f"  {asdict(DEFAULT_ERROR_METRIC_CONFIG)}",
        ]
        with open(result.report_path, "x", encoding="utf-8", newline="\n") as report:
            report.write("\n".join(lines) + "\n")

    def _waveform(self, coefficients: np.ndarray) -> np.ndarray:
        return _cubic_waveform(coefficients, self.timing)

    def _default_output_path(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return Path(str(self.daq.cali_path)).parent / f"automatic_{self.frame_rate_hz:g}fps_{stamp}.txt"

    def _print_result(self, result: AutomaticCalibrationResult) -> None:
        p0, p1, p2, p3 = result.coefficients
        self.log("Automatic calibration finished.")
        self.log(f"Candidates run: {result.evaluations}" + (" (stopped early)" if result.stopped_early else ""))
        self.log(f"Best candidate: evaluation {result.best_evaluation}")
        self.log(f"Effective frame rate: {result.frame_rate_hz:.9g} fps")
        self.log(f"Preconditioning cycles per candidate: {result.preconditioning_cycles}")
        self.log(f"Best error: {result.objective_error:.6g}")
        self.log(f"Best coefficients (p0, p1, p2, p3): {p0:.9g}, {p1:.9g}, {p2:.9g}, {p3:.9g}")
        self.log(f"Optimizer status: {result.optimizer_message}")
        self.log(f"Calibration file: {result.file_path}")
        self.log(f"Candidate log: {result.log_path}")
        self.log(f"Report: {result.report_path}")
        self.log("Click Setup again before normal acquisition.")


class AutomaticCalibrationJob:
    '''
    Runs the calibration in a background thread, so the GUI and the console stay free.

        job.evaluations, job.max_evaluations, job.best_error, job.current_error  -> progress
        job.calibrator.errors, job.calibrator.last_image                         -> for the GUI
        job.stop()    -> finish the current candidate, then save the best waveform so far
        job.cancel()  -> abort as soon as possible, no calibration file is saved
        job.wait()    -> wait for the result (raises the error if the calibration failed)
    '''

    def __init__(self, calibrator: AutomaticCalibrator):
        self.calibrator = calibrator
        self.result: AutomaticCalibrationResult | None = None
        self.error: Exception | None = None
        self._cancel_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def done(self) -> bool:
        return self._thread.ident is not None and not self._thread.is_alive()

    @property
    def evaluations(self) -> int:
        return self.calibrator.evaluations

    @property
    def max_evaluations(self) -> int:
        return self.calibrator.max_evaluations

    @property
    def best_error(self) -> float:
        return self.calibrator.best_error

    @property
    def current_error(self) -> float:
        return self.calibrator.current_error

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def cancel(self) -> None:
        self._cancel_event.set()

    def wait(self, timeout: float | None = None) -> AutomaticCalibrationResult | None:
        self._thread.join(timeout)
        if self._thread.is_alive():
            return None
        if self.error is not None:
            raise self.error
        return self.result

    def _run(self) -> None:
        try:
            self.result = self.calibrator.run(self._cancel_event, self._stop_event)
        except Exception as exc:
            self.error = exc
            cancelled = isinstance(exc, CalibrationCancelled)
            self.calibrator.log(f"{exc} No calibration file was saved." if cancelled else f"Automatic calibration failed: {exc}")


def start_automatic_calibration(
    daq,
    mda,
    *,
    acquisition_time_ms: float,
    coefficient_bounds,
    output_path: str | Path | None = None,
    seed: int | None = None,
    preconditioning_cycles: int = 1,
    log=print,
) -> AutomaticCalibrationJob:
    '''
    Start the automatic calibration in a background thread and return the job.
    acquisition_time_ms is the forward scan time, not the camera exposure (frame period = forward scan + 24 ms).
    '''
    job = AutomaticCalibrationJob(
        AutomaticCalibrator(
            daq,
            mda,
            acquisition_time_ms=acquisition_time_ms,
            coefficient_bounds=coefficient_bounds,
            output_path=output_path,
            seed=seed,
            preconditioning_cycles=preconditioning_cycles,
            log=log,
        )
    )
    job.start()
    return job


def check_preconditioning(
    daq,
    mda,
    *,
    coefficients,
    acquisition_time_ms: float,
    preconditioning_cycles: int = 3,
    log=print,
) -> list[float]:
    '''
    Hardware test for the number of warm-up cycles.

    Plays one waveform with several warm-up cycles and calculates the error of every image.
    The calibration uses 1 warm-up cycle by default, so it evaluates image 2.
    If image 2 has about the same error as images 3, 4, ..., one warm-up cycle is enough;
    if it is clearly different, increase preconditioning_cycles of the calibration.
    Like the calibration it needs Setup first, and Setup must be clicked again afterwards.

    Returns one error per image (warm-up images first, evaluation image last).
    '''
    timing = _calibration_timing(acquisition_time_ms, daq.sample_rate)
    waveform = _cubic_waveform(coefficients, timing)
    acquisition = TriggeredCalibrationAcquisition(
        daq,
        mda,
        frame_rate_hz=timing.derived_fps,
        expected_samples=timing.total_samples,
        max_abs_voltage=DEFAULT_WAVEFORM_CONFIG.max_abs_voltage,
        preconditioning_cycles=preconditioning_cycles,
    )
    try:
        acquisition.prepare()
        frames = acquisition.acquire_frames(waveform)
    finally:
        acquisition.close()

    errors = []
    for index, frame in enumerate(frames, start=1):
        metric = evaluate_calibration_image(frame, **asdict(DEFAULT_ERROR_METRIC_CONFIG))
        errors.append(float(metric.objective_error))
        kind = "evaluation" if index == len(frames) else "warm-up"
        log(
            f"Image {index}/{len(frames)} ({kind}): error={metric.objective_error:.4g} px, "
            f"P90 FWHM={metric.p90_fwhm:.4g} px, valid={metric.valid_fraction:.1%}"
        )
    log("Click Setup again before normal acquisition.")
    return errors
