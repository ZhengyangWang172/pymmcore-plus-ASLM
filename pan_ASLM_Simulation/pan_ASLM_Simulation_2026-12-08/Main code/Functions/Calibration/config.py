'''
Default parameters of the calibration algorithms (waveform, error function and optimizer).
Hardware addresses and camera settings are defined in the DAQ and MDA classes.
'''

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WaveformAlgorithmConfig:
    flyback_ms: float = 24.0
    polynomial_domain: tuple[float, float] = (0.0, 1.0)
    max_abs_voltage: float = 0.985


@dataclass
class ErrorMetricConfig:
    '''
    Parameters of the error function (error_metric.evaluate_calibration_image).

    bin_rows: rows averaged along the scan line into one profile. 16 is the LabVIEW decimating factor (3200 rows -> 200 bins).
    profile_width: width of the window across the line in camera pixels. The largest measurable FWHM is about 0.82 * profile_width.
    median_filter_size: number of bins in the median filter along the line.
    min_snr: below this SNR a bin counts as "no line measured" and gets the largest measurable FWHM.
    min_r_squared: only used for the diagnostics (valid_fraction and the reliable-bin statistics).
    '''
    bin_rows: int = 16
    profile_width: int = 31
    median_filter_size: int = 5
    transpose: bool = False
    background_percentile: float = 10.0
    projection_clip_percentile: float = 99.5
    min_snr: float = 2.5
    min_r_squared: float = 0.6
    max_nfev: int = 80


@dataclass
class DifferentialEvolutionConfig:
    '''
    Differential Evolution settings. The defaults are the LabVIEW optimization2.vi settings:
    population 10, scale factor (mutation) 0.9, crossover probability (recombination) 0.95,
    10 iterations after the initial population.

    max_attempts is the total number of candidates: population_size * (iterations + 1) = 10 * 11 = 110.
    tol = 0 runs all max_attempts candidates (unless the user stops or cancels).
    '''
    population_size: int = 10
    mutation: float = 0.9
    recombination: float = 0.95
    strategy: str = "rand1bin"
    max_attempts: int = 110
    tol: float = 0.0
    workers: int = 1
    polish: bool = False

    @property
    def max_iterations(self) -> int:
        # Number of generations after the initial population
        return self.max_attempts // self.population_size - 1


DEFAULT_WAVEFORM_CONFIG = WaveformAlgorithmConfig()
DEFAULT_ERROR_METRIC_CONFIG = ErrorMetricConfig()
DEFAULT_DE_CONFIG = DifferentialEvolutionConfig()
