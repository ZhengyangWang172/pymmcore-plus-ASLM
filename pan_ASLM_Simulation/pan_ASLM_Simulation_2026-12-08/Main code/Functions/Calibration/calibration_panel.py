'''
Calibration panel of the pan-ASLM (the second GUI panel).

Open it with the Calibration button next to Snap and Live (added by main_tools.py),
or from the Debug Console of the main GUI:

    from Functions.Calibration.calibration_panel import calibration
    calibration()

The panel opens as a floating dock of the main window (double-click its title bar to dock it next to the
Acquisition panel). It uses the DAQ, MDA and mmc of the main window and shows the calibration images
on the camera display of the main window.

The panel has three parts. Only one of them uses AO0 at a time:
    Static voltage    - hold the voice coil at one voltage (ManualStaticAO).
    Sawtooth          - continuous sawtooth on AO0 (SawtoothAO). The default is the reference sawtooth.
    Auto-calibration  - the panel does the Setup (one channel, Saving off, the calibration exposure)
                        and runs the automatic calibration. Generate waveform saves the Center
                        coefficients as a calibration file (no hardware is used).

Check a calibration file before imaging with the scanning Live of the main window: choose the file in the
calibration file box, Setup, Live. Without a sample, the scan line must be thin and even.

The laser is turned on by hand. Units: voltages in V, camera exposure in μs, forward scan in ms.

NB:
Static voltage, Sawtooth and Auto-calibration release the AO/CO tasks that Setup created.
Click Setup in the Acquisition panel again before a normal acquisition.
'''

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime
import io
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

import numpy as np
from qtpy.QtCore import QPointF, Qt, QTimer
from qtpy.QtGui import QPainter, QPen, QTextCursor
from qtpy.QtWidgets import (
    QApplication, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .automatic_calibration import check_preconditioning, start_automatic_calibration
from .calibration_io import load_calibration_file
from .config import DEFAULT_DE_CONFIG
from .error_metric import DEFAULT_FAILURE_PENALTY
from .manual_calibration_file import create_calibration_file
from .manual_static_ao import ManualStaticAO
from .sawtooth_ao import SawtoothAO
from .triggered_acquisition import CalibrationCancelled, release_setup_tasks
from .waveform import DEFAULT_FLYBACK_MS, DEFAULT_MAX_ABS_VOLTAGE

# Forward scan time (ms) of the frame rates. Frame period = forward scan + 24 ms flyback.
FRAME_RATES = {"1 fps": 976.0, "5 fps": 176.0}

# Starting suggestions for the bounds half widths (V) of p0, p1, p2, p3.
# Wide = first round around an old file, Narrow = second round around the first result.
HALF_WIDTHS = {
    "1 fps": {"Wide": (0.010, 0.020, 0.020, 0.020), "Narrow": (0.003, 0.006, 0.006, 0.006)},
    "5 fps": {"Wide": (0.020, 0.040, 0.040, 0.040), "Narrow": (0.005, 0.010, 0.010, 0.010)},
}

# The calibration thread starts and stops the camera sequence. With the psygnal backend these core events
# would call the Live button and the image preview from that thread, so they are blocked during a run.
CAMERA_EVENTS = (
    "continuousSequenceAcquisitionStarting",
    "continuousSequenceAcquisitionStarted",
    "sequenceAcquisitionStopped",
)


def cubic_from_calibration_file(path, sample_rate_hz: float):
    '''
    Fit p0..p3 to the forward scan of an existing calibration file (the 24 ms flyback is left out).
    Returns (coefficients, number of samples, fit RMS in V).
    '''
    voltage = load_calibration_file(path)
    n = voltage.size - int(round(sample_rate_hz * DEFAULT_FLYBACK_MS / 1000.0))
    x = np.arange(n) / n
    coefficients = np.polynomial.polynomial.polyfit(x, voltage[:n], 3)
    residual = voltage[:n] - np.polynomial.polynomial.polyval(x, coefficients)
    return coefficients, voltage.size, float(np.sqrt(np.mean(residual**2)))


def main_window():
    '''
    The main window of the program (Main_window.MainWindow), found among the top level widgets.
    Used by the Debug Console functions calibration(), reticle() and advanced_movement().
    '''
    window = next(
        (w for w in QApplication.topLevelWidgets() if hasattr(w, "image_frame") and hasattr(w, "MDA")),
        None,
    )
    if window is None:
        raise RuntimeError("The main window (Light Sheet Control) was not found.")
    return window


def calibration():
    '''
    Open the calibration panel as a floating dock of the main window. Calling it again shows the same panel.
    The Calibration button of main_tools.py calls this function.
    '''
    window = main_window()
    dock = getattr(window, "calibration_dock", None)
    if dock is None:
        panel = CalibrationPanel(
            window.DAQ,
            window.MDA,
            image_frame=window.image_frame,
            acquisition_panel=window.acquisition_panel,
        )
        dock = QDockWidget("Calibration", window)
        dock.setWidget(panel)
        window.addDockWidget(Qt.RightDockWidgetArea, dock)
        window.tabifyDockWidget(window.acquisition_panel.parentWidget(), dock)
        dock.setFloating(True)
        dock.resize(620, min(1100, window.screen().availableGeometry().height() - 60))
        window.calibration_dock = dock
    dock.show()
    dock.raise_()
    return dock.widget()


class ErrorPlot(QWidget):
    '''
    Error of every candidate (dots) and the best error so far (line). Penalised candidates are not drawn.
    '''

    def __init__(self, parent=None):
        super().__init__(parent)
        self.errors: list[float] = []
        self.setMinimumHeight(110)

    def set_errors(self, errors) -> None:
        self.errors = list(errors)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        palette = self.palette()
        painter.fillRect(self.rect(), palette.base())
        painter.setPen(palette.text().color())

        errors = np.asarray(self.errors, dtype=float)
        measured = np.isfinite(errors) & (errors < DEFAULT_FAILURE_PENALTY)
        if not measured.any():
            painter.drawText(self.rect(), Qt.AlignCenter, "Error per candidate (px)")
            return

        total = DEFAULT_DE_CONFIG.max_attempts + 1
        left, right, top, bottom = 46, 8, 8, 18
        width = self.width() - left - right
        height = self.height() - top - bottom
        low, high = errors[measured].min(), errors[measured].max()
        if high - low < 1e-9:
            high = low + 1.0

        def point(index, value):
            return QPointF(
                left + width * index / (total - 1),
                top + height * (high - value) / (high - low),
            )

        painter.drawText(2, top + 10, f"{high:.3g}")
        painter.drawText(2, top + height, f"{low:.3g}")
        painter.drawText(left, self.height() - 4, f"candidate (0-{total - 1}), error in px")
        painter.drawRect(left, top, width, height)

        for index in np.flatnonzero(measured):
            painter.drawEllipse(point(index, errors[index]), 2.0, 2.0)

        best = np.minimum.accumulate(np.where(measured, errors, np.inf))
        painter.setPen(QPen(palette.highlight().color(), 2))
        first = int(np.argmax(np.isfinite(best)))
        for index in range(first + 1, best.size):
            painter.drawLine(point(index - 1, best[index - 1]), point(index, best[index]))


class CalibrationPanel(QWidget):
    '''
    The second GUI panel: static voltage, sawtooth and automatic calibration.

    The inputs are:
        daq, mda: the DAQ and Acquisition objects of the main window.
        image_frame: the camera display of the main window (ImageFrame). Calibration images
            are shown there, and its Live/Snap buttons are disabled while the panel uses the camera.
        acquisition_panel: the Acquisition panel. It is disabled while the panel uses AO0, and its exposure
            is set by Use result for acquisition.

    The calibration and the warm-up check run in background threads.
    A timer reads their progress, messages and images every 200 ms, so the widgets are only touched here.

    This descriptive text is last edited 12-08-2026.
    '''

    def __init__(self, daq, mda, image_frame, acquisition_panel, parent=None):
        super().__init__(parent)
        self.daq = daq
        self.mda = mda
        self.mmc = mda.mmc
        self.image_frame = image_frame
        self.acquisition_panel = acquisition_panel

        self._static = ManualStaticAO(daq)
        self._sawtooth = SawtoothAO(daq)
        self._static_on = False
        self._sawtooth_on = False
        self._job = None                 # running AutomaticCalibrationJob
        self._check_thread = None        # running warm-up check
        self._check_errors = None
        self._result = None              # last saved waveform (.coefficients, .file_path): calibration or generated
        self._result_exposure = None     # camera exposure (ms) the result is made for
        self._run_exposure = None        # camera exposure (ms) of the current run
        self._run_bounds = None          # coefficient bounds of the current run
        self._shown_image = None
        self._messages = queue.SimpleQueue()   # messages from the calibration thread
        self._ticks = 0

        content = QWidget()
        layout = QVBoxLayout(content)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self._build_static_box())
        layout.addWidget(self._build_sawtooth_box())
        layout.addWidget(self._build_automatic_box())

        # Error plot and log share the bottom of the panel, so the panel fits on a 1080 p screen
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1000)
        self.output_tabs = QTabWidget()
        self.output_tabs.addTab(self.plot, "Error plot")
        self.output_tabs.addTab(self.log_view, "Log")
        # A hidden log does not scroll; show the newest line when the Log tab is opened
        self.output_tabs.currentChanged.connect(lambda: QTimer.singleShot(0, self.log_view.ensureCursorVisible))
        self.output_tabs.setMinimumHeight(150)
        layout.addWidget(self.output_tabs)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        QVBoxLayout(self).addWidget(scroll)
        self.layout().setContentsMargins(0, 0, 0, 0)

        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

        self._on_frame_rate_changed()
        cali_path = Path(str(self.daq.cali_path))
        if cali_path.is_file():
            self._safely(lambda: self._center_from_file(cali_path))
        self._update_controls()
        self._refresh_status()

    # ----------------------------
    # Building the widgets
    # ----------------------------
    def _build_static_box(self) -> QGroupBox:
        box = QGroupBox("Static voltage")
        row = QHBoxLayout(box)

        self.static_voltage = self._spin(-DEFAULT_MAX_ABS_VOLTAGE, DEFAULT_MAX_ABS_VOLTAGE, 0.715, 3, 0.005)
        # While the static voltage is on, a new value is written as soon as it is entered
        self.static_voltage.valueChanged.connect(
            lambda: self._static_on and self._safely(self._static_set)
        )
        self.static_set_btn = QPushButton("Set")
        self.static_set_btn.clicked.connect(lambda: self._safely(self._static_set))
        self.static_off_btn = QPushButton("Neutral")
        self.static_off_btn.clicked.connect(lambda: self._safely(self._static_stop))

        row.addWidget(QLabel("Voltage (V)"))
        row.addWidget(self.static_voltage)
        row.addWidget(self.static_set_btn)
        row.addWidget(self.static_off_btn)
        row.addStretch(1)
        return box

    def _build_sawtooth_box(self) -> QGroupBox:
        box = QGroupBox("Sawtooth")
        grid = QGridLayout(box)

        # Defaults = SawtoothAO.start() defaults (the reference sawtooth, -0.010 V to 0.950 V at 1 Hz).
        # Amplitude = half of the peak-to-peak range, offset = center of the range.
        self.saw_amplitude = self._spin(0.0, DEFAULT_MAX_ABS_VOLTAGE, 0.480, 3, 0.005)
        self.saw_offset = self._spin(-DEFAULT_MAX_ABS_VOLTAGE, DEFAULT_MAX_ABS_VOLTAGE, 0.470, 3, 0.005)
        self.saw_frequency = self._spin(0.1, 50.0, 1.0, 2, 0.1)
        self.saw_phase = self._spin(0.0, 360.0, 180.0, 1, 15.0)
        for spin in (self.saw_amplitude, self.saw_offset):
            spin.valueChanged.connect(self._update_controls)
        self.saw_range = QLabel()

        self.saw_start_btn = QPushButton("Start / Apply")
        self.saw_start_btn.clicked.connect(lambda: self._safely(self._sawtooth_start))
        self.saw_stop_btn = QPushButton("Stop")
        self.saw_stop_btn.clicked.connect(lambda: self._safely(self._sawtooth_stop))
        self.saw_default_btn = QPushButton("Defaults")
        self.saw_default_btn.clicked.connect(self._sawtooth_defaults)
        buttons = QHBoxLayout()
        for button in (self.saw_start_btn, self.saw_stop_btn, self.saw_default_btn):
            buttons.addWidget(button)

        self._add_pairs(grid, 0, ("Amplitude (V)", self.saw_amplitude), ("Offset (V)", self.saw_offset))
        self._add_pairs(grid, 1, ("Frequency (Hz)", self.saw_frequency), ("Phase (deg)", self.saw_phase))
        self._add_pairs(grid, 2, ("Output range", self.saw_range))
        grid.addLayout(buttons, 3, 0, 1, 4)
        return box

    def _build_automatic_box(self) -> QGroupBox:
        box = QGroupBox("Auto-calibration")
        layout = QVBoxLayout(box)
        grid = QGridLayout()
        layout.addLayout(grid)

        self.frame_rate = QComboBox()
        self.frame_rate.addItems([*FRAME_RATES, "Custom"])
        self.frame_rate.currentTextChanged.connect(self._on_frame_rate_changed)
        self.forward_ms = self._spin(10.0, 10000.0, 976.0, 1, 1.0)
        self.forward_ms.valueChanged.connect(self._on_forward_changed)
        self.exposure_us = self._spin(1.0, 1e6, 1220.0, 0, 1.0)    # whole μs, like Exposure (ms) of the Acquisition panel
        self.exposure_us.valueChanged.connect(self._on_exposure_changed)
        self.warmup_cycles = QSpinBox()
        self.warmup_cycles.setRange(0, 5)
        self.warmup_cycles.setValue(1)

        self.channel = QComboBox()
        channels = sorted(
            name.removeprefix("_address_do_")
            for name in vars(self.daq)
            if name.removeprefix("_address_do_").isdigit()
        )
        self.channel.addItems(channels)
        if self.mda.channels:
            self.channel.setCurrentText(self.mda.channels[0])

        self._add_pairs(grid, 0, ("Frame rate", self.frame_rate), ("Forward scan (ms)", self.forward_ms))
        self._add_pairs(grid, 1, ("Channel", self.channel), ("Camera exposure (μs)", self.exposure_us))
        self._add_pairs(grid, 2, ("Warm-up cycles", self.warmup_cycles))

        # Bounds: center and half width per coefficient, V(x) = p0 + p1 x + p2 x^2 + p3 x^3
        bounds_box = QGroupBox("Coefficient bounds (V)")
        grid = QGridLayout(bounds_box)
        for column, title in enumerate(("", "Center", "± half width", "Min", "Max")):
            grid.addWidget(QLabel(title), 0, column)
        self.centers, self.half_widths, self.bound_labels = [], [], []
        for row in range(4):
            center = self._spin(-2.0, 2.0, 0.0, 7, 0.001)    # 7 decimals: coefficients can be pasted in full
            half = self._spin(0.0, 1.0, 0.01, 5, 0.001)
            labels = (QLabel(), QLabel())
            for spin in (center, half):
                spin.valueChanged.connect(self._update_bounds_labels)
            grid.addWidget(QLabel(f"p{row}"), row + 1, 0)
            grid.addWidget(center, row + 1, 1)
            grid.addWidget(half, row + 1, 2)
            grid.addWidget(labels[0], row + 1, 3)
            grid.addWidget(labels[1], row + 1, 4)
            self.centers.append(center)
            self.half_widths.append(half)
            self.bound_labels.append(labels)
        self.end_voltage = QLabel()
        grid.addWidget(self.end_voltage, 5, 0, 1, 5)

        self.center_file_btn = QPushButton("Center from file…")
        self.center_file_btn.clicked.connect(lambda: self._safely(self._choose_center_file))
        self.center_result_btn = QPushButton("Center from result")
        self.center_result_btn.clicked.connect(self._center_from_result)
        self.wide_btn = QPushButton("Wide ±")
        self.wide_btn.clicked.connect(lambda: self._set_half_widths("Wide"))
        self.narrow_btn = QPushButton("Narrow ±")
        self.narrow_btn.clicked.connect(lambda: self._set_half_widths("Narrow"))
        bounds_buttons = QHBoxLayout()
        for button in (self.center_file_btn, self.center_result_btn, self.wide_btn, self.narrow_btn):
            bounds_buttons.addWidget(button)
        grid.addLayout(bounds_buttons, 6, 0, 1, 5)
        layout.addWidget(bounds_box)

        out_form = QFormLayout()
        self.folder = QLineEdit(str(Path(str(self.daq.cali_path)).parent))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_folder)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(browse)
        self.file_name = QLineEdit()
        out_form.addRow("Save folder", folder_row)
        out_form.addRow("File name", self.file_name)
        layout.addLayout(out_form)

        self.auto_start_btn = QPushButton("Start")
        self.auto_start_btn.clicked.connect(lambda: self._safely(self._automatic_start))
        self.auto_stop_btn = QPushButton("Stop && save best")   # && shows one &
        self.auto_stop_btn.setToolTip("Stop after this candidate and save the best waveform so far.")
        self.auto_stop_btn.clicked.connect(self._automatic_stop)
        self.auto_cancel_btn = QPushButton("Cancel")
        self.auto_cancel_btn.clicked.connect(self._automatic_cancel)
        self.check_btn = QPushButton("Check warm-up")
        self.check_btn.clicked.connect(lambda: self._safely(self._check_start))
        self.generate_btn = QPushButton("Generate waveform")
        self.generate_btn.setToolTip("Save p0..p3 of the Center column as a calibration file for the frame rate "
                                     "above, in Save folder / File name. No hardware is used.")
        self.generate_btn.clicked.connect(lambda: self._safely(self._generate_waveform))
        self.use_btn = QPushButton("Use result for acquisition")
        self.use_btn.clicked.connect(lambda: self._safely(self._use_result))
        buttons = QGridLayout()
        for column, button in enumerate((self.auto_start_btn, self.auto_stop_btn, self.auto_cancel_btn)):
            buttons.addWidget(button, 0, column)
        for column, button in enumerate((self.check_btn, self.generate_btn, self.use_btn)):
            buttons.addWidget(button, 1, column)
        layout.addLayout(buttons)

        self.progress = QProgressBar()
        self.progress.setRange(0, DEFAULT_DE_CONFIG.max_attempts)
        self.progress.setFormat("%v / %m candidates")
        self.auto_status = QLabel("Idle")
        self.auto_status.setWordWrap(True)
        self.plot = ErrorPlot()
        layout.addWidget(self.progress)
        layout.addWidget(self.auto_status)

        self._inputs = [
            self.frame_rate, self.channel,
            *self.centers, *self.half_widths, self.center_file_btn, self.wide_btn, self.narrow_btn,
            self.folder, browse, self.file_name, self.warmup_cycles, self.generate_btn,
        ]
        return box

    @staticmethod
    def _add_pairs(grid: QGridLayout, row: int, *pairs) -> None:
        '''Put (label, widget) pairs next to each other in one grid row.'''
        for index, (label, widget) in enumerate(pairs):
            grid.addWidget(QLabel(label), row, 2 * index)
            grid.addWidget(widget, row, 2 * index + 1)

    @staticmethod
    def _spin(low, high, value, decimals, step) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setKeyboardTracking(False)   # only apply a typed value when Enter is pressed
        return spin

    # ----------------------------
    # Static voltage and Sawtooth
    # ----------------------------
    def _take_ao(self) -> None:
        '''Free AO0 for the panel: release the Setup tasks if Setup was clicked.'''
        if self.mda._running:
            raise RuntimeError("Normal acquisition is running.")
        if self.daq._task_ao is not None:
            release_setup_tasks(self.daq)
            self.mda._setup = False
            self._log("Setup tasks released. Click Setup again before a normal acquisition.")

    def _static_set(self) -> None:
        self._sawtooth_stop()
        self._take_ao()
        voltage = self.static_voltage.value()
        self._static.set_voltage(voltage)
        self._static_on = True
        self._log(f"Static voltage {voltage:.3f} V.")

    def _static_stop(self) -> None:
        if self._static_on:
            self._static_on = False
            self._static.stop()
            self._log(f"Voice coil back to neutral ({self._neutral():.3f} V).")

    def _sawtooth_start(self) -> None:
        self._static_stop()
        self._sawtooth_stop()
        self._take_ao()
        frequency = self.saw_frequency.value()
        # One period in the buffer, so the continuous output has no jump where the buffer repeats
        self._sawtooth.start(
            amplitude=self.saw_amplitude.value(),
            offset=self.saw_offset.value(),
            frequency_hz=frequency,
            duration_s=1.0 / frequency,
            phase_deg=self.saw_phase.value(),
        )
        self._sawtooth_on = True
        self._log(f"Sawtooth {self.saw_range.text()} at {frequency:g} Hz.")

    def _sawtooth_stop(self) -> None:
        if self._sawtooth_on:
            self._sawtooth_on = False
            self._sawtooth.stop()
            self._log(f"Sawtooth stopped, voice coil back to neutral ({self._neutral():.3f} V).")

    def _sawtooth_defaults(self) -> None:
        self.saw_amplitude.setValue(0.480)
        self.saw_offset.setValue(0.470)
        self.saw_frequency.setValue(1.0)
        self.saw_phase.setValue(180.0)

    def _sawtooth_valid(self) -> bool:
        low = self.saw_offset.value() - self.saw_amplitude.value()
        high = self.saw_offset.value() + self.saw_amplitude.value()
        valid = max(abs(low), abs(high)) <= DEFAULT_MAX_ABS_VOLTAGE
        self.saw_range.setText(f"{low:.3f} V to {high:.3f} V")
        self.saw_range.setStyleSheet("" if valid else "color: red")
        self.saw_range.setToolTip("" if valid else f"Outside ±{DEFAULT_MAX_ABS_VOLTAGE} V")
        return valid

    # ----------------------------
    # Auto-calibration
    # ----------------------------
    def _on_frame_rate_changed(self, *_) -> None:
        name = self.frame_rate.currentText()
        if name in FRAME_RATES:
            self.forward_ms.setValue(FRAME_RATES[name])
        self._on_forward_changed()
        self._set_half_widths("Wide")
        self._update_controls()    # Forward scan and Camera exposure can only be typed in for Custom

    def _exposure_us(self, forward_ms: float) -> int:
        # Scan Width mode: the rolling shutter crosses the image in exposure * rows / scan width,
        # so exposure (μs) = 1000 * forward scan (ms) * scan width / rows. 1220 μs <-> 976 ms.
        return round(1000.0 * forward_ms * self.mda.scan_width / self.mmc.getImageHeight())

    def _on_forward_changed(self, *_) -> None:
        self._set_quietly(self.exposure_us, self._exposure_us(self.forward_ms.value()))
        self._new_file_name()

    def _on_exposure_changed(self, *_) -> None:
        forward = self.exposure_us.value() * self.mmc.getImageHeight() / (1000.0 * self.mda.scan_width)
        self._set_quietly(self.forward_ms, forward)
        self._on_forward_changed()      # back from the forward scan, in case it was limited to its range

    @staticmethod
    def _set_quietly(spin: QDoubleSpinBox, value: float) -> None:
        '''Set a value without its valueChanged signal (the two time fields set each other).'''
        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)

    def _rate_key(self) -> str:
        return "1 fps" if self.forward_ms.value() >= 500.0 else "5 fps"

    def _set_half_widths(self, kind: str) -> None:
        for spin, value in zip(self.half_widths, HALF_WIDTHS[self._rate_key()][kind]):
            spin.setValue(value)

    def _centers(self) -> np.ndarray:
        return np.array([c.value() for c in self.centers])

    def _bounds(self) -> list[tuple[float, float]]:
        bounds = [(c.value() - h.value(), c.value() + h.value()) for c, h in zip(self.centers, self.half_widths)]
        if any(high <= low for low, high in bounds):
            raise ValueError("Every half width must be larger than 0.")
        return bounds

    def _update_bounds_labels(self, *_) -> None:
        for (low_label, high_label), c, h in zip(self.bound_labels, self.centers, self.half_widths):
            low_label.setText(f"{c.value() - h.value():.5f}")
            high_label.setText(f"{c.value() + h.value():.5f}")
        start_low = self.centers[0].value() - self.half_widths[0].value()
        end_high = sum(c.value() + h.value() for c, h in zip(self.centers, self.half_widths))
        limit = DEFAULT_MAX_ABS_VOLTAGE
        ok = start_low >= -limit and end_high <= limit
        self.end_voltage.setText(
            f"Scan start ≥ {start_low:.3f} V, scan end ≤ {end_high:.3f} V" + ("" if ok else f", beyond ±{limit} V")
        )
        self.end_voltage.setStyleSheet("" if ok else "color: red")
        self.end_voltage.setToolTip("" if ok else f"Candidates beyond ±{limit} V are not output; they get the penalty.")

    def _choose_center_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Calibration file", str(self.daq.cali_path))
        if path:
            self._center_from_file(Path(path))

    def _center_from_file(self, path: Path) -> None:
        coefficients, samples, rms = cubic_from_calibration_file(path, self.daq.sample_rate)
        for spin, value in zip(self.centers, coefficients):
            spin.setValue(value)
        expected = round(self.daq.sample_rate * (self.forward_ms.value() + DEFAULT_FLYBACK_MS) / 1000.0)
        self._log(
            f"Bounds center from {path.name}: {samples} samples, fit RMS {1000 * rms:.2f} mV, "
            f"p = {np.round(coefficients, 7)}"
            + ("" if samples == expected else f". NB: {expected} samples expected for this frame rate.")
        )

    def _center_from_result(self) -> None:
        for spin, value in zip(self.centers, self._result.coefficients):
            spin.setValue(value)
        self._log("Bounds center = last result.")

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save folder", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def _new_file_name(self) -> None:
        name = self.frame_rate.currentText().replace(" ", "") if self.frame_rate.currentText() in FRAME_RATES \
            else f"{self.forward_ms.value():g}ms"
        self.file_name.setText(f"cal_{name}_{datetime.now():%Y%m%d_%H%M%S}.txt")

    def _output_path(self) -> Path:
        folder = Path(self.folder.text().strip())
        if not folder.is_dir():
            raise FileNotFoundError(f"Save folder does not exist: {folder}")
        name = self.file_name.text().strip()
        return folder / (name if name.endswith(".txt") else name + ".txt")

    def _setup_for_calibration(self, exposure_us: float) -> None:
        '''
        This is an instance function.
        The same Setup as the Acquisition panel (MDA.setup_sequence), with the channel of this panel,
        the given camera exposure, one frame and Saving off. The calibration then takes over the hardware from Setup.
        '''
        self._static_stop()
        self._sawtooth_stop()
        if self.mda._running:
            raise RuntimeError("Normal acquisition is running.")
        if self.mmc.isSequenceRunning():
            self.mmc.stopSequenceAcquisition()
            self._log("Live stopped.")

        channel, exposure = self.channel.currentText(), exposure_us / 1000.0   # MDA uses ms
        self.mda._setup = False
        printed = io.StringIO()
        with redirect_stdout(printed):     # setup_sequence prints its errors instead of raising them
            self.mda.setup_sequence(
                z_depth=self.mda.z_stepsize, channels=[channel], saving=False, exposure=exposure
            )
        if not self.mda._setup:
            raise RuntimeError(f"Setup failed. {printed.getvalue().strip()}")
        self._run_exposure = exposure
        self._log(f"Setup: channel {channel}, exposure {exposure_us:g} μs, Saving off.")

    def _automatic_start(self) -> None:
        bounds = self._bounds()
        output_path = self._output_path()
        self._run_bounds = np.array(bounds)
        self._setup_for_calibration(self.exposure_us.value())
        self._begin_run()
        try:
            self._job = start_automatic_calibration(
                self.daq,
                self.mda,
                acquisition_time_ms=self.forward_ms.value(),
                coefficient_bounds=bounds,
                output_path=output_path,
                preconditioning_cycles=self.warmup_cycles.value(),
                log=self._messages.put,
            )
        except Exception:
            self._end_run()
            raise
        self.plot.set_errors([])
        self.output_tabs.setCurrentWidget(self.plot)
        self.progress.setValue(0)
        self._show_status(f"Running: {output_path.name}")

    def _automatic_stop(self) -> None:
        self._job.stop()
        self._show_status("Stopping after this candidate, the best waveform so far will be saved…")

    def _automatic_cancel(self) -> None:
        self._job.cancel()
        self._show_status("Cancelling, no calibration file will be saved…")

    def _automatic_finished(self) -> None:
        job, self._job = self._job, None
        if job.error is None:
            self._result = job.result
            self._result_exposure = self._run_exposure
        self._end_run()
        self.plot.set_errors(job.calibrator.errors)
        if isinstance(job.error, CalibrationCancelled):
            self._show_status("Cancelled, no calibration file was saved.")
        elif job.error is not None:
            self._show_status(f"Failed: {job.error}", error=True)
        else:
            result = job.result
            ended = f"Stopped after {result.evaluations} candidates" if result.stopped_early else "Done"
            self._show_status(
                f"{ended}: best error {result.objective_error:.3f} px (candidate {result.best_evaluation}), "
                f"saved {result.file_path.name}"
            )
            low, high = self._run_bounds.T
            position = (result.coefficients - low) / (high - low)
            self._log(f"Best p0..p3 inside the bounds (0 = min, 1 = max): {np.round(position, 2)}")
            if np.any((position < 0.05) | (position > 0.95)):
                self._log("NB: a coefficient is at the edge of its bounds. Click Center from result and run this round again.")
        self._new_file_name()

    def _check_start(self) -> None:
        coefficients = self._result.coefficients if self._result is not None else self._centers()
        forward = self.forward_ms.value()
        self._setup_for_calibration(self.exposure_us.value())
        self._begin_run()
        self._check_errors = None

        def work():
            try:
                self._check_errors = check_preconditioning(
                    self.daq, self.mda, coefficients=coefficients, acquisition_time_ms=forward,
                    preconditioning_cycles=3, log=self._messages.put,
                )
            except Exception as exc:
                self._messages.put(f"Warm-up check failed: {exc}")

        self._check_thread = threading.Thread(target=work, daemon=True)
        self._check_thread.start()
        self._show_status("Warm-up check: 4 images of one waveform…")

    def _check_finished(self) -> None:
        self._check_thread = None
        self._end_run()
        errors = self._check_errors
        if errors is None:
            self._show_status("Warm-up check failed, see the Log.", error=True)
            return
        settled = float(np.mean(errors[2:]))
        difference = (errors[1] - settled) / settled
        advice = "1 warm-up cycle is enough" if abs(difference) <= 0.05 else "use 2 warm-up cycles"
        self._show_status(f"Warm-up check: image 2 differs from images 3-4 by {difference:+.1%}: {advice}.")

    def _generate_waveform(self) -> None:
        '''
        Save the Center coefficients as a calibration file (cubic forward scan + 24 ms flyback)
        for the forward scan time above. An existing file is not overwritten.
        The file becomes the result for Check warm-up, Center from result and Use result for acquisition.
        '''
        coefficients = self._centers()
        path = create_calibration_file(
            *coefficients,
            fps=1000.0 / (self.forward_ms.value() + DEFAULT_FLYBACK_MS),   # same timing as the calibration
            sample_rate_hz=self.daq.sample_rate,
            output_path=self._output_path(),
        )
        self._result = SimpleNamespace(coefficients=coefficients, file_path=path)
        self._result_exposure = self.exposure_us.value() / 1000.0
        voltage = load_calibration_file(path)
        self._show_status(
            f"Generated {path.name}: {voltage.size} samples, {voltage.min():.3f} V to {voltage.max():.3f} V"
        )
        self._log(f"p0..p3 = {coefficients.tolist()}, saved in {path.parent}")
        self._new_file_name()

    def _use_result(self) -> None:
        self.mda.cali_path = str(self._result.file_path)
        self.acquisition_panel.exposure_ms.setValue(self._result_exposure)
        self._log(
            f"Calibration file for acquisition: {self._result.file_path}. "
            f"Exposure in the Acquisition panel: {self._result_exposure:g} ms. Click Setup there before Start."
        )

    # ----------------------------
    # Shared helpers
    # ----------------------------
    def _begin_run(self) -> None:
        self._block_camera_events(True)
        self._update_controls(running=True)

    def _end_run(self) -> None:
        self._block_camera_events(False)
        self._update_controls(running=False)
        self._refresh_status()

    def _block_camera_events(self, block: bool) -> None:
        for name in CAMERA_EVENTS:
            signal = getattr(self.mmc.events, name)
            if not hasattr(signal, "block"):    # Qt backend: the events are already thread safe
                continue
            if block:
                signal.block()
            else:
                signal.unblock()

    def _running(self) -> bool:
        return self._job is not None or self._check_thread is not None

    def _update_controls(self, *_, running: bool | None = None) -> None:
        running = self._running() if running is None else running
        for widget in (self.static_voltage, self.static_set_btn, self.static_off_btn,
                       self.saw_amplitude, self.saw_offset, self.saw_frequency, self.saw_phase,
                       self.saw_stop_btn, self.saw_default_btn, self.check_btn, *self._inputs):
            widget.setEnabled(not running)
        custom = self.frame_rate.currentText() == "Custom"
        self.forward_ms.setEnabled(not running and custom)
        self.exposure_us.setEnabled(not running and custom)
        self.saw_start_btn.setEnabled(not running and self._sawtooth_valid())
        self.auto_start_btn.setEnabled(not running)
        self.auto_stop_btn.setEnabled(self._job is not None)
        self.auto_cancel_btn.setEnabled(self._job is not None)
        self.center_result_btn.setEnabled(not running and self._result is not None)
        self.use_btn.setEnabled(not running and self._result is not None)
        self._update_bounds_labels()

        # Main window: no Live/Snap while the calibration uses the camera, no Setup/Start while AO0 is in use
        self.image_frame.live_button.setEnabled(not running)
        self.image_frame.snap_button.setEnabled(not running)
        self.acquisition_panel.setEnabled(not (running or self._static_on or self._sawtooth_on))

    def _poll(self) -> None:
        while True:
            try:
                self._log(self._messages.get_nowait())
            except queue.Empty:
                break

        job = self._job
        if job is not None:
            calibrator = job.calibrator
            self.progress.setValue(job.evaluations)
            if len(calibrator.errors) != len(self.plot.errors):
                self.plot.set_errors(calibrator.errors)
                self.auto_status.setText(
                    f"Candidate {job.evaluations} / {job.max_evaluations}: error {job.current_error:.3f} px, "
                    f"best {job.best_error:.3f} px"
                )
            image = calibrator.last_image
            if image is not None and image is not self._shown_image:
                self._shown_image = image
                self.image_frame.preview._update_image(image)   # pymmcore-widgets 0.12.1 ImagePreview
            if job.done:
                self._automatic_finished()

        if self._check_thread is not None and not self._check_thread.is_alive():
            self._check_finished()

        self._ticks += 1
        if self._ticks % 5 == 0 and not self._running():
            self._refresh_status()

    def _refresh_status(self) -> None:
        if self._running():
            self.status.setText("Status:  AO0, ctr0 and camera: in use by this panel")
            return
        if self._static_on:
            ao = f"static {self.static_voltage.value():.3f} V"
        elif self._sawtooth_on:
            ao = f"sawtooth {self.saw_range.text()}"
        else:
            ao = "idle"
        items = [f"AO0: {ao}", f"Setup: {'done' if self.mda._setup else 'not done'}"]
        try:
            prop = lambda name: self.mmc.getProperty("Camera-1", name)
            items += [f"Exposure: {1000.0 * float(prop('Exposure')):g} μs",
                      *(f"{name}: {prop(name)}" for name in ("TriggerMode", "ScanMode", "ScanWidth"))]
        except Exception as exc:
            items.append(f"Camera: not readable ({exc})")
        self.status.setText("Status:  " + "  |  ".join(items))

    def _neutral(self) -> float:
        return float(np.asarray(self.daq.mirror_neutral_v).reshape(-1)[0])

    def _safely(self, action) -> None:
        try:
            action()
        except Exception as exc:
            self._show_status(f"Error: {exc}", error=True)
        self._update_controls()
        self._refresh_status()

    def _show_status(self, text: str, error: bool = False) -> None:
        self.auto_status.setText(text)
        self.auto_status.setStyleSheet("color: red" if error else "")
        if error:
            self.output_tabs.setCurrentWidget(self.log_view)
        self._log(text)

    def _log(self, text: str) -> None:
        self.log_view.appendPlainText(f"{datetime.now():%H:%M:%S}  {text}")
        self.log_view.moveCursor(QTextCursor.End)     # always show the newest line
        self.log_view.ensureCursorVisible()
