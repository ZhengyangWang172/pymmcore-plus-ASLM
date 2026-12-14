'''
Calibration file of the normal acquisition, after the Calibration button above the camera display:

    Calibration file: [file name]  Browse…

The box shows the file that Setup plays on the voice coil (MDA.cali_path), also when it is changed elsewhere
(Use result for acquisition in the Calibration panel, or MDA.cali_path in the Debug Console).
The whole path is in the tooltip. The name is red when the file is not found on this computer.

Browse chooses another file, for example a result of the Calibration panel:
    - the file is checked: plain numbers within the voltage limit, longer than the 24 ms flyback
      (read_calibration_file). An invalid file is refused and nothing changes;
    - MDA.cali_path is set (this also sets DAQ.cali_path);
    - the Exposure of the Acquisition panel is set for the frame rate of the file:
      exposure = forward scan * ScanWidth / image rows (1.22 ms for a 1 fps file);
    - when Setup was done, Setup runs again (the Setup button of the Acquisition panel), so the new file is used
      at once. A scanning Live goes on with the new file (scan_live.py). If this Setup fails, Start waits for
      a Setup that works: the old file is never played with the new exposure.
Check a file with the scanning Live after Setup: without a sample, the scan line must be thin and even.
Browse is disabled during an acquisition.

main_tools.py adds the box. Without main_tools.py, the file can be set in the Debug Console:
    MDA.cali_path = r"E:\\...\\calibration file_1fps_24ms_2"      then set the Exposure and click Setup

This descriptive text is last edited 12-08-2026.
'''

from __future__ import annotations

from pathlib import Path

import numpy as np
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QWidget

from .calibration_io import CalibrationFileValidationError, load_calibration_file
from .config import DEFAULT_WAVEFORM_CONFIG
from .reticle import add_image_button
from qtpy.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QWidget
REFRESH_MS = 1000        # the box is compared with MDA.cali_path every second


def read_calibration_file(path, sample_rate_hz: float) -> tuple[np.ndarray, float]:
    '''
    Load a calibration file for the acquisition. Returns (voltages, forward scan time in ms).
    The file must hold plain numbers within the voltage limit (load_calibration_file) and be longer than
    the 24 ms flyback. Its length sets the frame period: forward scan = length - 24 ms.
    '''
    voltage = load_calibration_file(path)
    flyback_ms = DEFAULT_WAVEFORM_CONFIG.flyback_ms
    forward_ms = 1000.0 * voltage.size / sample_rate_hz - flyback_ms
    if forward_ms <= 0:
        raise CalibrationFileValidationError(f"{voltage.size} samples is not longer than the {flyback_ms:g} ms flyback.")
    return voltage, forward_ms


class CalibrationFileBox(QWidget):
    '''
    The label, the file box and the Browse button.

    The inputs are:
        mda: the Acquisition object of the main window (MDA).
        acquisition_panel: the Acquisition panel of the main window, for its Exposure and its Setup button.
    '''

    def __init__(self, mda, acquisition_panel, parent=None):
        super().__init__(parent)
        self.mda = mda
        self.acquisition_panel = acquisition_panel
        self._shown = None                   # (path, found) shown in the box

        self.file_box = QLineEdit()
        self.file_box.setReadOnly(True)
        self.file_box.setMinimumWidth(220)
        self.browse_btn = QPushButton("Browse…")
        self.browse_btn.clicked.connect(self.browse)
        
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)     # the camera display keeps the height
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Calibration file:"))
        layout.addWidget(self.file_box)
        layout.addWidget(self.browse_btn)

        acquisition_panel.acquisition_running_changed.connect(lambda running: self.browse_btn.setEnabled(not running))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.show_file)
        self._timer.start(REFRESH_MS)
        self.show_file()

    def show_file(self) -> None:
        path = Path(str(self.mda.cali_path))
        shown = (str(path), path.is_file())
        if shown == self._shown:
            return
        self._shown = shown
        self.file_box.setText(path.name)
        self.file_box.setToolTip(str(path))
        self.file_box.setStyleSheet("" if shown[1] else "color: red")

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Calibration file", str(self.mda.cali_path))
        if not path:
            return
        try:
            self.use_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "Calibration file", f"{Path(path).name} is not used.\n{exc}")

    def use_file(self, path) -> None:
        '''
        Use the file for the normal acquisition, as described in the module text.
        '''
        _, forward_ms = read_calibration_file(path, self.mda.DAQ_VC.sample_rate)
        exposure_us = round(1000.0 * forward_ms * self.mda.scan_width / self.mda.mmc.getImageHeight())
        self.mda.cali_path = str(path)
        self.acquisition_panel.exposure_ms.setValue(exposure_us / 1000.0)    # the panel is in ms
        self.show_file()
        print(f"Calibration file for acquisition: {path}. Exposure {exposure_us / 1000.0:g} ms.")
        if self.mda._setup:
            self.mda._setup = False             # the Setup with the old file is not used any more
            self.acquisition_panel.setup_btn.click()


def add_calibration_file(window) -> CalibrationFileBox:
    '''
    Add the calibration file box after the Calibration button. It is kept as window.calibration_file.
    '''
    box = CalibrationFileBox(window.MDA, window.acquisition_panel)
    add_image_button(window.image_frame, box)
    window.calibration_file = box
    return box
