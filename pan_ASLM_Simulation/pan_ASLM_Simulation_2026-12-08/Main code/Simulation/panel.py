'''
Simulator panel of main_sim.py. It is not part of the microscope software: it stands for what is done by hand
on the microscope and for the sample.

    Laser on by hand    the laser turned on at the AOTF/AOM, as for the calibration and for Live.
                        During a normal acquisition the DAQ lines switch the lasers, as on the microscope.
    Sample              Dye: the beam seen as a line (calibration); Beads: beads fixed to the stage;
                        None: camera noise only.
    Signal              peak signal in counts above the camera offset (100 counts).
    Stage by hand       move an axis whose motor is off (Stage Jog), as by hand on the microscope.
                        The Calibrate Home dialog gets the same control for Y.
    Status              AO0 and the waist row, the lasers that are on, the trigger pulses and the camera frames.

This descriptive text is last edited 12-04-2026.
'''

from __future__ import annotations

import time

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QWidget,
)

from . import instrument


class HandStage(QGroupBox):
    '''
    Move the stage by hand while the motor of an axis is off. The controller then reads the new position.

    The inputs are:
        axes: the axes shown (0 = X, 1 = Y, 2 = Z).
    '''

    def __init__(self, axes=(0, 1, 2), parent=None):
        super().__init__("Stage by hand (only while the motor is off)", parent)
        self.rows = []
        layout = QGridLayout(self)
        for row, axis in enumerate(axes):
            stage_axis = instrument.microscope().axes[axis]
            position = QLabel()
            target = QDoubleSpinBox()
            target.setRange(*stage_axis.travel)
            target.setDecimals(4)
            target.setSuffix(" mm")
            target.setValue(stage_axis.position())
            move = QPushButton("Move by hand")
            move.clicked.connect(lambda _=False, stage_axis=stage_axis, target=target:
                                 stage_axis.move_by_hand(target.value()))
            layout.addWidget(QLabel("XYZ"[axis]), row, 0)
            layout.addWidget(position, row, 1)
            layout.addWidget(target, row, 2)
            layout.addWidget(move, row, 3)
            self.rows.append((stage_axis, position, target, move))
        if 1 in axes:
            low, high = instrument.microscope().axes[1].travel
            layout.addWidget(QLabel(f"Y stops at the walls of the chamber ({low:g} and {high:g} mm)."),
                             len(axes), 0, 1, 4)
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def refresh(self) -> None:
        for stage_axis, position, _, move in self.rows:
            position.setText(f"{stage_axis.position():.6f} mm")
            move.setEnabled(not stage_axis.enabled)


class SimulatorPanel(QWidget):
    '''
    The Simulator panel (see the module text). The status is updated every 250 ms.

    This descriptive text is last edited 12-04-2026.
    '''

    def __init__(self, parent=None):
        super().__init__(parent)
        self.microscope = instrument.microscope()
        self.laser = QCheckBox("Laser on by hand")
        self.channel = QComboBox()
        self.channel.addItems(list(instrument.LASER_LINES))
        self.sample = QComboBox()
        self.sample.addItems(instrument.SAMPLES)
        self.sample.setCurrentText(self.microscope.sample)
        self.signal = QSpinBox()
        self.signal.setRange(0, 60000)
        self.signal.setSuffix(" counts")
        self.signal.setValue(int(self.microscope.signal))
        self.status = QLabel()
        self.status.setWordWrap(True)

        self.laser.toggled.connect(self._set_laser)
        self.channel.currentTextChanged.connect(self._set_laser)
        self.sample.currentTextChanged.connect(lambda text: setattr(self.microscope, "sample", text))
        self.signal.valueChanged.connect(lambda value: setattr(self.microscope, "signal", float(value)))

        laser_row = QHBoxLayout()
        laser_row.addWidget(self.laser)
        laser_row.addWidget(self.channel)
        laser_row.addStretch()
        sample_row = QHBoxLayout()
        sample_row.addWidget(self.sample)
        sample_row.addWidget(QLabel("Signal"))
        sample_row.addWidget(self.signal)
        sample_row.addStretch()
        layout = QFormLayout(self)
        layout.addRow("Laser", laser_row)
        layout.addRow("Sample", sample_row)
        layout.addRow(HandStage())
        layout.addRow(self.status)

        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def _set_laser(self) -> None:
        self.microscope.set_hand_laser(self.channel.currentText() if self.laser.isChecked() else None)

    def refresh(self) -> None:
        microscope = self.microscope
        now = time.perf_counter()
        voltage = float(microscope.voice_coil_ao.voltage([now])[0])
        lasers = [channel for channel, on in microscope.lasers([now]).items() if on[0]]
        camera = microscope.camera
        if camera is None:
            state = "idle"
        elif camera.edge_trigger():
            state = "waiting for trigger pulses (Edge Trigger)"
        else:
            state = "running (Internal Trigger)"
        self.status.setText(
            f"AO0: {voltage:.4f} V (waist at row {microscope.voice_coil.waist_row(voltage):.0f} when settled)\n"
            f"Lasers on: {', '.join(lasers) or 'none'}\n"
            f"Trigger pulses: {microscope.pulses}    Camera: {state}, {microscope.frames} frames, "
            f"{microscope.missed_triggers} missed triggers"
        )


def add_simulator_dock(window) -> QDockWidget:
    '''
    Add the Simulator dock next to the Debug Console of the main window. The dock is kept as window.simulator_dock.
    '''
    console_dock = next(dock for dock in window.findChildren(QDockWidget) if dock.windowTitle() == "Debug Console")
    dock = QDockWidget("Simulator", window)
    dock.setWidget(SimulatorPanel())
    window.addDockWidget(Qt.BottomDockWidgetArea, dock)
    window.splitDockWidget(console_dock, dock, Qt.Horizontal)
    window.simulator_dock = dock
    return dock


def add_hand_stage(dialog) -> None:
    '''
    Calibrate Home dialog: add the hand control for Y, the axis whose two edges are captured.
    '''
    dialog.layout().addWidget(HandStage(axes=(1,)))
