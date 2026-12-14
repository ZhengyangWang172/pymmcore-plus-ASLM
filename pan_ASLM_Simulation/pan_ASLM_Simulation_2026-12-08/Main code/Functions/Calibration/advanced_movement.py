'''
Advanced Movement panel, for isotropic movement control, record and find a certain position.
'''

from __future__ import annotations

import threading
import time

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QComboBox, QDockWidget, QGridLayout, QLabel, QPushButton, QSpinBox, QWidget

AXES = "XYZ"
X_LIMITS_MM = (-40.0, 2.0)                  # X range of Calibrate Home (stages_movement.begin_set_home)
DEFAULT_STEPS_NM = (1_000, 1_000, 100)
STEP_INCREMENTS_NM = (100, 100, 10)
# Button texts (minus, plus) with the arrows of Stage Jog
ARROWS = (("-X ↓", "+X ↑"), ("-Y ←", "+Y →"), ("-Z ↓", "+Z ↑"))


class AdvancedMovementPanel(QWidget):
    '''
    The Advanced Movement panel.

    The inputs are:
        stage: the stages_movement object of the main window.
        blocked_widgets: widgets that also move the stage (Stage Jog, the Start button of the Acquisition panel).
            They are disabled while this panel moves the stage.

    A move runs in a background thread. A timer checks it every 100 ms. While the panel is shown, nothing moves
    and no acquisition runs, the timer also reads the position and the motor states every 0.5 s.

    '''

    def __init__(self, stage, blocked_widgets=(), parent=None):
        super().__init__(parent)
        self.stage = stage
        self.blocked_widgets = blocked_widgets
        self.records = []                    # recorded positions [x, y, z] (mm)
        self._motors_on = [False, False, False]
        self._acquiring = False
        self._thread = None                  # running move
        self._move_text = ""                 # what the running move does (the move thread updates it)
        self._done_text = ""
        self._move_error = None
        self._move_start = 0.0
        self._ticks = 0

        layout = QGridLayout(self)
        layout.addWidget(QLabel("Position (µm)"), 0, 1)
        layout.addWidget(QLabel("Step (nm)"), 0, 2)
        self.positions = []
        self.steps = []
        self.move_buttons = []
        for axis, name in enumerate(AXES):
            position = QLabel()
            position.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            step = QSpinBox()
            step.setRange(10, 1_000_000)
            step.setGroupSeparatorShown(True)
            step.setSingleStep(STEP_INCREMENTS_NM[axis])
            step.setValue(DEFAULT_STEPS_NM[axis])
            layout.addWidget(QLabel(name), axis + 1, 0)
            layout.addWidget(position, axis + 1, 1)
            layout.addWidget(step, axis + 1, 2)
            buttons = []
            for column, (text, direction) in enumerate(zip(ARROWS[axis], (-1, +1))):
                button = QPushButton(text)
                button.clicked.connect(lambda _=False, axis=axis, direction=direction:
                                       self._safely(lambda: self._jog(axis, direction)))
                layout.addWidget(button, axis + 1, 3 + column)
                buttons.append(button)
            self.positions.append(position)
            self.steps.append(step)
            self.move_buttons.append(buttons)

        self.record_btn = QPushButton("Record")
        self.record_btn.clicked.connect(lambda: self._safely(self._record))
        self.record_list = QComboBox()
        self.find_btn = QPushButton("Find")
        self.find_btn.clicked.connect(lambda: self._safely(self._find))
        layout.addWidget(self.record_btn, 4, 0)
        layout.addWidget(self.record_list, 4, 1, 1, 3)
        layout.addWidget(self.find_btn, 4, 4)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status, 5, 0, 1, 5)
        layout.setRowStretch(6, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._read_stage()

    # ----------------------------
    # Moves
    # ----------------------------
    def _jog(self, axis: int, direction: int) -> None:
        step_nm = direction * self.steps[axis].value()
        self._check_target(axis, self.stage.get_pos()[axis] + step_nm / 1e6)
        text = f"{AXES[axis]} {step_nm:+,} nm"
        self._start(text, f"Moved {text}.", lambda: self.stage.jog(axis, step_nm / 1e6))

    def _record(self) -> None:
        position = self.stage.get_pos()
        self.records.append(position)
        self.record_list.addItem(
            f"{len(self.records)}:  X {position[0]:.6f}  Y {position[1]:.6f}  Z {position[2]:.6f}"
        )
        self.record_list.setCurrentIndex(len(self.records) - 1)
        self._show_status(f"Recorded {len(self.records)}.")

    def _find(self) -> None:
        number = self.record_list.currentIndex() + 1
        x, y, z = self.records[number - 1]
        off = [AXES[axis] for axis in range(3) if not self.stage.isenabled(axis)]
        if off:
            raise ValueError(f"Not moved: the {', '.join(off)} motor is off. Find needs all motors on (Stage Jog).")
        for axis, value in enumerate((x, y, z)):
            self._check_target(axis, value)

        def work():
            self.stage.move_to([x, y, self.stage.get_pos()[2]])     # X and Y first, Z stays
            self._move_text = f"to record {number}: Z"
            self.stage.move_to([x, y, z])

        self._start(f"to record {number}: X and Y", f"At record {number}.", work)

    def _check_target(self, axis: int, value: float) -> None:
        if self.stage._boundary is None:
            raise ValueError("Not moved: the stage has no boundary (Calibrate Home was not finished). "
                             "Finish Calibrate Home in Stage Jog first.")
        low, high = X_LIMITS_MM if axis == 0 else self.stage._boundary[axis]
        if not low <= value <= high:
            raise ValueError(f"Not moved: {AXES[axis]} would be {value:.6f} mm, outside {low:g} .. {high:g} mm.")

    def _start(self, text: str, done_text: str, work) -> None:
        '''
        Run one move in a background thread. The move buttons and the blocked widgets are disabled until it ends.
        '''
        def run():
            try:
                work()
            except Exception as exc:
                self._move_error = exc

        self._move_text = text
        self._done_text = done_text
        self._move_error = None
        self._move_start = time.perf_counter()
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        for widget in self.blocked_widgets:
            widget.setEnabled(False)
        self._show_status(f"Moving {text} ...")

    def _move_finished(self) -> None:
        self._thread = None
        for widget in self.blocked_widgets:
            widget.setEnabled(True)
        if self._move_error is None:
            self._show_status(self._done_text)
        else:
            self._show_status(f"Move failed: {self._move_error}", error=True)
        self._read_stage()

    # ----------------------------
    # State
    # ----------------------------
    def set_acquisition_running(self, running: bool) -> None:
        '''
        Connected to acquisition_running_changed of the Acquisition panel.
        '''
        self._acquiring = running
        self._show_status("Acquisition running: no moves and no position reading." if running else "")
        self._update_controls()

    def _poll(self) -> None:
        self._ticks += 1
        if self._thread is not None:
            if self._thread.is_alive():
                self._show_status(f"Moving {self._move_text} ... {time.perf_counter() - self._move_start:.0f} s")
            else:
                self._move_finished()
        elif self._ticks % 5 == 0 and not self._acquiring and self.isVisible():
            self._read_stage()

    def _read_stage(self) -> None:
        '''
        Read the position and the motor states (stage.get_pos and stage.isenabled).
        '''
        try:
            position = self.stage.get_pos()
            self._motors_on = [bool(self.stage.isenabled(axis)) for axis in range(3)]
        except Exception as exc:
            self._show_status(f"Stage not readable: {exc}", error=True)
        else:
            for label, value in zip(self.positions, position):
                label.setText(f"{value * 1000:.3f}")       # mm -> µm
        self._update_controls()

    def _update_controls(self) -> None:
        idle = self._thread is None and not self._acquiring
        for axis, buttons in enumerate(self.move_buttons):
            for button in buttons:
                button.setEnabled(idle and self._motors_on[axis])
        self.record_btn.setEnabled(idle)
        self.record_list.setEnabled(idle)
        self.find_btn.setEnabled(idle and bool(self.records) and all(self._motors_on))

    def _safely(self, action) -> None:
        try:
            action()
        except Exception as exc:
            self._show_status(str(exc), error=True)
        self._update_controls()

    def _show_status(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet("color: red" if error else "")


def add_advanced_movement(window) -> QDockWidget:
    '''
    Add the Advanced Movement dock under Stage Jog in the main window.
    The dock is kept as window.advanced_movement_dock.
    '''
    stage_dock = next(dock for dock in window.findChildren(QDockWidget) if dock.windowTitle() == "Stage Jog")
    panel = AdvancedMovementPanel(window.stage, (stage_dock.widget(), window.acquisition_panel.start_btn))
    window.acquisition_panel.acquisition_running_changed.connect(panel.set_acquisition_running)
    dock = QDockWidget("Advanced Movement", window)
    dock.setWidget(panel)
    window.addDockWidget(Qt.LeftDockWidgetArea, dock)
    window.splitDockWidget(stage_dock, dock, Qt.Vertical)
    window.advanced_movement_dock = dock
    return dock


def advanced_movement() -> AdvancedMovementPanel:
    '''
    Show the Advanced Movement panel from the Debug Console. The first call adds it under Stage Jog.
    '''
    from .calibration_panel import main_window

    window = main_window()
    dock = getattr(window, "advanced_movement_dock", None)
    if dock is None:
        dock = add_advanced_movement(window)
    dock.show()
    dock.raise_()
    return dock.widget()
