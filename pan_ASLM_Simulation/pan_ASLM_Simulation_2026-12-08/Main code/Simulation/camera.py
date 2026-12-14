'''
Simulated Teledyne Photometrics Kinetix "Camera-1" for main_sim.py: a Python camera device of UniMMCore
(pymmcore-plus 0.18.1), loaded by Simulation/sim.cfg. Micro-Manager does not need to be installed.

The properties have the names and values that the pan-ASLM code uses with the PVCAM device adapter:
    Exposure        exposure of a row (ms)
    TriggerMode     Internal Trigger (the frames follow each other) or Edge Trigger (one frame per rising edge on PFI12)
    ScanMode        Auto (all rows exposed together) or Scan Width (rolling shutter, ScanWidth rows at a time)
    ScanWidth       rows exposed at a time in Scan Width mode
    ScanDirection   Down (row 0 first), Up (last row first) or Down-Up Alternate
    Port            stored only (the images are always 16 bit)
3200 x 3200 pixels, uint16, without ROI or binning. The frames are timed and drawn by Simulation/instrument.py.

In Edge Trigger mode a snap waits SNAP_TIMEOUT_S for a trigger and then fails, as the real camera without triggers.

This descriptive text is last edited 12-04-2026.
'''

from __future__ import annotations

import itertools
import threading

import numpy as np
from pymmcore_plus.experimental.unicore import CameraDevice

from . import instrument
from .instrument import AUTO_READOUT_S, COLUMNS, ROWS

SNAP_TIMEOUT_S = 5.0


class SimKinetix(CameraDevice):
    '''
    The simulated Kinetix. A sequence or a snap arms the camera of the simulated microscope at once,
    as startContinuousSequenceAcquisition does on the real camera, so no trigger pulse is lost.

    This descriptive text is last edited 12-04-2026.
    '''

    def __init__(self):
        super().__init__()
        self._exposure = 10.0
        self._scan_width = 1
        self.register_property("TriggerMode", default_value="Internal Trigger",
                               allowed_values=("Internal Trigger", "Edge Trigger"))
        self.register_property("ScanMode", default_value="Auto", allowed_values=("Auto", "Scan Width"))
        self.register_property("ScanWidth", default_value=1, limits=(1, ROWS), property_type=int,
                               getter=lambda camera: camera._scan_width, setter=SimKinetix._set_scan_width)
        self.register_property("ScanDirection", default_value="Down",
                               allowed_values=("Down", "Up", "Down-Up Alternate"))
        self.register_property("Port", default_value="Dynamic Range",
                               allowed_values=("Sensitivity", "Speed", "Dynamic Range", "Sub-Electron"))

    def _set_scan_width(self, value) -> None:
        self._scan_width = int(value)

    def set_property_value(self, prop_name: str, value) -> None:
        '''Set a property and report it to the GUI (Camera Properties), as the C++ device adapters do.'''
        super().set_property_value(prop_name, value)
        self.core.events.propertyChanged.emit(self.get_label(), prop_name, str(self.get_property_value(prop_name)))

    def get_exposure(self) -> float:
        return self._exposure

    def set_exposure(self, exposure: float) -> None:
        self._exposure = float(exposure)

    def shape(self) -> tuple[int, int]:
        return (ROWS, COLUMNS)

    def dtype(self):
        return np.uint16

    def edge_trigger(self) -> bool:
        return self.get_property_value("TriggerMode") == "Edge Trigger"

    def frame_timing(self, number: int) -> tuple[float, float, bool, float]:
        '''
        Timing of frame number (0, 1, ... of a sequence): exposure of a row (s), time between rows
        (s, 0 = all rows together), last row first ("Up"), duration until the end of the last row (s).
        '''
        exposure = self._exposure / 1000.0
        direction = self.get_property_value("ScanDirection")
        up = direction == "Up" or (direction == "Down-Up Alternate" and number % 2 == 1)
        if self.get_property_value("ScanMode") == "Scan Width":
            line_time = exposure / self._scan_width
            return exposure, line_time, up, (ROWS - 1) * line_time + exposure
        return exposure, 0.0, up, exposure + AUTO_READOUT_S

    def start_sequence(self, n, get_buffer):
        '''Arm the camera now and return the frames (n frames, or until the sequence is stopped).'''
        microscope = instrument.microscope()
        token = microscope.arm_camera(self)
        return self._frames(microscope, token, n, get_buffer)

    def _frames(self, microscope, token, n, get_buffer):
        # A sequence runs in the acquisition thread of UniMMCore and ends when its stop_event is set.
        # A snap runs in the thread that called snapImage (no stop_event).
        stop = getattr(threading.current_thread(), "stop_event", None)
        try:
            for _ in itertools.count() if n is None else range(n):
                frame = microscope.next_frame(self, stop, None if stop is not None else SNAP_TIMEOUT_S)
                if frame is None:
                    return
                image = get_buffer((ROWS, COLUMNS), np.uint16)
                microscope.renderer.render(frame, image)
                yield {}
        finally:
            microscope.disarm_camera(token)
