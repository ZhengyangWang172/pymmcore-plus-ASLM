'''
The simulated pan-ASLM: what the simulated DAQ card, stage controller and camera of main_sim.py are connected to.

    Wiring (the addresses of VoiceCoil_nidaqmx)
        Dev1/ao0                    -> voice coil: the position of the light-sheet waist along the camera rows
        Dev1/ctr0 output (PFI12)    -> camera trigger (Edge Trigger), and the start trigger of the AO tasks
        camera output               -> Dev1/port0/line0 (frame callback of Acquisition: falling edge = end of a frame)
                                       and Dev1/PFI0 (sample clock of the laser lines when several channels are used)
        Dev1/port0/line24, 23, 20, 19, 18 -> lasers 488, 560, 595, 640, 775 nm
        Dev1/port0/line30           -> blanking: a laser line only lights while the blanking line is high
        Laser on by hand            -> the laser turned on at the AOTF/AOM (Simulator panel), without the DAQ lines

    Voice coil
        AO0 -> second-order response (150 Hz, damping 0.6) -> waist row.
        VOICE_COIL_CUBIC is the voltage that puts the waist on the row fraction u of an "Up" scan (u = 0: the last
        image row, u = 1: row 0). It is the perfect calibration if the voice coil had no response time.
        AO0 starts at the neutral voltage 0.725 V.

    Camera (Kinetix-like: 3200 x 3200 pixels of 0.2 µm, uint16; the properties are in camera.py)
        Scan Width mode: the rows are exposed one after the other, ScanWidth rows at a time: the row with scan index
        k starts at start + k * Exposure / ScanWidth and is exposed for Exposure. Auto mode: all rows together.
        "Up" scans from the last row to row 0.
        Edge Trigger: a frame starts at a rising edge on PFI12. An edge during a frame is missed.
        Internal Trigger: the frames follow each other, at most 10 per second.

    Images: offset 100 counts, read noise 2 counts, shot noise.
        Dye:   the beam in dye solution, seen as a line along the rows (column 1605, 11 px tilt over the image).
               Its FWHM is 3.7 px where the waist is on the exposed row and grows with the distance to the waist
               (Rayleigh range 17 px); its peak falls as it widens.
        Beads: beads fixed to the stage, in three colors (488 nm; 560 and 595 nm; 640 and 775 nm). A bead lights
               where the light sheet crosses it; the sheet is as thick as the line of the Dye sample is wide.
        None:  noise only.
        Every row is lit by the lasers that are on during its exposure.

    Stage: X, Y, Z axes with trapezoidal moves (X, Y 5 mm/s, Z 1 mm/s). A motor that is off can be moved by hand.
        Y stops at the walls of the chamber (0.4 and 17.9 mm).

All times are time.perf_counter() seconds. Hardware events (trigger pulses, frames) carry their exact times,
so the images do not depend on how late a thread runs.

This descriptive text is last edited 12-04-2026.
'''

from __future__ import annotations

import bisect
from dataclasses import dataclass
import heapq
import itertools
import math
import queue
import threading
import time
import traceback

import numpy as np
from scipy import signal

# ----------------------------
# Wiring
# ----------------------------
VOICE_COIL_AO = "dev1/ao0"
CAMERA_TRIGGER = "dev1/pfi12"
CAMERA_OUTPUTS = ("dev1/port0/line0", "dev1/pfi0")
LASER_LINES = {
    "488": "dev1/port0/line24", "560": "dev1/port0/line23", "595": "dev1/port0/line20",
    "640": "dev1/port0/line19", "775": "dev1/port0/line18",
}
BLANKING_LINE = "dev1/port0/line30"

# ----------------------------
# Voice coil and beam
# ----------------------------
NEUTRAL_V = 0.725
# Two 1 fps calibrations of the pan-ASLM: the voice coil follows the first one exactly (before its response time),
# main_sim.py makes the calibration file the simulation starts with from the second one.
VOICE_COIL_CUBIC = (0.467645, 0.539973, -0.0469982, -0.0197759)
START_CALIBRATION_CUBIC = (0.467897, 0.553756, -0.0647667, -0.0162179)
VOICE_COIL_HZ = 150.0
VOICE_COIL_DAMPING = 0.6
AO_RATE_HZ = 10000.0
WAIST_FWHM_PX = 3.7
RAYLEIGH_PX = 17.0
FOUR_LN2 = 4 * math.log(2)

# ----------------------------
# Camera and sample
# ----------------------------
ROWS = COLUMNS = 3200
PIXEL_UM = 0.2
OFFSET = 100.0
READ_NOISE = 2.0
AUTO_READOUT_S = 0.012          # Auto scan mode: readout after the exposure
MIN_FRAME_INTERVAL_S = 0.1      # Internal Trigger: at most 10 frames per second
LINE_COLUMN = 1605.0
LINE_TILT_PX = 11.0
LINE_BAND_PX = 80               # columns computed on each side of the line
CHANNEL_GAIN = {"488": 1.0, "560": 0.9, "595": 0.8, "640": 0.7, "775": 0.5}
BEAD_COLOR = {"488": 0, "560": 1, "595": 1, "640": 2, "775": 2}
BEADS_PER_UM3 = 0.0005
BEAD_CELL_UM = (100.0, 100.0, 10.0)
BEAD_SIGMA_PX = 1.3
SAMPLES = ("Dye", "Beads", "None")

# ----------------------------
# Stage
# ----------------------------
STAGE_START_MM = (-20.0, 6.0, 0.0)
STAGE_TRAVEL_MM = ((-45.0, 25.0), (0.4, 17.9), (-1.0, 6.0))
STAGE_SPEED_MM_S = (5.0, 5.0, 1.0)
STAGE_ACCELERATION_MM_S2 = (50.0, 50.0, 20.0)
STAGE_SETTLE_S = 0.01


class EventClock(threading.Thread):
    '''
    Runs the timed hardware events (counter pulses, edges of the camera output) at their times, in time order.
    The function gets the exact time of its event as first argument.
    '''

    def __init__(self):
        super().__init__(name="Simulated hardware clock", daemon=True)
        self._events = []
        self._numbers = itertools.count()       # keeps the order of events at the same time
        self._condition = threading.Condition()

    def call_at(self, when: float, function, *args) -> None:
        with self._condition:
            heapq.heappush(self._events, (when, next(self._numbers), function, args))
            self._condition.notify()

    def run(self) -> None:
        while True:
            with self._condition:
                while not self._events:
                    self._condition.wait()
                when, _, function, args = self._events[0]
                wait = when - time.perf_counter()
                if wait > 0.02:
                    self._condition.wait(wait - 0.015)      # an earlier new event wakes the clock up
                    continue
                if wait <= 0:
                    heapq.heappop(self._events)
            if wait > 0:
                time.sleep(wait)                            # the last ms with the precise sleep
                continue
            try:
                function(when, *args)
            except Exception:
                traceback.print_exc()


class AnalogOutput:
    '''
    The voltage of one AO channel over time: a list of programs, each from its start time on.
    A program holds a voltage, or plays a waveform at its sample rate once (then holds the last sample) or repeated.
    '''

    def __init__(self, voltage: float = 0.0):
        self._lock = threading.Lock()
        self._starts = [-np.inf]
        self._programs = [(float(voltage),)]

    def hold(self, when: float, voltage: float) -> None:
        self._add(when, (float(voltage),))

    def play(self, when: float, waveform, rate: float, repeat: bool) -> None:
        self._add(when, (np.asarray(waveform, dtype=float).ravel(), float(rate), bool(repeat)))

    def stop(self, when: float) -> None:
        '''The output keeps the voltage it has at this time.'''
        self.hold(when, self.voltage([when])[0])

    def voltage(self, times) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        with self._lock:
            starts, programs = self._starts[:], self._programs[:]
        index = np.maximum(np.searchsorted(starts, times, side="right") - 1, 0)
        out = np.empty(times.shape)
        for i in np.unique(index):
            mask = index == i
            if len(programs[i]) == 1:
                out[mask] = programs[i][0]
                continue
            waveform, rate, repeat = programs[i]
            sample = np.maximum(np.floor((times[mask] - starts[i]) * rate + 1e-6).astype(np.int64), 0)
            out[mask] = waveform[sample % waveform.size if repeat else np.minimum(sample, waveform.size - 1)]
        return out

    def _add(self, when: float, program: tuple) -> None:
        with self._lock:
            i = bisect.bisect_right(self._starts, when)
            self._starts.insert(i, when)
            self._programs.insert(i, program)
            while len(self._starts) > 2 and self._starts[1] < when - 60.0:      # one minute of history
                del self._starts[0], self._programs[0]


class VoiceCoil:
    '''
    The voice coil on AO0: its second-order response to the voltage, and the row of the light-sheet waist.
    The response is computed at the AO sample rate when a frame needs it (the frames come in time order).
    '''

    def __init__(self, ao: AnalogOutput):
        self.ao = ao
        w0 = 2 * np.pi * VOICE_COIL_HZ
        b, a, _ = signal.cont2discrete(
            ([w0 ** 2], [1.0, 2 * VOICE_COIL_DAMPING * w0, w0 ** 2]), 1 / AO_RATE_HZ, method="zoh"
        )
        self._b, self._a = np.ravel(b), np.ravel(a)
        self._settled = signal.lfilter_zi(self._b, self._a)     # filter state at 1 V, settled
        self._lock = threading.Lock()
        self._sample = None                                     # last computed sample: time sample / AO_RATE_HZ
        self._state = None
        self._times = self._positions = None
        # The cubic is monotonic for u from -1 to 2: invert it by interpolation
        self._u = np.linspace(-1.0, 2.0, 30001)
        self._v = np.polynomial.polynomial.polyval(self._u, VOICE_COIL_CUBIC)

    def waist_row(self, position) -> np.ndarray:
        '''Image row of the waist for a coil position (in V, as the AO0 voltage after the response).'''
        return ROWS - 1 - ROWS * np.interp(position, self._v, self._u)

    def positions(self, times) -> np.ndarray:
        '''Coil position (V) at the given times.'''
        times = np.asarray(times, dtype=float)
        first, last = float(times.min()), float(times.max())
        with self._lock:
            if self._sample is None or first - self._sample / AO_RATE_HZ > 2.0:
                # After a pause the coil has settled: start again 1 s before the first time
                self._sample = int((first - 1.0) * AO_RATE_HZ)
                voltage = float(self.ao.voltage([self._sample / AO_RATE_HZ])[0])
                self._state = self._settled * voltage
                self._times, self._positions = np.array([self._sample / AO_RATE_HZ]), np.array([voltage])
            end = int(np.ceil(last * AO_RATE_HZ)) + 1
            if end > self._sample:
                t = np.arange(self._sample + 1, end + 1) / AO_RATE_HZ
                x, self._state = signal.lfilter(self._b, self._a, self.ao.voltage(t), zi=self._state)
                keep = self._times >= first - 1.0
                self._times = np.concatenate([self._times[keep], t])
                self._positions = np.concatenate([self._positions[keep], x])
                self._sample = end
            return np.interp(times, self._times, self._positions)


class DigitalLines:
    '''The state of the digital lines over time. A line is low before its first change.'''

    def __init__(self):
        self._lock = threading.Lock()
        self._changes = {}          # line -> (times, values)

    def set(self, when: float, line: str, value: bool) -> None:
        with self._lock:
            times, values = self._changes.setdefault(line, ([], []))
            i = bisect.bisect_right(times, when)
            times.insert(i, when)
            values.insert(i, bool(value))
            if len(times) > 10000:
                del times[:5000], values[:5000]

    def value(self, line: str, times) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        with self._lock:
            change_times, values = (list(part) for part in self._changes.get(line, ([], [])))
        if not change_times:
            return np.zeros(times.shape, dtype=bool)
        index = np.searchsorted(change_times, times, side="right") - 1
        return (index >= 0) & np.asarray(values)[np.maximum(index, 0)]


class Axis:
    '''
    One stage axis. A move follows a trapezoidal velocity profile; position() is the profile position
    (the reference position of the ACS controller). While the motor is off the axis can be moved by hand.
    '''

    def __init__(self, position: float, speed: float, acceleration: float, travel: tuple):
        self.speed = speed
        self.acceleration = acceleration
        self.travel = travel
        self.enabled = True
        self._lock = threading.Lock()
        self._start = self._target = float(position)
        self._t0 = self._ramp = self._peak = self._duration = 0.0

    def position(self, when: float | None = None) -> float:
        with self._lock:
            dt = (time.perf_counter() if when is None else when) - self._t0
            if dt >= self._duration:
                return self._target
            if dt <= 0:
                return self._start
            distance = abs(self._target - self._start)
            if dt < self._ramp:
                travelled = 0.5 * self.acceleration * dt ** 2
            elif dt < self._duration - self._ramp:
                travelled = 0.5 * self._peak * self._ramp + self._peak * (dt - self._ramp)
            else:
                travelled = distance - 0.5 * self.acceleration * (self._duration - dt) ** 2
            return self._start + math.copysign(travelled, self._target - self._start)

    def move(self, target: float) -> None:
        '''Start a move to target now (from where the axis is, also during a move).'''
        now = time.perf_counter()
        start = self.position(now)
        distance = abs(target - start)
        ramp = min(self.speed / self.acceleration, math.sqrt(distance / self.acceleration))
        peak = self.acceleration * ramp
        with self._lock:
            self._start, self._target, self._t0 = start, float(target), now
            self._ramp, self._peak = ramp, peak
            self._duration = 2 * ramp + ((distance - peak * ramp) / peak if peak > 0 else 0.0)

    def moving(self) -> bool:
        return time.perf_counter() < self._t0 + self._duration

    def in_position(self) -> bool:
        return self.enabled and time.perf_counter() >= self._t0 + self._duration + STAGE_SETTLE_S

    def halt(self) -> None:
        '''Stop where the axis is (the motor was turned off).'''
        self._place(self.position())

    def move_by_hand(self, position: float) -> None:
        '''Move the axis by hand (motor off). The axis stops at the ends of its travel.'''
        self._place(float(np.clip(position, *self.travel)))

    def _place(self, position: float) -> None:
        with self._lock:
            self._start = self._target = position
            self._t0, self._duration = time.perf_counter(), 0.0


@dataclass(frozen=True)
class Frame:
    '''
    One camera frame: start time, exposure of a row (s), time between rows (s, 0 = all rows together),
    last row first ("Up"), duration (s) and the stage position (mm) at the start.
    '''
    start: float
    exposure: float
    line_time: float
    up: bool
    duration: float
    stage: tuple

    @property
    def end(self) -> float:
        return self.start + self.duration


class Microscope:
    '''
    The simulated pan-ASLM. One instance (microscope()) is shared by the simulated nidaqmx, acspy and camera.

    The DAQ card writes AO0 and the digital lines, sends its counter pulses to edge() and listens to the edges
    (listen()). The camera arms itself (arm_camera) and gets its frames from next_frame(); the renderer makes
    the images. The Simulator panel sets the sample, the signal and the laser on by hand.

    This descriptive text is last edited 12-04-2026.
    '''

    def __init__(self):
        self.clock = EventClock()
        self.clock.start()
        self.voice_coil_ao = AnalogOutput(NEUTRAL_V)
        self.voice_coil = VoiceCoil(self.voice_coil_ao)
        self.lines = DigitalLines()
        self.axes = [Axis(*settings) for settings in
                     zip(STAGE_START_MM, STAGE_SPEED_MM_S, STAGE_ACCELERATION_MM_S2, STAGE_TRAVEL_MM)]
        self.renderer = Renderer(self)
        self.sample = "Dye"
        self.signal = 300.0         # peak counts above the offset
        self.pulses = 0             # rising edges on PFI12
        self.frames = 0             # frames exposed by the camera
        self.missed_triggers = 0    # trigger edges during a frame
        self.camera = None          # armed camera (a sequence or a snap runs)
        self._other_ao = {}
        self._listeners = []
        self._lock = threading.Lock()
        self._token = None
        self._queue = queue.Queue()
        self._busy_until = -np.inf
        self._last_start = -np.inf
        self._frame_number = 0

    # ----------------------------
    # Wiring
    # ----------------------------
    def analog_output(self, channel: str) -> AnalogOutput:
        '''The output of an AO channel. Only AO0 is connected (voice coil).'''
        if channel == VOICE_COIL_AO:
            return self.voice_coil_ao
        with self._lock:
            return self._other_ao.setdefault(channel, AnalogOutput())

    def listen(self, callback) -> None:
        '''callback(when, terminal, rising) gets every edge.'''
        with self._lock:
            self._listeners.append(callback)

    def unlisten(self, callback) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def edge(self, when: float, terminal: str, rising: bool) -> None:
        '''A rising or falling edge on a terminal (counter output or camera output) at time when.'''
        if terminal == CAMERA_TRIGGER and rising:
            self.pulses += 1
            self._trigger_camera(when)
        with self._lock:
            listeners = self._listeners[:]
        for callback in listeners:
            callback(when, terminal, rising)

    def lasers(self, times) -> dict:
        '''For each laser: on or off (bool array) at the given times.'''
        blanking = self.lines.value(BLANKING_LINE, times)
        return {channel: (blanking & self.lines.value(line, times)) | self.lines.value("hand " + channel, times)
                for channel, line in LASER_LINES.items()}

    def set_hand_laser(self, channel: str | None) -> None:
        '''Turn a laser on by hand (None: off).'''
        now = time.perf_counter()
        for name in LASER_LINES:
            self.lines.set(now, "hand " + name, name == channel)

    # ----------------------------
    # Camera
    # ----------------------------
    def arm_camera(self, camera):
        '''The camera waits for frames (a sequence or a snap starts). Returns the token for disarm_camera.'''
        with self._lock:
            self.camera = camera
            self._token = object()
            self._queue = queue.Queue()
            self._frame_number = 0
            return self._token

    def disarm_camera(self, token) -> None:
        with self._lock:
            if self._token is token:
                self.camera = self._token = None

    def next_frame(self, camera, stop: threading.Event | None, timeout: float | None) -> Frame | None:
        '''
        Wait for the next frame of the armed camera and return it after its last row is exposed.
        Edge Trigger: the frame of the next trigger edge. Internal Trigger: the frame after the previous one.
        Returns None when stop is set, raises TimeoutError after timeout s without a trigger.
        '''
        if camera.edge_trigger():
            deadline = None if timeout is None else time.perf_counter() + timeout
            while True:
                try:
                    frame = self._queue.get(timeout=0.05)
                    break
                except queue.Empty:
                    if stop is not None and stop.is_set():
                        return None
                    if deadline is not None and time.perf_counter() > deadline:
                        raise TimeoutError(f"No trigger within {timeout:g} s (TriggerMode is Edge Trigger).")
        else:
            start = max(time.perf_counter(), self._busy_until, self._last_start + MIN_FRAME_INTERVAL_S)
            frame = self._start_frame(start, camera)
        while (wait := frame.end - time.perf_counter()) > 0:
            if stop is None:
                time.sleep(min(wait, 0.05))
            elif stop.wait(min(wait, 0.05)):
                return None
        return frame

    def _trigger_camera(self, when: float) -> None:
        camera = self.camera
        if camera is None or not camera.edge_trigger():
            return
        if when < self._busy_until - 1e-9:
            self.missed_triggers += 1
            return
        self._queue.put(self._start_frame(when, camera))

    def _start_frame(self, when: float, camera) -> Frame:
        exposure, line_time, up, duration = camera.frame_timing(self._frame_number)
        frame = Frame(when, exposure, line_time, up, duration, tuple(axis.position(when) for axis in self.axes))
        self._frame_number += 1
        self.frames += 1
        self._busy_until = frame.end
        self._last_start = when
        self.clock.call_at(when, self._camera_output, True)
        self.clock.call_at(frame.end, self._camera_output, False)
        return frame

    def _camera_output(self, when: float, high: bool) -> None:
        for terminal in CAMERA_OUTPUTS:
            self.edge(when, terminal, high)


class Renderer:
    '''The camera images of the simulated microscope (see the module text).'''

    def __init__(self, microscope: Microscope):
        self.microscope = microscope
        self._rng = np.random.default_rng()
        self._noise = None          # noise frames, made for the first image
        self._cells = {}            # beads of each cell of the sample

    def render(self, frame: Frame, image: np.ndarray) -> None:
        '''Fill image (ROWS x COLUMNS, uint16) with the frame.'''
        microscope = self.microscope
        rows = np.arange(ROWS)
        scan = ROWS - 1 - rows if frame.up else rows
        starts = frame.start + scan * frame.line_time
        # Waist row during the exposure of every row, every 0.3 ms (at most 8 times)
        count = int(np.clip(np.ceil(frame.exposure / 0.0003), 1, 8))
        times = starts[:, None] + frame.exposure * (np.arange(count) + 0.5) / count
        positions = microscope.voice_coil.positions(times.ravel()).reshape(times.shape)
        waist = microscope.voice_coil.waist_row(positions)
        width = (WAIST_FWHM_PX * np.sqrt(1 + ((waist - rows[:, None]) / RAYLEIGH_PX) ** 2)).astype(np.float32)
        lasers = microscope.lasers(starts + frame.exposure / 2)

        self._fill_noise(image)
        if microscope.sample == "Dye":
            self._draw_line(image, width, lasers)
        elif microscope.sample == "Beads":
            self._draw_beads(image, width, lasers, frame.stage)

    def _fill_noise(self, image: np.ndarray) -> None:
        if self._noise is None:
            noise = OFFSET + 0.5 + READ_NOISE * self._rng.standard_normal((ROWS, COLUMNS), dtype=np.float32)
            noise = np.clip(noise, 0, 65535).astype(np.uint16)
            self._noise = [noise, np.ascontiguousarray(noise[:, ::-1]), np.ascontiguousarray(noise.T)]
        noise = self._noise[self._rng.integers(3)]
        shift = int(self._rng.integers(ROWS))
        image[:ROWS - shift] = noise[shift:]
        image[ROWS - shift:] = noise[:shift]

    def _draw_line(self, image: np.ndarray, width: np.ndarray, lasers: dict) -> None:
        gain = sum(CHANNEL_GAIN[channel] * on for channel, on in lasers.items()).astype(np.float32)
        if not gain.any():
            return
        center = (LINE_COLUMN + LINE_TILT_PX * (np.arange(ROWS) / ROWS - 0.5)).astype(np.float32)
        first = int(LINE_COLUMN - LINE_TILT_PX / 2) - LINE_BAND_PX
        columns = np.arange(first, first + 2 * LINE_BAND_PX + int(LINE_TILT_PX) + 1, dtype=np.float32)
        # Gaussian of FWHM width; its peak falls as it widens (the same power in every row)
        profile = (WAIST_FWHM_PX / width)[:, :, None] * np.exp(
            -FOUR_LN2 * ((columns - center[:, None, None]) / width[:, :, None]) ** 2
        )
        line = np.float32(self.microscope.signal) * gain[:, None] * profile.mean(axis=1)
        self._add(image, np.s_[:, first:first + columns.size], line)

    def _draw_beads(self, image: np.ndarray, width: np.ndarray, lasers: dict, stage: tuple) -> None:
        x_um, y_um, z_um = (1000.0 * position for position in stage)
        beads = self._beads_near(x_um, y_um, z_um)
        rows = (beads[:, 1] - y_um) / PIXEL_UM + ROWS / 2
        columns = (beads[:, 0] - x_um) / PIXEL_UM + COLUMNS / 2
        inside = (rows >= 0) & (rows < ROWS) & (columns >= 0) & (columns < COLUMNS)
        beads, rows, columns = beads[inside], rows[inside], columns[inside]
        row = rows.astype(int)
        sheet_px = width[row].mean(axis=1)
        gain = np.zeros(len(beads))
        for channel, on in lasers.items():
            gain += CHANNEL_GAIN[channel] * on[row] * (beads[:, 3] == BEAD_COLOR[channel])
        peak = (self.microscope.signal * gain * WAIST_FWHM_PX / sheet_px
                * np.exp(-FOUR_LN2 * ((beads[:, 2] - z_um) / (sheet_px * PIXEL_UM)) ** 2))
        bright = peak > 1.0
        for r, c, amplitude in zip(rows[bright], columns[bright], peak[bright]):
            spot_rows = np.arange(max(int(r) - 4, 0), min(int(r) + 5, ROWS))
            spot_columns = np.arange(max(int(c) - 4, 0), min(int(c) + 5, COLUMNS))
            spot = amplitude * np.exp(-((spot_rows[:, None] - r) ** 2 + (spot_columns[None, :] - c) ** 2)
                                      / (2 * BEAD_SIGMA_PX ** 2))
            self._add(image, np.s_[spot_rows[0]:spot_rows[-1] + 1, spot_columns[0]:spot_columns[-1] + 1],
                      spot.astype(np.float32))

    def _beads_near(self, x_um: float, y_um: float, z_um: float) -> np.ndarray:
        '''Beads (x, y, z in µm, color) of the cells around the field of view, within 10 µm of the light sheet.'''
        half = (COLUMNS / 2 * PIXEL_UM, ROWS / 2 * PIXEL_UM, 10.0)
        ranges = [range(math.floor((center - h) / size), math.floor((center + h) / size) + 1)
                  for center, h, size in zip((x_um, y_um, z_um), half, BEAD_CELL_UM)]
        return np.concatenate([self._cell(key) for key in itertools.product(*ranges)])

    def _cell(self, key: tuple) -> np.ndarray:
        if key not in self._cells:
            rng = np.random.default_rng([k + 2 ** 31 for k in key])     # the same beads every time
            count = rng.poisson(BEADS_PER_UM3 * math.prod(BEAD_CELL_UM))
            corner = np.array(key) * BEAD_CELL_UM
            self._cells[key] = np.column_stack(
                [corner + rng.random((count, 3)) * BEAD_CELL_UM, rng.integers(0, 3, count)]
            )
        return self._cells[key]

    def _add(self, image: np.ndarray, region, counts: np.ndarray) -> None:
        '''Add a signal (counts) with shot noise to a region of the image.'''
        noisy = counts + np.sqrt(counts) * self._rng.standard_normal(counts.shape, dtype=np.float32)
        image[region] = np.clip(image[region] + noisy, 0, 65535)


_microscope = None
_microscope_lock = threading.Lock()


def microscope() -> Microscope:
    '''The simulated microscope, made at the first call.'''
    global _microscope
    with _microscope_lock:
        if _microscope is None:
            _microscope = Microscope()
        return _microscope
