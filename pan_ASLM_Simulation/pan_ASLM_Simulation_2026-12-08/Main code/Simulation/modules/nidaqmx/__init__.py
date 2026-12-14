'''
Simulated nidaqmx (the NI-DAQmx Python API) for main_sim.py: the part the pan-ASLM code uses, on the simulated
card Dev1 of Simulation/instrument.py. It behaves as NI-DAQmx does:

    AO      With a sample clock the task plays its buffer at the sample rate, once (FINITE) or repeated
            (CONTINUOUS). With a digital start trigger it waits for the first edge; a retriggerable finite task
            plays its buffer again on every edge after the end of the previous play.
            Without a sample clock, write() sets the voltage at once. A stopped output keeps its voltage.
    CO      Pulses at freq with duty_cycle: samps_per_chan pulses (FINITE) or until stop() (CONTINUOUS).
            ctr0 drives PFI12 (ctr1 PFI13, ...).
    DO      Without a sample clock, write() sets the lines at once. With an external sample clock (source)
            the next sample of the buffer is written at every active clock edge (CONTINUOUS: the buffer repeats).
    DI      Change detection calls the callbacks of register_signal_event on the detected edges, in its own
            thread (as the event thread of NI-DAQmx).
    Two running tasks cannot use the same physical channel: error -50103 (the specified resource is reserved).
    A closed task cannot be used: error -200088. Starting a running task: error -200479.

Only Dev1 exists. The voltages are not limited here (the calibration code limits them).

This descriptive text is last edited 12-04-2026.
'''

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
import warnings

import numpy as np

from Simulation.instrument import microscope

from . import constants, errors
from .constants import AcquisitionType, Edge, LineGrouping, Signal
from .errors import DaqError, DaqWarning

COUNTER_OUTPUTS = {"dev1/ctr0": "dev1/pfi12", "dev1/ctr1": "dev1/pfi13", "dev1/ctr2": "dev1/pfi14",
                   "dev1/ctr3": "dev1/pfi15"}

_reserved = {}                      # physical channel -> running task
_reserved_lock = threading.Lock()
_task_numbers = itertools.count()
_signal_events = queue.Queue()      # (callback, arguments) of the DI events


def _names(channels: str) -> list[str]:
    '''Physical channel or terminal names: lowercase, without the leading "/", one per comma.'''
    return [name.strip().lower().lstrip("/") for name in str(channels).split(",") if name.strip()]


def _run_signal_events() -> None:
    while True:
        callback, arguments = _signal_events.get()
        try:
            callback(*arguments)
        except Exception:
            traceback.print_exc()


threading.Thread(target=_run_signal_events, name="Simulated DAQmx events", daemon=True).start()


class Task:
    '''
    A simulated NI-DAQmx task on Dev1, with one kind of channels (ao, co, do or di).

    This descriptive text is last edited 12-04-2026.
    '''

    def __init__(self, new_task_name: str = ""):
        self.name = new_task_name or f"_unnamedTask<{next(_task_numbers)}>"
        self.ao_channels = _AOChannels(self)
        self.co_channels = _COChannels(self)
        self.do_channels = _DOChannels(self)
        self.di_channels = _DIChannels(self)
        self.timing = _Timing(self)
        self.triggers = _Triggers()
        self._kind = None
        self._channels = []
        self._frequency = 1.0
        self._duty_cycle = 0.5
        self._rate = None               # sample clock (Hz); None: on demand
        self._clock = None              # terminal of an external sample clock
        self._clock_edge = Edge.RISING
        self._mode = None               # AcquisitionType of the timing
        self._samples = None            # samples per channel (FINITE)
        self._rising, self._falling = set(), set()     # lines of the change detection
        self._data = None
        self._events = []               # (signal type, callback)
        self._running = False
        self._closed = False
        self._run = None                # the current run: pulses of an earlier run are ignored
        self._triggered = False         # the AO buffer was started by a trigger edge
        self._done_at = None            # end of a finite generation (None: not known or never)
        self._sample = 0                # next sample of a clocked DO task

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ----------------------------
    # nidaqmx API
    # ----------------------------
    def write(self, data, auto_start=None, timeout=10.0) -> int:
        '''
        Without a sample clock: output data at once (the task only runs during the write).
        With a sample clock: data is the buffer for start(). auto_start=None: True without a sample clock.
        '''
        self._check_open()
        if self._rate is None:
            if not self._running:
                with _reserved_lock:
                    self._check_free()
            self._output(time.perf_counter(), data)
            return 1
        self._data = np.asarray(data, dtype=float if self._kind == "ao" else bool)
        if auto_start:
            self.start()
        return self._data.shape[-1] if self._data.ndim else 1

    def start(self) -> None:
        self._check_open()
        if self._running:
            raise DaqError("Specified operation cannot be performed while the task is running.", -200479, self.name)
        with _reserved_lock:
            self._check_free()
            for channel in self._channels:
                _reserved[channel] = self
        self._running = True
        self._run = run = object()
        self._triggered = False
        self._done_at = None
        self._sample = 0
        now = time.perf_counter()
        if self._kind == "co":
            count = None if self._mode == AcquisitionType.CONTINUOUS else (self._samples or 1)
            period = 1.0 / self._frequency
            if count is not None:
                self._done_at = now + (count - 1 + self._duty_cycle) * period
            microscope().clock.call_at(now, self._pulse, 0, period, count, run)
        elif self._kind == "ao" and self._rate is not None and self.triggers.start_trigger.source is None:
            self._play(now)
        microscope().listen(self._edge)

    def stop(self) -> None:
        self._check_open()
        if not self._running:
            return
        self._running = False
        self._run = None
        microscope().unlisten(self._edge)
        if self._kind == "ao":
            for channel in self._channels:
                microscope().analog_output(channel).stop(time.perf_counter())
        with _reserved_lock:
            for channel in self._channels:
                if _reserved.get(channel) is self:
                    del _reserved[channel]

    def close(self) -> None:
        if self._closed:
            warnings.warn(f"Attempted to close NI-DAQmx task of name {self.name} but task was already closed.",
                          errors.DaqResourceWarning, stacklevel=2)
            return
        self.stop()
        self._closed = True

    def is_task_done(self) -> bool:
        self._check_open()
        if not self._running:
            return True
        if self._kind == "ao" and self.triggers.start_trigger.retriggerable:
            return False
        return self._done_at is not None and time.perf_counter() >= self._done_at

    def register_signal_event(self, signal_type, callback_method) -> None:
        self._check_open()
        self._events = [(kind, callback) for kind, callback in self._events if kind != signal_type]
        if callback_method is not None:
            self._events.append((signal_type, callback_method))

    # ----------------------------
    # Simulation
    # ----------------------------
    def _add(self, kind: str, channels: str) -> None:
        self._check_open()
        self._kind = kind
        self._channels += _names(channels)

    def _check_open(self) -> None:
        if self._closed:
            raise DaqError("Task specified is invalid or does not exist.", -200088, self.name)

    def _check_free(self) -> None:
        '''Raise -50103 if a channel of this task is used by another running task (call with _reserved_lock).'''
        for channel in self._channels:
            owner = _reserved.get(channel)
            if owner is not None and owner is not self:
                raise DaqError(
                    "The specified resource is reserved. The operation could not be completed as specified.\n"
                    f"Channel: {channel} (used by the running task {owner.name})", -50103, self.name
                )

    def _output(self, when: float, data) -> None:
        '''Write one sample: the voltage of the AO channel, or the states of the DO lines.'''
        if self._kind == "ao":
            for channel in self._channels:
                microscope().analog_output(channel).hold(when, float(np.ravel(data)[0]))
        elif self._kind == "do":
            values = np.broadcast_to(np.asarray(data, dtype=bool), (len(self._channels),))
            for line, value in zip(self._channels, values):
                microscope().lines.set(when, line, value)

    def _play(self, when: float) -> None:
        repeat = self._mode == AcquisitionType.CONTINUOUS
        data = self._data.ravel() if repeat else self._data.ravel()[:self._samples]
        for channel in self._channels:
            microscope().analog_output(channel).play(when, data, self._rate, repeat)
        self._triggered = True
        self._done_at = None if repeat else when + data.size / self._rate

    def _pulse(self, when: float, number: int, period: float, count: int | None, run) -> None:
        if run is not self._run:
            return
        microscope().edge(when, COUNTER_OUTPUTS[self._channels[0]], True)
        if count is None or number + 1 < count:
            microscope().clock.call_at(when + period, self._pulse, number + 1, period, count, run)

    def _edge(self, when: float, terminal: str, rising: bool) -> None:
        '''An edge on a terminal of Dev1: start trigger (AO), sample clock (DO) or change detection (DI).'''
        if not self._running:
            return
        if self._kind == "ao":
            trigger = self.triggers.start_trigger
            if terminal != trigger.source or rising != (trigger.edge == Edge.RISING):
                return
            if self._triggered and not (trigger.retriggerable and when >= self._done_at - 1e-9):
                return
            self._play(when)
        elif self._kind == "do":
            if terminal != self._clock or rising != (self._clock_edge == Edge.RISING):
                return
            buffer = self._data.reshape(len(self._channels), -1)
            if self._mode == AcquisitionType.FINITE and self._sample >= buffer.shape[1]:
                return
            self._output(when, buffer[:, self._sample % buffer.shape[1]])
            self._sample += 1
        elif self._kind == "di" and terminal in (self._rising if rising else self._falling):
            for signal_type, callback in self._events:
                if signal_type == Signal.CHANGE_DETECTION_EVENT:
                    _signal_events.put((callback, (id(self), signal_type.value, None)))


class _Timing:
    def __init__(self, task: Task):
        self._task = task

    def cfg_samp_clk_timing(self, rate, source="", active_edge=Edge.RISING,
                            sample_mode=AcquisitionType.FINITE, samps_per_chan=1000):
        task = self._task
        task._rate, task._mode, task._samples = float(rate), sample_mode, int(samps_per_chan)
        task._clock, task._clock_edge = (_names(source) or [None])[0], active_edge

    def cfg_implicit_timing(self, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=1000):
        self._task._mode, self._task._samples = sample_mode, int(samps_per_chan)

    def cfg_change_detection_timing(self, rising_edge_chan="", falling_edge_chan="",
                                    sample_mode=AcquisitionType.FINITE, samps_per_chan=1000):
        self._task._rising, self._task._falling = set(_names(rising_edge_chan)), set(_names(falling_edge_chan))


class _StartTrigger:
    def __init__(self):
        self.source = None
        self.edge = Edge.RISING
        self.retriggerable = False

    def cfg_dig_edge_start_trig(self, trigger_source, trigger_edge=Edge.RISING):
        self.source = _names(trigger_source)[0]
        self.edge = trigger_edge


class _Triggers:
    def __init__(self):
        self.start_trigger = _StartTrigger()


class _Channels:
    def __init__(self, task: Task):
        self._task = task


class _AOChannels(_Channels):
    def add_ao_voltage_chan(self, physical_channel, name_to_assign_to_channel="", min_val=-10.0, max_val=10.0,
                            *args, **kwargs):
        self._task._add("ao", physical_channel)


class _COChannels(_Channels):
    def add_co_pulse_chan_freq(self, counter, name_to_assign_to_channel="", units=None, idle_state=None,
                               initial_delay=0.0, freq=1.0, duty_cycle=0.5):
        self._task._add("co", counter)
        self._task._frequency, self._task._duty_cycle = float(freq), float(duty_cycle)


class _DOChannels(_Channels):
    def add_do_chan(self, lines, name_to_assign_to_lines="", line_grouping=LineGrouping.CHAN_FOR_ALL_LINES):
        self._task._add("do", lines)


class _DIChannels(_Channels):
    def add_di_chan(self, lines, name_to_assign_to_lines="", line_grouping=LineGrouping.CHAN_FOR_ALL_LINES):
        self._task._add("di", lines)
