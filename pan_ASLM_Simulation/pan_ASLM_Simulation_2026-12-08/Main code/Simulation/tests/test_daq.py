'''
Tests of the simulated NI-DAQmx (Simulation/modules/nidaqmx) on the simulated microscope.
Run from Main code:  python -m unittest discover -s Simulation/tests -t . -v
'''

import threading
import time
import unittest
import warnings

import main_sim  # noqa: F401  first: the simulated modules and the core of main_sim.py

import nidaqmx
import numpy as np
from nidaqmx.constants import AcquisitionType, Edge, LineGrouping, Signal

from Simulation import instrument


def new_microscope():
    instrument._microscope = None
    return instrument.microscope()


class SimulatedDaqTests(unittest.TestCase):
    def setUp(self):
        self.microscope = new_microscope()
        self.edges = []
        self.microscope.listen(lambda when, terminal, rising: self.edges.append((when, terminal, rising)))

    def task(self):
        task = nidaqmx.Task()
        self.addCleanup(lambda: task._closed or task.close())
        return task

    def counter(self, pulses, frequency):
        task = self.task()
        task.co_channels.add_co_pulse_chan_freq("Dev1/ctr0", name_to_assign_to_channel="pulse_gen",
                                                freq=frequency, duty_cycle=0.1)
        task.timing.cfg_implicit_timing(AcquisitionType.FINITE, pulses)
        return task

    def triggered_ao(self, waveform, retriggerable):
        task = self.task()
        task.ao_channels.add_ao_voltage_chan("Dev1/ao0", "ao0")
        task.timing.cfg_samp_clk_timing(10000.0, sample_mode=AcquisitionType.FINITE, samps_per_chan=waveform.size)
        task.triggers.start_trigger.cfg_dig_edge_start_trig("/Dev1/PFI12", Edge.RISING)
        task.triggers.start_trigger.retriggerable = retriggerable
        task.write(waveform, False)
        return task

    def pulse_times(self):
        return [when for when, terminal, rising in self.edges if terminal == "dev1/pfi12" and rising]

    def test_counter_sends_finite_pulses_on_pfi12(self):
        task = self.counter(5, 50.0)
        task.start()
        self.assertFalse(task.is_task_done())
        time.sleep(0.25)
        times = self.pulse_times()
        self.assertEqual(len(times), 5)
        np.testing.assert_allclose(np.diff(times), 0.02, atol=1e-9)
        self.assertTrue(task.is_task_done())
        self.assertEqual(self.microscope.pulses, 5)

    def test_retriggerable_ao_plays_the_buffer_on_every_pulse(self):
        waveform = np.linspace(0.5, 0.9, 100)       # 10 ms at 10 kHz
        ao = self.triggered_ao(waveform, retriggerable=True)
        ao.start()
        counter = self.counter(3, 50.0)
        counter.start()
        time.sleep(0.15)
        output = self.microscope.voice_coil_ao
        for when in self.pulse_times():
            np.testing.assert_allclose(output.voltage(when + (np.arange(100) + 0.5) / 10000.0), waveform)
            self.assertAlmostEqual(output.voltage([when + 0.015])[0], 0.9)       # the last sample is held
        self.assertFalse(ao.is_task_done())

    def test_finite_ao_plays_once_and_is_done(self):
        waveform = np.linspace(0.5, 0.9, 100)
        ao = self.triggered_ao(waveform, retriggerable=False)
        ao.start()
        self.assertFalse(ao.is_task_done())
        self.counter(3, 50.0).start()
        time.sleep(0.15)
        first, second, _ = self.pulse_times()
        output = self.microscope.voice_coil_ao
        self.assertAlmostEqual(output.voltage([first + 0.00005])[0], 0.5)
        self.assertAlmostEqual(output.voltage([second + 0.00005])[0], 0.9)       # not started again
        self.assertTrue(ao.is_task_done())

    def test_continuous_ao_repeats_and_holds_its_voltage_when_stopped(self):
        waveform = np.linspace(0.0, 0.99, 100)
        task = self.task()
        task.ao_channels.add_ao_voltage_chan("Dev1/ao0", "ao0")
        task.timing.cfg_samp_clk_timing(10000.0, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=100)
        task.write(waveform, auto_start=False)
        started = time.perf_counter()
        task.start()
        time.sleep(0.05)
        output = self.microscope.voice_coil_ao
        self.assertAlmostEqual(output.voltage([started + 0.0255])[0], output.voltage([started + 0.0055])[0], places=2)
        task.stop()
        stopped = time.perf_counter()
        held = output.voltage([stopped])[0]
        self.assertEqual(output.voltage([stopped + 0.0055])[0], held)
        self.assertTrue(task.is_task_done())

    def test_on_demand_writes_set_the_voltage_and_the_laser_lines(self):
        ao = self.task()
        ao.ao_channels.add_ao_voltage_chan("Dev1/ao0", "ao0")
        ao.write(0.6, auto_start=True)
        self.assertAlmostEqual(self.microscope.voice_coil_ao.voltage([time.perf_counter()])[0], 0.6)

        laser, blank = self.task(), self.task()
        laser.do_channels.add_do_chan("Dev1/port0/line24", line_grouping=LineGrouping.CHAN_FOR_ALL_LINES)
        blank.do_channels.add_do_chan("Dev1/port0/line30")
        laser.write(True, True)
        self.assertFalse(self.microscope.lasers([time.perf_counter()])["488"][0])     # blanked
        blank.write(True, auto_start=True)
        lasers = self.microscope.lasers([time.perf_counter()])
        self.assertTrue(lasers["488"][0])
        self.assertFalse(lasers["560"][0])
        blank.write(False, True)
        self.assertFalse(self.microscope.lasers([time.perf_counter()])["488"][0])

    def test_a_channel_of_a_running_task_is_reserved(self):
        sawtooth = self.task()
        sawtooth.ao_channels.add_ao_voltage_chan("Dev1/ao0", "ao0")
        sawtooth.timing.cfg_samp_clk_timing(10000.0, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=10)
        sawtooth.write(np.zeros(10), auto_start=False)
        sawtooth.start()
        static = self.task()
        static.ao_channels.add_ao_voltage_chan("Dev1/ao0", "ao0")
        with self.assertRaises(nidaqmx.DaqError) as error:
            static.write(0.7, auto_start=True)
        self.assertEqual(error.exception.error_code, -50103)
        sawtooth.stop()
        static.write(0.7, auto_start=True)

    def test_closed_and_running_tasks(self):
        task = self.counter(1, 10.0)
        task.start()
        with self.assertRaises(nidaqmx.DaqError) as error:
            task.start()
        self.assertEqual(error.exception.error_code, -200479)
        task.close()
        with self.assertRaises(nidaqmx.DaqError) as error:
            task.start()
        self.assertEqual(error.exception.error_code, -200088)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            task.close()
        self.assertTrue(issubclass(caught[0].category, nidaqmx.errors.DaqResourceWarning))

    def test_clocked_laser_lines_change_at_every_frame_start(self):
        task = self.task()
        task.do_channels.add_do_chan("Dev1/port0/line24,Dev1/port0/line19",
                                     line_grouping=LineGrouping.CHAN_PER_LINE)
        task.timing.cfg_samp_clk_timing(1000, source="/Dev1/PFI0", active_edge=Edge.RISING,
                                        sample_mode=AcquisitionType.CONTINUOUS)
        task.write(np.identity(2, dtype=bool), False)
        task.start()
        states = []
        for _ in range(3):
            when = time.perf_counter()
            self.microscope.edge(when, "dev1/pfi0", True)
            self.microscope.edge(when + 0.001, "dev1/pfi0", False)
            states.append([bool(self.microscope.lines.value(line, [when])[0])
                           for line in ("dev1/port0/line24", "dev1/port0/line19")])
        self.assertEqual(states, [[True, False], [False, True], [True, False]])

    def test_change_detection_calls_back_on_the_falling_edge(self):
        called = threading.Event()
        task = self.task()
        task.di_channels.add_di_chan("Dev1/port0/line0")
        task.timing.cfg_change_detection_timing(rising_edge_chan="", falling_edge_chan="Dev1/port0/line0",
                                                sample_mode=AcquisitionType.CONTINUOUS)
        task.register_signal_event(Signal.CHANGE_DETECTION_EVENT, lambda handle, signal, data: called.set() or 0)
        task.start()
        self.microscope.edge(time.perf_counter(), "dev1/port0/line0", True)
        self.assertFalse(called.wait(0.2))
        self.microscope.edge(time.perf_counter(), "dev1/port0/line0", False)
        self.assertTrue(called.wait(1.0))


if __name__ == "__main__":
    unittest.main()
