'''
Tests of the simulated camera (Simulation/camera.py) in the UniMMCore of main_sim.py, and of its images.
Run from Main code:  python -m unittest discover -s Simulation/tests -t . -v
'''

import time
import unittest
from unittest import mock

import main_sim  # first: the simulated modules and the core of main_sim.py

import nidaqmx
import numpy as np
from nidaqmx.constants import AcquisitionType

from Functions.Calibration.automatic_calibration import _calibration_timing, _cubic_waveform
from Functions.Calibration.error_metric import evaluate_calibration_image
from Simulation import camera, instrument


def create_waveform(coefficients):
    '''The 1 fps calibration waveform (976 ms forward scan + 24 ms flyback) of cubic coefficients.'''
    return _cubic_waveform(coefficients, _calibration_timing(976.0, 10000.0))


class SimulatedCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = main_sim.core
        cls.core.loadSystemConfiguration(str(main_sim.CONFIG))

    def setUp(self):
        instrument._microscope = None
        self.microscope = instrument.microscope()
        for name, value in (("TriggerMode", "Internal Trigger"), ("ScanMode", "Auto"), ("ScanDirection", "Down"),
                            ("Exposure", 10.0), ("ScanWidth", 1)):
            self.core.setProperty("Camera-1", name, value)

    def tearDown(self):
        if self.core.isSequenceRunning():
            self.core.stopSequenceAcquisition()

    def counter(self, pulses, frequency):
        task = nidaqmx.Task()
        self.addCleanup(task.close)
        task.co_channels.add_co_pulse_chan_freq("Dev1/ctr0", freq=frequency, duty_cycle=0.1)
        task.timing.cfg_implicit_timing(AcquisitionType.FINITE, pulses)
        return task

    def test_camera_properties(self):
        self.assertEqual(self.core.getCameraDevice(), "Camera-1")
        self.assertEqual((self.core.getImageWidth(), self.core.getImageHeight()), (3200, 3200))
        self.assertEqual(self.core.getImageBitDepth(), 16)
        self.assertEqual(set(self.core.getAllowedPropertyValues("Camera-1", "TriggerMode")),
                         {"Internal Trigger", "Edge Trigger"})
        self.core.setProperty("Camera-1", "ScanWidth", "4")
        self.assertEqual(self.core.getProperty("Camera-1", "ScanWidth"), 4)

    def test_property_changes_are_reported_to_the_gui(self):
        changes = []

        def changed(*args):
            changes.append(args)

        self.core.events.propertyChanged.connect(changed)
        self.addCleanup(self.core.events.propertyChanged.disconnect, changed)
        self.core.setProperty("Camera-1", "TriggerMode", "Edge Trigger")
        self.core.setProperty("Camera-1", "Exposure", 1.22)
        self.assertIn(("Camera-1", "TriggerMode", "Edge Trigger"), changes)
        self.assertIn(("Camera-1", "Exposure", "1.22"), changes)

    def test_snap_shows_the_line_with_its_waist_at_the_neutral_voltage(self):
        self.core.snapImage()
        dark = self.core.getImage()
        self.assertEqual((dark.shape, dark.dtype), ((3200, 3200), np.uint16))
        self.assertAlmostEqual(dark.mean(), instrument.OFFSET, delta=1.0)

        self.microscope.set_hand_laser("488")
        self.core.snapImage()
        metric = evaluate_calibration_image(self.core.getImage())
        waist = self.microscope.voice_coil.waist_row(instrument.NEUTRAL_V)
        at_waist = np.argmin(abs(metric.row_positions - waist))
        far = np.argmin(abs(metric.row_positions - (waist + 300)))
        self.assertLess(metric.fwhm_across_fov[at_waist], 4.5)
        self.assertGreater(metric.filtered_fwhm_across_fov[far], 15)    # too wide to fit: the largest width
        self.assertAlmostEqual(metric.center_across_fov[at_waist], instrument.LINE_COLUMN, delta=2)

    def test_snap_in_edge_trigger_mode_times_out_without_trigger(self):
        self.core.setProperty("Camera-1", "TriggerMode", "Edge Trigger")
        with mock.patch.object(camera, "SNAP_TIMEOUT_S", 0.3), self.assertRaises(Exception):
            self.core.snapImage()
        self.assertIsNone(self.microscope.camera)

    def test_one_frame_per_trigger_pulse_in_edge_trigger_mode(self):
        for name, value in (("TriggerMode", "Edge Trigger"), ("ScanMode", "Scan Width"), ("ScanWidth", 4),
                            ("ScanDirection", "Up"), ("Exposure", 0.22)):
            self.core.setProperty("Camera-1", name, value)
        self.core.startContinuousSequenceAcquisition()
        self.assertIsNotNone(self.microscope.camera)            # armed at once
        self.counter(3, 5.0).start()
        time.sleep(1.0)
        self.assertEqual(self.core.getRemainingImageCount(), 3)
        self.assertEqual(self.microscope.missed_triggers, 0)

    def test_triggers_during_a_frame_are_missed(self):
        for name, value in (("TriggerMode", "Edge Trigger"), ("ScanMode", "Scan Width"), ("ScanWidth", 4),
                            ("Exposure", 1.22)):            # 977 ms frames, triggers every 200 ms
            self.core.setProperty("Camera-1", name, value)
        self.core.startContinuousSequenceAcquisition()
        self.counter(5, 5.0).start()
        time.sleep(1.8)
        self.assertEqual(self.core.getRemainingImageCount(), 1)
        self.assertEqual(self.microscope.missed_triggers, 4)

    def test_stop_ends_the_wait_for_triggers(self):
        self.core.setProperty("Camera-1", "TriggerMode", "Edge Trigger")
        self.core.startContinuousSequenceAcquisition()
        started = time.perf_counter()
        self.core.stopSequenceAcquisition()
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertFalse(self.core.isSequenceRunning())
        self.assertIsNone(self.microscope.camera)

    def test_beads_are_fixed_to_the_stage(self):
        # A frame of the 1 fps rolling shutter with the voice coil calibration: the waist is on every exposed row
        microscope = self.microscope
        microscope.sample, microscope.signal = "Beads", 3000.0
        microscope.set_hand_laser("488")
        start = time.perf_counter() + 0.01
        microscope.voice_coil_ao.play(start - 0.1, create_waveform(instrument.VOICE_COIL_CUBIC), 10000.0, True)
        images = []
        for x in (-20.0, -20.0 + 100 * instrument.PIXEL_UM / 1000):        # then 100 px further along X
            image = np.empty((3200, 3200), np.uint16)
            microscope.renderer.render(instrument.Frame(start + 0.9, 0.00122, 0.000305, True, 0.977, (x, 6.0, 0.0)), image)
            images.append(image.astype(float))
            start += 1.0
        self.assertGreater(images[0].max(), 1000)
        # The same beads, 100 columns further left
        correlation = np.corrcoef(images[0][:, 100:].ravel(), images[1][:, :-100].ravel())[0, 1]
        self.assertGreater(correlation, 0.9)


if __name__ == "__main__":
    unittest.main()
