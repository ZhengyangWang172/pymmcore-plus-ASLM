'''
Tests of main_sim.py: the GitHub main window with the tools, the normal acquisition (also 595 and 775 nm from the
Acquisition panel), Calibrate Home, the scanning Live and the calibration file box, all on the simulated hardware
(about 55 s).
Run from Main code:  python -m unittest discover -s Simulation/tests -t . -v
'''

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import contextlib
from dataclasses import asdict
import io
from pathlib import Path
import tempfile
import time
import unittest

import main_sim  # first: the simulated modules and the core of main_sim.py

import numpy as np
import tifffile
from qtpy.QtWidgets import QApplication, QDockWidget

import main
from Functions.Calibration.config import DEFAULT_ERROR_METRIC_CONFIG
from Functions.Calibration.error_metric import evaluate_calibration_image
from Functions.Calibration.manual_calibration_file import create_calibration_file
from GUI_windows.CalibrateHomeDialog import CalibrateHomeDialog
from nidaqmx.constants import AcquisitionType
from Main_window import MainWindow
from Simulation import instrument
from Simulation.panel import HandStage

APP = QApplication.instance() or QApplication([])


def line_signal(image):
    '''Signal of the line above the offset (sum over the line columns, mean over the rows).'''
    return float((image[:, 1585:1625].astype(float) - instrument.OFFSET).sum(axis=1).mean())


class MainSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cwd = os.getcwd()
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        main_sim.OUTPUT = Path(cls.folder.name) / "output"
        main_sim.CALIBRATION_FILE = Path(cls.folder.name) / "data" / "calibration file_1fps_24ms_2"
        main_sim.prepare_folders()
        instrument._microscope = None
        cls.microscope = instrument.microscope()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.DAQ, cls.stage, cls.MDA, cls.mmc = main.setup_classes()
        cls.window = MainWindow(cls.mmc, cls.DAQ, cls.stage, cls.MDA)
        APP.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.window.hide()               # not close(): MainWindow.closeEvent ends the process
        os.chdir(cls.cwd)
        cls.folder.cleanup()

    def setUp(self):
        self.microscope.set_hand_laser(None)

    def tearDown(self):
        if self.mmc.isSequenceRunning():
            self.window.image_frame.live_button.click()         # Live off

    def run_gui(self, seconds):
        '''Let the GUI run (display, Live) for some seconds. Returns the trigger pulses in that time.'''
        pulses = self.microscope.pulses
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            APP.processEvents()
            time.sleep(0.01)
        return self.microscope.pulses - pulses

    def live_error(self):
        '''Calibration error (px) of the newest Live image: small when the whole line is sharp.'''
        return evaluate_calibration_image(self.mmc.getLastImage(), **asdict(DEFAULT_ERROR_METRIC_CONFIG)).objective_error

    def acquire(self, channels, slices):
        self.MDA.setup_sequence(z_depth=slices * 0.0002, z_stepsize=0.0002, channels=channels, saving=True,
                                exposure=1.22, silence=True)
        self.assertTrue(self.MDA._setup)
        with contextlib.redirect_stdout(io.StringIO()):
            self.MDA.run_sequence()
            self.assertTrue(self.MDA._finished_event.wait(30))
        return {channel: tifffile.TiffFile(f"{self.MDA._tif_path}00000{channel}.tif") for channel in channels}

    def test_main_window_has_the_tools_and_the_simulator(self):
        titles = {dock.windowTitle() for dock in self.window.findChildren(QDockWidget)}
        self.assertTrue({"Stage Jog", "Advanced Movement", "Acquisition", "Camera Properties", "Debug Console",
                         "Simulator"} <= titles)
        self.assertIs(self.mmc, main_sim.core)
        self.assertEqual(self.mmc.getPixelSizeUm(), 0.2)
        self.assertEqual(Path(self.DAQ.cali_path), main_sim.CALIBRATION_FILE)
        self.assertEqual(np.loadtxt(self.DAQ.cali_path).size, 10000)        # 1 fps
        self.assertTrue(os.path.samefile(Path.cwd(), main_sim.OUTPUT))

    def test_calibrate_home_with_the_hand_control(self):
        dialog = CalibrateHomeDialog(self.stage)
        hand = dialog.findChild(HandStage)
        stage_axis, _, target, move = hand.rows[0]
        self.assertIs(stage_axis, self.microscope.axes[1])
        self.assertTrue(move.isEnabled())               # Y motor off during Calibrate Home
        for wall in (0.4, 17.9):
            target.setValue(wall)
            move.click()
            dialog.capture.click()
        np.testing.assert_allclose(self.stage._boundary[1], [0.4, 17.9])
        self.assertTrue(all(self.stage.isenabled(axis) for axis in range(3)))
        hand.refresh()
        self.assertFalse(move.isEnabled())

    def test_normal_acquisition_saves_the_z_stack(self):
        z_start = self.stage.get_pos()[2]
        pulses = self.microscope.pulses
        stack = self.acquire(["488"], 3)["488"]
        images = [page.asarray() for page in stack.pages]
        stack.close()
        self.assertEqual(len(images), 3)
        self.assertEqual(self.microscope.pulses - pulses, 3)
        self.assertTrue(all(line_signal(image) > 500 for image in images))      # lit by the DAQ laser lines
        self.assertAlmostEqual(self.stage.get_pos()[2] - z_start, 0.0004, delta=1e-6)   # 2 steps between 3 slices
        self.assertFalse(self.microscope.lasers([time.perf_counter()])["488"][0])        # blanked at the end

    def test_595_and_775_from_the_acquisition_panel(self):
        panel = self.window.acquisition_panel
        boxes = {name: getattr(panel, f"ch_{name}") for name in ("488", "560", "595", "640", "775")}
        self.assertEqual([box.text() for box in boxes.values()], list(boxes))
        for name, box in boxes.items():
            box.setChecked(name in ("595", "775"))
        panel.exposure_ms.setValue(1.22)
        panel.z_depth.setValue(0.01)
        panel.z_stepsize.setValue(0.005)                # 2 slices
        panel.saving.setChecked(True)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                panel.setup_btn.click()
                self.assertTrue(self.MDA._setup)
                self.assertEqual(self.MDA.channels, ["595", "775"])
                panel.start_btn.click()
                self.assertTrue(self.MDA._finished_event.wait(30))
                self.run_gui(0.5)
            signal = {}
            for channel in ("595", "775"):
                with tifffile.TiffFile(f"{self.MDA._tif_path}00000{channel}.tif") as stack:
                    signal[channel] = [line_signal(page.asarray()) for page in stack.pages]
            self.assertEqual([len(signal["595"]), len(signal["775"])], [2, 2])
            ratio = np.mean(signal["775"]) / np.mean(signal["595"])     # the DAQ switched the right lasers
            self.assertAlmostEqual(ratio, instrument.CHANNEL_GAIN["775"] / instrument.CHANNEL_GAIN["595"], delta=0.1)
        finally:
            for name, box in boxes.items():
                box.setChecked(name == "488")
            panel.exposure_ms.setValue(10.0)            # the panel defaults, for the other tests
            panel.z_depth.setValue(0.1)
            panel.z_stepsize.setValue(0.0002)
            panel.saving.setChecked(False)

    def test_two_channels_alternate_the_lasers(self):
        stacks = self.acquire(["488", "640"], 2)
        signal = {}
        for channel, stack in stacks.items():
            signal[channel] = [line_signal(page.asarray()) for page in stack.pages]
            stack.close()
        self.assertEqual([len(signal["488"]), len(signal["640"])], [2, 2])
        ratio = np.mean(signal["640"]) / np.mean(signal["488"])
        self.assertAlmostEqual(ratio, instrument.CHANNEL_GAIN["640"], delta=0.1)

    def test_live_scans_after_setup_and_start_needs_no_new_setup(self):
        self.microscope.set_hand_laser("488")
        live = self.window.image_frame.live_button
        self.MDA._setup = False                             # as after the calibration
        self.mmc.setProperty("Camera-1", "TriggerMode", "Internal Trigger")
        live.click()
        self.run_gui(1.0)
        self.assertFalse(self.window.scan_live.scanning)
        self.assertGreater(self.live_error(), 15.0)         # standing light sheet: only the rows at the waist are sharp
        self.MDA.setup_sequence(z_depth=0.0006, z_stepsize=0.0002, channels=["488"], saving=True, exposure=1.22,
                                silence=True)              # Setup during Live
        self.assertTrue(self.mmc.isSequenceRunning())
        self.assertTrue(self.window.scan_live.scanning)
        self.assertGreaterEqual(self.run_gui(3.3), 3)       # 1 fps calibration file
        self.assertLess(self.live_error(), 6.0)             # scanned: the whole line is sharp
        live.click()
        self.assertFalse(self.window.scan_live.scanning)
        self.assertEqual((self.DAQ._task_co._mode, self.DAQ._task_co._samples), (AcquisitionType.FINITE, 3))
        self.assertEqual(self.run_gui(1.2), 0)
        pulses = self.microscope.pulses
        with contextlib.redirect_stdout(io.StringIO()):
            self.MDA.run_sequence()                         # no new Setup
            self.assertTrue(self.MDA._finished_event.wait(30))
        self.assertEqual(self.microscope.pulses - pulses, 3)
        with tifffile.TiffFile(f"{self.MDA._tif_path}00000488.tif") as stack:
            self.assertEqual(len(stack.pages), 3)

    def test_start_during_live_stops_live_first(self):
        self.microscope.set_hand_laser("488")
        frame, panel = self.window.image_frame, self.window.acquisition_panel
        self.MDA.setup_sequence(z_depth=0.0004, z_stepsize=0.0002, channels=["488"], saving=True, exposure=1.22,
                                silence=True)
        frame.live_button.click()
        self.run_gui(1.2)
        self.assertTrue(self.window.scan_live.scanning)
        with contextlib.redirect_stdout(io.StringIO()):
            panel.start_btn.click()
            self.assertFalse(self.window.scan_live.scanning)
            self.assertTrue(self.MDA._finished_event.wait(30))
            self.run_gui(0.5)
        with tifffile.TiffFile(f"{self.MDA._tif_path}00000488.tif") as stack:
            self.assertEqual(len(stack.pages), 2)
        self.assertFalse(self.mmc.isSequenceRunning())
        self.assertTrue(frame.live_button.isEnabled())

    def test_calibration_file_box_changes_the_frame_rate_of_live(self):
        self.microscope.set_hand_laser("488")
        box, panel = self.window.calibration_file, self.window.acquisition_panel
        two_fps = Path(self.folder.name) / "data" / "calibration file_2fps"
        create_calibration_file(*instrument.START_CALIBRATION_CUBIC, fps=2.0, sample_rate_hz=10000.0,
                                output_path=two_fps)
        self.assertEqual(box.file_box.text(), main_sim.CALIBRATION_FILE.name)
        panel.exposure_ms.setValue(1.22)
        with contextlib.redirect_stdout(io.StringIO()):
            panel.setup_btn.click()
            self.window.image_frame.live_button.click()
            self.assertIn(self.run_gui(2.2), (2, 3))        # 1 fps
            box.use_file(two_fps)                           # Setup again, Live goes on
        self.assertEqual(Path(self.DAQ.cali_path), two_fps)
        self.assertEqual(box.file_box.text(), two_fps.name)
        self.assertAlmostEqual(panel.exposure_ms.value(), 0.595)
        self.assertAlmostEqual(self.mmc.getExposure(), 0.595)
        self.assertTrue(self.window.scan_live.scanning)
        self.assertGreaterEqual(self.run_gui(2.2), 4)       # 2 fps
        self.window.image_frame.live_button.click()
        with contextlib.redirect_stdout(io.StringIO()):
            box.use_file(main_sim.CALIBRATION_FILE)         # back to the 1 fps file for the other tests
        self.assertAlmostEqual(panel.exposure_ms.value(), 1.22)

    def test_scanning_live_shows_the_better_calibration(self):
        self.microscope.set_hand_laser("488")
        box, live = self.window.calibration_file, self.window.image_frame.live_button
        true_file = Path(self.folder.name) / "data" / "voice coil cubic"
        if not true_file.exists():
            create_calibration_file(*instrument.VOICE_COIL_CUBIC, fps=1.0, sample_rate_hz=10000.0,
                                    output_path=true_file)
        self.MDA.setup_sequence(z_depth=0.0002, channels=["488"], saving=False, exposure=1.22, silence=True)
        live.click()
        errors = {}
        for path in (true_file, main_sim.CALIBRATION_FILE):        # the start file last, for the other tests
            with contextlib.redirect_stdout(io.StringIO()):
                box.use_file(path)                                  # Setup again, Live goes on
            self.run_gui(2.3)
            errors[path] = self.live_error()
        live.click()
        self.assertLess(errors[true_file], 4.0)
        self.assertLess(errors[true_file], errors[main_sim.CALIBRATION_FILE] - 0.5)


if __name__ == "__main__":
    unittest.main()
