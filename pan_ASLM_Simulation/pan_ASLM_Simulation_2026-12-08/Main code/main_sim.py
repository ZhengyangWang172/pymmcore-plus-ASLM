'''
Simulation launcher: the pan-ASLM GUI with the tools of main_tools.py, on simulated hardware.

    python main_sim.py

The code of the device package (GitHub code, Functions/Calibration, main_tools.py) runs unchanged.
Before it starts, this file:
    - puts Simulation/modules first on the module path, so the simulated nidaqmx (DAQ card) and acspy (stage)
      are imported instead of the real ones;
    - creates a UniMMCore (pymmcore-plus) first: it becomes CMMCorePlus.instance(), which Acquisition uses.
      Acquisition loads Simulation/sim.cfg (the simulated Kinetix, Camera-1) and the pixel size is set to 0.2 µm;
    - gives VoiceCoil_nidaqmx the calibration file Simulation/data/calibration file_1fps_24ms_2
      (made at the first start from a 1 fps calibration of the pan-ASLM);
    - saves the acquisitions in Simulation/output (instead of the E: drive). It is also the working directory,
      where Acquisition makes the date folder;
    - adds the Simulator panel next to the Debug Console, and the hand control of Y to the Calibrate Home dialog.

main.py and main_tools.py still start the microscope. See README_SIMULATION.txt and Simulation/__init__.py.

This descriptive text is last edited 12-07-2026.
'''

import os
import sys
from pathlib import Path

os.environ["QT_API"] = "pyside6"        # as main.py, before Qt is imported

HERE = Path(__file__).resolve().parent
SIMULATION = HERE / "Simulation"
sys.path[:0] = [str(SIMULATION / "modules"), str(HERE)]     # the simulated nidaqmx and acspy are found first

from pymmcore_plus.experimental.unicore import UniMMCore

# The first core becomes CMMCorePlus.instance(). Its adapter path is the Simulation folder (no Micro-Manager)
core = UniMMCore(mm_path=str(SIMULATION))

import main
import main_tools       # noqa: F401  adds the tools (Reticle, Calibration, calibration file, scanning Live, ...)
from Functions.Acquisition import Acquisition
from Functions.Calibration.manual_calibration_file import create_calibration_file
from Functions.VoiceCoil_nidaqmx import VoiceCoil_nidaqmx
from GUI_windows.CalibrateHomeDialog import CalibrateHomeDialog
from Main_window import MainWindow
from Simulation import instrument, panel

CONFIG = SIMULATION / "sim.cfg"
CALIBRATION_FILE = SIMULATION / "data" / "calibration file_1fps_24ms_2"
OUTPUT = SIMULATION / "output"

# ----------------------------
# The GitHub classes with the simulated defaults
# ----------------------------
build_daq = VoiceCoil_nidaqmx.__init__
build_acquisition = Acquisition.__init__
setup_tiff = Acquisition._setup_tiff
build_home_dialog = CalibrateHomeDialog.__init__
build_main_window = MainWindow.__init__         # already with the tools of main_tools.py


def build_simulated_daq(self, *args, **kwargs):
    kwargs.setdefault("cali_path", str(CALIBRATION_FILE))
    build_daq(self, *args, **kwargs)


def build_simulated_acquisition(self, stages_movement, DAQ, config_path=str(CONFIG)):
    build_acquisition(self, stages_movement, DAQ, config_path)
    # 0.2 µm pixels: 3200 px = 640 µm, the tile size of Acquisition._tile_move
    self.mmc.definePixelSizeConfig("Res0.2um")
    self.mmc.setPixelSizeUm("Res0.2um", instrument.PIXEL_UM)


def setup_simulated_tiff(self, disk=None):
    setup_tiff(self, OUTPUT if disk is None else disk)


def build_simulated_home_dialog(self, *args, **kwargs):
    build_home_dialog(self, *args, **kwargs)
    panel.add_hand_stage(self)


def build_simulated_main_window(self, *args, **kwargs):
    build_main_window(self, *args, **kwargs)
    panel.add_simulator_dock(self).hide()


VoiceCoil_nidaqmx.__init__ = build_simulated_daq
Acquisition.__init__ = build_simulated_acquisition
Acquisition._setup_tiff = setup_simulated_tiff
CalibrateHomeDialog.__init__ = build_simulated_home_dialog
MainWindow.__init__ = build_simulated_main_window


def prepare_folders() -> None:
    '''
    Make the calibration file the simulation starts with, and the output folder (the working directory).
    '''
    if not CALIBRATION_FILE.exists():
        CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        create_calibration_file(*instrument.START_CALIBRATION_CUBIC, fps=1.0, sample_rate_hz=10000.0,
                                output_path=CALIBRATION_FILE)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.chdir(OUTPUT)


if __name__ == '__main__':
    prepare_folders()
    main.run()
