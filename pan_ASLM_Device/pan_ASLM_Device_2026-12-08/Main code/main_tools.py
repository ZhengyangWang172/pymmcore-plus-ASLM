'''
Start the light sheet control program with the updated function buttons in the GUI window
'''
import main    # first: main.py selects PySide6 (QT_API) before Qt is imported

from qtpy.QtWidgets import QPushButton

from Main_window import MainWindow
from Functions.Calibration.advanced_movement import add_advanced_movement
from Functions.Calibration.calibration_file import add_calibration_file
from Functions.Calibration.calibration_panel import calibration
from Functions.Calibration.reticle import add_image_button, add_reticle_button
from Functions.Calibration.scan_live import add_scan_live


def add_tools(window):
    '''
    Add the Reticle and Calibration buttons, the calibration file box, the scanning Live
    and the Advanced Movement panel to a built main window.
    '''
    add_reticle_button(window.image_frame)
    calibration_button = QPushButton("Calibration")
    calibration_button.clicked.connect(lambda: calibration())
    add_image_button(window.image_frame, calibration_button)
    add_calibration_file(window)
    add_scan_live(window)
    add_advanced_movement(window)


build_main_window = MainWindow.__init__


def build_main_window_with_tools(self, *args, **kwargs):
    build_main_window(self, *args, **kwargs)
    add_tools(self)


MainWindow.__init__ = build_main_window_with_tools

if __name__ == '__main__':
    main.run()
