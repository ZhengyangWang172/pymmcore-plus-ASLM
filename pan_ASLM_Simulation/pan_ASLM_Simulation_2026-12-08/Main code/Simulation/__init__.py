'''
Simulated pan-ASLM hardware for main_sim.py. The GitHub code and the calibration tools run on it unchanged.

    modules/nidaqmx     the NI DAQ card Dev1 (AO0 voice coil, ctr0 trigger pulses, laser and blanking lines,
                        camera input)
    modules/acspy       the ACS stage controller (X, Y, Z)
    camera.py           the Kinetix camera Camera-1, a Python camera device of UniMMCore (pymmcore-plus)
    instrument.py       the microscope behind them: wiring, voice coil, lasers, stage, sample and camera images
    panel.py            the Simulator panel (laser on by hand, sample, moving the stage by hand)
    sim.cfg             the Micro-Manager configuration of the simulated camera
    data/               the calibration file the simulation starts with (made by main_sim.py)
    output/             the acquisitions (the E: drive of the microscope PC)
    tests/              tests of the simulation

main.py and main_tools.py do not use this folder.
'''
