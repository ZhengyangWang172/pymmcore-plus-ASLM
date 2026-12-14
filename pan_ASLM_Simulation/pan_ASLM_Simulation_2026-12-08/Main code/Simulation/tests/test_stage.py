'''
Tests of the simulated acspy (Simulation/modules/acspy) with the GitHub class stages_movement.
Run from Main code:  python -m unittest discover -s Simulation/tests -t . -v
'''

import contextlib
import io
import time
import unittest

import main_sim  # noqa: F401  first: the simulated modules and the core of main_sim.py

import numpy as np
from acspy import acsc

from Functions.stages_movement import stages_movement
from Simulation import instrument


class SimulatedStageTests(unittest.TestCase):
    def setUp(self):
        instrument._microscope = None
        self.microscope = instrument.microscope()
        self.stage = stages_movement()
        self.addCleanup(self.stage.close)

    def test_start_position_and_motors(self):
        self.assertEqual(self.stage.get_pos(), list(instrument.STAGE_START_MM))
        self.assertTrue(all(self.stage.isenabled(axis) for axis in range(3)))

    def test_jog_waits_until_the_reference_position_arrives(self):
        started = time.perf_counter()
        self.stage.jog(2, 0.0002)
        elapsed = time.perf_counter() - started
        self.assertAlmostEqual(self.stage.get_pos()[2], 0.0002, delta=1e-6)
        self.assertLess(elapsed, 0.024)                 # a Z step fits in the 24 ms flyback

    def test_move_to_moves_all_axes_and_waits_in_position(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage.move_to([-19.4, 6.5, 0.001])
        np.testing.assert_allclose(self.stage.get_pos(), [-19.4, 6.5, 0.001])
        self.assertTrue(all(axis.in_position() for axis in self.microscope.axes))

    def test_move_beyond_the_boundary_is_refused(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.stage.jog(1, 20.0)
        self.assertIn("exceeds boundary", output.getvalue())
        self.assertEqual(self.stage.get_pos()[1], instrument.STAGE_START_MM[1])

    def test_a_motor_that_is_off_cannot_move_but_can_be_moved_by_hand(self):
        self.stage.disable_y()
        self.assertFalse(self.stage.isenabled(1))
        with self.assertRaises(acsc.AcscError):
            self.stage.jog(1, 0.01)
        self.microscope.axes[1].move_by_hand(7.25)
        self.assertEqual(self.stage.get_pos()[1], 7.25)
        self.stage.enable_y()
        self.stage.jog(1, 0.01)
        self.assertAlmostEqual(self.stage.get_pos()[1], 7.26, delta=1e-6)

    def test_calibrate_home_with_the_walls_of_the_chamber(self):
        self.stage.begin_set_home()
        self.assertEqual([self.stage.isenabled(axis) for axis in range(3)], [False, False, True])
        hand = self.microscope.axes[1]
        hand.move_by_hand(-5.0)                 # stops at the wall
        self.assertEqual(self.stage.capture_set_home_edge(), 0.4)
        hand.move_by_hand(30.0)
        self.assertEqual(self.stage.capture_set_home_edge(), 17.9)
        home, boundary = self.stage.finish_set_home()
        np.testing.assert_allclose(home, [-20.0, 9.15, 0.0])
        np.testing.assert_allclose(boundary, [[-40, 2], [0.4, 17.9], [-0.5, 5]])
        self.assertTrue(all(self.stage.isenabled(axis) for axis in range(3)))

    def test_relative_point_to_point_move(self):
        axis = self.stage._controller.axes[0]
        axis.ptpr(0.1)
        while not axis.in_position:
            time.sleep(0.001)
        self.assertAlmostEqual(axis.rpos, -19.9)


if __name__ == "__main__":
    unittest.main()
