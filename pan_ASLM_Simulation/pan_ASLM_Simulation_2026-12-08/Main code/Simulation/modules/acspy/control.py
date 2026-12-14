'''
Simulated acspy.control for main_sim.py: Controller and Axis as used by stages_movement, on the simulated stage.

This descriptive text is last edited 12-04-2026.
'''

from . import acsc


class Controller:
    def __init__(self, contype="simulator", address="10.0.0.100", port=701, n_axes=8):
        self.contype = contype
        self.address = address
        self.port = port
        self.hc = None
        self.axes = [Axis(self, n) for n in range(n_axes)]

    def connect(self):
        if self.contype == "simulator":
            self.hc = acsc.openCommDirect()
        else:
            self.hc = acsc.openCommEthernetTCP(self.address, self.port)

    def disconnect(self):
        acsc.closeComm(self.hc)

    def enable_all(self, wait=acsc.SYNCHRONOUS):
        for axis in self.axes:
            axis.enable()

    def disable_all(self, wait=acsc.SYNCHRONOUS):
        for axis in self.axes:
            axis.disable()


class Axis:
    def __init__(self, controller, axisno, name=None):
        self.controller = controller
        self.axisno = axisno
        self.name = name

    def enable(self, wait=acsc.SYNCHRONOUS):
        acsc.enable(self.controller.hc, self.axisno, wait)

    def disable(self, wait=acsc.SYNCHRONOUS):
        acsc.disable(self.controller.hc, self.axisno, wait)

    def ptp(self, target, coordinates="absolute", wait=True):
        '''Start a point-to-point move (returns at once).'''
        flags = acsc.AMF_RELATIVE if coordinates == "relative" else 0
        acsc.toPoint(self.controller.hc, flags, self.axisno, target)

    def ptpr(self, distance, wait=True):
        self.ptp(distance, coordinates="relative", wait=wait)

    @property
    def rpos(self):
        return acsc.getRPosition(self.controller.hc, self.axisno)

    @property
    def fpos(self):
        return acsc.getFPosition(self.controller.hc, self.axisno)

    @property
    def enabled(self):
        return acsc.getMotorState(self.controller.hc, self.axisno)["enabled"]

    @property
    def in_position(self):
        return acsc.getMotorState(self.controller.hc, self.axisno)["in position"]

    @property
    def moving(self):
        return acsc.getMotorState(self.controller.hc, self.axisno)["moving"]
