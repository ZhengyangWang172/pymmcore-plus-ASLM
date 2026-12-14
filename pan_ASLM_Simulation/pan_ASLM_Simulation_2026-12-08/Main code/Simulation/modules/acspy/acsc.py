'''
Simulated acspy.acsc (the ACS SPiiPlus C library) for main_sim.py: the functions the pan-ASLM code uses,
on the stage of Simulation/instrument.py (axis 0 = X, 1 = Y, 2 = Z, positions in mm).

    toPoint         starts a point-to-point move (absolute, or relative with AMF_RELATIVE) and returns at once.
    getRPosition    reference position (the motion profile); getFPosition: feedback position (the same here).
    getMotorState   enabled, in position (stopped and settled), moving.
    A move of a motor that is off, or beyond the travel of the axis, raises AcscError.
    While a motor is off its position is where the hand puts it (Simulator panel), as RPOS follows FPOS
    on the controller.

This descriptive text is last edited 12-04-2026.
'''

import itertools

from Simulation.instrument import microscope

SYNCHRONOUS = None
AMF_WAIT = 0x00000001
AMF_RELATIVE = 0x00000002

_handles = itertools.count(1)
_open = set()


class AcscError(Exception):
    pass


def openCommEthernetTCP(address="10.0.0.100", port=701):
    return _open_handle()


def openCommDirect():
    return _open_handle()


def closeComm(hcomm):
    _open.discard(hcomm)


def enable(hcomm, axis, wait=SYNCHRONOUS):
    _axis(hcomm, axis).enabled = True


def disable(hcomm, axis, wait=SYNCHRONOUS):
    stage_axis = _axis(hcomm, axis)
    stage_axis.enabled = False
    stage_axis.halt()


def toPoint(hcomm, flags, axis, target, wait=SYNCHRONOUS):
    stage_axis = _axis(hcomm, axis)
    if flags and flags & AMF_RELATIVE:
        target = stage_axis.position() + target
    if not stage_axis.enabled:
        raise AcscError(f"Axis {axis}: the motor is disabled (simulated controller).")
    low, high = stage_axis.travel
    if not low <= target <= high:
        raise AcscError(f"Axis {axis}: {target} mm is beyond the travel {low} .. {high} mm (simulated controller).")
    stage_axis.move(target)


def getRPosition(hcomm, axis, wait=SYNCHRONOUS):
    return _axis(hcomm, axis).position()


def getFPosition(hcomm, axis, wait=SYNCHRONOUS):
    return _axis(hcomm, axis).position()


def getMotorState(hcomm, axis, wait=SYNCHRONOUS):
    stage_axis = _axis(hcomm, axis)
    return {"enabled": stage_axis.enabled, "in position": stage_axis.in_position(),
            "moving": stage_axis.moving(), "accelerating": False}


def _open_handle():
    handle = next(_handles)
    _open.add(handle)
    return handle


def _axis(hcomm, axis):
    if hcomm not in _open:
        raise AcscError("No connection to the controller (simulated controller).")
    axes = microscope().axes
    if not 0 <= axis < len(axes):
        raise AcscError(f"Axis {axis} does not exist (simulated controller with {len(axes)} axes).")
    return axes[axis]
