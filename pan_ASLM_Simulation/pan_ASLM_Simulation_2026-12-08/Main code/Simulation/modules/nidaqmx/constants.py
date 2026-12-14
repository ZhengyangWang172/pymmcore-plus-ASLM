'''
Simulated nidaqmx.constants: the constants the pan-ASLM code uses.
'''

from enum import Enum


class AcquisitionType(Enum):
    FINITE = 10178
    CONTINUOUS = 10123


class Edge(Enum):
    RISING = 10280
    FALLING = 10171


class LineGrouping(Enum):
    CHAN_PER_LINE = 0
    CHAN_FOR_ALL_LINES = 1


class Signal(Enum):
    CHANGE_DETECTION_EVENT = 12511
