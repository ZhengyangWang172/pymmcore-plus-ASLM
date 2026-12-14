'''
Scanning Live: after Setup, Live shows the scanned light sheet (ASLM) at the frame rate of the calibration file.

    Before Setup        Live is the normal Live of the camera: the light sheet stands still (alignment, calibration).
    After Setup         The camera waits for trigger pulses (Edge Trigger). When Live starts, the AO and counter tasks
                        of Setup start: ctr0 sends pulses on PFI12 until Live stops, and every pulse plays the
                        calibration file on the voice coil and starts one camera frame, as in an acquisition.
                        When Live stops, both tasks stop and ctr0 is set back to the pulses of one stack,
                        so Start can follow without a new Setup.
    Setup during Live   Live stops for the Setup (the camera settings change) and starts again by itself.
    Start during Live   The main window stops Live before the acquisition (GUI_windows/Image_panel.py).

The lasers are not switched: turn the laser on by hand (AOTF/AOM), as for the calibration.
The camera input of the DAQ (port0/line0) is not started, so the acquisition callback does not run:
nothing is saved and the stage does not move.
While Live scans, the display is refreshed every 100 ms (otherwise every exposure time: 1 ms after Setup).

main_tools.py adds it. GUI_windows and the GitHub Functions are not changed: ScanLive listens to the Live events
of the core and wraps MDA.setup_sequence of the running program.

This descriptive text is last edited 12-07-2026.
'''

from __future__ import annotations

PREVIEW_INTERVAL_MS = 100       # display refresh while Live scans


class ScanLive:
    '''
    Start and stop the Setup tasks of the DAQ together with Live.

    The inputs are:
        mda: the Acquisition object of the main window (MDA). Its DAQ is mda.DAQ_VC.
        preview: the ImagePreview of the camera display (ImageFrame.preview).
    '''

    def __init__(self, mda, preview):
        self.mda = mda
        self.daq = mda.DAQ_VC
        self.mmc = mda.mmc
        self.preview = preview
        self.scanning = False
        self._interval = None           # display refresh before the scan (ms)
        self.mmc.events.continuousSequenceAcquisitionStarted.connect(self._on_live_started)
        self.mmc.events.sequenceAcquisitionStopped.connect(self._on_live_stopped)

        setup = mda.setup_sequence

        def setup_keeping_live(*args, **kwargs):
            live = self.mmc.isSequenceRunning()
            if live:
                self.mmc.stopSequenceAcquisition()
            setup(*args, **kwargs)
            if live and mda._setup:
                self.mmc.startContinuousSequenceAcquisition()

        mda.setup_sequence = setup_keeping_live

    def _on_live_started(self, *_) -> None:
        # The acquisition (MDA._running) and the calibration (MDA._setup is False then) also start the camera
        if self.mda._running or not self.mda._setup or self.mda._trigger != 'Edge Trigger':
            return
        from nidaqmx.constants import AcquisitionType

        self.daq._task_co.timing.cfg_implicit_timing(AcquisitionType.CONTINUOUS)
        self.daq._task_ao.start()           # armed: waits for the first pulse on PFI12
        self.daq._task_co.start()
        self.scanning = True
        self._interval = self.preview.streaming_timer.interval()
        self.preview.streaming_timer.setInterval(PREVIEW_INTERVAL_MS)

    def _on_live_stopped(self, *_) -> None:
        if not self.scanning:
            return
        from nidaqmx.constants import AcquisitionType

        self.scanning = False
        self.daq._task_co.stop()
        self.daq._task_ao.stop()
        # Back to Setup: one pulse per frame of the stack
        self.daq._task_co.timing.cfg_implicit_timing(AcquisitionType.FINITE, self.mda._stack_height)
        self.preview.streaming_timer.setInterval(self._interval)


def add_scan_live(window) -> ScanLive:
    '''
    Make Live scan after Setup in the main window. It is kept as window.scan_live.
    '''
    window.scan_live = ScanLive(window.MDA, window.image_frame.preview)
    return window.scan_live
