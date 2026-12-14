from __future__ import annotations

import threading
import time

import numpy as np

from .manual_static_ao import ManualStaticAO
from .waveform import DEFAULT_MAX_ABS_VOLTAGE, validate_waveform


class CalibrationCancelled(RuntimeError):
    pass


def release_setup_tasks(daq) -> None:
    '''
    Close the AO/CO/blanking tasks that Setup created (DAQ.program_waveforms), so AO0 and ctr0 are free.
    The caller sets MDA._setup = False: Setup must be clicked again before a normal acquisition.
    '''
    for name in ("_task_co", "_task_co1", "_task_ao", "_blank"):
        task = getattr(daq, name)
        if task is not None:
            task.close()
            if task in daq._all_tasks:
                daq._all_tasks.remove(task)
            setattr(daq, name, None)


class TriggeredCalibrationAcquisition:
    '''
    The hardware part of the automatic calibration and of the warm-up check: play a voice coil waveform
    and get the matching camera image. It uses the DAQ, MDA and mmc of the main GUI:
    - AO0 plays the waveform. It is armed first and started by the first rising edge on PFI12.
    - ctr0 sends one trigger pulse per frame on PFI12. The same pulse triggers the camera (Edge Trigger).
    - The camera runs a continuous sequence acquisition, so one pulse = one image.

    Every waveform is played (preconditioning_cycles + 1) times in a row and only the last image is evaluated.
    The warm-up cycles let the voice coil settle from the previous waveform. 1 warm-up cycle = LabVIEW.

    The laser is not switched here: it is turned on by hand (AOTF/AOM).

    NB:
    prepare() releases the AO/CO/blanking tasks of Setup and sets MDA._setup = False.
    Click Setup again before a normal acquisition.

    This descriptive text is last edited 12-03-2026.
    '''

    CAMERA_DEVICE = "Camera-1"
    REQUIRED_CAMERA_PROPERTIES = {
        "TriggerMode": "Edge Trigger",
        "ScanDirection": "Up",
        "ScanMode": "Scan Width",
        "Port": "Dynamic Range",
    }
    REQUIRED_SCAN_WIDTH = 4

    def __init__(
        self,
        daq,
        mda,
        frame_rate_hz: float,
        expected_samples: int,
        max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE,
        preconditioning_cycles: int = 1,
    ):
        self.daq = daq
        self.mda = mda
        self.mmc = mda.mmc
        self.frame_rate_hz = float(frame_rate_hz)
        self.expected_samples = int(expected_samples)
        self.max_abs_voltage = float(max_abs_voltage)
        self.preconditioning_cycles = int(preconditioning_cycles)
        self.total_cycles = self.preconditioning_cycles + 1
        self.total_samples = self.expected_samples * self.total_cycles

        # Read back from the camera in prepare(), for the timing check and the report
        self.camera_exposure_ms: float | None = None
        self.camera_scan_width: int | None = None
        self.image_height: int | None = None

        self._ao_task = None
        self._co_task = None
        self._owns_hardware = False
        self._camera_sequence_started = False

    def prepare(self) -> None:
        '''
        Take over the hardware from Setup.

        The order is:
            First check that Setup was done, no acquisition runs and the camera is set.
            Then release the Setup tasks and create the calibration AO and CO tasks.
            Lastly start the camera sequence.
        '''
        if not self.mda._setup:
            raise RuntimeError("Click Setup first.")
        if self.mda._running:
            raise RuntimeError("Normal acquisition is already running.")
        self._read_camera_state()

        # From here on Setup is used up, also if a step fails
        self._owns_hardware = True
        self.mda._setup = False
        try:
            release_setup_tasks(self.daq)
            self._create_daq_tasks()
            if self.mmc.isSequenceRunning():
                self.mmc.stopSequenceAcquisition()
            self._drain_buffer()
            self.mmc.startContinuousSequenceAcquisition()
            self._camera_sequence_started = True
        except BaseException:
            try:
                self.close()
            except Exception as cleanup_error:
                print(f"Calibration prepare cleanup failed: {cleanup_error}")
            raise

    def acquire(self, waveform: np.ndarray, cancel_event: threading.Event | None = None) -> np.ndarray:
        '''Play one candidate waveform (warm-up cycles + 1) and return the last image. Used by the optimizer.'''
        return self._play_candidate(waveform, cancel_event, keep_warmup=False)[-1]

    def acquire_frames(self, waveform: np.ndarray, cancel_event: threading.Event | None = None) -> list[np.ndarray]:
        '''Same as acquire(), but return every image: the warm-up images first, the evaluation image last.'''
        return self._play_candidate(waveform, cancel_event, keep_warmup=True)

    def _play_candidate(self, waveform, cancel_event, keep_warmup: bool) -> list[np.ndarray]:
        '''
        This is an instance function.

        The order is important:
            First the waveform is checked and repeated for every cycle.
            Then the AO task is armed (it waits for the first rising edge on PFI12).
            Then the counter starts the pulse train, which starts the AO and triggers the camera.
            Lastly we wait until the AO and the counter are done and every camera image has arrived,
            so the next candidate never starts in the middle of this one.

        A missing image (timeout) or an extra image is a synchronization problem and raises an error.
        '''
        arr = np.asarray(waveform, dtype=np.float64)
        validate_waveform(arr, expected_samples=self.expected_samples, max_abs_voltage=self.max_abs_voltage).require_valid()

        self._drain_buffer()
        deadline = time.monotonic() + self.total_cycles / self.frame_rate_hz + 2.0
        frames: list[np.ndarray] = []
        received = 0
        ao_done = co_done = False
        try:
            self._ao_task.write(np.tile(arr, self.total_cycles), auto_start=False)
            self._ao_task.start()
            self._co_task.start()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise CalibrationCancelled("Automatic calibration cancelled.")
                ao_done = ao_done or bool(self._ao_task.is_task_done())
                co_done = co_done or bool(self._co_task.is_task_done())

                while self.mmc.getRemainingImageCount() > 0:
                    if received == self.total_cycles:
                        raise RuntimeError("More camera images were received than candidate trigger cycles.")
                    frame = self.mmc.popNextImage()
                    received += 1
                    if keep_warmup or received == self.total_cycles:
                        frames.append(np.array(frame))

                if ao_done and co_done and received == self.total_cycles:
                    return frames
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Calibration candidate timed out (AO done={ao_done}, counter done={co_done}, "
                        f"camera frames={received}/{self.total_cycles})."
                    )
                time.sleep(0.002)
        finally:
            self._stop_task(self._co_task)
            self._stop_task(self._ao_task)

    def close(self) -> None:
        '''
        Give the hardware back. Every step is tried, also if an earlier step fails:
            stop the camera sequence
            close the calibration tasks
            move the voice coil back to DAQ.mirror_neutral_v
        The errors are raised together at the end.
        '''
        errors: list[Exception] = []

        def attempt(step) -> None:
            try:
                step()
            except Exception as exc:
                errors.append(exc)

        if self._camera_sequence_started:
            self._camera_sequence_started = False
            if self.mmc.isSequenceRunning():
                attempt(self.mmc.stopSequenceAcquisition)
        for task in (self._co_task, self._ao_task):
            if task is not None:
                self._stop_task(task)
                attempt(task.close)
        self._co_task = self._ao_task = None

        if self._owns_hardware:
            self._owns_hardware = False
            attempt(self._restore_neutral)

        if errors:
            raise RuntimeError(
                "Calibration cleanup encountered errors: " + "; ".join(str(error) for error in errors)
            ) from errors[0]

    def _read_camera_state(self) -> None:
        '''
        This is an instance function.
        Check the rolling shutter settings that Setup writes to the camera,
        and read the exposure, scan width and image height for the timing check and the report.
        '''
        values = {
            name: str(self.mmc.getProperty(self.CAMERA_DEVICE, name)).strip()
            for name in (*self.REQUIRED_CAMERA_PROPERTIES, "ScanWidth", "Exposure")
        }
        wrong = [
            f"{name}={values[name]!r} (expected {expected!r})"
            for name, expected in self.REQUIRED_CAMERA_PROPERTIES.items()
            if values[name] != expected
        ]
        self.camera_scan_width = int(float(values["ScanWidth"]))
        if self.camera_scan_width != self.REQUIRED_SCAN_WIDTH:
            wrong.append(f"ScanWidth={self.camera_scan_width} (expected {self.REQUIRED_SCAN_WIDTH})")
        if wrong:
            raise RuntimeError(
                "Camera is not in the required pan-ASLM rolling-shutter state: " + ", ".join(wrong)
                + ". Set the camera in the Imaging GUI and click Setup again."
            )
        self.camera_exposure_ms = float(values["Exposure"])
        self.image_height = int(self.mmc.getImageHeight())

    def _create_daq_tasks(self) -> None:
        import nidaqmx

        self._ao_task = nidaqmx.Task()
        self._co_task = nidaqmx.Task()

        # AO0: all cycles of one candidate, started by the first counter pulse
        self._ao_task.ao_channels.add_ao_voltage_chan(
            self.daq.name + self.daq._address_ao_mirror,
            self.daq._address_ao_mirror,
        )
        self._ao_task.timing.cfg_samp_clk_timing(
            float(self.daq.sample_rate),
            sample_mode=nidaqmx.constants.AcquisitionType.FINITE,
            samps_per_chan=self.total_samples,
        )
        self._ao_task.triggers.start_trigger.cfg_dig_edge_start_trig(
            "/" + self.daq.name + self.daq._channel_co0_output,
            nidaqmx.constants.Edge.RISING,
        )

        # ctr0: one pulse per cycle, the same pulses trigger the camera
        self._co_task.co_channels.add_co_pulse_chan_freq(
            self.daq.name + self.daq._address_do_ctr,
            name_to_assign_to_channel="calibration_trigger",
            freq=self.frame_rate_hz,
            duty_cycle=0.1,
        )
        self._co_task.timing.cfg_implicit_timing(
            nidaqmx.constants.AcquisitionType.FINITE,
            samps_per_chan=self.total_cycles,
        )

    def _restore_neutral(self) -> None:
        manual = ManualStaticAO(self.daq, self.max_abs_voltage)
        manual.set_voltage(float(np.asarray(self.daq.mirror_neutral_v).reshape(-1)[0]))
        manual.stop()

    def _drain_buffer(self) -> None:
        while self.mmc.getRemainingImageCount() > 0:
            self.mmc.popNextImage()

    @staticmethod
    def _stop_task(task) -> None:
        # Stopping a task that is already done or failed must not hide the error that is being raised
        try:
            task.stop()
        except Exception:
            pass
