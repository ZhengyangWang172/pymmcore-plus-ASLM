from __future__ import annotations

import numpy as np

from .manual_static_ao import ManualStaticAO
from .waveform import DEFAULT_MAX_ABS_VOLTAGE, generate_sawtooth


class SawtoothAO:
    def __init__(self, daq, max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE):
        self.daq = daq
        self.max_abs_voltage = max_abs_voltage
        self._task = None

    def start(
        self,
        amplitude: float = 0.480,
        offset: float = 0.470,
        frequency_hz: float = 1.0,
        duration_s: float = 1.0,
        phase_deg: float = 180.0,
    ) -> np.ndarray:
        if self._task is not None:
            raise RuntimeError("Sawtooth AO is already running.")
        if self.daq._task_ao is not None:
            raise RuntimeError("Normal acquisition AO task is already configured.")

        sample_rate = float(self.daq.sample_rate)
        waveform = generate_sawtooth(
            amplitude=amplitude,
            offset=offset,
            frequency_hz=frequency_hz,
            sample_rate_hz=sample_rate,
            duration_s=duration_s,
            phase_deg=phase_deg,
            max_abs_voltage=self.max_abs_voltage,
        )

        import nidaqmx

        task = nidaqmx.Task()
        address = self.daq.name + self.daq._address_ao_mirror
        try:
            task.ao_channels.add_ao_voltage_chan(address, self.daq._address_ao_mirror)
            task.timing.cfg_samp_clk_timing(
                sample_rate,
                sample_mode=nidaqmx.constants.AcquisitionType.CONTINUOUS,
                samps_per_chan=waveform.size,
            )
            task.write(waveform, auto_start=False)
            task.start()
        except Exception:
            task.close()
            raise

        self._task = task
        return waveform

    def stop(self) -> None:
        if self._task is None:
            return

        task = self._task
        self._task = None
        try:
            task.stop()
        finally:
            try:
                task.close()
            finally:
                neutral = float(np.asarray(self.daq.mirror_neutral_v).reshape(-1)[0])
                manual = ManualStaticAO(self.daq, self.max_abs_voltage)
                manual.set_voltage(neutral)
                manual.stop()
