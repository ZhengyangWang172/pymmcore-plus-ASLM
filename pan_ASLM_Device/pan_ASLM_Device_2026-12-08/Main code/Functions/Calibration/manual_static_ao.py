from __future__ import annotations

import numpy as np

from .waveform import DEFAULT_MAX_ABS_VOLTAGE, validate_waveform


class ManualStaticAO:
    def __init__(self, daq, max_abs_voltage: float = DEFAULT_MAX_ABS_VOLTAGE):
        self.daq = daq
        self.max_abs_voltage = max_abs_voltage
        self._task = None

    def set_voltage(self, voltage: float) -> None:
        value = float(voltage)
        validate_waveform(
            [value],
            expected_samples=1,
            max_abs_voltage=self.max_abs_voltage,
        ).require_valid()

        if self._task is None:
            if self.daq._task_ao is not None:
                raise RuntimeError("Normal acquisition AO task is already configured.")
            self._task = self._create_task()

        try:
            self._task.write(value, auto_start=True)
        except Exception:
            self._task.close()
            self._task = None
            raise

    def stop(self) -> None:
        if self._task is None:
            return

        neutral = float(np.asarray(self.daq.mirror_neutral_v).reshape(-1)[0])

        try:
            validate_waveform(
                [neutral],
                expected_samples=1,
                max_abs_voltage=self.max_abs_voltage,
            ).require_valid()
            self._task.write(neutral, auto_start=True)
        finally:
            self._task.close()
            self._task = None

    def _create_task(self):
        import nidaqmx

        task = nidaqmx.Task()
        address = self.daq.name + self.daq._address_ao_mirror
        try:
            task.ao_channels.add_ao_voltage_chan(address, self.daq._address_ao_mirror)
        except Exception:
            task.close()
            raise
        return task
