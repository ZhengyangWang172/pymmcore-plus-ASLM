'''
Simulated nidaqmx.errors: the errors and warnings the pan-ASLM code uses.
'''


class Error(Exception):
    pass


class DaqError(Error):
    '''An NI-DAQmx error: the message, the NI-DAQmx error code and the task name, as in nidaqmx.'''

    def __init__(self, message: str, error_code: int, task_name: str = ""):
        if task_name:
            message = f"{message}\n\nTask Name: {task_name}"
        super().__init__(f"{message}\n\nStatus Code: {error_code}")
        self.error_code = error_code


class DaqWarning(Warning):
    pass


class DaqResourceWarning(ResourceWarning):
    pass
