"""Windows Job ownership: assign a suspended child before any of its code runs."""
import ctypes as C
from ctypes import wintypes as W
import subprocess
import time


class Limits(C.Structure):
    _fields_ = [('PerProcessUserTimeLimit', C.c_longlong), ('PerJobUserTimeLimit', C.c_longlong),
                ('LimitFlags', W.DWORD), ('MinimumWorkingSetSize', C.c_size_t),
                ('MaximumWorkingSetSize', C.c_size_t), ('ActiveProcessLimit', W.DWORD),
                ('Affinity', C.c_size_t), ('PriorityClass', W.DWORD), ('SchedulingClass', W.DWORD)]


class IO(C.Structure):
    _fields_ = [(name, C.c_ulonglong) for name in
                ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]


class Extended(C.Structure):
    _fields_ = [('BasicLimitInformation', Limits), ('IoInfo', IO),
                ('ProcessMemoryLimit', C.c_size_t), ('JobMemoryLimit', C.c_size_t),
                ('PeakProcessMemoryUsed', C.c_size_t), ('PeakJobMemoryUsed', C.c_size_t)]


class Accounting(C.Structure):
    _fields_ = [(name, C.c_longlong) for name in
                ('TotalUserTime', 'TotalKernelTime', 'ThisPeriodTotalUserTime', 'ThisPeriodTotalKernelTime')]
    _fields_ += [(name, W.DWORD) for name in
                 ('TotalPageFaultCount', 'TotalProcesses', 'ActiveProcesses', 'TotalTerminatedProcesses')]


class OwnedJob:
    def __init__(self):
        self.k = C.WinDLL('kernel32', use_last_error=True)
        definitions = {
            'CreateJobObjectW': ([C.c_void_p, W.LPCWSTR], W.HANDLE),
            'SetInformationJobObject': ([W.HANDLE, C.c_int, C.c_void_p, W.DWORD], W.BOOL),
            'QueryInformationJobObject': ([W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.c_void_p], W.BOOL),
            'AssignProcessToJobObject': ([W.HANDLE, W.HANDLE], W.BOOL),
            'TerminateJobObject': ([W.HANDLE, W.UINT], W.BOOL),
            'TerminateProcess': ([W.HANDLE, W.UINT], W.BOOL),
            'WaitForSingleObject': ([W.HANDLE, W.DWORD], W.DWORD),
            'ResumeThread': ([W.HANDLE], W.DWORD),
            'CloseHandle': ([W.HANDLE], W.BOOL)}
        for name, (args, result) in definitions.items():
            fn = getattr(self.k, name)
            fn.argtypes, fn.restype = args, result
        self.handle = self.k.CreateJobObjectW(None, None)
        if not self.handle:
            raise C.WinError(C.get_last_error())
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE; no breakaway
        if not self.k.SetInformationJobObject(self.handle, 9, C.byref(limits), C.sizeof(limits)):
            self.k.CloseHandle(self.handle)
            raise C.WinError(C.get_last_error())
        self.pid = None

    def start(self, executable, env):
        import _winapi
        process, thread, pid, _ = _winapi.CreateProcess(
            executable, subprocess.list2cmdline([executable, 'serve']), None, None, False,
            0x4 | 0x08000000, env, None, subprocess.STARTUPINFO())
        try:
            if not self.k.AssignProcessToJobObject(self.handle, process):
                raise RuntimeError('Cannot establish exclusive Job ownership')
            self.pid = pid
            if self.k.ResumeThread(thread) == 0xffffffff:
                raise C.WinError(C.get_last_error())
        except BaseException:
            # This handle identifies our still-suspended child, never a PID lookup.
            self.k.TerminateProcess(process, 1)
            if self.k.WaitForSingleObject(process, 5000) != 0:
                raise RuntimeError('Suspended child exit unconfirmed')
            raise
        finally:
            _winapi.CloseHandle(thread)
            _winapi.CloseHandle(process)

    def accounting(self):
        value = Accounting()
        if not self.k.QueryInformationJobObject(self.handle, 1, C.byref(value), C.sizeof(value), None):
            raise C.WinError(C.get_last_error())
        return {name: getattr(value, name) for name, _ in value._fields_}

    def shutdown(self, timeout=10):
        started = time.perf_counter()
        before = self.accounting()
        if not self.k.TerminateJobObject(self.handle, 1):
            raise C.WinError(C.get_last_error())
        while True:
            after = self.accounting()
            if after['ActiveProcesses'] == 0:
                self.k.CloseHandle(self.handle)
                self.handle = None
                return {'verified': True, 'method': 'owned Windows Job active process count zero',
                        'before': before, 'after': after,
                        'cleanup_ms': (time.perf_counter()-started)*1000}
            if time.perf_counter()-started >= timeout:
                raise RuntimeError('Owned server tree exit unconfirmed; stop batch')
            time.sleep(.02)

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)  # kill-on-close fallback; not a confirmation
            self.handle = None
