"""Optional Windows core partition for the isolated CPU benchmark only."""
from contextlib import contextmanager
import ctypes


def _cores():
    # GetLogicalProcessorInformation returns records for one processor group.
    class ProcessorInfo(ctypes.Structure):
        _fields_ = [("mask", ctypes.c_size_t), ("relationship", ctypes.c_int),
                    ("reserved", ctypes.c_uint64 * 2)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if kernel.GetActiveProcessorGroupCount() != 1:
        raise RuntimeError("CPU partition requires one Windows processor group")
    query = kernel.GetLogicalProcessorInformation
    query.argtypes = [ctypes.POINTER(ProcessorInfo), ctypes.POINTER(ctypes.c_ulong)]
    size = ctypes.c_ulong()
    if query(None, ctypes.byref(size)) or ctypes.get_last_error() != 122:  # ERROR_INSUFFICIENT_BUFFER
        raise ctypes.WinError(ctypes.get_last_error())
    records = (ProcessorInfo * (size.value // ctypes.sizeof(ProcessorInfo)))()
    if not query(records, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    return sorted(record.mask for record in records if record.relationship == 0)  # RelationProcessorCore


def _current_mask():
    import win32api
    import win32process
    return win32process.GetProcessAffinityMask(win32api.GetCurrentProcess())[0]


def split_masks(replay_cores):
    """Reserve the last complete physical cores, keeping SMT siblings together."""
    allowed = _current_mask()
    cores = [mask for mask in _cores() if mask & allowed == mask]
    if type(replay_cores) is not int or not 0 < replay_cores < len(cores):
        raise ValueError("Need at least one whole core for each pool")
    return sum(cores[:-replay_cores]), sum(cores[-replay_cores:])


@contextmanager
def affinity(mask):
    """Only change this process. New children inherit the temporary mask."""
    import win32api
    import win32process
    process = win32api.GetCurrentProcess()
    original = _current_mask()
    if type(mask) is not int or mask <= 0 or mask & original != mask:
        raise ValueError("Mask must be a nonempty subset of current affinity")
    win32process.SetProcessAffinityMask(process, mask)
    try:
        yield
    finally:
        win32process.SetProcessAffinityMask(process, original)
