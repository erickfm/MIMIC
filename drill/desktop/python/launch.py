"""Run the Drill server so it can't outlive the desktop app.

  python launch.py <path/to/serve.py> [serve.py args...]

Runs serve.py in this process (runpy, as __main__), plus:
- stdin is a pipe from the app; when it closes (the app quit or crashed) this process ends and
  takes the sims and other children it started with it.
- Windows: the process puts itself in a Job Object with KILL_ON_JOB_CLOSE, so Windows ends every
  child (the sims) when this process ends, however it ends.
- POSIX: the app starts this as its own process group; on stdin EOF the whole group gets SIGTERM.
"""
import os, runpy, signal, sys, threading

_job = None   # keep the job handle open for the life of the process


def _windows_kill_on_close():
    global _job
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                   "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        return
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) and \
            k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):   # 9 = JobObjectExtendedLimitInformation
        _job = job


def _end():
    try:   # stdout is a pipe to the app, which may be gone (BrokenPipeError must not stop the exit)
        print("drill launch: the app went away; stopping the server", flush=True)
    except Exception:
        pass
    if os.name != "nt":
        try:
            os.killpg(os.getpgid(0), signal.SIGTERM)    # this process group: the server and its sims
        except Exception:
            pass
    os._exit(0)


def _watch_stdin(fd):
    # os.read on the raw descriptor: a daemon thread blocked inside sys.stdin's buffered reader
    # makes interpreter shutdown abort ("could not acquire lock for <stdin>")
    try:
        while os.read(fd, 4096):
            pass
    except Exception:
        pass
    _end()


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: launch.py <serve.py> [args...]")
    script = os.path.abspath(sys.argv[1])
    if os.name == "nt":
        try:
            _windows_kill_on_close()
        except Exception as e:
            print(f"drill launch: no job object ({e}); children may outlive a crash", flush=True)
    if sys.stdin is not None and not sys.stdin.isatty():
        fd = os.dup(sys.stdin.fileno())
        sys.stdin = open(os.devnull)    # the server never reads stdin; the pipe is only the app's lifeline
        threading.Thread(target=_watch_stdin, args=(fd,), daemon=True).start()
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
