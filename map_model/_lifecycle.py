"""Cross-platform launcher-exit watchdog and child-process lifecycle management.

On POSIX, `scripts/map-python.mjs` forwards SIGINT/SIGTERM/SIGHUP directly to the
Python child. On Windows, forced termination (`TerminateProcess`) of the Node
launcher bypasses JS signal handlers; watching the launcher's Win32 kernel
process handle ensures `map_model.*` workers never remain orphaned holding
port 8768, DST worldgen ports, or GPU memory.

Child subprocesses (such as DST worldgen servers) are tracked in a
lock-serialized registry — and on Windows, `map_model` workers bind themselves
to a `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Win32 Job Object — so forced
termination (`os._exit`, `TerminateProcess`, or `SIGTERM`) never orphans
descendant processes.
"""

from __future__ import annotations

import _thread
import ctypes
import os
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Optional, Sequence

_CHILD_PROCS_LOCK = threading.Lock()
_CHILD_PROCS: Dict[subprocess.Popen, threading.Lock] = {}
_INFLIGHT_SPAWNS = 0
_INFLIGHT_COND = threading.Condition(_CHILD_PROCS_LOCK)
_SHUTTING_DOWN = threading.Event()
_WIN32_JOB_LOCK = threading.Lock()
_WIN32_PROCESS_JOB: Optional[int] = None


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _win_error(code: int, message: str) -> OSError:
    """Construct a WinError on Windows or a compatible OSError carrying `winerror`."""
    if hasattr(ctypes, "WinError"):
        return ctypes.WinError(code, message)
    err = OSError(None, f"{message} (winerror={code})")
    err.winerror = code  # type: ignore[attr-defined]
    return err


def ensure_win32_process_job(
    *,
    _kernel32: Any = None,
    _get_last_error: Optional[Callable[[], int]] = None,
) -> int:
    """Attach the current process to a kill-on-close Win32 Job Object once.

    Any child or grandchild spawned by this worker inherits job membership and
    is terminated atomically by the Windows kernel when this process exits.
    Raises an actionable WinError/OSError (preserving the original Win32 error
    code before closing handles) if creation, configuration, or assignment fails.
    """
    global _WIN32_PROCESS_JOB
    if _kernel32 is None and os.name != "nt":
        return 0
    with _WIN32_JOB_LOCK:
        if _kernel32 is None and _WIN32_PROCESS_JOB is not None:
            return _WIN32_PROCESS_JOB
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

        kernel32 = _kernel32
        if kernel32 is None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            kernel32.CreateJobObjectW.restype = ctypes.c_void_p
            kernel32.SetInformationJobObject.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            kernel32.SetInformationJobObject.restype = ctypes.c_int
            kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            kernel32.AssignProcessToJobObject.restype = ctypes.c_int
            kernel32.GetCurrentProcess.argtypes = []
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int

        get_err = _get_last_error or ctypes.get_last_error

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            err = int(get_err())
            raise _win_error(err, "Failed to create Windows kill-on-close Job Object (CreateJobObjectW)")

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_set = kernel32.SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok_set:
            err = int(get_err())
            kernel32.CloseHandle(job)
            raise _win_error(
                err,
                "Failed to configure Windows kill-on-close Job Object (SetInformationJobObject)",
            )

        ok_assign = kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
        if not ok_assign:
            err = int(get_err())
            kernel32.CloseHandle(job)
            raise _win_error(
                err,
                "Failed to assign worker to Windows kill-on-close Job Object (AssignProcessToJobObject)",
            )

        job_int = int(job)
        if _kernel32 is None:
            _WIN32_PROCESS_JOB = job_int
        return job_int


def is_shutting_down() -> bool:
    return _SHUTTING_DOWN.is_set()


def request_shutdown() -> None:
    """Signal shutdown lock-free so stalled spawns cannot block teardown."""
    _SHUTTING_DOWN.set()


def _reset_shutdown_state() -> None:
    """Test-only helper to clear the global shutdown latch between unit tests."""
    _SHUTTING_DOWN.clear()


def _kill_and_reap_locked(proc: subprocess.Popen) -> None:
    """Kill and reap `proc` (and its POSIX process group if session leader).

    Caller must hold `proc`'s lifecycle lock so `proc` cannot be concurrently
    reaped (and its PID recycled) between `poll()` and `killpg()`/`kill()`.
    """
    if proc.poll() is not None:
        return
    if os.name != "nt":
        try:
            pgid = os.getpgid(proc.pid)
            if pgid == proc.pid and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def spawn_child_process(
    cmd: Sequence[str],
    *,
    _popen: Optional[Callable[..., subprocess.Popen]] = None,
    **kwargs: Any,
) -> subprocess.Popen:
    """Require Windows Job Object attachment, spawn without holding registry lock, and register atomically.

    `_CHILD_PROCS_LOCK` is held only for microsecond state updates (never across
    `Popen` or `wait`), so a stalled child launch can never block `request_shutdown()`
    or the watchdog's forced-exit deadline, while in-flight spawns are still tracked
    and immediately torn down if shutdown begins before `Popen` returns.
    """
    global _INFLIGHT_SPAWNS
    if os.name == "nt":
        ensure_win32_process_job()
    popen_fn = _popen or subprocess.Popen
    proc_lock = threading.Lock()
    with _CHILD_PROCS_LOCK:
        if _SHUTTING_DOWN.is_set():
            raise RuntimeError("Process shutdown in progress")
        _INFLIGHT_SPAWNS += 1
    try:
        proc = popen_fn(cmd, **kwargs)
        with _CHILD_PROCS_LOCK:
            _CHILD_PROCS[proc] = proc_lock
            should_kill = _SHUTTING_DOWN.is_set()
        if should_kill:
            with proc_lock:
                if proc.poll() is None:
                    _kill_and_reap_locked(proc)
                with _CHILD_PROCS_LOCK:
                    _CHILD_PROCS.pop(proc, None)
            raise RuntimeError("Process shutdown in progress")
        return proc
    finally:
        with _CHILD_PROCS_LOCK:
            _INFLIGHT_SPAWNS -= 1
            _INFLIGHT_COND.notify_all()


def register_child_process(proc: subprocess.Popen) -> None:
    """Track a spawned child process for deterministic teardown on shutdown."""
    proc_lock = threading.Lock()
    with _CHILD_PROCS_LOCK:
        if _SHUTTING_DOWN.is_set():
            should_kill = True
        else:
            _CHILD_PROCS[proc] = proc_lock
            should_kill = False
    if should_kill:
        with proc_lock:
            _kill_and_reap_locked(proc)
        raise RuntimeError("Process shutdown in progress")


def poll_child_process(proc: subprocess.Popen) -> Optional[int]:
    """Poll a registered child process while serialized against teardown."""
    with _CHILD_PROCS_LOCK:
        proc_lock = _CHILD_PROCS.get(proc)
    if proc_lock is None:
        return proc.returncode if proc.returncode is not None else proc.poll()
    with proc_lock:
        rc = proc.poll()
        if rc is not None:
            with _CHILD_PROCS_LOCK:
                _CHILD_PROCS.pop(proc, None)
        return rc


def stop_child_process(proc: subprocess.Popen, graceful_timeout: float = 0.0) -> None:
    """Stop, reap, and unregister a child process safely across threads."""
    with _CHILD_PROCS_LOCK:
        proc_lock = _CHILD_PROCS.get(proc)
    if proc_lock is None:
        # Already unregistered (or never registered); only reap if not already exited
        if proc.returncode is not None:
            return
        proc_lock = threading.Lock()
    if graceful_timeout > 0.0 and not _SHUTTING_DOWN.is_set():
        with proc_lock:
            if proc.poll() is not None:
                with _CHILD_PROCS_LOCK:
                    _CHILD_PROCS.pop(proc, None)
                return
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + graceful_timeout
        while time.monotonic() < deadline and not _SHUTTING_DOWN.is_set():
            with proc_lock:
                if proc.poll() is not None:
                    with _CHILD_PROCS_LOCK:
                        _CHILD_PROCS.pop(proc, None)
                    return
            time.sleep(0.05)
    with proc_lock:
        if proc.poll() is None:
            _kill_and_reap_locked(proc)
        with _CHILD_PROCS_LOCK:
            _CHILD_PROCS.pop(proc, None)


def terminate_registered_children() -> None:
    """Force-kill and reap all currently registered child processes."""
    with _CHILD_PROCS_LOCK:
        items = list(_CHILD_PROCS.items())
    for proc, proc_lock in items:
        with proc_lock:
            if proc.poll() is None:
                _kill_and_reap_locked(proc)
            with _CHILD_PROCS_LOCK:
                _CHILD_PROCS.pop(proc, None)


def _wait_win32_parent_exit(pid: int) -> bool:
    """Block until Windows process `pid` exits via kernel32 WaitForSingleObject."""
    from ctypes import wintypes

    SYNCHRONIZE = 0x00100000
    INFINITE = 0xFFFFFFFF
    WAIT_OBJECT_0 = 0x00000000
    ERROR_ACCESS_DENIED = 5

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not handle:
        err = ctypes.get_last_error()
        # Only exit if the parent process is actually gone (not access denied)
        return err != ERROR_ACCESS_DENIED
    try:
        res = kernel32.WaitForSingleObject(handle, INFINITE)
        return res == WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def arm_parent_exit_watchdog(
    *,
    env_var: str = "DST_MAP_LAUNCHER_PID",
    grace_sec: float = 1.5,
    _wait_fn: Optional[Callable[[int], bool]] = None,
    _interrupt_fn: Optional[Callable[[], None]] = None,
    _force_exit_fn: Optional[Callable[[int], None]] = None,
) -> Optional[threading.Thread]:
    """Start a daemon thread on Windows that stops this process if its launcher dies.

    On Windows (when `_wait_fn` is None), also attaches the current process to a
    kill-on-close Job Object so descendant processes cannot outlive this worker.
    """
    if _wait_fn is None and os.name != "nt":
        return None
    if _wait_fn is None and os.name == "nt":
        ensure_win32_process_job()
    raw = (os.environ.get(env_var) or "").strip()
    if not raw:
        return None
    try:
        parent_pid = int(raw)
    except ValueError:
        return None
    if parent_pid <= 0 or parent_pid == os.getpid():
        return None

    wait_fn = _wait_fn or _wait_win32_parent_exit
    interrupt_fn = _interrupt_fn or _thread.interrupt_main
    force_exit_fn = _force_exit_fn or os._exit

    def _watch() -> None:
        if not wait_fn(parent_pid):
            return
        deadline = time.monotonic() + max(0.0, grace_sec)
        request_shutdown()
        try:
            interrupt_fn()
        except Exception:
            pass
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)

        # Bound best-effort child teardown so a stalled Popen or hung proc.wait()
        # can never prevent forced exit from firing. On Windows, the mandatory
        # kill-on-close Job Object terminates all descendants atomically on exit.
        inflight_wait = min(0.05, max(0.0, grace_sec))

        def _teardown() -> None:
            if inflight_wait > 0:
                with _CHILD_PROCS_LOCK:
                    wait_end = time.monotonic() + inflight_wait
                    while _INFLIGHT_SPAWNS > 0:
                        rem = wait_end - time.monotonic()
                        if rem <= 0:
                            break
                        _INFLIGHT_COND.wait(timeout=rem)
            terminate_registered_children()

        teardown_thread = threading.Thread(target=_teardown, name="watchdog-teardown", daemon=True)
        teardown_thread.start()
        teardown_budget = min(0.5, max(0.05, grace_sec)) if grace_sec > 0 else 0.05
        teardown_thread.join(timeout=teardown_budget)
        force_exit_fn(1)

    t = threading.Thread(target=_watch, name="parent-exit-watchdog", daemon=True)
    t.start()
    return t
