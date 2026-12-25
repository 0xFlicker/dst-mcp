"""Cross-platform launcher-exit watchdog for `map_model` CLI entrypoints.

On POSIX, `scripts/map-python.mjs` forwards SIGINT/SIGTERM/SIGHUP directly to the
Python child. On Windows, forced termination (`TerminateProcess`) of the Node
launcher bypasses JS signal handlers; watching the launcher's Win32 kernel
process handle ensures `map_model.*` workers never remain orphaned holding
port 8768 or GPU memory.
"""

from __future__ import annotations

import _thread
import os
import threading
import time
from typing import Callable, Optional


def _wait_win32_parent_exit(pid: int) -> bool:
    """Block until Windows process `pid` exits via kernel32 WaitForSingleObject."""
    import ctypes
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
    """Start a daemon thread on Windows that stops this process if its launcher dies."""
    if _wait_fn is None and os.name != "nt":
        return None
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
        try:
            interrupt_fn()
        except Exception:
            pass
        if grace_sec > 0:
            time.sleep(grace_sec)
        force_exit_fn(1)

    t = threading.Thread(target=_watch, name="parent-exit-watchdog", daemon=True)
    t.start()
    return t
