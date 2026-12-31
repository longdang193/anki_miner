"""Build-time identity and data-home isolation for portable Windows previews."""

from __future__ import annotations

import os
import re
import sys
from importlib import import_module
from pathlib import Path

_METADATA_MODULE = "anki_miner._preview_build"


def _read_build_commit() -> str | None:
    try:
        metadata = import_module(_METADATA_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != _METADATA_MODULE:
            raise
        return None  # The marker is deliberately absent in stable releases.

    value = getattr(metadata, "PREVIEW_COMMIT", None)
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{40}", value) is None:
        raise ValueError("Invalid generated Anki Miner preview commit.")
    return value


PREVIEW_COMMIT = _read_build_commit()


def configure_preview_home() -> None:
    """Replace inherited stable settings before any app/config imports."""
    if PREVIEW_COMMIT is None:
        return
    local_app_data = os.environ.get("LOCALAPPDATA")
    root = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    if not root.is_absolute():
        raise ValueError("Preview requires an absolute LOCALAPPDATA path.")
    os.environ["ANKI_MINER_HOME"] = str(root / "Anki Miner Preview" / "profile")


def write_build_commit() -> int:
    """Send only the embedded SHA to stdout, even in a Windows GUI build."""
    if PREVIEW_COMMIT is None:
        return 2
    if sys.stdout is not None:
        print(PREVIEW_COMMIT, flush=True)
        return 0
    if sys.platform != "win32":
        return 2

    # PyInstaller's windowed bootloader sets sys.stdout to None, even when
    # a parent supplies a standard output pipe to CreateProcess. Use that
    # inherited handle directly; do not attach a console or create a file.
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32
    get_handle = kernel32.GetStdHandle
    get_handle.argtypes = [wintypes.DWORD]
    get_handle.restype = wintypes.HANDLE
    handle = get_handle(-11)  # STD_OUTPUT_HANDLE
    if handle in (None, 0, ctypes.c_void_p(-1).value):
        return 2

    write_file = kernel32.WriteFile
    write_file.argtypes = [
        wintypes.HANDLE,
        ctypes.c_char_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    write_file.restype = wintypes.BOOL
    output = (PREVIEW_COMMIT + "\n").encode("ascii")
    written = wintypes.DWORD()
    ok = write_file(handle, output, len(output), ctypes.byref(written), None)
    return 0 if ok and written.value == len(output) else 2
