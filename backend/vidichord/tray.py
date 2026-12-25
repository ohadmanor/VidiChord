"""Windows system tray icon for running VidiChord without a console window.

Implemented directly against Win32 (``user32`` and ``shell32``) via ``ctypes``
so the app needs no extra tray dependency. On non-Windows platforms or when
disabled, :class:`TrayIcon` is a no-op.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Callable

if sys.platform == "win32":
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    LRESULT = ctypes.c_ssize_t
    WPARAM = ctypes.c_size_t
    LPARAM = ctypes.c_ssize_t
    HCURSOR = wintypes.HANDLE
    HBRUSH = wintypes.HANDLE
    HICON = wintypes.HANDLE
    HMENU = wintypes.HANDLE
    HWND = wintypes.HWND
    HINSTANCE = wintypes.HINSTANCE

    WNDPROCTYPE = ctypes.WINFUNCTYPE(LRESULT, HWND, wintypes.UINT, WPARAM, LPARAM)

    WM_NULL = 0x0000
    WM_DESTROY = 0x0002
    WM_CLOSE = 0x0010
    WM_COMMAND = 0x0111
    WM_USER = 0x0400
    WM_TRAYICON = WM_USER + 20
    WM_LBUTTONUP = 0x0202
    WM_LBUTTONDBLCLK = 0x0203
    WM_RBUTTONUP = 0x0205
    WM_CONTEXTMENU = 0x007B

    NIM_ADD = 0x00000000
    NIM_DELETE = 0x00000002

    NIF_MESSAGE = 0x00000001
    NIF_ICON = 0x00000002
    NIF_TIP = 0x00000004

    IMAGE_ICON = 1
    LR_LOADFROMFILE = 0x00000010
    LR_DEFAULTSIZE = 0x00000040
    IDI_APPLICATION = 32512

    MF_STRING = 0x00000000
    MF_SEPARATOR = 0x00000800
    TPM_LEFTALIGN = 0x0000
    TPM_BOTTOMALIGN = 0x0020
    TPM_RIGHTBUTTON = 0x0002

    _CMD_OPEN = 1001
    _CMD_LOG = 1002
    _CMD_QUIT = 1003

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROCTYPE),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", HINSTANCE),
            ("hIcon", HICON),
            ("hCursor", HCURSOR),
            ("hbrBackground", HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", HICON),
        ]

    class _NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", HICON),
            ("szTip", wintypes.WCHAR * 128),
        ]

    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = HINSTANCE

    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM

    _user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, HINSTANCE]
    _user32.UnregisterClassW.restype = wintypes.BOOL

    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        HWND, HMENU, HINSTANCE, wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = HWND

    _user32.DefWindowProcW.argtypes = [HWND, wintypes.UINT, WPARAM, LPARAM]
    _user32.DefWindowProcW.restype = LRESULT

    _user32.DestroyWindow.argtypes = [HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL

    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.PostQuitMessage.restype = None

    _user32.PostMessageW.argtypes = [HWND, wintypes.UINT, WPARAM, LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL

    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = wintypes.BOOL

    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL

    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = LRESULT

    _user32.LoadImageW.argtypes = [
        HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ]
    _user32.LoadImageW.restype = wintypes.HANDLE

    _user32.LoadIconW.argtypes = [HINSTANCE, wintypes.LPCWSTR]
    _user32.LoadIconW.restype = HICON

    _user32.DestroyIcon.argtypes = [HICON]
    _user32.DestroyIcon.restype = wintypes.BOOL

    _user32.CreatePopupMenu.argtypes = []
    _user32.CreatePopupMenu.restype = HMENU

    _user32.AppendMenuW.argtypes = [HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
    _user32.AppendMenuW.restype = wintypes.BOOL

    _user32.SetMenuDefaultItem.argtypes = [HMENU, wintypes.UINT, wintypes.UINT]
    _user32.SetMenuDefaultItem.restype = wintypes.BOOL

    _user32.DestroyMenu.argtypes = [HMENU]
    _user32.DestroyMenu.restype = wintypes.BOOL

    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL

    _user32.SetForegroundWindow.argtypes = [HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL

    _user32.TrackPopupMenu.argtypes = [
        HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        HWND, ctypes.c_void_p,
    ]
    _user32.TrackPopupMenu.restype = wintypes.BOOL

    _shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
    _shell32.Shell_NotifyIconW.restype = wintypes.BOOL

    _shell32.ExtractIconW.argtypes = [HINSTANCE, wintypes.LPCWSTR, wintypes.UINT]
    _shell32.ExtractIconW.restype = HICON


class TrayIcon:
    """Background system tray icon with Open / Open Log / Quit actions."""

    def __init__(
        self,
        tooltip: str,
        on_open: Callable[[], None],
        on_quit: Callable[[], None],
        *,
        icon_path: Path | None = None,
        log_path: Path | None = None,
    ) -> None:
        self._tooltip = tooltip[:127]
        self._on_open = on_open
        self._on_quit = on_quit
        self._icon_path = icon_path
        self._log_path = log_path
        self._thread: threading.Thread | None = None
        self._hwnd: int | None = None
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self._wndproc_ref = None  # prevent GC while window is alive

    def start(self) -> bool:
        """Start the tray icon thread. Returns True if the icon was registered."""
        if sys.platform != "win32":
            return False
        self._thread = threading.Thread(target=self._run, name="vidichord-tray", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)
        return self._hwnd is not None

    def stop(self) -> None:
        """Remove the tray icon and exit its message loop."""
        if sys.platform != "win32" or self._stopped.is_set():
            return
        self._stopped.set()
        hwnd = self._hwnd
        if hwnd:
            try:
                _user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _load_icon(self, hinst: int) -> tuple[int, bool]:
        """Return ``(hicon, should_destroy)`` for the tray icon."""
        if self._icon_path is not None and self._icon_path.is_file():
            handle = _user32.LoadImageW(
                None,
                str(self._icon_path),
                IMAGE_ICON,
                0,
                0,
                LR_LOADFROMFILE | LR_DEFAULTSIZE,
            )
            if handle:
                return handle, True

        if getattr(sys, "frozen", False):
            handle = _shell32.ExtractIconW(hinst, sys.executable, 0)
            if handle and handle > 1:
                return handle, True

        return _user32.LoadIconW(None, ctypes.cast(IDI_APPLICATION, wintypes.LPCWSTR)), False

    def _open_log(self) -> None:
        if self._log_path is None:
            return
        try:
            if self._log_path.is_file():
                os.startfile(str(self._log_path))
        except Exception:
            pass

    def _show_menu(self, hwnd: int) -> None:
        menu = _user32.CreatePopupMenu()
        if not menu:
            return
        try:
            _user32.AppendMenuW(menu, MF_STRING, _CMD_OPEN, "Open VidiChord")
            _user32.SetMenuDefaultItem(menu, _CMD_OPEN, 0)
            if self._log_path is not None:
                _user32.AppendMenuW(menu, MF_STRING, _CMD_LOG, "Open Log")
            _user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, MF_STRING, _CMD_QUIT, "Quit")

            point = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(point))
            _user32.SetForegroundWindow(hwnd)
            _user32.TrackPopupMenu(
                menu,
                TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON,
                point.x,
                point.y,
                0,
                hwnd,
                None,
            )
            _user32.PostMessageW(hwnd, WM_NULL, 0, 0)
        finally:
            _user32.DestroyMenu(menu)

    def _run(self) -> None:
        hinst = _kernel32.GetModuleHandleW(None)
        class_name = f"VidiChordTray_{os.getpid()}_{id(self)}"
        nid = _NOTIFYICONDATAW()
        icon_added = False
        hicon = None
        owns_icon = False

        def remove_icon() -> None:
            nonlocal icon_added
            if icon_added:
                _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                icon_added = False

        def wndproc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_TRAYICON:
                event = lparam & 0xFFFF
                if event in (WM_LBUTTONUP, WM_LBUTTONDBLCLK):
                    self._on_open()
                    return 0
                if event in (WM_RBUTTONUP, WM_CONTEXTMENU):
                    self._show_menu(hwnd)
                    return 0
            elif msg == WM_COMMAND:
                cmd = wparam & 0xFFFF
                if cmd == _CMD_OPEN:
                    self._on_open()
                    return 0
                if cmd == _CMD_LOG:
                    self._open_log()
                    return 0
                if cmd == _CMD_QUIT:
                    remove_icon()
                    _user32.DestroyWindow(hwnd)
                    self._on_quit()
                    return 0
            elif msg == WM_CLOSE:
                remove_icon()
                _user32.DestroyWindow(hwnd)
                return 0
            elif msg == WM_DESTROY:
                remove_icon()
                _user32.PostQuitMessage(0)
                return 0
            return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc_ref = WNDPROCTYPE(wndproc)

        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = class_name

        atom = _user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._ready.set()
            return

        hwnd = None
        try:
            hwnd = _user32.CreateWindowExW(
                0, class_name, "VidiChord", 0,
                0, 0, 0, 0,
                None, None, hinst, None,
            )
            if not hwnd:
                self._ready.set()
                return

            hicon, owns_icon = self._load_icon(hinst)

            nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
            nid.hWnd = hwnd
            nid.uID = 1
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
            nid.uCallbackMessage = WM_TRAYICON
            nid.hIcon = hicon
            nid.szTip = self._tooltip

            if _shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)):
                icon_added = True
                self._hwnd = hwnd

            self._ready.set()

            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            remove_icon()
            self._hwnd = None
            if owns_icon and hicon:
                _user32.DestroyIcon(hicon)
            _user32.UnregisterClassW(class_name, hinst)
            self._ready.set()
