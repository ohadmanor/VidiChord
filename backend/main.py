"""VidiChord entry point.

Starts the API and static host, then opens a browser at it.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

_MAX_LOG_BYTES = 2 * 1024 * 1024


def _configure_console() -> Path | None:
    """Make stdout/stderr safe for Hebrew titles and windowless (console=False) runs.

    In a PyInstaller GUI build on Windows, ``sys.stdout`` and ``sys.stderr`` are
    ``None``. Without redirection, ``print()`` and uvicorn's log formatter fail.
    Redirect both to ``VidiChord.log`` beside the executable and return its path.
    """
    if sys.stdout is None or sys.stderr is None:
        log_path: Path | None = None
        stream = None
        try:
            base = (
                Path(sys.executable).resolve().parent
                if getattr(sys, "frozen", False)
                else Path(__file__).resolve().parent
            )
            log_path = base / "VidiChord.log"
            mode = "w" if log_path.is_file() and log_path.stat().st_size > _MAX_LOG_BYTES else "a"
            stream = log_path.open(mode, encoding="utf-8", errors="replace", buffering=1)
        except OSError:
            log_path = None
            stream = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
        return log_path

    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", "") or ""
        if encoding.lower() not in ("utf-8", "utf8"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass
    return None


def _update_splash(text: str) -> None:
    try:
        import pyi_splash  # type: ignore[import-not-found]

        pyi_splash.update_text(text)
    except Exception:
        pass


def _close_splash() -> None:
    try:
        import pyi_splash  # type: ignore[import-not-found]

        pyi_splash.close()
    except Exception:
        pass


def _configure_hf() -> None:
    """Quiet huggingface_hub's symlink warning and avoid OpenMP duplicate-lib aborts."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # torch and ctranslate2 each ship libiomp5md.dll on Windows; setting this
    # before either is imported prevents OMP Error #15 regardless of import order.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _opt_out_of_power_throttling() -> None:
    """Ask Windows to run this process at full speed even when it is not in view.

    Windows decides how hard to run a process from its window: one that is
    hidden or minimised gets a low quality-of-service level, and on battery
    that means efficiency cores at their most efficient clock. VidiChord's
    window is a console that sits behind the browser for the whole of a
    minutes-long analysis, which is exactly the case the heuristic gets wrong.
    Opting out of execution-speed throttling is the documented way to say so:
    ControlMask names the mechanism, a zero StateMask switches it off.

    Best effort. Windows releases without the setting reject the call, and
    nothing here is worth failing start-up over.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        process_power_throttling = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
        state = _PowerThrottlingState(
            Version=1,  # PROCESS_POWER_THROTTLING_CURRENT_VERSION
            ControlMask=0x1,  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            StateMask=0,
        )
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            process_power_throttling,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    except Exception:
        pass


# At module level rather than in main(), so that it also runs in the worker
# processes chord analysis spawns: each one re-runs this file - as __main__ in
# the frozen build, where freeze_support() below then takes over, and as
# __mp_main__ from source - but neither reaches main(). Children do not
# inherit the setting (checked: a child of an opted-out process reads back the
# system default), so each process has to ask for itself.
_opt_out_of_power_throttling()


def _configure_path() -> None:
    """Put the bundled ffmpeg on PATH, and warn if Node.js is missing.

    yt-dlp needs a JavaScript runtime to solve YouTube's player challenges.
    """
    from vidichord.config import FFMPEG_DIR

    if FFMPEG_DIR.is_dir():
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(FFMPEG_DIR)

    if shutil.which("node") is None:
        print(
            "Note: Node.js was not found on PATH. Some YouTube downloads may "
            "fail without a JavaScript runtime.",
            file=sys.stderr,
        )


def _on_server_ready(port: int, url: str, open_browser: bool) -> None:
    """Wait until uvicorn is accepting connections, then close the splash and open the browser."""
    def watch() -> None:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.2)
        _close_splash()
        if open_browser:
            webbrowser.open(url)

    threading.Thread(target=watch, name="vidichord-ready", daemon=True).start()


def main() -> None:
    log_path = _configure_console()
    _configure_hf()
    _update_splash("Starting VidiChord...")

    # The package lives beside this file when running from source.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _configure_path()

    # YouTube breaks yt-dlp every few weeks, and a newer yt-dlp is usually
    # out by then. Look for one now, before anything imports it, in the
    # background so the app opens at once. The packaged app does this too,
    # into a folder beside the exe.
    from vidichord.pipeline import ytdlp_update

    ytdlp_update.check_in_background()

    import uvicorn

    from vidichord.config import BACKEND_DIR, PORT
    from vidichord.tray import TrayIcon

    version = _version()
    url = f"http://127.0.0.1:{PORT}"
    print(f"VidiChord {version} listening on {url}")

    config = uvicorn.Config(
        "vidichord.server:app",
        host="127.0.0.1",
        port=PORT,
        log_level=os.environ.get("VIDICHORD_LOG_LEVEL", "warning"),
    )
    server = uvicorn.Server(config)

    open_browser = os.environ.get("VIDICHORD_NO_BROWSER") != "1"
    use_tray = (
        sys.platform == "win32"
        and open_browser
        and os.environ.get("VIDICHORD_NO_TRAY") != "1"
    )

    tray: TrayIcon | None = None
    if use_tray:
        def _quit() -> None:
            server.should_exit = True

            def _force_exit() -> None:
                time.sleep(3.0)
                os._exit(0)

            threading.Thread(target=_force_exit, daemon=True).start()

        ico_candidate = BACKEND_DIR / "VidiChord.ico"
        tray = TrayIcon(
            tooltip=f"VidiChord {version}",
            on_open=lambda: webbrowser.open(url),
            on_quit=_quit,
            icon_path=ico_candidate if ico_candidate.is_file() else None,
            log_path=log_path,
        )
        tray.start()

    _on_server_ready(PORT, url, open_browser=open_browser)

    try:
        server.run()
    finally:
        _close_splash()
        if tray is not None:
            tray.stop()


def _version() -> str:
    from vidichord import __version__

    return __version__


if __name__ == "__main__":
    # Chord extraction fans madmom out over worker processes. In the frozen
    # build a spawned worker re-runs this executable, and without this call it
    # would start another server instead of doing its work.
    import multiprocessing

    multiprocessing.freeze_support()
    main()
