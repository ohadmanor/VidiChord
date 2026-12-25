"""Tests for the Windows system tray helper."""

from __future__ import annotations

import sys

import pytest

from vidichord.tray import TrayIcon


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only tray icon")
def test_tray_icon_starts_and_stops_cleanly() -> None:
    tray = TrayIcon(
        tooltip="VidiChord Test",
        on_open=lambda: None,
        on_quit=lambda: None,
    )
    started = tray.start()
    try:
        assert started is True
    finally:
        tray.stop()
    assert tray._hwnd is None
