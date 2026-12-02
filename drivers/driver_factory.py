"""Factory for auto-detecting the host OS and creating the optimal controller driver."""

from __future__ import annotations

import logging
import platform

from drivers.base_driver import BaseControllerDriver
from drivers.keyboard_driver import LinuxKeyboardDriver
from drivers.linux_driver import LinuxDriver
from drivers.macos_driver import MacOSDriver
from drivers.websocket_driver import WebSocketDriver
from drivers.windows_driver import WindowsDriver

logger = logging.getLogger(__name__)


def create_driver(
    prefer_websocket: bool = False,
    prefer_keyboard: bool = False,
    key_scheme: str = "arrows",
    ws_host: str = "localhost",
    ws_port: int = 8765,
) -> BaseControllerDriver:
    """Detect the current operating system and return the optimal controller driver.

    Args:
        prefer_websocket: When ``True``, bypass OS native drivers and start
            :class:`WebSocketDriver` directly (ideal for browser racing games).
        prefer_keyboard: When ``True``, emit PWM virtual keyboard presses
            (``arrows`` or ``wasd``) for keyboard-only browser games.
        key_scheme: Keyboard layout when ``prefer_keyboard=True`` (``"arrows"`` or ``"wasd"``).
        ws_host: Host interface for the WebSocket server (native fallback or direct).
        ws_port: Port for the WebSocket server.

    Returns:
        An initialized :class:`BaseControllerDriver` instance.
    """
    if prefer_websocket:
        logger.info("WebSocket-only mode selected; initializing WebSocketDriver.")
        return WebSocketDriver(host=ws_host, port=ws_port)

    system = platform.system()
    logger.info("Detected operating system: %s", system)

    if prefer_keyboard:
        if system == "Linux":
            return LinuxKeyboardDriver(key_scheme=key_scheme, ws_host=ws_host, ws_port=ws_port)
        if system == "Darwin":
            return MacOSDriver(ws_host=ws_host, ws_port=ws_port)
        logger.warning("Keyboard PWM mode requested on '%s'; falling back to MacOSDriver/pynput.", system)
        return MacOSDriver(ws_host=ws_host, ws_port=ws_port)

    if system == "Linux":
        return LinuxDriver(ws_host=ws_host, ws_port=ws_port)
    if system == "Windows":
        return WindowsDriver(ws_host=ws_host, ws_port=ws_port)
    if system == "Darwin":
        return MacOSDriver(ws_host=ws_host, ws_port=ws_port)

    logger.warning("Unsupported OS '%s'; defaulting to WebSocketDriver.", system)
    return WebSocketDriver(host=ws_host, port=ws_port)
