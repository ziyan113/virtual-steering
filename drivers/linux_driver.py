"""Linux virtual Xbox 360 controller backend using vgamepad over uinput."""

from __future__ import annotations

import logging
from typing import Any

from drivers.base_driver import BaseControllerDriver
from drivers.websocket_driver import WebSocketDriver

logger = logging.getLogger(__name__)

UDEV_FIX_INSTRUCTIONS = """
[SteerCV] Native Linux gamepad initialization failed ({reason}).
To grant non-root access to /dev/uinput (Fedora / Ubuntu / Arch):

  1. Ensure the uinput kernel module is loaded:
     sudo modprobe uinput

  2. Create a udev rule allowing the 'input' group (or logged-in user) access:
     echo 'KERNEL=="uinput", MODE="0660", GROUP="input", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/99-uinput.rules

  3. Add your user to the 'input' group and reload udev rules:
     sudo usermod -aG input "$USER"
     sudo udevadm control --reload-rules && sudo udevadm trigger

  4. Log out and log back in (or reboot) for group membership to take effect.

[SteerCV] Falling back to WebSocketDriver on ws://{host}:{port}.
""".strip()


class LinuxDriver(BaseControllerDriver):
    """Virtual Xbox 360 gamepad driver for Linux using ``vgamepad`` + ``uinput``.

    If ``/dev/uinput`` is missing or inaccessible (``PermissionError`` /
    ``FileNotFoundError`` / ``OSError``), prints actionable ``udev`` setup
    instructions and transparently falls back to :class:`WebSocketDriver`.
    """

    def __init__(
        self,
        ws_host: str = "localhost",
        ws_port: int = 8765,
        gamepad: Any | None = None,
    ) -> None:
        """Initialize the Linux ``VX360Gamepad`` or fall back to WebSocket.

        Args:
            ws_host: Host for the fallback :class:`WebSocketDriver`.
            ws_port: Port for the fallback :class:`WebSocketDriver`.
            gamepad: Optional pre-built gamepad instance (primarily for testing).
        """
        self._gamepad: Any | None = None
        self._fallback: WebSocketDriver | None = None
        self._closed = False

        if gamepad is not None:
            self._gamepad = gamepad
            return

        try:
            import vgamepad

            self._gamepad = vgamepad.VX360Gamepad()
            logger.info("Initialized Linux VX360Gamepad over /dev/uinput.")
        except (PermissionError, FileNotFoundError, OSError, ImportError) as exc:
            print(UDEV_FIX_INSTRUCTIONS.format(reason=exc, host=ws_host, port=ws_port))
            logger.warning("LinuxDriver falling back to WebSocketDriver: %s", exc)
            self._fallback = WebSocketDriver(host=ws_host, port=ws_port)

    @property
    def is_fallback(self) -> bool:
        """Return ``True`` if running via the WebSocket fallback."""
        return self._fallback is not None

    @property
    def driver_name(self) -> str:
        if self._fallback is not None:
            return f"Linux Fallback -> {self._fallback.driver_name}"
        return "LinuxDriver (vgamepad / uinput)"

    def set_steering(self, angle: float) -> None:
        clamped = self.clamp_steering(angle)
        if self._fallback is not None:
            self._fallback.set_steering(clamped)
            return
        if self._gamepad is not None:
            self._gamepad.left_joystick_float(x_value_float=clamped, y_value_float=0.0)
            self._gamepad.update()

    def set_throttle(self, val: float) -> None:
        clamped = self.clamp_unit(val)
        if self._fallback is not None:
            self._fallback.set_throttle(clamped)
            return
        if self._gamepad is not None:
            self._gamepad.right_trigger_float(value_float=clamped)
            self._gamepad.update()

    def set_brake(self, val: float) -> None:
        clamped = self.clamp_unit(val)
        if self._fallback is not None:
            self._fallback.set_brake(clamped)
            return
        if self._gamepad is not None:
            self._gamepad.left_trigger_float(value_float=clamped)
            self._gamepad.update()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._fallback is not None:
            self._fallback.close()
            self._fallback = None
        if self._gamepad is not None:
            try:
                self._gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
                self._gamepad.right_trigger_float(value_float=0.0)
                self._gamepad.left_trigger_float(value_float=0.0)
                self._gamepad.update()
            except Exception:
                pass
            self._gamepad = None
