"""Windows virtual Xbox 360 controller backend using vgamepad and ViGEmBus."""

from __future__ import annotations

import logging
from typing import Any

from drivers.base_driver import BaseControllerDriver
from drivers.websocket_driver import WebSocketDriver

logger = logging.getLogger(__name__)

VIGEM_INSTRUCTIONS = """
[SteerCV] Windows virtual gamepad initialization failed ({reason}).
Please ensure the ViGEmBus driver is installed:
  https://github.com/nefarius/ViGEmBus/releases
Falling back to WebSocketDriver on ws://{host}:{port}.
""".strip()


class WindowsDriver(BaseControllerDriver):
    """Virtual Xbox 360 gamepad driver for Windows using ``vgamepad`` (ViGEmBus)."""

    def __init__(
        self,
        ws_host: str = "localhost",
        ws_port: int = 8765,
        gamepad: Any | None = None,
    ) -> None:
        """Initialize ``VX360Gamepad`` via ViGEmBus, falling back to WebSocket on error.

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
            logger.info("Initialized Windows VX360Gamepad via ViGEmBus.")
        except Exception as exc:
            print(VIGEM_INSTRUCTIONS.format(reason=exc, host=ws_host, port=ws_port))
            logger.warning("WindowsDriver falling back to WebSocketDriver: %s", exc)
            self._fallback = WebSocketDriver(host=ws_host, port=ws_port)

    @property
    def is_fallback(self) -> bool:
        """Return ``True`` if running via the WebSocket fallback."""
        return self._fallback is not None

    @property
    def driver_name(self) -> str:
        if self._fallback is not None:
            return f"Windows Fallback -> {self._fallback.driver_name}"
        return "WindowsDriver (vgamepad / ViGEmBus)"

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
