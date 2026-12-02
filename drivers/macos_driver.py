"""macOS controller backend using pynput PWM key tapping and WebSocket streaming."""

from __future__ import annotations

import logging
from typing import Any

from drivers.keyboard_driver import PWMKeyboardDriver

logger = logging.getLogger(__name__)


class MacOSDriver(PWMKeyboardDriver):
    """macOS analog-simulation driver combining ``pynput`` PWM + WebSocket.

    Because macOS lacks a native kernel virtual Xbox gamepad driver comparable
    to Linux ``uinput`` or Windows ``ViGEmBus``, this driver simulates analog
    steering, throttle, and brake using Pulse-Width Modulation (PWM) key tapping
    while simultaneously streaming full-resolution float values over
    :class:`WebSocketDriver` for browser racing games.
    """

    def __init__(
        self,
        ws_host: str = "localhost",
        ws_port: int = 8765,
        pwm_hz: float = 25.0,
        steer_left_key: str = "a",
        steer_right_key: str = "d",
        throttle_key: str = "w",
        brake_key: str = "s",
        deadzone: float = 0.05,
        keyboard_controller: Any | None = None,
        enable_websocket: bool = True,
    ) -> None:
        if keyboard_controller is not None:
            resolved_kb: Any | None = keyboard_controller
        else:
            try:
                from pynput.keyboard import Controller

                resolved_kb = Controller()
            except Exception as exc:
                logger.warning(
                    "pynput keyboard Controller unavailable (%s); PWM key tapping disabled.",
                    exc,
                )
                resolved_kb = None

        super().__init__(
            key_map={
                "left": steer_left_key,
                "right": steer_right_key,
                "throttle": throttle_key,
                "brake": brake_key,
            },
            keyboard_controller=resolved_kb,
            pwm_hz=pwm_hz,
            deadzone=deadzone,
            ws_host=ws_host,
            ws_port=ws_port,
            enable_websocket=enable_websocket,
            thread_name="SteerCV-MacOS-PWM",
        )

    @property
    def driver_name(self) -> str:
        if self._ws_driver is not None:
            return f"MacOSDriver (pynput PWM + {self._ws_driver.url})"
        return "MacOSDriver (pynput PWM)"
