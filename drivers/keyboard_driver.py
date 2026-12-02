"""Shared PWM keyboard modulation and Linux uinput virtual keyboard driver."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from drivers.base_driver import BaseControllerDriver
from drivers.linux_driver import UDEV_FIX_INSTRUCTIONS
from drivers.websocket_driver import WebSocketDriver

logger = logging.getLogger(__name__)


class PWMKeyboardDriver(BaseControllerDriver):
    """Base driver simulating analog axes via frame-safe Pulse-Frequency / PWM key taps.

    Small deflections emit short, fixed-width key taps (``pulse_ms``, default 22 ms
    so 60 FPS browser games reliably register each tap without aliasing) spaced
    out proportionally to the input magnitude. Large deflections (``>= hold_threshold``)
    transition smoothly into a continuous key hold.
    """

    def __init__(
        self,
        key_map: dict[str, Any],
        keyboard_controller: Any | None = None,
        pwm_hz: float = 20.0,
        deadzone: float = 0.04,
        pulse_ms: float = 26.0,
        hold_threshold: float = 0.85,
        ws_host: str = "localhost",
        ws_port: int = 8765,
        enable_websocket: bool = False,
        thread_name: str = "SteerCV-PWM-Keyboard",
    ) -> None:
        self._period = 1.0 / max(5.0, pwm_hz)
        self._deadzone = deadzone
        self._pulse_s = max(0.010, pulse_ms / 1000.0)
        self._hold_threshold = hold_threshold
        self._keys = dict(key_map)
        self._keyboard = keyboard_controller

        self._lock = threading.Lock()
        self._steering = 0.0
        self._throttle = 0.0
        self._brake = 0.0
        self._pressed: set[Any] = set()
        self._channel_timers: dict[str, float] = {
            "left": 0.0,
            "right": 0.0,
            "throttle": 0.0,
            "brake": 0.0,
        }
        self._stop_event = threading.Event()
        self._closed = False

        self._ws_driver: WebSocketDriver | None = (
            WebSocketDriver(host=ws_host, port=ws_port) if enable_websocket else None
        )

        self._pwm_thread = threading.Thread(
            target=self._pwm_loop,
            name=thread_name,
            daemon=True,
        )
        self._pwm_thread.start()

    def set_steering(self, angle: float) -> None:
        clamped = self.clamp_steering(angle)
        with self._lock:
            self._steering = clamped
        if self._ws_driver is not None:
            self._ws_driver.set_steering(clamped)

    def set_throttle(self, val: float) -> None:
        clamped = self.clamp_unit(val)
        with self._lock:
            self._throttle = clamped
        if self._ws_driver is not None:
            self._ws_driver.set_throttle(clamped)

    def set_brake(self, val: float) -> None:
        clamped = self.clamp_unit(val)
        with self._lock:
            self._brake = clamped
        if self._ws_driver is not None:
            self._ws_driver.set_brake(clamped)

    def _set_key_state(self, key: Any, active: bool) -> None:
        """Press or release a key only when its logical state changes."""
        if self._keyboard is None:
            return
        if active and key not in self._pressed:
            try:
                self._keyboard.press(key)
                self._pressed.add(key)
            except Exception as exc:
                logger.debug("Failed to press key %r: %s", key, exc)
        elif not active and key in self._pressed:
            try:
                self._keyboard.release(key)
                self._pressed.discard(key)
            except Exception as exc:
                logger.debug("Failed to release key %r: %s", key, exc)

    def _release_all_keys(self) -> None:
        """Ensure no virtual keys remain stuck on shutdown."""
        for key in list(self._pressed):
            self._set_key_state(key, False)

    def _channel_active(self, channel: str, duty: float, now: float) -> bool:
        """Return whether ``channel`` key should be held down at timestamp ``now``."""
        if duty <= self._deadzone:
            self._channel_timers[channel] = 0.0
            return False
        if duty >= self._hold_threshold:
            return True

        period = min(0.45, self._pulse_s / duty)
        cycle_start = self._channel_timers[channel]
        if cycle_start <= 0.0 or (now - cycle_start) >= period:
            self._channel_timers[channel] = now
            return True
        return (now - cycle_start) < self._pulse_s

    def _pwm_loop(self) -> None:
        """Run frame-safe pulse-frequency modulation across analog channels."""
        tick_s = 0.005

        while not self._stop_event.is_set():
            now = time.perf_counter()
            with self._lock:
                steer = self._steering
                throttle = self._throttle
                brake = self._brake

            duties = {
                "left": -steer if steer < -self._deadzone else 0.0,
                "right": steer if steer > self._deadzone else 0.0,
                "throttle": throttle if throttle > self._deadzone else 0.0,
                "brake": brake if brake > self._deadzone else 0.0,
            }
            for channel, duty in duties.items():
                self._set_key_state(
                    self._keys[channel], self._channel_active(channel, duty, now)
                )

            self._stop_event.wait(timeout=tick_s)

        self._release_all_keys()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            self._steering = 0.0
            self._throttle = 0.0
            self._brake = 0.0
        self._stop_event.set()
        if self._pwm_thread.is_alive():
            self._pwm_thread.join(timeout=1.5)
        self._release_all_keys()
        if self._ws_driver is not None:
            self._ws_driver.close()
            self._ws_driver = None


class _LibEvdevKeyboardAdapter:
    """Thin press/release adapter around a ``libevdev`` virtual ``uinput`` keyboard."""

    def __init__(self, key_codes: list[Any]) -> None:
        import libevdev

        self._libevdev = libevdev
        dev = libevdev.Device()
        dev.name = "SteerCV Virtual Keyboard"
        for code in key_codes:
            dev.enable(code)
        self._uinput = dev.create_uinput_device()

    def press(self, key_code: Any) -> None:
        self._emit(key_code, 1)

    def release(self, key_code: Any) -> None:
        self._emit(key_code, 0)

    def _emit(self, key_code: Any, value: int) -> None:
        self._uinput.send_events(
            [
                self._libevdev.InputEvent(key_code, value=value),
                self._libevdev.InputEvent(self._libevdev.EV_SYN.SYN_REPORT, value=0),
            ]
        )


class LinuxKeyboardDriver(PWMKeyboardDriver):
    """Linux virtual keyboard driver using ``libevdev`` over ``/dev/uinput`` with PWM.

    Ideal for browser racing games on CrazyGames/Poki (e.g. *Racing Limits*)
    that listen to Arrow or WASD keys rather than the browser Gamepad API.
    """

    def __init__(
        self,
        key_scheme: str = "arrows",
        pwm_hz: float = 20.0,
        deadzone: float = 0.04,
        ws_host: str = "localhost",
        ws_port: int = 8765,
        keyboard_controller: Any | None = None,
    ) -> None:
        self._is_fallback = False
        self._key_scheme = key_scheme

        if keyboard_controller is not None:
            key_map = {"left": "left", "right": "right", "throttle": "up", "brake": "down"}
            super().__init__(
                key_map=key_map,
                keyboard_controller=keyboard_controller,
                pwm_hz=pwm_hz,
                deadzone=deadzone,
                ws_host=ws_host,
                ws_port=ws_port,
                enable_websocket=False,
                thread_name="SteerCV-Linux-Kbd-PWM",
            )
            return

        try:
            import libevdev

            if key_scheme == "wasd":
                key_map = {
                    "left": libevdev.EV_KEY.KEY_A,
                    "right": libevdev.EV_KEY.KEY_D,
                    "throttle": libevdev.EV_KEY.KEY_W,
                    "brake": libevdev.EV_KEY.KEY_S,
                }
            else:
                key_map = {
                    "left": libevdev.EV_KEY.KEY_LEFT,
                    "right": libevdev.EV_KEY.KEY_RIGHT,
                    "throttle": libevdev.EV_KEY.KEY_UP,
                    "brake": libevdev.EV_KEY.KEY_DOWN,
                }
            adapter = _LibEvdevKeyboardAdapter(list(key_map.values()))
            super().__init__(
                key_map=key_map,
                keyboard_controller=adapter,
                pwm_hz=pwm_hz,
                deadzone=deadzone,
                ws_host=ws_host,
                ws_port=ws_port,
                enable_websocket=False,
                thread_name="SteerCV-Linux-Kbd-PWM",
            )
            logger.info("Initialized Linux uinput virtual keyboard (%s).", key_scheme)
        except (PermissionError, FileNotFoundError, OSError, ImportError) as exc:
            print(UDEV_FIX_INSTRUCTIONS.format(reason=exc, host=ws_host, port=ws_port))
            logger.warning("LinuxKeyboardDriver falling back to WebSocketDriver: %s", exc)
            self._is_fallback = True
            super().__init__(
                key_map={"left": "left", "right": "right", "throttle": "up", "brake": "down"},
                keyboard_controller=None,
                pwm_hz=pwm_hz,
                deadzone=deadzone,
                ws_host=ws_host,
                ws_port=ws_port,
                enable_websocket=True,
                thread_name="SteerCV-Linux-Kbd-Fallback",
            )

    @property
    def is_fallback(self) -> bool:
        return self._is_fallback

    @property
    def driver_name(self) -> str:
        if self._is_fallback and self._ws_driver is not None:
            return f"LinuxKeyboard Fallback -> {self._ws_driver.driver_name}"
        return f"LinuxKeyboardDriver (uinput PWM / {self._key_scheme})"
