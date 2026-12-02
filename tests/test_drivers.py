"""Unit and integration tests for SteerCV cross-platform controller drivers."""

from __future__ import annotations

import asyncio
import json
import platform
import time
from unittest.mock import MagicMock, patch

import pytest
import websockets

from drivers.driver_factory import create_driver
from drivers.keyboard_driver import LinuxKeyboardDriver
from drivers.linux_driver import LinuxDriver
from drivers.macos_driver import MacOSDriver
from drivers.websocket_driver import WebSocketDriver
from drivers.windows_driver import WindowsDriver


class TestDriverFactory:
    """Verify OS auto-detection in ``driver_factory.create_driver`` using mocks."""

    def test_selects_linux_driver(self) -> None:
        mock_instance = MagicMock(spec=LinuxDriver)
        with (
            patch("drivers.driver_factory.platform.system", return_value="Linux"),
            patch("drivers.driver_factory.LinuxDriver", return_value=mock_instance) as cls_mock,
        ):
            driver = create_driver(ws_host="127.0.0.1", ws_port=9001)
            assert driver is mock_instance
            cls_mock.assert_called_once_with(ws_host="127.0.0.1", ws_port=9001)

    def test_selects_windows_driver(self) -> None:
        mock_instance = MagicMock(spec=WindowsDriver)
        with (
            patch("drivers.driver_factory.platform.system", return_value="Windows"),
            patch("drivers.driver_factory.WindowsDriver", return_value=mock_instance) as cls_mock,
        ):
            driver = create_driver(ws_host="127.0.0.1", ws_port=9002)
            assert driver is mock_instance
            cls_mock.assert_called_once_with(ws_host="127.0.0.1", ws_port=9002)

    def test_selects_macos_driver(self) -> None:
        mock_instance = MagicMock(spec=MacOSDriver)
        with (
            patch("drivers.driver_factory.platform.system", return_value="Darwin"),
            patch("drivers.driver_factory.MacOSDriver", return_value=mock_instance) as cls_mock,
        ):
            driver = create_driver(ws_host="127.0.0.1", ws_port=9003)
            assert driver is mock_instance
            cls_mock.assert_called_once_with(ws_host="127.0.0.1", ws_port=9003)

    def test_prefer_websocket_bypasses_native_driver(self) -> None:
        driver = create_driver(prefer_websocket=True, ws_host="127.0.0.1", ws_port=0)
        try:
            assert isinstance(driver, WebSocketDriver)
        finally:
            driver.close()

    def test_unknown_os_defaults_to_websocket_driver(self) -> None:
        with patch("drivers.driver_factory.platform.system", return_value="FreeBSD"):
            driver = create_driver(ws_host="127.0.0.1", ws_port=0)
            try:
                assert isinstance(driver, WebSocketDriver)
            finally:
                driver.close()


class TestDriverBackends:
    """Verify clamping, PWM modulation, udev fallback, and WebSocket streaming."""

    def test_linux_driver_udev_fallback_on_permission_error(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch("vgamepad.VX360Gamepad", side_effect=PermissionError("Operation not permitted")):
            driver = LinuxDriver(ws_host="127.0.0.1", ws_port=0)
            try:
                assert driver.is_fallback is True
                assert "WebSocketDriver" in driver.driver_name
                captured = capsys.readouterr()
                assert "/dev/uinput" in captured.out
                assert "99-uinput.rules" in captured.out
                assert "udevadm" in captured.out
            finally:
                driver.close()

    def test_linux_driver_udev_fallback_on_missing_device(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with patch("vgamepad.VX360Gamepad", side_effect=FileNotFoundError("/dev/uinput")):
            driver = LinuxDriver(ws_host="127.0.0.1", ws_port=0)
            try:
                assert driver.is_fallback is True
                captured = capsys.readouterr()
                assert "modprobe uinput" in captured.out
            finally:
                driver.close()

    def test_windows_driver_clamping_with_mock_gamepad(self) -> None:
        mock_pad = MagicMock()
        driver = WindowsDriver(gamepad=mock_pad)
        try:
            driver.set_steering(2.5)
            mock_pad.left_joystick_float.assert_called_with(x_value_float=1.0, y_value_float=0.0)
            driver.set_steering(-3.0)
            mock_pad.left_joystick_float.assert_called_with(x_value_float=-1.0, y_value_float=0.0)

            driver.set_throttle(1.4)
            mock_pad.right_trigger_float.assert_called_with(value_float=1.0)
            driver.set_brake(-0.2)
            mock_pad.left_trigger_float.assert_called_with(value_float=0.0)
        finally:
            driver.close()

    def test_macos_driver_pwm_with_mock_keyboard(self) -> None:
        mock_kb = MagicMock()
        driver = MacOSDriver(
            pwm_hz=50.0,
            keyboard_controller=mock_kb,
            enable_websocket=False,
        )
        try:
            driver.set_steering(1.0)
            driver.set_throttle(0.5)
            time.sleep(0.08)
            pressed_keys = {call.args[0] for call in mock_kb.press.call_args_list}
            assert "d" in pressed_keys
            assert "w" in pressed_keys
        finally:
            driver.close()
        released_keys = {call.args[0] for call in mock_kb.release.call_args_list}
        assert "d" in released_keys

    def test_factory_selects_linux_keyboard_driver(self) -> None:
        mock_instance = MagicMock(spec=LinuxKeyboardDriver)
        with (
            patch("drivers.driver_factory.platform.system", return_value="Linux"),
            patch(
                "drivers.driver_factory.LinuxKeyboardDriver", return_value=mock_instance
            ) as cls_mock,
        ):
            driver = create_driver(
                prefer_keyboard=True, key_scheme="wasd", ws_host="127.0.0.1", ws_port=9004
            )
            assert driver is mock_instance
            cls_mock.assert_called_once_with(
                key_scheme="wasd", ws_host="127.0.0.1", ws_port=9004
            )

    def test_linux_keyboard_driver_pwm_with_mock_controller(self) -> None:
        mock_kb = MagicMock()
        driver = LinuxKeyboardDriver(pwm_hz=50.0, keyboard_controller=mock_kb)
        try:
            driver.set_steering(-1.0)
            driver.set_brake(0.6)
            time.sleep(0.08)
            pressed = {call.args[0] for call in mock_kb.press.call_args_list}
            assert "left" in pressed
            assert "down" in pressed
        finally:
            driver.close()
        released = {call.args[0] for call in mock_kb.release.call_args_list}
        assert "left" in released

    def test_small_steer_emits_discrete_tap_instead_of_continuous_hold(self) -> None:
        mock_kb = MagicMock()
        driver = LinuxKeyboardDriver(keyboard_controller=mock_kb)
        try:
            driver.set_steering(0.10)  # 22ms pulse every ~220ms
            time.sleep(0.08)
            presses = [c.args[0] for c in mock_kb.press.call_args_list if c.args[0] == "right"]
            releases = [c.args[0] for c in mock_kb.release.call_args_list if c.args[0] == "right"]
            assert len(presses) == 1
            assert len(releases) == 1
        finally:
            driver.close()

    def test_websocket_driver_streams_60hz_json(self) -> None:
        driver = WebSocketDriver(host="127.0.0.1", port=0, stream_hz=60.0)
        try:
            driver.set_steering(-0.42)
            driver.set_throttle(0.85)
            driver.set_brake(0.15)

            async def _read_once() -> dict[str, float]:
                async with websockets.connect(driver.url) as ws:
                    raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    return json.loads(raw)

            payload = asyncio.run(_read_once())
            assert payload["steering"] == pytest.approx(-0.42)
            assert payload["throttle"] == pytest.approx(0.85)
            assert payload["brake"] == pytest.approx(0.15)
        finally:
            driver.close()


@pytest.mark.skipif(platform.system() != "Linux", reason="Linux uinput integration check")
def test_linux_driver_initializes_cleanly_on_fedora() -> None:
    """Verify native ``LinuxDriver`` (vgamepad / uinput) initializes without fallback."""
    driver = LinuxDriver(ws_host="127.0.0.1", ws_port=0)
    try:
        assert driver.is_fallback is False, (
            "LinuxDriver fell back to WebSocket; check /dev/uinput permissions."
        )
        assert "uinput" in driver.driver_name
        driver.set_steering(0.35)
        driver.set_throttle(0.75)
        driver.set_brake(0.10)
    finally:
        driver.close()


@pytest.mark.skipif(platform.system() != "Linux", reason="Linux uinput integration check")
def test_linux_keyboard_driver_initializes_cleanly_on_fedora() -> None:
    """Verify ``LinuxKeyboardDriver`` initializes over ``/dev/uinput`` without fallback."""
    driver = LinuxKeyboardDriver(key_scheme="arrows", ws_host="127.0.0.1", ws_port=0)
    try:
        assert driver.is_fallback is False
        assert "LinuxKeyboardDriver" in driver.driver_name
        driver.set_steering(0.0)
        driver.set_throttle(0.0)
        driver.set_brake(0.0)
    finally:
        driver.close()
