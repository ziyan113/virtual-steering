"""Cross-platform 60Hz WebSocket controller driver for browser racing games."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

import websockets

from drivers.base_driver import BaseControllerDriver

logger = logging.getLogger(__name__)


class WebSocketDriver(BaseControllerDriver):
    """Lightweight local WebSocket server streaming JSON telemetry at 60Hz.

    Streams payloads of the form ``{"steering": float, "throttle": float, "brake": float}``
    to all connected browser clients on ``ws://<host>:<port>``.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8765,
        stream_hz: float = 60.0,
    ) -> None:
        """Start the background asyncio WebSocket server thread.

        Args:
            host: Interface to bind the WebSocket server to.
            port: TCP port to listen on (use ``0`` for an ephemeral port).
            stream_hz: Broadcast frequency in Hz (default ``60.0``).
        """
        self._host = host
        self._port = port
        self._interval = 1.0 / max(1.0, stream_hz)

        self._lock = threading.Lock()
        self._steering: float = 0.0
        self._throttle: float = 0.0
        self._brake: float = 0.0

        self._clients: set[Any] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._closed = False

        self._thread = threading.Thread(
            target=self._run_server_loop,
            name="SteerCV-WebSocketDriver",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)
        if self._startup_error is not None:
            raise RuntimeError(
                f"Failed to start WebSocketDriver on ws://{host}:{port}"
            ) from self._startup_error

    @property
    def host(self) -> str:
        """Bound host name."""
        return self._host

    @property
    def port(self) -> int:
        """Bound TCP port (resolved if ``0`` was passed)."""
        return self._port

    @property
    def url(self) -> str:
        """Full WebSocket server URL."""
        return f"ws://{self._host}:{self._port}"

    @property
    def driver_name(self) -> str:
        return f"WebSocketDriver ({self.url})"

    def get_state(self) -> dict[str, float]:
        """Return a thread-safe snapshot of the current controller state."""
        with self._lock:
            return {
                "steering": self._steering,
                "throttle": self._throttle,
                "brake": self._brake,
            }

    def set_steering(self, angle: float) -> None:
        clamped = self.clamp_steering(angle)
        with self._lock:
            self._steering = clamped

    def set_throttle(self, val: float) -> None:
        clamped = self.clamp_unit(val)
        with self._lock:
            self._throttle = clamped

    def set_brake(self, val: float) -> None:
        clamped = self.clamp_unit(val)
        with self._lock:
            self._brake = clamped

    async def _handler(self, websocket: Any) -> None:
        """Register connected browser clients until they disconnect."""
        self._clients.add(websocket)
        try:
            async for _ in websocket:
                # Inbound messages are ignored; server is unidirectional telemetry.
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self._clients.discard(websocket)

    async def _broadcast_loop(self) -> None:
        """Broadcast JSON controller state at ``stream_hz`` until stopped."""
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            if self._clients:
                payload = json.dumps(self.get_state())
                stale: list[Any] = []
                for client in list(self._clients):
                    try:
                        await client.send(payload)
                    except Exception:
                        stale.append(client)
                for client in stale:
                    self._clients.discard(client)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
            except asyncio.TimeoutError:
                pass

    async def _serve(self) -> None:
        """Run the WebSocket server and broadcaster concurrently."""
        self._stop_event = asyncio.Event()
        try:
            async with websockets.serve(self._handler, self._host, self._port) as server:
                if server.sockets:
                    self._port = int(server.sockets[0].getsockname()[1])
                self._ready.set()
                await self._broadcast_loop()
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()

    def _run_server_loop(self) -> None:
        """Thread target owning the dedicated asyncio event loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        finally:
            loop.close()

    def close(self) -> None:
        """Neutralize outputs, stop the broadcast loop, and join the server thread."""
        if self._closed:
            return
        self._closed = True
        with self._lock:
            self._steering = 0.0
            self._throttle = 0.0
            self._brake = 0.0
        if self._loop is not None and self._stop_event is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
