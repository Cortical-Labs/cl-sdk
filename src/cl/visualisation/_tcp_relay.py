"""
Relay the device web console into VS Code's remote port forwarding.

VS Code renders remote Jupyter output in a webview on the user's computer. A
device address embedded in an iframe is therefore resolved and contacted by the
computer running VS Code, not by the remote Jupyter kernel. This is unreliable
for devices reached through Cloudflare SSH because the SSH server address may be
a device-local or otherwise non-browser-routable address.

For real-device visualisations, this module starts `socat` on the device and
creates the following path::

    VS Code webview -> localhost:<port> -> VS Code port forwarding
        -> device 127.0.0.1:<port> -> socat -> device nginx 127.0.0.1:80

Forwarding to nginx port 80 preserves the device web console's existing HTTP
and WebSocket routing. The relay listener binds only to device loopback because
SSH port forwarding is the intended way to reach it.

Port 8342 is used when starting a relay without a requested port. A healthy
relay is shared by all visualisations in the Python process. Supplying a
different port replaces it, while supplying the current port, or no port at
all, reuses it. The process is stopped when the interpreter exits.
"""

import atexit
import os
import signal
import socket
import subprocess
import threading
import time

_LISTEN_HOST        = '127.0.0.1'
_DEVICE_HTTP_HOST   = '127.0.0.1'
_DEVICE_HTTP_PORT   = 80
_DEFAULT_RELAY_PORT = 8342
_START_TIMEOUT_SEC  = 1.0

def _validate_port(port: int) -> None:
    """Reject values that cannot be used as a TCP port."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f'ssh_tunnel_port must be an integer from 1 to 65535, got {port!r}')

def _check_port_available(port: int) -> None:
    """Check whether the relay can bind `port` on device loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        # Match socat's reuseaddr setting so this probe has the same bind
        # semantics as the listener it precedes.
        candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            candidate.bind((_LISTEN_HOST, port))
        except OSError as error:
            raise RuntimeError(f'remote port {port} is already in use or unavailable') from error

def _wait_until_listening(process: subprocess.Popen, port: int) -> bool:
    """Wait briefly for socat to accept connections, or notice an early exit."""
    deadline = time.monotonic() + _START_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False

        # Connecting is a stronger readiness check than merely observing that
        # the parent process is alive. socat forks a short-lived child for this
        # empty probe connection, just as it does for real connections.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.05)
            if probe.connect_ex((_LISTEN_HOST, port)) == 0:
                return True

        time.sleep(0.01)

    return False

def _terminate_process_group(process: subprocess.Popen) -> None:
    """Stop the socat listener and any forked connection handlers."""
    # The listener is launched in a new session, making its PID the process
    # group ID. Signalling the group also reaches children created by `fork`.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=1)

class _SocatRelay:
    """Manage one loopback TCP listener backed by a socat subprocess."""

    def __init__(self, target: tuple[str, int], port: int):
        _validate_port(port)
        self._target  = target
        self._port    = port
        self._process : subprocess.Popen[bytes] | None   = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        """Start socat and return once its loopback listener is reachable."""
        # socat is part of the device image at this fixed path. Avoid searching
        # PATH so a notebook environment cannot select a different executable.
        socat = '/usr/bin/socat'

        # This produces a useful error before launching socat. There remains a
        # small bind race, so readiness and process state are checked below too.
        _check_port_available(self._port)

        target_host, target_port = self._target
        try:
            process = subprocess.Popen(
                [
                    socat,
                    # `fork` allows iframe HTTP requests and WebSockets to use
                    # concurrent, independently-lived TCP connections.
                    f'TCP4-LISTEN:{self._port},bind={_LISTEN_HOST},reuseaddr,fork',
                    f'TCP4-CONNECT:{target_host}:{target_port}',
                ],
                stdin             = subprocess.DEVNULL,
                stdout            = subprocess.DEVNULL,
                stderr            = subprocess.DEVNULL,
                # Give the relay its own process group so stop() can also reap
                # the per-connection children created by socat.
                start_new_session = True,
            )
        except OSError as error:
            raise RuntimeError(f'failed to launch socat: {error}') from error

        if not _wait_until_listening(process, self._port):
            _terminate_process_group(process)
            _check_port_available(self._port)
            raise RuntimeError(f'failed to bind remote port {self._port}')

        self._process = process

    def stop(self) -> None:
        """Stop the listener and make this relay available for replacement."""
        process       = self._process
        self._process = None
        if process is not None:
            _terminate_process_group(process)

_device_http_relay: _SocatRelay | None = None
_device_http_relay_lock                = threading.Lock()

def get_device_http_relay_port(port: int | None = None) -> int:
    """
    Return the port of a suitable running device HTTP relay.

    With no requested `port`, an existing healthy relay is preferred even if
    it uses a non-default port. This lets a prior override remain active across
    later visualisations. The default is used only when a relay must be created.

    A requested port replaces an existing relay only when the ports differ.
    Dead relays are always replaced. Relay selection and replacement are locked
    because multiple notebook operations may request a visualisation together.
    """
    global _device_http_relay

    relay_port = _DEFAULT_RELAY_PORT if port is None else port
    _validate_port(relay_port)

    with _device_http_relay_lock:
        restart = (
            _device_http_relay is None
            or not _device_http_relay.is_running
            or (port is not None and _device_http_relay.port != relay_port)
        )
        if restart:
            # Stop before checking/binding the replacement. This is required
            # when a dead process still owns resources, and ensures a port
            # change never leaves two managed listeners behind.
            if _device_http_relay is not None:
                _device_http_relay.stop()
                _device_http_relay = None

            relay = _SocatRelay((_DEVICE_HTTP_HOST, _DEVICE_HTTP_PORT), relay_port)
            try:
                relay.start()
            except Exception as error:
                raise RuntimeError(
                    'CL visualiser: unable to expose the device web console on '
                    f'remote port {relay_port}: {error}. Choose a free device port with '
                    'the ssh_tunnel_port parameter.'
                ) from error

            _device_http_relay = relay
            print(
                'CL visualiser: exposing the device web console for VS Code on '
                f'remote port {relay_port}.\n\nIf the visualiser does not show, forward '
                f"remote port {relay_port} in VS Code's Ports view and use the same local "
                'port, then re-run this script.\nThe device port can be specified with the ssh_tunnel_port parameter.'
            )

        return _device_http_relay.port

def _stop_device_http_relay() -> None:
    """Detach and stop the process-wide relay during interpreter shutdown."""
    global _device_http_relay

    # Clear the singleton under the lock, then wait for socat outside it. This
    # avoids holding the lock during process termination.
    with _device_http_relay_lock:
        relay = _device_http_relay
        _device_http_relay = None

    if relay is not None:
        relay.stop()

atexit.register(_stop_device_http_relay)
