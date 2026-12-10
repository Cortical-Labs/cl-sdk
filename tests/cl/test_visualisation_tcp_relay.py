import shutil
import socket
import socketserver
import threading

import pytest

import cl.visualisation._tcp_relay as relay_module


class _ReplyHandler(socketserver.BaseRequestHandler):
    def handle(self):
        request = self.request
        if not isinstance(request, socket.socket):
            return

        data = request.recv(1024)
        if not data:
            return
        request.sendall(b'upstream:' + data)


class _ReplyServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads      = True


@pytest.mark.skipif(shutil.which('socat') is None, reason='socat is not installed')
def test_socat_relay_forwards_multiple_connections_bidirectionally():
    upstream = _ReplyServer(('127.0.0.1', 0), _ReplyHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        candidate.bind(('127.0.0.1', 0))
        relay_port = int(candidate.getsockname()[1])

    relay = relay_module._SocatRelay(
        ('127.0.0.1', upstream.server_address[1]),
        relay_port,
    )
    relay.start()

    try:
        assert relay.is_running
        for payload in (b'http request', b'websocket frame'):
            with socket.create_connection(('127.0.0.1', relay.port), timeout=1) as client:
                client.sendall(payload)
                assert client.recv(1024) == b'upstream:' + payload
    finally:
        relay.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=1)

    assert not relay.is_running


@pytest.mark.skipif(shutil.which('socat') is None, reason='socat is not installed')
def test_device_http_relay_reuses_running_relay_for_same_or_no_override(monkeypatch):
    upstream = _ReplyServer(('127.0.0.1', 0), _ReplyHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        candidate.bind(('127.0.0.1', 0))
        relay_port = int(candidate.getsockname()[1])

    monkeypatch.setattr(relay_module, '_DEVICE_HTTP_PORT', upstream.server_address[1])
    monkeypatch.setattr(relay_module, '_device_http_relay', None)

    try:
        assert relay_module.get_device_http_relay_port(relay_port) == relay_port
        first_process = relay_module._device_http_relay._process

        assert relay_module.get_device_http_relay_port() == relay_port
        process_without_override = relay_module._device_http_relay._process

        assert relay_module.get_device_http_relay_port(relay_port) == relay_port
        process_with_same_override = relay_module._device_http_relay._process

        assert first_process is not None
        assert process_without_override is not None
        assert process_with_same_override is not None
        assert first_process.pid == process_without_override.pid
        assert first_process.pid == process_with_same_override.pid
        assert first_process.poll() is None

        with socket.create_connection(('127.0.0.1', relay_port), timeout=1) as client:
            client.sendall(b'same port')
            assert client.recv(1024) == b'upstream:same port'
    finally:
        relay_module._stop_device_http_relay()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=1)


def test_socat_relay_uses_loopback_listener_and_device_target(monkeypatch):
    calls = []

    class FakeProcess:
        pid = 123

        def poll(self):
            return None

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return FakeProcess()

    stopped = []
    monkeypatch.setattr(relay_module, '_check_port_available', lambda port: None)
    monkeypatch.setattr(relay_module.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(relay_module, '_wait_until_listening', lambda process, port: True)
    monkeypatch.setattr(relay_module, '_terminate_process_group', stopped.append)

    relay = relay_module._SocatRelay(('127.0.0.1', 80), 8766)
    relay.start()

    assert calls == [
        (
            [
                '/usr/bin/socat',
                'TCP4-LISTEN:8766,bind=127.0.0.1,reuseaddr,fork',
                'TCP4-CONNECT:127.0.0.1:80',
            ],
            {
                'stdin': relay_module.subprocess.DEVNULL,
                'stdout': relay_module.subprocess.DEVNULL,
                'stderr': relay_module.subprocess.DEVNULL,
                'start_new_session': True,
            },
        )
    ]

    process = relay._process
    assert process is not None
    relay.stop()
    assert stopped == [process]
    assert relay._process is None
    assert not relay.is_running


def test_socat_relay_reports_launch_failure(monkeypatch):
    monkeypatch.setattr(relay_module, '_check_port_available', lambda port: None)
    monkeypatch.setattr(
        relay_module.subprocess,
        'Popen',
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError('missing socat')),
    )

    with pytest.raises(RuntimeError, match='failed to launch socat: missing socat'):
        relay_module._SocatRelay(('127.0.0.1', 80), 8766).start()


def test_socat_relay_reports_occupied_device_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        port = int(listener.getsockname()[1])
        listener.listen()

        with pytest.raises(RuntimeError, match=f'remote port {port} is already in use'):
            relay_module._SocatRelay(('127.0.0.1', 80), port).start()


@pytest.mark.parametrize('port', [True, 0, 65536, '8342'])
def test_socat_relay_rejects_invalid_ports(port):
    with pytest.raises(ValueError, match='ssh_tunnel_port'):
        relay_module._SocatRelay(('127.0.0.1', 80), port)


def test_device_http_relay_is_reused_and_stopped(monkeypatch, capsys):
    instances = []

    class FakeRelay:
        def __init__(self, target, port):
            self.target     = target
            self.port       = port
            self.started    = False
            self.stopped    = False
            self.is_running = False
            instances.append(self)

        def start(self):
            self.started = True
            self.is_running = True

        def stop(self):
            self.stopped = True
            self.is_running = False

    monkeypatch.setattr(relay_module, '_SocatRelay', FakeRelay)
    monkeypatch.setattr(relay_module, '_device_http_relay', None)

    assert relay_module.get_device_http_relay_port() == 8342
    assert relay_module.get_device_http_relay_port() == 8342
    assert len(instances) == 1
    assert instances[0].target == ('127.0.0.1', 80)
    assert instances[0].port == 8342
    assert instances[0].started
    output = capsys.readouterr().out
    assert output.count('remote port 8342') == 2
    assert 'ssh_tunnel_port parameter' in output

    assert relay_module.get_device_http_relay_port(8766) == 8766
    assert instances[0].stopped
    assert len(instances) == 2
    assert instances[1].port == 8766

    # No override keeps whichever healthy forwarding is already running.
    assert relay_module.get_device_http_relay_port() == 8766
    assert not instances[1].stopped
    assert len(instances) == 2

    # A matching override reuses the healthy forwarding.
    assert relay_module.get_device_http_relay_port(8766) == 8766
    assert not instances[1].stopped
    assert len(instances) == 2

    relay_module._stop_device_http_relay()
    assert instances[1].stopped


def test_device_http_relay_failure_suggests_ssh_tunnel_port(monkeypatch):
    class ExistingRelay:
        port       = 8342
        is_running = True
        stopped    = False

        def stop(self):
            self.stopped = True
            self.is_running = False

    class FakeRelay:
        is_running = False

        def __init__(self, target, port):
            self.target = target
            self.port   = port

        def start(self):
            raise RuntimeError(f'remote port {self.port} is already in use')

        def stop(self):
            pass

    existing = ExistingRelay()
    monkeypatch.setattr(relay_module, '_SocatRelay', FakeRelay)
    monkeypatch.setattr(relay_module, '_device_http_relay', existing)

    with pytest.raises(RuntimeError) as error:
        relay_module.get_device_http_relay_port(8766)

    assert 'remote port 8766' in str(error.value)
    assert 'ssh_tunnel_port parameter' in str(error.value)
    assert existing.stopped
    assert relay_module._device_http_relay is None
