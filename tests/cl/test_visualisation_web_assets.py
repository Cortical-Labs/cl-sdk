import asyncio
import html
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import cl.visualisation
import cl.visualisation.visualisation as visualisation_module
from cl._sim.visualisation._http_server import (
    StaticHttpServer,
    WebStaticHandler,
)
from cl._sim.visualisation._websocket_subprocess import (
    OverviewProtocol,
    SubprocessWebSocketServer,
)

EXPECTED_WEB_ASSETS = {
    "css/common.css",
    "css/applications/visualiser-base.css",
    "css/dashboard/form.css",
    "css/mea/components.css",
    "css/mea/standalone.css",
    "css/vis/style.css",
    "index.html",
    "js/activity-webgl-renderer.mjs",
    "js/dashboard/form.mjs",
    "js/engine.mjs",
    "js/main.mjs",
    "js/mea/analysis.mjs",
    "js/mea/channel-detail-controller.mjs",
    "js/mea/layout.mjs",
    "js/mea/main.mjs",
    "js/mea/three.core.min.js",
    "js/mea/three.module.min.js",
    "js/msgpack-lite-numpy.js",
    "js/responsive-layout.mjs",
    "js/ws-relay.mjs",
}


def _web_directory() -> Path:
    return Path(cl.visualisation.__file__).resolve().parent / "web"


def _make_custom_visualiser(
    monkeypatch,
    tmp_path: Path,
    *,
    is_simulator: bool,
    websocket_port: int | None,
    http_port: int | None,
    ssh_server_address: str = "10.10.0.239",
    ssh_tunnel_port: int | None = None,
) -> str:
    class FakeNeurons:
        def _start_simulator_services(self):
            pass

    javascript_file = tmp_path / "visualiser.mjs"
    javascript_file.write_text(
        "function createVisualiser() { return { reset() {}, process() {}, draw() {} }; }",
        encoding="utf-8",
    )

    monkeypatch.setattr(cl, "is_simulator", lambda: is_simulator)
    monkeypatch.setattr(visualisation_module, "in_vscode", lambda: True)
    if is_simulator:
        def fail_if_device_relay_is_started(ssh_tunnel_port=None):
            raise AssertionError("device HTTP relay must not run for a simulator")

        monkeypatch.setattr(
            visualisation_module,
            "_get_device_http_relay_port",
            fail_if_device_relay_is_started,
        )
    else:
        monkeypatch.setattr(
            visualisation_module,
            "_get_device_http_relay_port",
            lambda ssh_tunnel_port=None: ssh_tunnel_port or 8342,
        )
    monkeypatch.setenv("SSH_CONNECTION", f"192.0.2.10 54321 {ssh_server_address} 22")
    monkeypatch.setattr(cl.Neurons, "_get_instance", staticmethod(lambda: FakeNeurons()))
    monkeypatch.setattr(cl.Neurons, "_get_ws_port", staticmethod(lambda: websocket_port))
    monkeypatch.setattr(cl.Neurons, "_get_http_port", staticmethod(lambda: http_port))

    return html.unescape(
        cl.visualisation.create_visualiser(
            javascript_file,
            ssh_tunnel_port=ssh_tunnel_port,
        )
    )


def test_visualisation_web_assets_are_packaged():
    web_directory = _web_directory()
    packaged_assets = {
        str(path.relative_to(web_directory))
        for path in web_directory.rglob("*")
        if path.is_file()
    }

    assert packaged_assets == EXPECTED_WEB_ASSETS

def test_remote_vscode_custom_visualiser_uses_simulator_websocket_port(monkeypatch, tmp_path, capsys):
    generated = _make_custom_visualiser(
        monkeypatch,
        tmp_path,
        is_simulator  = True,
        websocket_port = 1037,
        http_port      = 8765,
    )

    assert 'const deviceHostname = "localhost:1037";' in generated
    assert 'const deviceWsProtocol = "ws";' in generated
    assert 'const configBaseUrl = null;' in generated
    output = capsys.readouterr().out
    assert "forward remote port 1037 in VS Code's Ports view" in output
    assert 'ssh_tunnel_port' not in output

def test_remote_vscode_custom_visualiser_uses_device_http_relay(monkeypatch, tmp_path):
    generated = _make_custom_visualiser(
        monkeypatch,
        tmp_path,
        is_simulator  = False,
        websocket_port = None,
        http_port      = None,
    )

    assert 'const sshIp = "localhost";' in generated
    assert 'const deviceHostname   = "localhost:8342" || _baseUrl.host' in generated
    assert 'const deviceWsProtocol = "ws" ||' in generated
    assert "window.origin === 'null' && !remoteVsCode" in generated

def test_remote_vscode_custom_visualiser_forwards_ssh_tunnel_port(monkeypatch, tmp_path):
    generated = _make_custom_visualiser(
        monkeypatch,
        tmp_path,
        is_simulator    = False,
        websocket_port  = None,
        http_port       = None,
        ssh_tunnel_port = 8766,
    )

    assert 'const deviceHostname   = "localhost:8766" || _baseUrl.host' in generated

def test_remote_vscode_iframe_uses_device_http_relay_without_ssh_metadata(monkeypatch):
    monkeypatch.setattr(cl, "is_simulator", lambda: False)
    monkeypatch.setattr(visualisation_module, "in_vscode", lambda: True)
    monkeypatch.setattr(
        visualisation_module,
        "_get_device_http_relay_port",
        lambda ssh_tunnel_port=None: ssh_tunnel_port or 8342,
    )
    monkeypatch.delenv("SSH_CONNECTION", raising=False)

    generated = html.unescape(
        cl.visualisation.create_iframe_visualiser("/vis/?jupyterMode=1")
    )

    assert 'src="http://localhost:8342/vis/?jupyterMode=1"' in generated

def test_remote_vscode_iframe_forwards_ssh_tunnel_port(monkeypatch):
    requested_ports = []
    monkeypatch.setattr(cl, "is_simulator", lambda: False)
    monkeypatch.setattr(visualisation_module, "in_vscode", lambda: True)
    monkeypatch.setattr(
        visualisation_module,
        "_get_device_http_relay_port",
        lambda ssh_tunnel_port=None: requested_ports.append(ssh_tunnel_port) or ssh_tunnel_port,
    )

    generated = html.unescape(
        cl.visualisation.create_iframe_visualiser("/vis/", ssh_tunnel_port=8766)
    )

    assert requested_ports == [8766]
    assert 'src="http://localhost:8766/vis/"' in generated

def test_device_iframe_outside_vscode_remains_relative(monkeypatch):
    monkeypatch.setattr(cl, "is_simulator", lambda: False)
    monkeypatch.setattr(visualisation_module, "in_vscode", lambda: False)

    def fail_if_device_relay_is_started(ssh_tunnel_port=None):
        raise AssertionError("device HTTP relay must only run under VS Code")

    monkeypatch.setattr(
        visualisation_module,
        "_get_device_http_relay_port",
        fail_if_device_relay_is_started,
    )

    generated = html.unescape(cl.visualisation.create_iframe_visualiser("/vis/"))

    assert 'src="/vis/"' in generated

def test_ssh_tunnel_port_is_ignored_outside_device_vscode(monkeypatch, tmp_path):
    generated = _make_custom_visualiser(
        monkeypatch,
        tmp_path,
        is_simulator    = True,
        websocket_port  = 1037,
        http_port       = 8765,
        ssh_tunnel_port = 8999,
    )

    assert 'const deviceHostname = "localhost:1037";' in generated

def test_remote_vscode_simulator_iframe_brackets_ipv6_host(monkeypatch):
    monkeypatch.setattr(cl, "is_simulator", lambda: True)
    monkeypatch.setattr(visualisation_module, "in_vscode", lambda: True)
    monkeypatch.setenv("SSH_CONNECTION", "192.0.2.10 54321 2001:db8::29 22")
    monkeypatch.setattr(cl.Neurons, "_get_http_port", staticmethod(lambda: None))

    generated = html.unescape(cl.visualisation.create_iframe_visualiser("/vis/"))

    assert 'src="http://[2001:db8::29]/vis/"' in generated

def test_remote_vscode_simulator_does_not_start_device_relay(monkeypatch, tmp_path):
    generated = _make_custom_visualiser(
        monkeypatch,
        tmp_path,
        is_simulator       = True,
        websocket_port     = 1037,
        http_port          = 8765,
        ssh_server_address = "127.0.1.2",
    )

    assert 'const sshIp = "127.0.1.2";' in generated
    assert 'const deviceHostname = "localhost:1037";' in generated

    iframe = html.unescape(cl.visualisation.create_iframe_visualiser("/visualiser"))
    assert 'src="http://127.0.1.2:8765/visualiser"' in iframe

def test_visualiser_translate_path_stays_inside_sdk_web_directory():
    handler = object.__new__(WebStaticHandler)
    handler.web_directory = _web_directory()

    assert Path(handler.translate_path("/visualiser")) == _web_directory() / "index.html"

    assert handler.translate_path("/visualiser-other/main.mjs") == ""
    assert handler.translate_path("/visualiser/../../outside") == ""

def test_overview_actions_receive_device_compatible_replies():
    success = json.loads(OverviewProtocol.make_reply(True))
    failure = json.loads(OverviewProtocol.make_reply(False, "Unknown action"))

    assert success == {"status": "reply", "success": True}
    assert failure == {
        "status": "reply",
        "success": False,
        "message": "Unknown action",
    }

def test_simulator_overview_handler_replies_to_control_actions():
    class FakeWebSocket:
        def __init__(self):
            self.incoming = [
                json.dumps({"action": "stimulate", "channel": 27}),
                json.dumps({"action": "reset"}),
                json.dumps({"action": "unexpected"}),
            ]
            self.sent: list[str] = []

        def __aiter__(self):
            async def messages():
                for message in self.incoming:
                    yield message

            return messages()

        async def send(self, message: str):
            self.sent.append(message)

    class FakeLiveReader:
        def get_channel_stats(self):
            return [0.0] * 64, [1.0] * 64

    class FakeReader:
        def get_playback_speed(self):
            return 1.0

        def get_is_paused(self):
            return False

    server = object.__new__(SubprocessWebSocketServer)
    server._overview_clients = set()
    server._live_reader = FakeLiveReader()
    server._reader = FakeReader()
    websocket = FakeWebSocket()

    asyncio.run(server._handle_overview(websocket))

    messages = [json.loads(message) for message in websocket.sent]
    assert [message["status"] for message in messages] == [
        "reset",
        "reply",
        "reset",
        "reply",
        "reply",
    ]
    assert messages[1] == {"status": "reply", "success": True}
    assert messages[3] == {"status": "reply", "success": True}
    assert messages[4] == {
        "status": "reply",
        "success": False,
        "message": "Unknown action",
    }

def test_sdk_http_server_keeps_visualiser_endpoints():
    server = StaticHttpServer(app_html="<!doctype html><title>app visualiser</title>")
    server.start()
    assert server.url is not None
    base_url = server.url.removesuffix("/visualiser")

    try:
        with urlopen(server.url) as response:
            assert b'/visualiser/js/main.mjs' in response.read()

        canonical_paths = {
            f"/visualiser/{asset_path}"
            for asset_path in EXPECTED_WEB_ASSETS
        }
        for path in sorted(canonical_paths):
            with urlopen(base_url + path) as response:
                assert response.status == 200
                assert response.read(1)

        with urlopen(base_url + "/_/config") as response:
            config = json.load(response)
            assert config["overview_url"].endswith("/_/ws/overview")

        with urlopen(base_url + "/app") as response:
            assert b"app visualiser" in response.read()

        try:
            urlopen(base_url + "/visualiser-other/main.mjs")
        except HTTPError as error:
            assert error.code == 404
        else:
            raise AssertionError("non-visualiser prefix unexpectedly served")
    finally:
        server.stop()
