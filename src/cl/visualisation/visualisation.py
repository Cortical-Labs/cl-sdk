import ipaddress
import json
import os
import uuid
from pathlib import Path

from ..util import in_vscode
from ._tcp_relay import get_device_http_relay_port as _get_device_http_relay_port

def _get_vscode_ssh_host() -> str | None:
    """Return the SSH server host for a remote VS Code session."""
    if not in_vscode():
        return None

    ssh_connection = os.environ.get('SSH_CONNECTION', '').split()
    if len(ssh_connection) < 3:
        return None

    return ssh_connection[2]

def _format_url_host(host: str) -> str:
    """Bracket an IPv6 literal for use in a URL authority."""
    try:
        is_ipv6 = ipaddress.ip_address(host).version == 6
    except ValueError:
        is_ipv6 = False
    return f'[{host}]' if is_ipv6 else host

def _generate_iframe(
    unique_id     : str,
    *,
    iframe_content: str | None = None,
    iframe_src    : str | None = None,
    sandbox       : str | None = None,
    relay_port    : int | None = None,
):
    if iframe_content is not None and iframe_src is not None:
        raise ValueError("Only one of iframe_content or iframe_src should be provided.")

    if iframe_content is not None:
        # Escape the iframe content for srcdoc attribute
        iframe_content = iframe_content.replace('&', '&amp;').replace('"', '&quot;')

    if iframe_src is not None and in_vscode():
        import cl

        if cl.is_simulator():
            port = None
            try:
                from ..neurons import Neurons
                port = Neurons._get_http_port()
            except Exception:
                pass

            device_host = _format_url_host(_get_vscode_ssh_host() or 'localhost')
        else:
            # VS Code can forward this newly-opened high port to the client. The
            # relay targets nginx on device port 80, retaining its HTTP and
            # WebSocket routing without needing a browser-reachable device host.
            device_host = 'localhost'
            port        = _get_device_http_relay_port(relay_port)

        port_str = f':{port}' if port else ''
        iframe_src = f"http://{device_host}{port_str}/{iframe_src.lstrip('/')}"

    return f"""
<iframe
    id="iframe-{unique_id}"
    {f'srcdoc="{iframe_content}"' if iframe_content is not None else ""}
    {f'src="{iframe_src}"' if iframe_src is not None else ""}
    {f'sandbox="{sandbox}"' if sandbox is not None else ""}
    style="width: 100%; border: none; display: block;"
    scrolling="no"
></iframe>
"""

def _generate_aspect_ratio_observer(unique_id: str, aspect_ratio: float) -> str:
    """Generate JavaScript to maintain aspect ratio in sidebar mode."""
    return f"""
// Maintain aspect ratio in sidebar mode
const iframe = document.getElementById('iframe-{unique_id}');
if (iframe) {{
    const aspectRatio = {aspect_ratio};
    const updateHeight = () => {{
        const width = iframe.offsetWidth;
        iframe.style.height = (width / aspectRatio) + 'px';
    }};

    // Initial height
    updateHeight();

    // Watch for width changes
    const resizeObserver = new ResizeObserver(updateHeight);
    resizeObserver.observe(iframe);
}}
"""

def _generate_message_handlers(unique_id: str) -> str:
    """Generate JavaScript message handlers for resize and scroll events."""
    return f"""
// Listen for resize messages from the iframe
window.addEventListener('message', function(event) {{
    if (event.data && event.data.type === 'resize' && event.data.id === '{unique_id}') {{
        const iframe = document.getElementById('iframe-{unique_id}');
        if (iframe) {{
            iframe.style.height = event.data.height + 'px';
        }}
    }}
    if (event.data && event.data.type === 'scroll' && event.data.id === '{unique_id}') {{
        const iframe = document.getElementById('iframe-{unique_id}');
        if (!iframe) return;

        // Find the scrollable parent by walking up from the iframe
        function findScrollableAncestor(element) {{
            let current = element.parentElement;
            while (current) {{
                const style = window.getComputedStyle(current);
                const overflowY = style.overflowY;
                const isScrollable = (overflowY === 'auto' || overflowY === 'scroll') &&
                                        current.scrollHeight > current.clientHeight;
                if (isScrollable) {{
                    return current;
                }}
                current = current.parentElement;
            }}
            return null;
        }}

        // Find scrollable ancestor starting from iframe
        let scrollTarget = findScrollableAncestor(iframe);

        // If not found, check for sidebar panel
        if (!scrollTarget) {{
            const panel = document.getElementById('cl-visualiser-panel');
            if (panel && panel.contains(iframe) && panel.scrollHeight > panel.clientHeight) {{
                scrollTarget = panel;
            }}
        }}

        // Fallback to document scrolling element
        if (!scrollTarget) {{
            scrollTarget = document.scrollingElement || document.documentElement;
        }}

        // Apply scroll - handle deltaMode for line/page scrolling
        let deltaY = event.data.deltaY || 0;
        let deltaX = event.data.deltaX || 0;
        if (event.data.deltaMode === 1) {{ // DOM_DELTA_LINE
            deltaY *= 16;
            deltaX *= 16;
        }} else if (event.data.deltaMode === 2) {{ // DOM_DELTA_PAGE
            deltaY *= scrollTarget.clientHeight || 400;
            deltaX *= scrollTarget.clientWidth || 400;
        }}

        scrollTarget.scrollBy({{ left: deltaX, top: deltaY }});
    }}
    if (event.data && event.data.type === 'escape' && event.data.id === '{unique_id}') {{
        // Deactivate the layout handler wrapper when Escape is pressed inside a
        // sandboxed iframe (where direct cross-frame keydown listeners are blocked)
        const iframe = document.getElementById('iframe-{unique_id}');
        if (iframe) {{
            const wrapper = iframe.closest('.cl-visualiser-wrapper');
            if (wrapper && typeof layoutHandler !== 'undefined') {{
                layoutHandler.deactivateWrapper(wrapper);
            }}
        }}
    }}
}});
"""

def _generate_wrapper_script(
    unique_id   : str,
    use_sidebar : bool,
    aspect_ratio: float | None
) -> str:
    """Generate the wrapper script that handles layout and event forwarding."""
    script_dir            = Path(__file__).parent
    layout_handler        = Path(script_dir / 'layout_handler.mjs').read_text(encoding='utf-8') if use_sidebar else ""
    ws_relay              = Path(script_dir / 'web/js/ws-relay.mjs').read_text(encoding='utf-8')
    aspect_ratio_observer = _generate_aspect_ratio_observer(unique_id, aspect_ratio) if (aspect_ratio is not None) else ""

    return f"""
        <script type="module">
            const iframeId = 'iframe-{unique_id}';
            {layout_handler}
            {aspect_ratio_observer}
{_generate_message_handlers(unique_id)}
{ws_relay}
            createVisualiserWebSocketRelay(() => document.getElementById(iframeId));
        </script>
        """

def create_iframe_visualiser(
    iframe_url   : str,
    use_sidebar  : bool = True,
    aspect_ratio : float | None = None,
    **kwargs,
) -> str:
    """
    Create the HTML needed to display an iframe in a Jupyter notebook.

    Args:
        iframe_url: URL to load in the iframe for the visualiser.
        use_sidebar: Whether to enable the sidebar layout for the visualiser, when used in Jupyter notebook/lab.
        aspect_ratio: Optional aspect ratio (width/height) for the visualiser. Only applies in sidebar mode.
    """
    ssh_tunnel_port = kwargs.pop('ssh_tunnel_port', None)
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(f"create_iframe_visualiser() got an unexpected keyword argument '{unexpected}'")

    unique_id = str(uuid.uuid4())

    return f"""
{_generate_iframe(unique_id, iframe_src=iframe_url, relay_port=ssh_tunnel_port)}
{_generate_wrapper_script(unique_id, use_sidebar, aspect_ratio)}
"""


def create_visualiser(
    javascript_file: str | Path,
    html_file      : str | Path | None = None,
    data_streams   : list[str]  | None = None,
    use_sidebar    : bool              = True,
    aspect_ratio   : float | None      = None,
    **kwargs,
) -> str:
    """
    Create the HTML needed to display a custom visualiser in a Jupyter notebook, using the built-in data stream Javascript engine.

    Args:
        javascript_file: Path to the visualiser's JavaScript module file.
        html_file: Optional path to an HTML file to include in the visualiser.
        data_streams: Optional list of data stream names to connect to the visualiser.
        use_sidebar: Whether to enable the sidebar layout for the visualiser, when used in Jupyter notebook/lab.
        aspect_ratio: Optional aspect ratio (width/height) for the visualiser. Only applies in sidebar mode.
    """
    ssh_tunnel_port = kwargs.pop('ssh_tunnel_port', None)
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(f"create_visualiser() got an unexpected keyword argument '{unexpected}'")

    # Create a unique id for the parent div. It is also used
    # to defeat the js import cache within vscode.
    unique_id = str(uuid.uuid4())

    #
    # We need access to the engine code. Normally this would be
    # a simple js module import, however, we are in a notebook
    # which might be running in vscode and it's not clear what the
    # path to the file will be. So for now, the simple
    # solution is to read the engine code from a file and inject
    # it into the html each time it is needed.
    #
    # We do the same with msgpack-lite-numpy.js.
    #
    # There might be a jupyter way to ensure that we only get one
    # copy of this code on the page, one that works when the page
    # is saved and then reloaded.
    #
    import cl

    running_on_device = not cl.is_simulator()

    script_dir = Path(__file__).parent

    # Read the SDK's bundled JS for inlining.
    msgpack_source = Path(script_dir / 'web' / 'js' / 'msgpack-lite-numpy.js').read_text(encoding='utf-8')
    engine         = Path(script_dir / 'web' / 'js' / 'engine.mjs').read_text(encoding='utf-8')
    websocket_port = None
    if not running_on_device:
        # Make sure the simulator services are running so the visualiser can connect to the data streams.
        from cl import Neurons
        neurons = Neurons._get_instance()
        neurons._start_simulator_services()
        websocket_port = Neurons._get_ws_port()

    # Load the visualiser code.
    mjs = Path(javascript_file).read_text(encoding='utf-8')

    html = ""
    if html_file is not None:
        html = Path(html_file).read_text(encoding='utf-8')

    remote_vscode    = in_vscode()
    device_http_port = (
        _get_device_http_relay_port(ssh_tunnel_port)
        if running_on_device and remote_vscode
        else None
    )
    ssh_host = (
        'localhost'
        if running_on_device and remote_vscode
        else _get_vscode_ssh_host()
    )

    # VS Code forwards remote ports through localhost in its webview. The SDK's
    # simulator services bind to loopback, so their SSH address is not directly
    # reachable from the client even though the device services are.
    websocket_host = ssh_host if running_on_device and ssh_host else 'localhost'
    if ':' in websocket_host and not websocket_host.startswith('['):
        websocket_host = f'[{websocket_host}]'

    device_hostname = None
    device_ws_protocol = None
    if running_on_device:
        if device_http_port:
            device_hostname = f'localhost:{device_http_port}'
            device_ws_protocol = 'ws'
        elif ssh_host:
            device_hostname = websocket_host
            device_ws_protocol = 'ws'
    elif websocket_port:
        device_hostname = f"{websocket_host}:{websocket_port}"
        device_ws_protocol = 'ws'
        if ssh_host:
            print(
                f"CL visualiser: using VS Code port forwarding for the remote SDK at http://localhost:{websocket_port}. "
                f"If the visualiser does not connect, forward remote port {websocket_port} "
                "in VS Code's Ports view."
            )

    # HTTP server URL so the inlined engine can fetch /_/config (simulator only;
    # on device the engine derives the WebSocket URL from the page instead).
    config_base_url = None
    if not (ssh_host and not running_on_device):
        try:
            from cl.neurons import Neurons
            http_port = Neurons._get_http_port()
            if http_port:
                config_base_url = f"http://{websocket_host}:{http_port}"
        except Exception:
            pass

    # Inline shared stylesheets because the sandboxed opaque-origin iframe can't
    # reliably load them via external <link> elements.
    visualiser_common_css = Path(script_dir / 'web' / 'css' / 'common.css').read_text(encoding='utf-8')
    visualiser_base_css   = Path(script_dir / 'web' / 'css' / 'applications' / 'visualiser-base.css').read_text(encoding='utf-8')
    visualiser_stylesheet = f"<style>{visualiser_common_css}\n{visualiser_base_css}</style>"

    _page_head = f"""
<!DOCTYPE html>
<html>
<head>
    {visualiser_stylesheet}
    <style>
        html, body {{
            margin: 0;
            padding: 0;
            overflow: hidden;
            width: 100%;
            min-height: 100%;
        }}
        #{unique_id} {{
            width: 100%;
            min-height: 100%;
        }}

        @media (prefers-color-scheme: dark) {{

            body {{
                color: #ddd;
            }}
        }}
    </style>
</head>
<body>
    <div id="{unique_id}">
        {html}
    </div>"""

    _page_tail = """
</body>
</html>
"""

    _resize_scroll_handlers = f"""
        // Notify parent of size changes for dynamic iframe height
        function notifyParentOfSize() {{
            const height = document.body.scrollHeight;
            window.parent.postMessage({{ type: 'resize', id: '{unique_id}', height: height }}, '*');
        }}

        // Observe size changes
        const resizeObserver = new ResizeObserver(notifyParentOfSize);
        resizeObserver.observe(document.body);

        // Initial size notification
        notifyParentOfSize();

        // Forward scroll events to parent
        window.addEventListener('wheel', (e) => {{
            window.parent.postMessage({{
                type: 'scroll',
                id: '{unique_id}',
                deltaY: e.deltaY,
                deltaX: e.deltaX,
                deltaMode: e.deltaMode
            }}, '*');
        }}, {{ passive: true }});

        // Forward Escape key to parent for layout handler deactivation
        // (direct cross-frame keydown listeners are unavailable in sandboxed iframes)
        window.addEventListener('keydown', (e) => {{
            if (e.key === 'Escape') {{
                window.parent.postMessage({{ type: 'escape', id: '{unique_id}' }}, '*');
            }}
        }});"""

    if running_on_device:
        # On device the iframe is sandboxed (opaque origin), so every resource must be
        # inlined — external <script src>/<link> requests are cookie-less and can be
        # rejected by an authenticating proxy. Classic (non-module) script tags share
        # one global scope, so engine.mjs can see uniqueId / createVisualiser /
        # dataStreams declared in the preceding tags.
        msgpack_tag = f"<script>{msgpack_source}</script>"
        engine_tag  = f"<script>{engine}</script>"

        iframe_content = f"""{_page_head}
    {msgpack_tag}
    <script>
        const uniqueId = '{unique_id}';
        const dataStreams = {json.dumps(data_streams or [])};
        const sshIp = {json.dumps(ssh_host)};
        const configBaseUrl = null;

        // Provide hostname and WebSocket protocol for the sandboxed iframe,
        // since location.hostname is unavailable with an opaque origin.
        // document.baseURI is inherited from the parent document regardless of sandbox.
        const _baseUrl = new URL(document.baseURI);
        const deviceHostname   = {json.dumps(device_hostname)} || _baseUrl.host || 'localhost';
        const deviceWsProtocol = {json.dumps(device_ws_protocol)} || (_baseUrl.protocol === 'https:' ? 'wss' : 'ws');
    </script>
    <script>
        {mjs}
    </script>
    {engine_tag}
    <script>
        {_resize_scroll_handlers}
    </script>
{_page_tail}"""
    else:
        # Off device: inline everything into a single module script so the SDK's
        # engine variant (with Jupyter/VSCode-specific adaptations) is used.
        iframe_content = f"""{_page_head}
    <script type="module">
        {msgpack_source}
        const uniqueId = '{unique_id}';
        const dataStreams = {json.dumps(data_streams or [])};
        const sshIp = {json.dumps(ssh_host)};
        const configBaseUrl = {json.dumps(config_base_url)};
        const deviceHostname = {json.dumps(device_hostname)};
        const deviceWsProtocol = {json.dumps(device_ws_protocol)};
        {mjs}
        {engine}

        {_resize_scroll_handlers}
    </script>
{_page_tail}"""

    return f"""
{_generate_iframe(unique_id, iframe_content=iframe_content, sandbox='allow-scripts' if running_on_device else None)}
{_generate_wrapper_script(unique_id, use_sidebar, aspect_ratio)}
"""
