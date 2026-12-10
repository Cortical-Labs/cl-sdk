// WebSocket relay for sandboxed visualiser iframes (see engine.mjs RelayWebSocket).
//
// A sandboxed iframe has an opaque origin, so some browsers omit authentication
// cookies from WebSocket handshakes. The first-party host opens the socket and
// relays frames over a MessagePort. Callers provide the iframe they own; relay
// URLs are always validated and rebuilt against this page's origin.

const WS_ALLOWED_PREFIX = '/_/ws/';

export function createVisualiserWebSocketRelay(getIframe)
{
    let relay = null;

    function teardown()
    {
        if (!relay)
            return;

        try { relay.closeSocket(); } catch (e) { /* ignore */ }
        try { relay.port.close(); } catch (e) { /* ignore */ }
        relay = null;
    }

    function setup(port, source, requestId)
    {
        let socket = null;
        let currentId = 0;

        function closeSocket()
        {
            if (!socket)
                return;

            socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null;
            try { socket.close(); } catch (e) { /* ignore */ }
            socket = null;
        }

        port.onmessage = (event) =>
        {
            const msg = event.data;
            if (!msg)
                return;

            if (msg.kind === 'open')
            {
                const id = msg.id;
                let target;
                try
                {
                    const requested = new URL(msg.url, window.location.href);
                    if (!requested.pathname.startsWith(WS_ALLOWED_PREFIX))
                    {
                        port.postMessage({ kind: 'close', id });
                        return;
                    }

                    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                    target = `${wsProtocol}//${window.location.host}${requested.pathname}${requested.search}`;
                }
                catch (e)
                {
                    port.postMessage({ kind: 'close', id });
                    return;
                }

                closeSocket();
                currentId = id;

                socket = new WebSocket(target);
                socket.binaryType = 'arraybuffer';
                socket.onopen = () =>
                {
                    if (id === currentId)
                        port.postMessage({ kind: 'open', id });
                };
                socket.onmessage = (event) =>
                {
                    if (id !== currentId)
                        return;

                    if (event.data instanceof ArrayBuffer)
                        port.postMessage({ kind: 'message', id, data: event.data }, [event.data]);
                    else
                        port.postMessage({ kind: 'message', id, data: event.data });
                };
                socket.onerror = () =>
                {
                    if (id === currentId)
                        port.postMessage({ kind: 'error', id });
                };
                socket.onclose = () =>
                {
                    if (id === currentId)
                        port.postMessage({ kind: 'close', id });
                };
            }
            else if (msg.kind === 'send')
            {
                if (socket && socket.readyState === WebSocket.OPEN)
                    socket.send(msg.data);
            }
            else if (msg.kind === 'close' && msg.id === currentId)
                closeSocket();
        };

        relay = { port, closeSocket, source, requestId };
    }

    function handlePortRequest(event)
    {
        if (event.data?.type !== 'cl-visualiser-ws-request-port')
            return;

        // The sandboxed frame has an opaque origin, so event.source is the
        // authorisation gate: only the iframe managed by this host may connect.
        const iframe = getIframe();
        if (!iframe || event.source !== iframe.contentWindow)
            return;

        const requestId = event.data.requestId ?? null;

        // engine.mjs retries until it receives a port. Ignore retries from one
        // document, but replace the relay when the same iframe navigates and a
        // newly-loaded engine presents a different request ID.
        if (relay && relay.source === event.source && relay.requestId === requestId)
            return;

        teardown();

        const channel = new MessageChannel();
        setup(channel.port1, event.source, requestId);

        // targetOrigin '*' is required for an opaque-origin recipient. It is safe
        // because event.source was verified against the iframe above.
        event.source.postMessage(
            { type: 'cl-visualiser-ws-port', requestId },
            '*',
            [channel.port2]
        );
    }

    window.addEventListener('message', handlePortRequest);

    // The child cannot reliably notify us when it is removed or replaced.
    const removalObserver = new MutationObserver(() =>
    {
        const iframe = getIframe();
        if (relay && (!iframe || relay.source !== iframe.contentWindow))
            teardown();
    });
    removalObserver.observe(document.documentElement, { childList: true, subtree: true });

    return {
        teardown,
        destroy()
        {
            teardown();
            removalObserver.disconnect();
            window.removeEventListener('message', handlePortRequest);
        },
    };
}
