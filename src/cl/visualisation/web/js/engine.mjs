//
// This code assumes that the visualiser has been injected above,
// and that a function called 'createVisualiser' has been defined.
// 'createVisualiser' is the visualisation-specific implementation
// created by the user.
//
// These values are injected from Python:
//
//  const uniqueId         = '{unique_id}';              // ID of containing div
//  const dataStreams      = json.dumps(data_streams);   // Array of data stream names
//  const sshIp            = '{ssh_ip}';                 // SSH device IP, only used in VSCode Server mode (null if not used)
//  const configBaseUrl    = '{config_base_url}';        // Optional /_/config base URL; undefined uses same origin, null skips the endpoint
//  const deviceHostname   = '{device_hostname}';        // Optional host[:port] override for sandboxed/remote iframes
//  const deviceWsProtocol = '{device_ws_protocol}';     // Optional ws/wss override for sandboxed srcdoc iframes
//

const visualisationDiv  = document.getElementById(uniqueId);
const vis               = createVisualiser(uniqueId, visualisationDiv);

function isUnderVsCode()
{
    return location.protocol === 'vscode-webview:' ||
        (typeof sshIp !== 'undefined' && !!sshIp);
}

function isEmbeddedContext()
{
    try
    {
        return location.href === 'about:srcdoc' && !!parent?.location;
    }
    catch (e)
    {
        return false;
    }
}

function getRobustHostname()
{
    if (typeof deviceHostname !== 'undefined' && deviceHostname)
        return deviceHostname;

    if (typeof sshIp !== 'undefined' && sshIp)
        return sshIp;

    if (isUnderVsCode())
        return 'localhost';

    try
    {
        if (isEmbeddedContext())
            return parent.location.host;
    }
    catch (e)
    {
        // Fall through to this document's host.
    }

    return location.host;
}

function getWsProtocol()
{
    if (typeof deviceWsProtocol !== 'undefined' && deviceWsProtocol)
        return deviceWsProtocol;

    if (isUnderVsCode())
        return 'ws';

    let protocol = location.protocol;
    try
    {
        if (isEmbeddedContext())
            protocol = parent.location.protocol;
    }
    catch (e)
    {
        // Fall back to this document's protocol.
    }

    return protocol === 'https:' ? 'wss' : 'ws';
}

function normaliseConfiguredWebSocketUrl(value)
{
    if (typeof deviceHostname === 'undefined' || !deviceHostname)
        return value;

    try
    {
        const url = new URL(value);
        url.host = deviceHostname;
        url.protocol = getWsProtocol() + ':';
        return url.toString();
    }
    catch (e)
    {
        return value;
    }
}

const initialConnectIntervalMs  = 500;
const maxConnectIntervalMs      = typeof sshIp !== 'undefined' ? 1000 : 10000;

//
// This should be set large enough to account for network jitter.
// It will smooth the rendering when updates arrive late.
// Defaults to 100ms.
//

const bufferMs = vis.bufferMs !== undefined ? vis.bufferMs : 100;

//
// Different jupyter environments / versions use different classes for the cell output.
// Basically we're looking for a parent that doesn't get replaced when the cell output
// is regenerated. We watch this element for mutation events so that we can detect when
// our content is removed, and then disconnect and disable the reconnection loop.
//
// If none of our classes match, we fall back to the body tag and log a warning.
//

const outputContainerClasses =
    [
        '.output_container',        // VSCode Jupyter
        '.output_wrapper',          // Jupyter on Gershom image
        '.jp-Cell-outputWrapper'    // Jupyter installed locally on macos via pip
    ];
let outputContainer;

while (!outputContainer && outputContainerClasses.length)
{
    const parentClass   = outputContainerClasses.shift();
    outputContainer     = visualisationDiv.closest(parentClass);
}

if (!outputContainer)
{
    // We didn't find a parent element. Log all parent candicate classes then fall back to the body tag.
    console.warn("Did not find visusalisation parent element by class, falling back to document.body. Candidate classes follow:")

    let element = visualisationDiv.parentElement;
    while (element)
    {
        console.warn('Candidate parent element classlist: ' + element.classList);
        element = element.parentElement;
    }

    outputContainer = document.body;
}

let ws;
let connectInterval = initialConnectIntervalMs;
let scheduledReconnect;
let connectionAttempt = 0;
let isConnecting      = false;

let hasBeenRemoved      = false;
let animationRequestId  = null;

let framesPerSecond;
let updateQueues;
let latestTimestamps;
let baseTimestampMs;
let baseTimestampFrames;
let lastRenderTimestampMs;
let playbackPaused = false;
let pausedTimestampFrames = null;
let pausedDrawn = false;

// Cached WebSocket URL from /_/config endpoint
let cachedWsUrl = null;

function reset()
{
    console.log('Resetting visualiser state');

    updateQueues        = {};
    latestTimestamps    = {};
    baseTimestampMs     = null;
    baseTimestampFrames = null;
    playbackPaused      = false;
    pausedTimestampFrames = null;
    pausedDrawn         = false;

    for (const dataStreamName of dataStreams)
    {
        latestTimestamps[dataStreamName]    = -1;
        updateQueues[dataStreamName]        = [];
    }
}

function stopRendering()
{
    if (animationRequestId !== null)
        cancelAnimationFrame(animationRequestId);
    animationRequestId = null;
}

function setFramesPerSecond(newFramesPerSecond)
{
    if (!newFramesPerSecond || newFramesPerSecond <= 0)
        return;

    if (framesPerSecond === undefined || framesPerSecond == newFramesPerSecond)
    {
        framesPerSecond = newFramesPerSecond;
        return;
    }

    const timestampMs = lastRenderTimestampMs ?? performance.now();
    if (!playbackPaused && baseTimestampMs !== null && baseTimestampFrames !== null && timestampMs >= baseTimestampMs)
    {
        const relativeMs     = timestampMs - baseTimestampMs;
        const relativeFrames = Math.floor(relativeMs * framesPerSecond / 1000);
        baseTimestampFrames  = baseTimestampFrames + relativeFrames;
        baseTimestampMs      = timestampMs;
    }

    framesPerSecond = newFramesPerSecond;
}

function setPlaybackState(isPaused, timestamp)
{
    const wasPaused = playbackPaused;
    playbackPaused = !!isPaused;
    if (playbackPaused)
    {
        if (timestamp !== undefined && (!wasPaused || timestamp !== pausedTimestampFrames))
        {
            pausedTimestampFrames = timestamp;
            pausedDrawn = false;
        }
    }
    else if (wasPaused && pausedTimestampFrames !== null)
    {
        // Resume from the frozen recording position, allowing for network buffering.
        baseTimestampFrames = pausedTimestampFrames;
        baseTimestampMs = performance.now() + bufferMs;
        pausedTimestampFrames = null;
    }
}

// If the visualiser is removed from the DOM, close the connection
const mutationObserver = new MutationObserver(
    (mutationsList) =>
    {
        if (!outputContainer.contains(visualisationDiv))
        {
            console.log('Visualiser has been removed from the DOM, closing WebSocket connection');
            hasBeenRemoved = true;
            disconnect();
            mutationObserver.disconnect();
        }
    });
mutationObserver.observe(outputContainer, { childList: true, subtree: true });

function render(timestampMs)
{
    lastRenderTimestampMs = timestampMs;

    // Keep the render loop going
    animationRequestId = requestAnimationFrame(render);

    if (playbackPaused && pausedTimestampFrames === null)
        return;

    if (!playbackPaused && baseTimestampMs === null)
    {
        // Check for an update in each queue, if we have any we sync on the lowest timestamp
        let lowestTimestamp = Number.MAX_SAFE_INTEGER;
        for (const dataStreamName of dataStreams)
        {
            const updateQueue = updateQueues[dataStreamName];
            if (updateQueue.length)
                lowestTimestamp = Math.min(lowestTimestamp, updateQueue[0].timestamp);
        }

        // No updates yet
        if (lowestTimestamp == Number.MAX_SAFE_INTEGER)
            return;

        console.log('Resetting render base timestamp with a buffer of ' + bufferMs + 'ms');

        // Synchronise based on this render timestamp + buffer ms, and the first recieved update
        baseTimestampMs     = timestampMs + bufferMs
        baseTimestampFrames = lowestTimestamp;
        return;
    }

    if (!playbackPaused && timestampMs < baseTimestampMs)
    {
        // We're still doing our initialbuffering
        return;
    }

    //
    // Determine our buffered render time, process updates with a lower
    // timestamp, and then invoke the visualisation draw function.
    //

    const relativeMs        = timestampMs - baseTimestampMs;
    const relativeFrames    = Math.floor(relativeMs * framesPerSecond / 1000);
    const renderUpToFrame   = playbackPaused ? pausedTimestampFrames : baseTimestampFrames + relativeFrames;
    let processedUpdate = false;

    for (const dataStreamName of dataStreams)
    {
        const updateQueue = updateQueues[dataStreamName];
        while (updateQueue.length && (updateQueue[0].timestamp < renderUpToFrame ||
               (playbackPaused && updateQueue[0].timestamp === renderUpToFrame)))
        {
            processedUpdate = true;
            const dataToProcess = updateQueue.shift();
            vis.process(
                dataToProcess.data_stream,
                dataToProcess.timestamp,
                dataToProcess.data);
        }
    }

    //
    // Pass both the browser animation timestamp and the
    // appropriate data-stream-relative timestamp to the visualiser.
    //
    // The latter can be used to animate things relative to data stream
    // timestamps passed to process().
    //

    if (!playbackPaused || !pausedDrawn || processedUpdate)
        vis.draw(timestampMs, renderUpToFrame);
    if (playbackPaused)
        pausedDrawn = true;
}

// ----------------------------------------------------------------------------
// WebSocket relay (sandboxed visualiser)
//
// When the visualiser runs in a sandboxed iframe it has an opaque origin. Some
// browsers won't attach authentication cookies to a WebSocket opened from an
// opaque origin, so an authenticating proxy in front of the server may reject
// the handshake. To work around this we ask the parent frame (which has a real,
// first-party origin and therefore the cookie) to open the socket on our behalf
// and relay frames over a MessagePort. RelayWebSocket mimics just the slice of
// the WebSocket API this engine uses.
// ----------------------------------------------------------------------------

let relaySocketSeq = 0;

const canUseRelay = (() =>
{
    try
    {
        // A sandboxed iframe has an opaque origin ("null"). Some browsers won't
        // attach authentication cookies to requests it makes, so route the
        // WebSocket through the first-party parent frame instead.
        const remoteVsCode = typeof sshIp !== 'undefined' && !!sshIp;
        const canUse = window.parent && window.parent !== window && window.origin === 'null' && !remoteVsCode;
        console.log('WebSocket relay is ' + (canUse ? 'available' : 'not available'));
        return canUse;
    }
    catch (e)
    {
        return false;
    }
})();

let relayPort = null;
let relayResolved = !canUseRelay;
const relayRequestId = `${Date.now()}-${Math.random().toString(36).slice(2)}`;

const relayReady = (async () =>
{
    if (!canUseRelay)
        return null;

    return await new Promise((resolve) =>
    {
        let settled  = false;
        let attempts = 0;

        function onMessage(event)
        {
            // Accept legacy parents that do not echo a request ID; current hosts
            // echo it so responses from a prior iframe document are ignored.
            if (settled || event.source !== window.parent ||
                event.data?.type !== 'cl-visualiser-ws-port' ||
                (event.data.requestId !== undefined && event.data.requestId !== relayRequestId) ||
                !event.ports?.[0])
                return;

            settled = true;
            window.removeEventListener('message', onMessage);
            resolve(event.ports[0]);
        }
        window.addEventListener('message', onMessage);

        function requestPort()
        {
            if (settled)
                return;

            // Give up after ~2s and fall back to a direct connection.
            if (attempts++ >= 20)
            {
                settled = true;
                window.removeEventListener('message', onMessage);
                console.warn('WebSocket relay port not received; falling back to direct connection');
                resolve(null);
                return;
            }

            window.parent.postMessage(
                { type: 'cl-visualiser-ws-request-port', requestId: relayRequestId },
                '*'
            );
            setTimeout(requestPort, 100);
        }
        requestPort();
    });
})();

class RelayWebSocket
{
    constructor(port, url)
    {
        this.url        = url;
        this.binaryType = 'arraybuffer';
        this.readyState = 0; // CONNECTING
        this.onopen     = null;
        this.onmessage  = null;
        this.onclose    = null;
        this.onerror    = null;
        this.id         = ++relaySocketSeq;
        this._port      = port;

        this._port.onmessage = (event) => this._onPortMessage(event.data);
        this._port.postMessage({ kind: 'open', id: this.id, url });
    }

    _onPortMessage(msg)
    {
        if (!msg || msg.id !== this.id)
            return;

        switch (msg.kind)
        {
            case 'open':
                this.readyState = 1; // OPEN
                this.onopen?.({});
                break;
            case 'message':
                this.onmessage?.({ data: msg.data });
                break;
            case 'error':
                this.onerror?.({});
                break;
            case 'close':
                this.readyState = 3; // CLOSED
                this.onclose?.({});
                break;
        }
    }

    send(data)
    {
        if (this.readyState !== 1)
            return;

        if (data instanceof ArrayBuffer)
            this._port.postMessage({ kind: 'send', data }, [data]);
        else
            this._port.postMessage({ kind: 'send', data });
    }

    close()
    {
        if (this.readyState === 3)
            return;

        this.readyState = 3; // CLOSED
        try { this._port.postMessage({ kind: 'close', id: this.id }); } catch (e) { /* ignore */ }
    }
}

function connect()
{
    console.log('connect: ' + document.visibilityState);

    if (document.visibilityState != 'visible')
        return;

    // Wait until we know whether to use the parent WebSocket relay (resolved by
    // relayReady below). Prevents opening a direct socket in a sandboxed context
    // before the relay port arrives.
    if (canUseRelay && !relayResolved)
        return;

    if (ws)
    {
        if (ws.readyState == WebSocket.CONNECTING || ws.readyState == WebSocket.OPEN)
            return;

        ws.close();
        ws = undefined;
    }

    if (isConnecting)
        return;

    isConnecting = true;
    const thisConnectionAttempt = ++connectionAttempt;

    function scheduleReconnect()
    {
        console.log('Scheduling reconnect in ' + connectInterval + ' ms');

        if (scheduledReconnect)
        {
            clearTimeout(scheduledReconnect);
            scheduledReconnect = undefined;
        }

        scheduledReconnect =
            setTimeout(
                () =>
                {
                    disconnect();
                    connect();
                },
                connectInterval);

        // Increment the interval in case reconnecting fails
        connectInterval *= 1.25;
        if (connectInterval > maxConnectIntervalMs)
            connectInterval = maxConnectIntervalMs;
    }

    // Handle timeout ourselves
    scheduleReconnect();

    // Don't connect if our visualiser has been removed from the DOM
    if (!document.body.contains(visualisationDiv))
    {
        console.log('Visualiser has been removed from the DOM, not connecting');
        isConnecting = false;
        return;
    }

    // Fetch the WebSocket URL from the /_/config endpoint. configBaseUrl is
    // optionally injected for Jupyter notebook mode (where relative fetch won't
    // work), or set to null by hosts which do not provide the endpoint.
    async function getWebSocketUrl()
    {
        if (cachedWsUrl)
            return cachedWsUrl;

        if (typeof configBaseUrl === 'undefined' || configBaseUrl !== null)
        {
            const baseUrl = typeof configBaseUrl === 'undefined' ? '' : configBaseUrl;

            try
            {
                const response = await fetch(baseUrl + '/_/config');
                if (response.ok)
                {
                    const config = await response.json();
                    if (config.live_streaming_url)
                    {
                        cachedWsUrl = normaliseConfiguredWebSocketUrl(config.live_streaming_url);
                        console.log('Using live streaming URL from config:', cachedWsUrl);
                        return cachedWsUrl;
                    }
                    else if (config.websocket_url)
                    {
                        cachedWsUrl = normaliseConfiguredWebSocketUrl(config.websocket_url + '/_/ws/live_streaming');
                        console.log('Using WebSocket URL from config:', cachedWsUrl);
                        return cachedWsUrl;
                    }
                }
            }
            catch (e)
            {
                console.log('Failed to fetch /_/config:', e.message);
            }
        }

        // Fallback: construct URL from location (works when served from HTTP server)
        const hostname = getRobustHostname();
        const protocol = getWsProtocol();
        cachedWsUrl = `${protocol}://${hostname}/_/ws/live_streaming`;
        console.log('Using fallback WebSocket URL:', cachedWsUrl);
        return cachedWsUrl;
    }

    getWebSocketUrl().then(connectionString =>
    {
        if (!isConnecting || thisConnectionAttempt != connectionAttempt)
            return;

        // In a sandboxed context we relay through the parent frame so the
        // authentication cookie is attached to the handshake (see RelayWebSocket).
        ws = relayPort
            ? new RelayWebSocket(relayPort, connectionString)
            : new WebSocket(connectionString);

        // We want ArrayBuffer objects when receiving binary messages
        ws.binaryType = 'arraybuffer';
        const socket = ws;

    ws.onopen =
        function (event)
        {
            if (ws !== socket)
                return;

            console.log(`Connected to WebSocket server at ${connectionString}`);

            isConnecting = false;

            clearTimeout(scheduledReconnect);
            scheduledReconnect = undefined;

            reset();
            vis.reset();

            // Reset the reconnection interval
            connectInterval = initialConnectIntervalMs;

            // Subscribe to the streams
            for (const dataStreamName of dataStreams)
                ws.send(
                    JSON.stringify(
                        {
                            action: 'subscribe',
                            type:   'data_stream',
                            name:   dataStreamName
                        }));

            // Start our rendering loop
            animationRequestId = requestAnimationFrame(render);
        };

    let pendingNewDataMessage;
    let binaryHandler;

    function handleDataStreamUpdate(data)
    {
        //
        // We previously recieved a new_data message,
        // and we now expect a msgpack encoded payload.
        //

        const message           = pendingNewDataMessage;
        pendingNewDataMessage   = null;

        const updateQueue = updateQueues[message.data_stream];
        if (!updateQueue)
            return;

        message.data = msgpack.decode(new Uint8Array(data));
        updateQueue.push(message);

        // TODO: Don't let the update queue grow indefinitely
    }

    function handleSpikes(data)
    {
        const message           = pendingNewDataMessage;
        pendingNewDataMessage   = null;

        const updateQueue = updateQueues['cl_spikes'];
        if (!updateQueue)
            return;

        const samplesPerSpike       = 75;
        const dataView              = new DataView(data);
        const timestampSizeBytes    = 8; // uint64
        const channelSizeBytes      = 1; // uint8
        const sampleSizeBytes       = 4; // float32

        const channelsOffset    = message.spike_count * timestampSizeBytes;
        const channelsSize      = message.spike_count * channelSizeBytes;
        const channelsPadding   = (timestampSizeBytes - (channelsSize & (timestampSizeBytes - 1))) & (timestampSizeBytes - 1);
        const samplesOffset     = channelsOffset + channelsSize + channelsPadding;

        for (let i = 0; i < message.spike_count; i++)
        {
            const tsOffset  = i * timestampSizeBytes;
            const tsLow     = dataView.getUint32(tsOffset, true);
            const tsHigh    = dataView.getUint32(tsOffset + 4, true);
            const timestamp = Number(BigInt(tsHigh) << 32n | BigInt(tsLow));

            const channel   = dataView.getUint8(channelsOffset + (i * channelSizeBytes), true);
            const samples   = new Float32Array(data, samplesOffset + (i * samplesPerSpike * sampleSizeBytes), samplesPerSpike);

            updateQueue.push({ data_stream: 'cl_spikes', timestamp, data: { channel, samples } });
        }
    }

    function handleStims(data) {
        const message = pendingNewDataMessage;
        pendingNewDataMessage = null;

        const updateQueue = updateQueues['cl_stims'];
        if (!updateQueue)
            return;

        const dataView = new DataView(data);
        const timestampSizeBytes = 8; // uint64
        const channelSizeBytes = 1; // uint8

        const channelsOffset = message.stim_count * timestampSizeBytes;

        for (let i = 0; i < message.stim_count; i++)
        {
            const tsOffset = i * timestampSizeBytes;
            const tsLow = dataView.getUint32(tsOffset, true);
            const tsHigh = dataView.getUint32(tsOffset + 4, true);
            const timestamp = Number(BigInt(tsHigh) << 32n | BigInt(tsLow));

            const channel = dataView.getUint8(channelsOffset + (i * channelSizeBytes), true);

            updateQueue.push({ data_stream: 'cl_stims', timestamp, data: { channel } });
        }
    }

    ws.onmessage =
        function (event)
        {
            if (ws !== socket)
                return;

            if (event.data instanceof ArrayBuffer)
            {
                if (binaryHandler)
                {
                    const handler = binaryHandler;
                    binaryHandler = undefined;

                    handler(event.data);
                }
                else
                    console.log('Received unexpected binary message: ' + event.data);

                return;
            }

            const message = JSON.parse(event.data);

            if (message.status == 'new_data')
            {
                // The data itself will arrive in binary form as the next message
                pendingNewDataMessage   = message;
                binaryHandler           = handleDataStreamUpdate;
            }
            else if (message.status == 'cl_spikes')
            {
                // The data itself will arrive in binary form as the next message
                pendingNewDataMessage   = message;
                binaryHandler           = handleSpikes;
            }
            else if (message.status == 'cl_stims')
            {
                // The data itself will arrive in binary form as the next message
                pendingNewDataMessage   = message;
                binaryHandler           = handleStims;
            }
            else if (message.status == 'reset')
            {
                if (framesPerSecond != message.frames_per_second)
                {
                    console.log('Frames per second set to ' + message.frames_per_second + 'Hz');
                    framesPerSecond = message.frames_per_second;
                }

                reset();
                setPlaybackState(message.is_paused, message.timestamp);
                if (message.reset_visualiser !== false)
                    vis.reset();
            }
            else if (message.status == 'timing')
            {
                if (framesPerSecond != message.frames_per_second)
                {
                    console.log('Frames per second set to ' + message.frames_per_second + 'Hz');
                    setFramesPerSecond(message.frames_per_second);
                }
                setPlaybackState(message.is_paused, message.timestamp);
            }
            else if (message.status == 'attributes_reset')
            {
                // console.log(`Data stream [${message.data_stream}]: attributes reset to: ${JSON.stringify(message.attributes)}`);

                if (vis.attributesReset)
                    vis.attributesReset(message.data_stream, message.attributes);
            }
            else if (message.status == 'attributes_updated')
            {
                // console.log(`Data stream [${message.data_stream}]: attributes updated: ${JSON.stringify(message.attributes)}`);

                if (vis.attributesUpdated)
                    vis.attributesUpdated(message.data_stream, message.attributes);
            }
            else
                console.log('Unhandled text message: ' + event.data);
        };

    ws.onclose =
        function ()
        {
            if (ws !== socket)
                return;

            console.log('WebSocket connection closed');
            isConnecting = false;
            stopRendering();
            if (!hasBeenRemoved && document.visibilityState == 'visible')
                scheduleReconnect();
        };

    ws.onerror =
        function (error)
        {
            if (ws !== socket)
                return;

            console.log('WebSocket error, closing and scheduling reconnect');
            isConnecting = false;
            ws.close();

            if (document.visibilityState == 'visible')
                scheduleReconnect();
        };
    }).catch(error =>
    {
        console.log('Failed to connect to WebSocket server:', error);
        isConnecting = false;

        if (document.visibilityState == 'visible')
            scheduleReconnect();
    });
}

function disconnect() {
    connectionAttempt++;
    isConnecting = false;
    // Stop immediately: relayed sockets may never deliver the old close event
    // once a reconnect replaces the MessagePort's handler.
    stopRendering();

    if (ws) {
        const socket = ws;
        ws = undefined;
        socket.close();
    }
    clearTimeout(scheduledReconnect);
    scheduledReconnect = undefined;
}

// pagehide is more reliable than beforeunload when an iframe is removed from the
// DOM, giving the relay a chance to close the parent-side socket.
window.addEventListener('beforeunload', disconnect);
window.addEventListener('pagehide', disconnect);

function considerVisibility() {
    if (document.visibilityState === "visible") {
        // Reset the reconnection interval and connect
        connectInterval = initialConnectIntervalMs;
        connect();
    } else {
        disconnect();
    }
}

window.addEventListener("visibilitychange", () => {
    considerVisibility();
});

window.addEventListener("pageshow", () => {
    considerVisibility();
});

// Wait for the relay port (if we're a sandboxed visualiser) before the first
// connect so the initial socket is created via the relay. Non-relay contexts
// resolve to null immediately.
relayReady.then((port) => {
    relayPort = port;
    relayResolved = true;
    considerVisibility();
});
