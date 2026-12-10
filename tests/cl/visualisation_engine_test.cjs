const assert = require('node:assert/strict');
const fs     = require('node:fs');
const vm     = require('node:vm');

const source = fs.readFileSync(process.argv[2], 'utf8');

async function checkEngine(transport)
{
    const animations = new Map();
    const listeners  = new Map();
    const sockets    = [];
    const draws      = [];
    const updates    = [];
    let nextAnimationId = 0;
    let browserTime = 0;
    let resetCount = 0;

    const port = {
        onmessage: null,
        postMessage(message) { if (message.kind === 'open') sockets.push(message); }
    };
    const parent = {
        postMessage(message)
        {
            listeners.get('message')?.({
                source: parent,
                data: { type: 'cl-visualiser-ws-port', requestId: message.requestId },
                ports: [port]
            });
        }
    };
    const window = {
        origin: transport === 'relay' ? 'null' : 'http://localhost',
        addEventListener(name, callback) { listeners.set(name, callback); },
        removeEventListener(name) { listeners.delete(name); }
    };
    window.parent = transport === 'relay' ? parent : window;

    class WebSocket
    {
        static CONNECTING = 0;
        static OPEN       = 1;
        constructor() { this.readyState = 0; sockets.push(this); }
        send() {}
        // A close acknowledgement can arrive after the next connection opens.
        close() { this.readyState = 2; }
    }

    const container = { contains: () => true };
    const context = vm.createContext({
        console: { log() {}, warn() {} },
        uniqueId: 'visualiser',
        dataStreams: ['state'],
        configBaseUrl: null,
        location: { protocol: 'http:', host: 'localhost', href: 'http://localhost/app' },
        window,
        document: {
            visibilityState: 'visible',
            body: container,
            getElementById: () => ({ closest: () => container })
        },
        MutationObserver: class { observe() {} },
        WebSocket,
        setTimeout: () => 1,
        clearTimeout() {},
        requestAnimationFrame(callback)
        {
            animations.set(++nextAnimationId, callback);
            return nextAnimationId;
        },
        cancelAnimationFrame(id) { animations.delete(id); },
        performance: { now: () => browserTime },
        msgpack: { decode: () => ({}) },
        createVisualiser: () => ({
            bufferMs: 0,
            reset() { resetCount++; },
            process(name, timestamp) { updates.push(timestamp); },
            draw(browserTimestamp, streamTimestamp) { draws.push(streamTimestamp); }
        })
    });
    vm.runInContext(source, context);
    const settle = async () => { await Promise.resolve(); await Promise.resolve(); };
    await settle();

    function open()
    {
        if (transport === 'relay')
            port.onmessage({ data: { kind: 'open', id: sockets.at(-1).id } });
        else
        {
            sockets.at(-1).readyState = 1;
            sockets.at(-1).onopen({});
        }
        vm.runInContext(`
            ws.onmessage({ data: JSON.stringify({ status: 'reset', frames_per_second: 25000 }) });
            for (const timestamp of [0, 25000, 50000])
            {
                ws.onmessage({ data: JSON.stringify({ status: 'new_data', data_stream: 'state', timestamp }) });
                ws.onmessage({ data: new Uint8Array([0]).buffer });
            }
        `, context);
    }

    function animate(timestamp)
    {
        browserTime = timestamp;
        const callbacks = [...animations.values()];
        animations.clear();
        for (const callback of callbacks) callback(timestamp);
    }

    open();
    animate(0);
    animate(1000);
    assert.deepEqual(updates, [0], 'only one second of stream data should have played');
    assert.deepEqual(draws, [25000], 'the app clock should advance at the recording rate');

    vm.runInContext("ws.onmessage({ data: JSON.stringify({ status: 'timing', frames_per_second: 50000 }) });", context);
    animate(1500);
    assert.deepEqual(updates, [0, 25000], 'a speed change must preserve the stream clock position');
    assert.equal(draws.at(-1), 50000, '2x playback must advance one recording second in half a wall-clock second');
    vm.runInContext("ws.onmessage({ data: JSON.stringify({ status: 'timing', frames_per_second: 25000 }) });", context);
    animate(2000);
    assert.equal(draws.at(-1), 62500, 'returning to 1x must preserve the clock position and recording rate');

    const resetsBeforePause = resetCount;
    vm.runInContext(`ws.onmessage({ data: JSON.stringify({
        status: 'timing', frames_per_second: 25000, is_paused: true, timestamp: 62500
    }) });`, context);
    animate(2500);
    const drawsWhenPaused = draws.length;
    animate(3000);
    assert.equal(draws.length, drawsWhenPaused, 'paused playback must stop drawing as the browser clock advances');
    vm.runInContext(`
        ws.onmessage({ data: JSON.stringify({ status: 'new_data', data_stream: 'state', timestamp: 62500 }) });
        ws.onmessage({ data: new Uint8Array([0]).buffer });
    `, context);
    animate(3100);
    assert.equal(updates.at(-1), 62500, 'EOF events arriving after the pause must still be processed');
    assert.equal(draws.at(-1), 62500, 'late events must retain the frozen recording position');
    assert.equal(resetCount, resetsBeforePause, 'pause must preserve app state and queued stream data');
    vm.runInContext(`ws.onmessage({ data: JSON.stringify({
        status: 'timing', frames_per_second: 25000, is_paused: false, timestamp: 62500
    }) });`, context);
    animate(4100);
    assert.equal(draws.at(-1), 87500, 'resume must advance from the paused position without a clock jump');
    vm.runInContext(`ws.onmessage({ data: JSON.stringify({
        status: 'reset', frames_per_second: 25000, reset_visualiser: true, is_paused: true, timestamp: 7000
    }) });`, context);
    animate(4500);
    assert.equal(resetCount, resetsBeforePause + 1, 'a seek while paused must reset the app');
    assert.equal(draws.at(-1), 7000, 'a paused seek must draw the new recording position');

    const oldSocket = sockets.at(-1);
    vm.runInContext("document.visibilityState = 'hidden'; considerVisibility();", context);
    assert.equal(animations.size, 0, 'disconnect must stop rendering before a close acknowledgement');
    vm.runInContext("document.visibilityState = 'visible'; considerVisibility();", context);
    await settle();
    open();
    if (transport === 'direct')
    {
        oldSocket.onmessage({ data: JSON.stringify({ status: 'reset', frames_per_second: 50000 }) });
        oldSocket.onerror({});
        oldSocket.onclose({});
    }
    else
        port.onmessage({ data: { kind: 'close', id: oldSocket.id } });
    assert.equal(animations.size, 1, 'reconnect must have only one animation loop');
    draws.length = 0;
    animate(5000);
    animate(6000);
    assert.deepEqual(draws, [25000], 'reconnect must draw once per animation frame');
}

(async () => {
    await checkEngine('direct');
    await checkEngine('relay');
})().catch(error => { console.error(error); process.exitCode = 1; });
