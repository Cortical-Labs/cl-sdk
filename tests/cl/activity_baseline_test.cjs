const assert = require('node:assert/strict');
const fs     = require('node:fs');
const vm     = require('node:vm');

const source = fs.readFileSync(process.argv[2], 'utf8').replace(/^export /gm, '');
const trace  = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

async function checkBaseline(packed)
{
    const sockets = [];
    const location = { protocol: 'http:', host: 'localhost', pathname: '/visualiser', search: '' };
    const window = { location, addEventListener() {}, removeEventListener() {} };
    window.parent = window;
    class WebSocket
    {
        static OPEN       = 1;
        static CONNECTING = 0;
        constructor() { this.readyState = 0; sockets.push(this); }
        send() {}
        close() {}
    }
    const context = vm.createContext({
        console: { log() {} },
        location,
        window,
        document: { documentElement: { dataset: { visualiserHost: 'sdk' } }, visibilityState: 'visible' },
        localStorage: { getItem: () => null, setItem() {} },
        WebSocket,
        ArrayBuffer,
        Int16Array,
        URLSearchParams,
        fetch: async () => ({ ok: false }),
        setTimeout: () => 1,
        clearTimeout() {},
    });
    vm.runInContext(source, context);
    vm.runInContext('connect()', context);
    for (let turn = 0; turn < 4; turn++)
        await Promise.resolve();
    const socket = sockets[0];
    socket.readyState = WebSocket.OPEN;
    socket.onopen({});

    let rendered;
    for (const message of trace)
    {
        if (message.text)
            socket.onmessage({ data: message.text });
        else
        {
            socket.onmessage({ data: Uint8Array.from(Buffer.from(message.binary, 'base64')).buffer });
            rendered = vm.runInContext(packed
                ? `(() => {
                    const batch  = getPackedAnalysisToRender(getBufferSize());
                    return Array.from({ length: 64 }, (_, channel) => {
                        const offset = (channel * batch.stride + batch.count - 1) * 4;
                        return { min: batch.data[offset] / 65535, max: batch.data[offset + 1] / 65535,
                                 valid: !!(batch.data[offset + 2] & PACKED_ANALYSIS_FLAG_VALID) };
                    });
                   })()`
                : `(() => {
                    const batch = getAnalysisToRender(getBufferSize());
                    return batch[batch.length - 1].map(sample => ({
                        min: sample.min, max: sample.max, valid: !sample.outOfRange,
                    }));
                   })()`, context);
        }
    }

    assert.equal(sockets.length, 1, 'baseline must recover without reconnecting');
    for (const [channel, sample] of rendered.entries())
    {
        assert.ok(sample.valid, `channel ${channel} must come back into the visible range`);
        assert.ok(Math.abs((sample.min + sample.max) / 2 - 0.5) < 0.003,
                  `channel ${channel} must settle near its centred baseline`);
        assert.ok(sample.max - sample.min < 0.2, `channel ${channel} must retain its settled waveform`);
    }
}

Promise.all([checkBaseline(false), checkBaseline(true)]).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
