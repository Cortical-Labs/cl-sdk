const defaults =
    {
        'visibleAbsUv':          100,
        'dcOffsetCorrection':    true,
        'hideCrosstalk':         true
    };

const channelCount              = 64;

const initialConnectIntervalMs  = 500;
const isSdkVisualiserHost       = document.documentElement.dataset.visualiserHost === 'sdk' ||
    window.location.pathname === '/visualiser' ||
    window.location.pathname.startsWith('/visualiser/');
const maxConnectIntervalMs      = isSdkVisualiserHost ? 1000 : 10000;

const targetBufferSizeMs        = 100;
const maxBufferSizeMs           = 250;

const analysis                  = [];
const analysisSamplePool        = [];
const valuesPerAnalysisSample   = channelCount * 3;

function acquireAnalysisSample(source, sourceOffset)
{
    const sample = analysisSamplePool.pop() ||
        new Int16Array(valuesPerAnalysisSample);
    for (let value = 0; value < valuesPerAnalysisSample; value++)
        sample[value] = source[sourceOffset + value];
    return sample;
}

function releaseAnalysisSample(sample)
{
    analysisSamplePool.push(sample);
}

function recycleAnalysisBuffer()
{
    for (const sample of analysis)
        releaseAnalysisSample(sample);
    analysis.length = 0;
}

const baselineOffset            = new Float32Array(channelCount);
const baselineTarget            = new Float32Array(channelCount);
const baselineCandidate         = new Float32Array(channelCount);
const baselineValid             = new Uint8Array(channelCount);
const baselineCandidateValid    = new Uint8Array(channelCount);

let baselineCandidatePending       = false;
let baselineCandidateStarted       = false;
let baselineSmoothingActive        = false;
let baselineCandidateCleanSamples  = 0;
let baselinePostStimSamples        = 0;
let baselineCandidateStartSequence = 0;
let nextReceivedSampleSequence     = 0;

const previousChannelMin        = new Int16Array(channelCount);
const previousChannelMax        = new Int16Array(channelCount);

const uvPerRawAdc               = 0.195;

// Match the LCD visualiser's gradual baseline tracking. Statistics arrive at
// one-second intervals, but offsets move on the acquisition sample clock so a
// new mean never produces a visible step in retained waveform history.
const baselineMaxStdDevUv           = 5;
const baselineSmoothingAlphaAt5Ms   = 0.02;
const baselinePostStimHoldoffMs     = 50;
const baselineConfirmationWindowMs = 100;
const baselineSettledEpsilonRaw     = 0.01;

const FLAG_HAS_SPIKE            = 1 << 0;
const FLAG_HAS_STIM             = 1 << 1;

// Set during a reset message, lets us know how many ms are processed to
// produce each analysis result.
let analysisMs = 0;

function getAnalysisSampleMs()
{
    return analysisMs > 0 ? analysisMs : 5;
}

function getBaselinePostStimSamples()
{
    return Math.ceil(baselinePostStimHoldoffMs / getAnalysisSampleMs());
}

function getBaselineConfirmationSamples()
{
    return Math.ceil(baselineConfirmationWindowMs / getAnalysisSampleMs());
}

function cancelBaselineCandidate()
{
    baselineCandidatePending      = false;
    baselineCandidateStarted      = false;
    baselineCandidateCleanSamples = 0;
}

function resetBaselineTracking(channelMeans)
{
    baselineOffset.fill(0);
    baselineTarget.fill(0);
    baselineValid.fill(0);
    baselineCandidateValid.fill(0);
    baselineSmoothingActive = false;
    baselinePostStimSamples = 0;
    cancelBaselineCandidate();

    if (!channelMeans)
        return;

    for (let channel = 0; channel < channelCount; channel++)
    {
        const mean = Number(channelMeans[channel]);
        if (!Number.isFinite(mean) || mean <= -32768 || mean >= 32767)
            continue;

        baselineOffset[channel] = mean;
        baselineTarget[channel] = mean;
        baselineValid[channel]  = 1;
    }
}

function stageBaselineStatistics(channelMeans, channelStdDevs)
{
    if (!channelMeans || !channelStdDevs || baselinePostStimSamples > 0)
        return;

    const maxStdDevRaw = baselineMaxStdDevUv / uvPerRawAdc;
    let anyValid       = false;

    for (let channel = 0; channel < channelCount; channel++)
    {
        const mean   = Number(channelMeans[channel]);
        const stdDev = Number(channelStdDevs[channel]);
        const valid  = Number.isFinite(mean) && mean > -32768 && mean < 32767 &&
            Number.isFinite(stdDev) && stdDev >= 0 && stdDev <= maxStdDevRaw;

        baselineCandidateValid[channel] = valid ? 1 : 0;
        if (valid)
        {
            baselineCandidate[channel] = mean;
            anyValid                   = true;
        }
    }

    baselineCandidatePending       = anyValid;
    baselineCandidateStarted       = false;
    baselineCandidateCleanSamples  = 0;
    baselineCandidateStartSequence = nextReceivedSampleSequence;
}

function smoothBaselineOffsets()
{
    if (!baselineSmoothingActive)
        return;

    // Preserve the LCD's 0.02-per-5-ms response if a simulator uses another
    // analysis cadence.
    const alpha = 1 - Math.pow(1 - baselineSmoothingAlphaAt5Ms, getAnalysisSampleMs() / 5);
    let stillSmoothing = false;

    for (let channel = 0; channel < channelCount; channel++)
    {
        if (!baselineValid[channel])
            continue;

        const difference = baselineTarget[channel] - baselineOffset[channel];
        if (Math.abs(difference) <= baselineSettledEpsilonRaw)
        {
            baselineOffset[channel] = baselineTarget[channel];
            continue;
        }

        baselineOffset[channel] += difference * alpha;
        stillSmoothing = true;
    }

    baselineSmoothingActive = stillSmoothing;
}

function updateBaselineForSample(hasStim, sampleSequence)
{
    if (baselineCandidatePending && !baselineCandidateStarted &&
        sampleSequence >= baselineCandidateStartSequence)
    {
        baselineCandidateStarted = true;

        // A stim from the tail of the already-buffered data can still overlap
        // the status statistics even though it is processed after that status
        // arrived. Reject rather than merely delaying that candidate.
        if (baselinePostStimSamples > 0)
            cancelBaselineCandidate();
    }

    if (hasStim)
    {
        baselinePostStimSamples = getBaselinePostStimSamples();
        if (baselineCandidateStarted)
            cancelBaselineCandidate();
    }
    else if (baselinePostStimSamples > 0)
    {
        baselinePostStimSamples--;
    }
    else if (baselineCandidatePending && baselineCandidateStarted &&
             ++baselineCandidateCleanSamples >= getBaselineConfirmationSamples())
    {
        for (let channel = 0; channel < channelCount; channel++)
        {
            if (!baselineCandidateValid[channel])
                continue;

            baselineTarget[channel] = baselineCandidate[channel];
            if (!baselineValid[channel])
            {
                baselineOffset[channel] = baselineTarget[channel];
                baselineValid[channel]  = 1;
            }
            else if (baselineOffset[channel] !== baselineTarget[channel])
            {
                baselineSmoothingActive = true;
            }
        }
        cancelBaselineCandidate();
    }

    smoothBaselineOffsets();
}

function batchHasStim(int16Array)
{
    for (let offset = 2; offset < int16Array.length; offset += 3)
        if (int16Array[offset] & FLAG_HAS_STIM)
            return true;
    return false;
}

// Packed renderer format. Rows are channels; columns are time samples. Values
// match RGBA16UI texture components: normalised min, max, flags, reserved. The
// WebGL 2D renderer uploads this directly; the 3D renderer reads it in-place.
// VALID describes the min/max components only. SPIKE and STIM remain useful
// when the waveform itself is outside the visible range.
export const PACKED_ANALYSIS_FLAG_VALID = 1 << 0;
export const PACKED_ANALYSIS_FLAG_SPIKE = 1 << 1;
export const PACKED_ANALYSIS_FLAG_STIM  = 1 << 2;
const PACKED_VALUES_PER_SAMPLE = 4;
// Covers a 320 ms catch-up batch at the normal 5 ms sample cadence without a
// growth allocation in the renderer-facing analysis path.
const PACKED_INITIAL_STRIDE = 64;
const packedAnalysisToRender = {
    packed: true,
    count: 0,
    stride: PACKED_INITIAL_STRIDE,
    data: new Uint16Array(
        channelCount * PACKED_INITIAL_STRIDE * PACKED_VALUES_PER_SAMPLE
    ),
    // OR of every sample's flags per channel for batch-level event checks.
    channelFlags: new Uint16Array(channelCount),
};

const REPLY_TIMEOUT_MS          = 10_000;

const WS_CONNECTION_LOST_MSG    = "Live connection lost. Refresh to restore controls, or restart device if issue persists.";

let ws;
let connectInterval     = initialConnectIntervalMs;
let scheduledReconnect;
let connectionAttempt   = 0;
let isConnecting        = false;
let listenersRegistered = false;

// Cached WebSocket URL, optionally discovered from the SDK simulator server.
let cachedWsUrl         = null;

let visibleAbsRaw;
let isDcOffsetCorrectionEnabled;
let isHideCrosstalkEnabled;

const pendingReplies = [];

const stimHideChunks                = 2;
let replaceWithMeanCount            = 0;

const shouldHideCrosstalk           = new Uint32Array(channelCount);
const shouldInjectStimFlag          = new Uint32Array(channelCount);

// Initialise from local storage
getVisibleAbsUv();
getDcOffsetCorrection();
getHideCrosstalk();

// Simulator playback timing. Device messages omit these fields, retaining the
// defaults and therefore the existing live-device behaviour.
let playbackSpeed   = 1.0;
let playbackPaused  = false;

export function getAnalysisMsPerResult()
{
    return playbackSpeed > 0 ? analysisMs / playbackSpeed : analysisMs;
}

export function getIsPlaybackPaused()
{
    return playbackPaused;
}

export function getUrlSearchParams()
{
    // Get URL parameters, supporting iframe embedding
    let searchParams;
    try {
        searchParams = window.parent?.location.search ?? window.location.search;

        // Merge with own search params to allow overrides
        const parentParams = new URLSearchParams(searchParams);
        const ownParams = new URLSearchParams(window.location.search);
        for (const [key, value] of ownParams.entries()) {
            parentParams.set(key, value);
        }
        searchParams = parentParams.toString() ? `?${parentParams.toString()}` : '';
    }
    catch (e) {
        // Cross-origin iframe, fall back to own location
        searchParams = window.location.search;
    }
    return new URLSearchParams(searchParams);
}

const urlParams = getUrlSearchParams();
const isJupyterMode = urlParams.get('jupyterMode') === '1';

function rejectPendingReplies(error)
{
    while (pendingReplies.length)
    {
        const pending = pendingReplies.shift();
        clearTimeout(pending.timeout);
        pending.reject(error);
    }
}

function sendAction(action, timeoutMessage)
{
    if (ws == null || ws.readyState !== WebSocket.OPEN)
        return Promise.reject(new Error(WS_CONNECTION_LOST_MSG));

    return new Promise((resolve, reject) =>
    {
        const pending = { resolve, reject, timeout: null };
        pending.timeout = setTimeout(() =>
        {
            const index = pendingReplies.indexOf(pending);
            if (index === -1)
                return;

            pendingReplies.splice(index, 1);
            reject(new Error(timeoutMessage));

            // Replies have no correlation ID. Once one times out, a late reply
            // could otherwise resolve a newer request, so invalidate this socket
            // and every queued action before reconnecting.
            rejectPendingReplies(new Error(WS_CONNECTION_LOST_MSG));
            disconnect();
        }, REPLY_TIMEOUT_MS);
        pendingReplies.push(pending);

        try
        {
            // Enqueue before sending: a local/simulated WebSocket may reply in
            // the same task, and the protocol returns uncorrelated FIFO replies.
            ws.send(JSON.stringify(action));
        }
        catch (error)
        {
            const index = pendingReplies.indexOf(pending);
            if (index !== -1)
                pendingReplies.splice(index, 1);
            clearTimeout(pending.timeout);
            reject(error);
        }
    });
}

export function stimulate(channel)
{
    return sendAction(
        {
            "action" : "stimulate",
            "channel": channel
        },
        "Stimulate action timed out"
    );
}

export function reset(force = false)
{
    return sendAction(
        {
            "action": "reset",
            "force" : force
        },
        "Reset action timed out"
    );
}

export function setVisibleAbsUv(uV)
{
    if (!isJupyterMode)
        localStorage.setItem('visibleRangeAbsUv', uV);
    visibleAbsRaw = uV / uvPerRawAdc;
}

export function getVisibleAbsUv()
{
    visibleAbsRaw = (parseFloat(localStorage.getItem('visibleRangeAbsUv')) || defaults.visibleAbsUv) / uvPerRawAdc
    return visibleAbsRaw * uvPerRawAdc;
}

export function setDcOffsetCorrection(enable)
{
    if (enable === isDcOffsetCorrectionEnabled)
        return;

    isDcOffsetCorrectionEnabled = enable;
    if (!isJupyterMode)
        localStorage.setItem('isDcOffsetCorrectionEnabled', enable ? 'true' : 'false');
}

export function getDcOffsetCorrection()
{
    const settingValue = localStorage.getItem('isDcOffsetCorrectionEnabled');

    if (settingValue === 'true')
        isDcOffsetCorrectionEnabled = true;
    else if (settingValue === 'false')
        isDcOffsetCorrectionEnabled = false;
    else
        // If not set, use the default
        isDcOffsetCorrectionEnabled = defaults.dcOffsetCorrection;

    return isDcOffsetCorrectionEnabled;
}

export function setHideCrosstalk(enable)
{
    if (enable === isHideCrosstalkEnabled)
        return;

    isHideCrosstalkEnabled = enable;
    localStorage.setItem('isHideCrosstalkEnabled', enable ? 'true' : 'false');
}

export function getHideCrosstalk()
{
    const settingValue = localStorage.getItem('isHideCrosstalkEnabled');

    if (settingValue === 'true')
        isHideCrosstalkEnabled = true;
    else if (settingValue === 'false')
        isHideCrosstalkEnabled = false;
    else
        // If not set, use the default
        isHideCrosstalkEnabled = defaults.hideCrosstalk;

    return isHideCrosstalkEnabled;
}

export function connect()
{
    console.log('connect: ' + document.visibilityState);

    if (document.visibilityState != 'visible')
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

    async function getWebSocketUrl()
    {
        if (cachedWsUrl)
            return cachedWsUrl;

        if (isSdkVisualiserHost)
        {
            try
            {
                const response = await fetch('/_/config');
                if (response.ok)
                {
                    const config = await response.json();
                    if (config.overview_url)
                    {
                        cachedWsUrl = config.overview_url;
                        console.log('Using WebSocket URL from /_/config:', cachedWsUrl);
                        return cachedWsUrl;
                    }
                    if (config.websocket_url)
                    {
                        cachedWsUrl = config.websocket_url + '/_/ws/overview';
                        console.log('Using WebSocket URL from /_/config:', cachedWsUrl);
                        return cachedWsUrl;
                    }
                }
            }
            catch (e)
            {
                console.log('Failed to fetch /_/config, using default URL:', e.message);
            }
        }

        const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
        cachedWsUrl = `${protocol}://${location.host}/_/ws/overview`;
        console.log('Using default WebSocket URL:', cachedWsUrl);
        return cachedWsUrl;
    }

    getWebSocketUrl().then(wsUrl =>
    {
        if (!isConnecting || thisConnectionAttempt != connectionAttempt)
            return;

        ws = new WebSocket(wsUrl);

        // We want ArrayBuffer objects when receiving binary messages
        ws.binaryType = 'arraybuffer';

    ws.onopen =
        function(event)
        {
            console.log('Connected to WebSocket server');

            isConnecting = false;

            clearTimeout(scheduledReconnect);
            scheduledReconnect = undefined;

            // Reset the reconnection interval
            connectInterval = initialConnectIntervalMs;
        };

    ws.onmessage =
        function(event)
        {
            if (event.data instanceof ArrayBuffer)
            {
                const int16Array = new Int16Array(event.data);
                const sampleCount = Math.floor(int16Array.length / valuesPerAnalysisSample);

                // Status precedes its binary acquisition batch. If this packet
                // can complete the candidate's clean window, reject it up front
                // when a later sample in the same packet contains stimulation.
                // Otherwise early samples could promote a mean contaminated by
                // that later event before preprocessAnalysis() reaches it.
                if (baselineCandidatePending)
                {
                    const firstQueuedSequence  = nextReceivedSampleSequence - analysis.length;
                    const queuedAfterCandidate = Math.max(
                        0,
                        nextReceivedSampleSequence - Math.max(firstQueuedSequence, baselineCandidateStartSequence)
                    );
                    const cleanBeforePacket   = baselineCandidateCleanSamples + queuedAfterCandidate;
                    const confirmationSamples = getBaselineConfirmationSamples();
                    const couldCommitInPacket = cleanBeforePacket < confirmationSamples &&
                        cleanBeforePacket + sampleCount >= confirmationSamples;

                    if (couldCommitInPacket && batchHasStim(int16Array))
                        cancelBaselineCandidate();
                }

                // We receive more than one analysis result at a time,
                // and split them here.
                for (let i = 0; i < int16Array.length; i += valuesPerAnalysisSample)
                {
                    analysis.push(acquireAnalysisSample(int16Array, i));
                    nextReceivedSampleSequence++;

                    if (analysis.length > maxBufferSizeMs / analysisMs)
                        releaseAnalysisSample(analysis.shift());
                }

                if (buffering && analysis.length * analysisMs >= targetBufferSizeMs)
                {
                    console.log(`Buffering complete, ${analysis.length * analysisMs} ms, targetBufferSizeMs: ${targetBufferSizeMs}`);
                    buffering = false;
                }
            }
            else
            {
                // console.log('Received text message: ' + event.data);

                const message = JSON.parse(event.data);

                if (message.status == 'reset')
                {
                    if (message.analysisMs)
                        analysisMs = message.analysisMs;

                    if (message.playback_speed > 0)
                        playbackSpeed = message.playback_speed;

                    playbackPaused = !!message.is_paused;

                    nextReceivedSampleSequence = 0;
                    resetBaselineTracking(message.channel_mean);

                    shouldHideCrosstalk.fill(0);
                    shouldInjectStimFlag.fill(0);
                    replaceWithMeanCount = 0;

                    recycleAnalysisBuffer();
                    buffering = true;
                }
                else if (message.status == 'status')
                {
                    //
                    // The server periodically updates the rolling channel mean and stddev.
                    //

                    if (message.playback_speed > 0)
                        playbackSpeed = message.playback_speed;

                    playbackPaused = !!message.is_paused;

                    stageBaselineStatistics(message.channel_mean, message.channel_stddev);
                }
                else if (message.status == 'reply' && pendingReplies.length)
                {
                    const pending = pendingReplies.shift();
                    clearTimeout(pending.timeout);
                    pending.resolve(message);
                }
            }
        };

    ws.onclose =
        function()
        {
            console.log('WebSocket connection closed');
            isConnecting = false;
            disconnect();

            recycleAnalysisBuffer();
            buffering = true;

            if (document.visibilityState == 'visible')
                scheduleReconnect();
        };

    ws.onerror =
        function(error)
        {
            console.log('WebSocket error');
            isConnecting = false;
            disconnect();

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

    // Setup visibility change handling
    if (!listenersRegistered)
    {
        window.addEventListener('visibilitychange', considerVisibility);
        window.addEventListener('pageshow', considerVisibility);
        listenersRegistered = true;
    }
}

function disconnect(removeListeners = false)
{
    connectionAttempt++;
    isConnecting = false;
    rejectPendingReplies(new Error(WS_CONNECTION_LOST_MSG));

    if (ws)
    {
        ws.close();
        ws = undefined;
    }

    clearTimeout(scheduledReconnect);
    scheduledReconnect = undefined;

    if (!removeListeners)
        return;

    if (listenersRegistered)
    {
        window.removeEventListener('visibilitychange', considerVisibility);
        window.removeEventListener('pageshow', considerVisibility);
        listenersRegistered = false;
    }
}

window.addEventListener('beforeunload', () => disconnect(true));

function considerVisibility()
{
    if (document.visibilityState == 'visible')
    {
        // Reset the reconnection interval and connect
        connectInterval = initialConnectIntervalMs;
        connect();
    }
    else
        disconnect();
}

let buffering = true;

export function isBuffering()
{
    return buffering;
}

export function getBufferSize()
{
    return analysis.length;
}

// Discard any buffered analysis results without rendering them. Used when the
// 2D view resumes (e.g. after switching back from 3D): the buffer fills while
// the 2D loop is stopped, and replaying that backlog in one frame would flash
// every previously-active channel.
export function flushAnalysisBuffer()
{
    recycleAnalysisBuffer();
}

export function getAnalysisToRender(maxEntries)
{
    if (!maxEntries)
        return [];

    if (playbackPaused)
        return [];

    const analysisToRender = Math.min(maxEntries, analysis.length);

    if (analysisToRender < maxEntries)
        buffering = true;

    const firstSampleSequence = nextReceivedSampleSequence - analysis.length;
    return processAnalysisToRender(
        analysis.splice(0, analysisToRender),
        firstSampleSequence
    );
}

function ensurePackedAnalysisCapacity(count)
{
    if (packedAnalysisToRender.stride >= count)
        return;

    let stride = Math.max(8, packedAnalysisToRender.stride);
    while (stride < count)
        stride *= 2;

    packedAnalysisToRender.stride = stride;
    packedAnalysisToRender.data = new Uint16Array(
        channelCount * stride * PACKED_VALUES_PER_SAMPLE
    );
}

// Allocation-free renderer path. Reuses one channel-major typed buffer instead
// of allocating 64 objects per 5ms sample. Caller must consume synchronously.
export function getPackedAnalysisToRender(maxEntries)
{
    const count = !playbackPaused && maxEntries
        ? Math.min(maxEntries, analysis.length)
        : 0;
    packedAnalysisToRender.count = count;
    packedAnalysisToRender.channelFlags.fill(0);

    if (!playbackPaused && maxEntries && count < maxEntries)
        buffering = true;

    if (!count)
        return packedAnalysisToRender;

    ensurePackedAnalysisCapacity(count);

    const data                = packedAnalysisToRender.data;
    const stride              = packedAnalysisToRender.stride;
    const visibleMin          = 0 - visibleAbsRaw;
    const visibleMax          = visibleAbsRaw;
    const visibleRange        = visibleMax - visibleMin;
    const firstSampleSequence = nextReceivedSampleSequence - analysis.length;

    for (let sample = 0; sample < count; sample++)
    {
        const int16Array = analysis[sample];
        preprocessAnalysis(int16Array, firstSampleSequence + sample);

        for (let channel = 0; channel < channelCount; channel++)
        {
            const rawOffset = channel * 3;
            const min       = int16Array[rawOffset + 0];
            const max       = int16Array[rawOffset + 1];
            const rawFlags  = int16Array[rawOffset + 2];
            const hasSpike  = !!(rawFlags & FLAG_HAS_SPIKE);
            let hasStim     = !!(rawFlags & FLAG_HAS_STIM);

            if (hasStim)
                shouldInjectStimFlag[channel] = 0;
            else if (shouldInjectStimFlag[channel])
            {
                shouldInjectStimFlag[channel]--;
                hasStim = true;
            }

            const visible = !(max < visibleMin || min > visibleMax);
            let flags     = 0;
            let valueMin  = 0;
            let valueMax  = 0;

            if (visible)  flags |= PACKED_ANALYSIS_FLAG_VALID;
            if (hasSpike) flags |= PACKED_ANALYSIS_FLAG_SPIKE;
            if (hasStim)  flags |= PACKED_ANALYSIS_FLAG_STIM;

            if (visible)
            {
                const clampedMin = Math.min(visibleMax, Math.max(visibleMin, min));
                const clampedMax = Math.min(visibleMax, Math.max(visibleMin, max));
                valueMin = Math.round((clampedMin - visibleMin) / visibleRange * 65535);
                valueMax = Math.round((clampedMax - visibleMin) / visibleRange * 65535);
            }

            const packedOffset =
                ((channel * stride) + sample) * PACKED_VALUES_PER_SAMPLE;
            data[packedOffset + 0] = valueMin;
            data[packedOffset + 1] = valueMax;
            data[packedOffset + 2] = flags;
            data[packedOffset + 3] = 0;
            packedAnalysisToRender.channelFlags[channel] |= flags;
        }
    }

    // Remove consumed references without allocating splice's returned array,
    // and recycle their storage for the next WebSocket packet.
    for (let sample = 0; sample < count; sample++)
        releaseAnalysisSample(analysis[sample]);
    analysis.copyWithin(0, count);
    analysis.length -= count;
    return packedAnalysisToRender;
}

function preprocessAnalysis(int16Array, sampleSequence)
{
    //
    // First we need to know if ANY channel is stimming,
    // as all* non-stimming channels will be replaced with the rolling mean.
    //
    // * except any that have stimmed during the period that we're replacing with mean ...
    //

    let anyStim = false;
    for (let channel = 0; channel < channelCount; channel++)
        if (int16Array[channel * 3 + 2] & FLAG_HAS_STIM)
        {
            anyStim = true;
            break;
        }

    updateBaselineForSample(anyStim, sampleSequence);

    if (isHideCrosstalkEnabled && anyStim && stimHideChunks)
    {
        // We'll be replacing the min/max data with the previous clean sample.
        replaceWithMeanCount = stimHideChunks;
        shouldHideCrosstalk.fill(1);
    }

    for (let channel = 0; channel < channelCount; channel++)
    {
        let     min       = int16Array[channel * 3 + 0];
        let     max       = int16Array[channel * 3 + 1];
        const   flags     = int16Array[channel * 3 + 2];
        let     hasStim   = flags & FLAG_HAS_STIM;

        // Except any stimming channel from having its min/max replaced
        // This has been commented out to allow crosstalk hiding on stim channels too for cleaner display.
        // if (hasStim)
        //     shouldHideCrosstalk[channel] = 0;

        //
        // If we should, replace measured values with the rolling mean.
        //

        if (shouldHideCrosstalk[channel])
        {
            // Re-use previous non-stim min/max values
            min = previousChannelMin[channel];
            max = previousChannelMax[channel];
        }
        else
        {
            if (!hasStim)
            {
                // Remember the previous min/max for this channel
                previousChannelMin[channel] = min;
                previousChannelMax[channel] = max;
            }
        }

        if (isDcOffsetCorrectionEnabled)
        {
            //
            // Apply DC offset correction
            //

            min -= baselineOffset[channel];
            max -= baselineOffset[channel];
        }

        int16Array[channel * 3 + 0] = min;
        int16Array[channel * 3 + 1] = max;
    }

    if (replaceWithMeanCount)
        if (--replaceWithMeanCount == 0)
            shouldHideCrosstalk.fill(0);
}

function processAnalysisToRender(analysisToRender, firstSampleSequence)
{
    //
    // Apply DC offset correction, if enabled
    // Apply normalisation, if enabled
    // Scale the data to range 0.0 to 1.0, ready for easy scaled rendering.
    //

    for (let i = 0; i < analysisToRender.length; i++)
    {
        const int16Array        = analysisToRender[i];
        const processedResult   = [];

        // Might as well reuse the same array
        analysisToRender[i]     = processedResult;

        // Update rolling averages, apply stateful adjustments, etc.
        preprocessAnalysis(int16Array, firstSampleSequence + i);

        for (let channel = 0; channel < channelCount; channel++)
        {
            const visibleMin    = 0 - visibleAbsRaw;
            const visibleMax    = visibleAbsRaw;
            const visibleRange  = visibleMax - visibleMin;

            const min           = int16Array[channel * 3 + 0];
            const max           = int16Array[channel * 3 + 1];
            const flags         = int16Array[channel * 3 + 2];

            // Ignore spikes on unconnected ADC channels
            const hasSpike      = !!(flags & FLAG_HAS_SPIKE);
            let hasStim         = !!(flags & FLAG_HAS_STIM);

            // shouldInjectStimFlag is used to retain the "hasStim" flag for the set number of updates.
            // Currently set to 0 so only the update that actually had the stim pulse has the flag.
            if (hasStim)
                shouldInjectStimFlag[channel] = 0; // Previously 2;
            else if (shouldInjectStimFlag[channel])
            {
                shouldInjectStimFlag[channel]--;
                hasStim = true;
            }

            // Is this data visible at all with this range?
            if (max < visibleMin || min > visibleMax)
            {
                processedResult.push(
                    {
                        outOfRange: true,
                        hasSpike:   hasSpike,
                        hasStim:    hasStim
                    });
                continue;
            }

            // Clamp to visible range
            const clampedMin    = Math.min(visibleMax, Math.max(visibleMin, min));
            const clampedMax    = Math.min(visibleMax, Math.max(visibleMin, max));

            // Shift into 0 <--> visibleRange - 1
            const shiftedMin    = clampedMin - visibleMin;
            const shiftedMax    = clampedMax - visibleMin;

            // Scale into floating point 0.0 <-> 1.0
            const scaledMin     = shiftedMin / visibleRange;
            const scaledMax     = shiftedMax / visibleRange;

            processedResult.push(
                {
                    min:        scaledMin,
                    max:        scaledMax,
                    hasSpike:   hasSpike,
                    hasStim:    hasStim
                });
        }

        releaseAnalysisSample(int16Array);
    }

    return analysisToRender;
}
