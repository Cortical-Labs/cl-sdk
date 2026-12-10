/*
 * Fast 2D activity path. This owns one WebGL2 context and one canvas covering
 * the complete 8x8 grid; it does not replace the 64 DOM tile wrappers or their
 * hidden Canvas2D fallback canvases.
 *
 * Texture rows are channels and texture columns are circular time history.
 * Each frame transfers one/two rectangular batches, then advances writeIndex.
 * One instanced draw renders 64 quads from that ring. No bitmap shifts, per-tile
 * draw calls, or per-tile uniform calls remain in JavaScript hot path.
 *
 * A matching CPU texture mirror is retained for WebGL context restoration.
 * While a context is lost, main.mjs exposes and updates the Canvas2D fallback.
 */

/*
 * Four static vertices form unit quad. Per-instance attributes position each
 * tile in atlas and carry logical display state. Attribute 0 stays enabled,
 * avoiding desktop-OpenGL emulation on macOS.
 */
const VERTEX_SHADER_SOURCE = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec2 aPosition;
layout(location = 1) in vec4 aViewport;
layout(location = 2) in vec4 aDisplay;
layout(location = 3) in vec4 aTile;
layout(location = 4) in float aFlashStart;

uniform vec2 uAtlasSize;
uniform int uTextureWidth;

out vec2 vLocalPixel;
flat out vec2 vViewportSize;
flat out vec2 vDisplaySize;
flat out float vCornerRadius;
flat out float vHistoryPixelWidth;
flat out float vSpikeMarkerHeightPixels;
flat out float vFocusAlpha;
flat out float vFlashStart;
flat out int vHistoryLength;
flat out int vChannel;

void main()
{
    vec2 atlasPixel = aViewport.xy + aPosition * aViewport.zw;
    vec2 clipPosition = atlasPixel / uAtlasSize * 2.0 - 1.0;
    vec2 safeViewportSize = max(aViewport.zw, vec2(1.0));
    vec2 safeDisplaySize = max(aDisplay.xy, vec2(1.0));
    float historyLength = min(
        max(1.0, floor(aTile.x + 0.5)),
        float(max(uTextureWidth, 1))
    );
    gl_Position = vec4(clipPosition, 0.0, 1.0);

    vLocalPixel               = aPosition * aViewport.zw;
    vViewportSize             = aViewport.zw;
    vDisplaySize              = aDisplay.xy;
    vCornerRadius             = aDisplay.z;
    vHistoryPixelWidth        = safeViewportSize.x / historyLength;
    vSpikeMarkerHeightPixels  =
        aDisplay.w * safeViewportSize.y / safeDisplaySize.y;
    vHistoryLength            = int(historyLength);
    vChannel                  = int(aTile.y + 0.5);
    vFocusAlpha               = aTile.z;
    vFlashStart               = aFlashStart;
}
`;

const UNIT_QUAD = new Float32Array([
    0, 0,
    1, 0,
    0, 1,
    1, 1,
]);

/*
 * Runs once per physical tile pixel. Vertex shader supplies instance-local
 * coordinates/state; fragment shader fetches circular history and colours it.
 *
 * Visual precedence is: background/flash -> trace or stim -> spike marker.
 */
const FRAGMENT_SHADER_SOURCE = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

// Circular history. Texture X is time; texture Y is the channel number.
uniform highp usampler2D uHistory;
uniform int uTextureWidth;
uniform int uWriteIndex;
uniform int uSampleCount;
uniform vec4 uBackgroundColour;
uniform vec4 uTraceColour;
uniform vec4 uSpikeColour;
uniform vec4 uStimColour;
uniform vec4 uFlashColour;
uniform float uTime;
uniform float uFlashDuration;

in vec2 vLocalPixel;
flat in vec2 vViewportSize;
flat in vec2 vDisplaySize;
flat in float vCornerRadius;
flat in float vHistoryPixelWidth;
flat in float vSpikeMarkerHeightPixels;
flat in float vFocusAlpha;
flat in float vFlashStart;
flat in int vHistoryLength;
flat in int vChannel;

out vec4 outputColour;

bool outsideRoundedCorner()
{
    // The WebGL canvas sits below transparent DOM tiles, so the shader must cut
    // transparent corners matching their CSS border radius.
    float radius = min(vCornerRadius, min(vDisplaySize.x, vDisplaySize.y) * 0.5);
    if (radius <= 0.0)
        return false;

    vec2 point = vLocalPixel * vDisplaySize / vViewportSize;
    vec2 edgeDistance = min(point, vDisplaySize - point);
    if (edgeDistance.x >= radius || edgeDistance.y >= radius)
        return false;

    vec2 cornerDistance = vec2(radius) - edgeDistance;
    return dot(cornerDistance, cornerDistance) > radius * radius;
}

int textureXForHistoryColumn(int historyColumn, int blankColumns, int available)
{
    int textureX = uWriteIndex - available + historyColumn - blankColumns;
    // Valid columns put textureX in [-uTextureWidth, uTextureWidth), so one
    // correction is sufficient. Avoid integer modulo in every fragment because
    // it is disproportionately expensive on some ANGLE/desktop-GL backends.
    if (textureX < 0)
        textureX += uTextureWidth;
    return textureX;
}

uint flagsAtHistoryColumn(
    int historyColumn,
    int historyLength,
    int blankColumns,
    int available
)
{
    if (historyColumn < blankColumns || historyColumn >= historyLength)
        return 0u;

    int textureX = textureXForHistoryColumn(
        historyColumn,
        blankColumns,
        available
    );
    return texelFetch(uHistory, ivec2(textureX, vChannel), 0).b;
}

float spikeTriangleCoverage(
    vec2 point,
    float anchorX,
    float markerHeight,
    float markerWidth,
    float inverseDiagonalLength
)
{
    // Positive values are inside each of the triangle's three half-planes.
    // Their minimum is an edge-distance approximation in physical pixels:
    // negative outside, positive inside, zero exactly on the boundary.
    float diagonalInside = (
        markerHeight * (point.x - anchorX + markerWidth) -
        markerWidth * point.y
    ) * inverseDiagonalLength;
    float rightInside = anchorX - point.x;
    float bottomInside = point.y;
    float insideDistance = min(
        rightInside,
        min(bottomInside, diagonalInside)
    );

    // Keep a solid fill and add a one-physical-pixel antialiased outline. Using
    // the same colour makes the marker subtly larger without changing its style.
    float fillCoverage = smoothstep(-0.45, 0.2, insideDistance);
    float outlineCoverage = 1.0 - smoothstep(
        0.2,
        1.1,
        abs(insideDistance)
    );
    return max(fillCoverage, outlineCoverage);
}

void main()
{
    if (outsideRoundedCorner())
    {
        outputColour = vec4(0.0);
        return;
    }

    // Start opaque inside the tile. Spike flash temporarily mixes its entire
    // background towards the flash colour and fades back over time. The decay is
    // derived here from a per-tile start time and a single time uniform, so the
    // hot path uploads one float per frame instead of a 64-float amount array.
    float vFlashAmount = clamp(
        1.0 - (uTime - vFlashStart) / uFlashDuration,
        0.0,
        1.0
    );
    vec4 colour = mix(uBackgroundColour, uFlashColour, vFlashAmount);

    // Map this physical X pixel to a logical history column. sampleCount may be
    // smaller than historyLength during startup, leaving blank columns at left.
    int historyLength = min(vHistoryLength, uTextureWidth);
    int available = min(uSampleCount, historyLength);
    int historyX = min(
        historyLength - 1,
        int(floor(vLocalPixel.x * float(historyLength) / vViewportSize.x))
    );
    int blankColumns = historyLength - available;

    // uWriteIndex points to the next column to overwrite. Subtract available
    // to locate the oldest visible sample, then wrap into texture storage.
    // Blank startup columns still run through the marker code below because a
    // triangle anchored in the first real sample extends two columns left.
    uvec4 sampleData = uvec4(0u);
    if (historyX >= blankColumns)
    {
        int textureX = textureXForHistoryColumn(
            historyX,
            blankColumns,
            available
        );
        sampleData = texelFetch(uHistory, ivec2(textureX, vChannel), 0);
    }

    // RGBA16UI texel layout:
    //   R = normalised minimum, G = normalised maximum,
    //   B = valid/spike/stim bit flags, A = reserved.
    // texelFetch performs an exact integer lookup with no filtering.
    uint flags = sampleData.b;
    bool valid = (flags & 1u) != 0u;
    bool spike = (flags & 2u) != 0u;
    bool stim  = (flags & 4u) != 0u;

    if (stim)
    {
        // Stimulation artefacts intentionally occupy the complete tile height.
        colour = uStimColour;
    }
    else if (valid)
    {
        // Convert WebGL's bottom-up physical coordinate to Canvas2D's top-down
        // logical row only when waveform data will use it.
        float logicalY = floor(
            (vViewportSize.y - vLocalPixel.y) *
            vDisplaySize.y / vViewportSize.y
        );
        logicalY = clamp(logicalY, 0.0, vDisplaySize.y - 1.0);

        float valueMin = float(sampleData.r) / 65535.0;
        float valueMax = float(sampleData.g) / 65535.0;
        // These calculations mirror getRenderedRangeHeight/Y() in main.mjs:
        // quantise range thickness, anchor zero to an integer row, then clamp.
        float rangeHeight = clamp(
            ceil((valueMax - valueMin) * vDisplaySize.y),
            1.0,
            vDisplaySize.y
        );
        float zeroY = floor((vDisplaySize.y - 1.0) * 0.5);
        float rangeCentre = (valueMin + valueMax) * 0.5;
        float centreY = zeroY + floor((0.5 - rangeCentre) * vDisplaySize.y + 0.5);
        float rangeY = centreY - floor((rangeHeight - 1.0) * 0.5);
        rangeY = clamp(rangeY, 0.0, vDisplaySize.y - rangeHeight);

        if (logicalY >= rangeY && logicalY < rangeY + rangeHeight)
        {
            // Blend explicitly with the background because framebuffer blending
            // is disabled. This implements focus opacity while remaining opaque.
            colour = mix(colour, uTraceColour, uTraceColour.a * vFocusAlpha);
        }
    }

    // Draw a filled version of Canvas2D's spike triangle. Geometry is evaluated in
    // physical framebuffer pixels so HiDPI changes resolution, not stroke shape.
    bool inSpikeMarkerBand =
        vLocalPixel.y < vSpikeMarkerHeightPixels + 1.0;
    float spikeCoverage = 0.0;
    if (inSpikeMarkerBand)
    {
        float markerWidth = 2.0 * vHistoryPixelWidth;
        float inverseDiagonalLength = inversesqrt(max(
            vSpikeMarkerHeightPixels * vSpikeMarkerHeightPixels +
            markerWidth * markerWidth,
            0.0001
        ));
        // Extra history fetches are needed only in the few bottom marker rows.
        bool spikeRight1 = (
            flagsAtHistoryColumn(
                historyX + 1,
                historyLength,
                blankColumns,
                available
            ) & 2u
        ) != 0u;
        bool spikeRight2 = (
            flagsAtHistoryColumn(
                historyX + 2,
                historyLength,
                blankColumns,
                available
            ) & 2u
        ) != 0u;

        if (spike)
            spikeCoverage = max(
                spikeCoverage,
                spikeTriangleCoverage(
                    vLocalPixel,
                    (float(historyX) + 0.5) * vHistoryPixelWidth,
                    vSpikeMarkerHeightPixels,
                    markerWidth,
                    inverseDiagonalLength
                )
            );
        if (spikeRight1)
            spikeCoverage = max(
                spikeCoverage,
                spikeTriangleCoverage(
                    vLocalPixel,
                    (float(historyX + 1) + 0.5) * vHistoryPixelWidth,
                    vSpikeMarkerHeightPixels,
                    markerWidth,
                    inverseDiagonalLength
                )
            );
        if (spikeRight2)
            spikeCoverage = max(
                spikeCoverage,
                spikeTriangleCoverage(
                    vLocalPixel,
                    (float(historyX + 2) + 0.5) * vHistoryPixelWidth,
                    vSpikeMarkerHeightPixels,
                    markerWidth,
                    inverseDiagonalLength
                )
            );
    }

    if (spikeCoverage > 0.0)
        colour = mix(colour, uSpikeColour, uSpikeColour.a * spikeCoverage);

    outputColour = colour;
}
`;

const userAgent = navigator.userAgent || '';
const IS_MACOS_SAFARI =
    navigator.vendor?.includes('Apple') &&
    userAgent.includes('Macintosh') &&
    !userAgent.includes('Mobile') &&
    /safari/i.test(userAgent) &&
    !/chrome|chromium|crios|android|fxios/i.test(userAgent);

const CONTEXT_OPTIONS = {
    // Transparent atlas pixels expose grid gaps/rounded corners. Multisampling,
    // depth, and stencil are unnecessary for axis-aligned 2D integer data.
    alpha: true,
    antialias: false,
    depth: false,
    stencil: false,
    // No framebuffer readback is required, so retaining presented frames would
    // only add memory/bandwidth cost.
    preserveDrawingBuffer: false,
    // Default avoids cross-GPU compositor copies on Windows/Linux. WebKit uses
    // the integrated GPU by default on dual-GPU Macs, where this full-DPR atlas
    // performed more smoothly with the original high-performance preference.
    powerPreference: IS_MACOS_SAFARI ? 'high-performance' : 'default',
    // A software WebGL implementation can be slower than the retained 2D path.
    // Let the browser reject major caveats so creation falls back automatically.
    failIfMajorPerformanceCaveat: true,
    desynchronized: false,
};

const FLAG_VALID               = 1;
const FLAG_SPIKE               = 2;
const FLAG_STIM                = 4;
const VALUES_PER_TEXEL         = 4;
const FLASH_DURATION_MS        = 200;
// Sentinel start time meaning "no active flash"; large-negative so the shader's
// decay clamps to zero. Kept finite so it survives the float32 upload unchanged.
const FLASH_NONE               = -1e9;
// Rebase the flash time origin before uTime grows large enough to lose float32
// precision in the shader's (uTime - flashStart) subtraction.
const FLASH_REBASE_MS          = 1e6;
const INSTANCE_FLOATS          = 12;
const INSTANCE_STRIDE_BYTES    = INSTANCE_FLOATS * Float32Array.BYTES_PER_ELEMENT;
// Covers a 320 ms catch-up batch at the normal 5 ms sample cadence, keeping
// Safari's occasional delayed frame out of the allocation path.
const SAFARI_PREWARMED_UPLOAD_WIDTH = 64;
// Match the default 3D visualiser's 8 planes * 192 samples. Keeping more than
// the visible tile width does not change the displayed time span, but makes the
// circular texture wrap, and its second texSubImage2D upload, far less frequent.
const MIN_HISTORY_TEXTURE_WIDTH    = 8 * 192;
const DEBUG_FPS_HISTORY_LENGTH     = 512;
const DEBUG_FPS_EMA_ALPHA          = 0.05;
const DEBUG_FPS_STATS_INTERVAL_MS  = 500;

// CPU and GPU use the same RGBA16UI layout: min, max, flags, reserved.
// Sixteen-bit values are sufficient for the displayed pixel heights and halve
// transfer/storage versus 32-bit values while retaining exact integer flags.

function compileShader(gl, type, source)
{
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);

    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
    {
        const message = gl.getShaderInfoLog(shader);
        gl.deleteShader(shader);
        throw new Error(`2D WebGL shader compilation failed: ${message}`);
    }

    return shader;
}

function createProgram(gl)
{
    const vertexShader   = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SOURCE);
    const fragmentShader = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SOURCE);
    const program        = gl.createProgram();

    gl.attachShader(program, vertexShader);
    gl.attachShader(program, fragmentShader);
    gl.linkProgram(program);
    gl.deleteShader(vertexShader);
    gl.deleteShader(fragmentShader);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    {
        const message = gl.getProgramInfoLog(program);
        gl.deleteProgram(program);
        throw new Error(`2D WebGL program link failed: ${message}`);
    }

    return program;
}

function clampUnit(value)
{
    return Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0));
}

function calculateOnePercentLowFps(fpsHistory)
{
    if (fpsHistory.length === 0)
        return 0;

    const slowestFps = fpsHistory.slice().sort((a, b) => a - b);
    const sampleCount = Math.max(1, Math.ceil(slowestFps.length * 0.01));
    let totalFrameTimeMs = 0;
    for (let index = 0; index < sampleCount; index++)
        totalFrameTimeMs += 1000 / slowestFps[index];

    return 1000 / (totalFrameTimeMs / sampleCount);
}

class ActivityWebGLRenderer
{
    constructor(grid, canvas, gl, channelCount, debugMode, onAvailabilityChange)
    {
        this.grid                   = grid;
        this.canvas                 = canvas;
        this.gl                     = gl;
        this.channelCount           = channelCount;
        this.debugMode              = debugMode;
        this.onAvailabilityChange   = onAvailabilityChange;
        this.contextLost            = false;
        this.textureWidth           = 0;
        this.writeIndex             = 0;
        this.sampleCount            = 0;
        // Two history textures are ping-ponged so a texSubImage2D upload never
        // targets the texture the previous frame sampled. On Metal/ANGLE (macOS
        // Safari) writing a texture the GPU is still reading inserts a
        // synchronisation stall; alternating removes that write-after-read hazard.
        this.textures               = [null, null];
        this.currentTexture         = 0;
        // Monotonic count of appended columns plus how many each texture has
        // uploaded. The difference is replayed from the CPU mirror when a texture
        // becomes current, so both stay correct even though each lags a frame.
        this.totalAppended          = 0;
        this.textureSyncedTotal     = [0, 0];
        this.rects                  = [];
        this.instanceData           = new Float32Array(channelCount * INSTANCE_FLOATS);
        this.focusMask              = null;
        // Per-tile flash start times (relative to flashTimeBase) uploaded to
        // attribute 4. The shader fades these using uTime, so the hot path never
        // recomputes and uploads a 64-float amount array during a flash decay.
        this.flashStartData         = new Float32Array(channelCount).fill(FLASH_NONE);
        this.channelToRect          = new Int32Array(channelCount).fill(-1);
        this.flashTimeBase          = 0;
        this.latestFlashStart       = FLASH_NONE;
        this.flashDirty             = false;
        // A WebGL framebuffer retains its last pixels. After the final non-zero
        // flash frame, one more render is required to paint the normal background.
        this.flashNeedsClearFrame   = false;
        this.staticUniformsDirty    = true;
        this.debugCanvas            = null;
        this.debugContext           = null;
        this.debugPixelRatio        = 1;
        this.debugLastTimestamp     = undefined;
        this.debugFpsHistory         = [];
        this.debugFpsAverageHistory  = [];
        this.debugFpsOnePercentLow   = 0;
        this.debugLastStatsTimestamp = undefined;
        this.colours = {
            background: new Float32Array([0, 0, 0, 1]),
            trace:      new Float32Array([1, 1, 1, 1]),
            spike:      new Float32Array([0, 1, 0, 1]),
            stim:       new Float32Array([0, 1, 1, 1]),
            flash:      new Float32Array([0.25, 0.25, 0.25, 1]),
        };

        this._initialiseGl();
        if (this.debugMode)
            this._createDebugFpsOverlay();
        this._registerContextEvents();
    }

    get active()
    {
        return !this.contextLost && !!this.gl && !!this.program;
    }

    _createDebugFpsOverlay()
    {
        const canvas = document.createElement('canvas');
        const context = canvas.getContext('2d');
        if (!context)
            return;

        canvas.className = 'mea-2d-debug-canvas';
        canvas.setAttribute('aria-hidden', 'true');
        this.grid.appendChild(canvas);
        this.debugCanvas  = canvas;
        this.debugContext = context;
    }

    _registerContextEvents()
    {
        // Context loss can happen after startup (GPU reset, memory pressure,
        // browser policy). Prevent the default permanent loss, hide this atlas,
        // and let main.mjs reveal its already-created Canvas2D tile layer.
        this.canvas.addEventListener('webglcontextlost', (event) =>
        {
            event.preventDefault();
            this.contextLost = true;
            this.canvas.hidden = true;
            this.resetDebugFpsTimestamp();
            if (this.onAvailabilityChange)
                this.onAvailabilityChange(false);
        });

        this.canvas.addEventListener('webglcontextrestored', () =>
        {
            try
            {
                // All WebGL objects died with the old context. Recompile them,
                // upload the CPU ring in one operation, and resume the atlas.
                this.gl = this.canvas.getContext('webgl2', CONTEXT_OPTIONS);
                this.contextLost = false;
                this._initialiseGl();
                this.render(performance.now());
                this.canvas.hidden = false;
                this.resetDebugFpsTimestamp();
                if (this.onAvailabilityChange)
                    this.onAvailabilityChange(true);
            }
            catch (error)
            {
                console.error(error);
                this.contextLost = true;
                this.canvas.hidden = true;
                if (this.onAvailabilityChange)
                    this.onAvailabilityChange(false);
            }
        });
    }

    _initialiseGl()
    {
        // Everything created here belongs to the current WebGL context, so this
        // same routine is used both at startup and after context restoration.
        const gl = this.gl;
        // Every flat value is identical at all four vertices of an instance.
        // Let Apple GPUs use the first-vertex convention instead of emulating
        // OpenGL's default provoking vertex when WebKit exposes the extension.
        const provokingVertex = gl.getExtension('WEBGL_provoking_vertex');
        if (provokingVertex)
            provokingVertex.provokingVertexWEBGL(
                provokingVertex.FIRST_VERTEX_CONVENTION_WEBGL
            );
        this.program = createProgram(gl);
        // Unit quad at location 0; locations 1-3 advance once per tile instance.
        this.vao = gl.createVertexArray();
        gl.bindVertexArray(this.vao);
        this.vertexBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vertexBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, UNIT_QUAD, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

        this.instanceBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, this.instanceData, gl.DYNAMIC_DRAW);
        for (let location = 1; location <= 3; location++)
        {
            gl.enableVertexAttribArray(location);
            gl.vertexAttribPointer(
                location,
                4,
                gl.FLOAT,
                false,
                INSTANCE_STRIDE_BYTES,
                (location - 1) * 4 * Float32Array.BYTES_PER_ELEMENT
            );
            gl.vertexAttribDivisor(location, 1);
        }

        // Dedicated per-tile flash-start buffer (attribute 4). Separate from the
        // interleaved instance buffer so a new spike updates only these 64 floats
        // — and only on frames where a spike actually starts — rather than
        // re-uploading the whole instance buffer or a per-frame uniform array.
        this.flashBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.flashBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, this.flashStartData, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(4);
        gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(4, 1);

        this.uniforms = {};
        for (const name of [
            'uHistory',
            'uTextureWidth',
            'uWriteIndex',
            'uSampleCount',
            'uAtlasSize',
            'uBackgroundColour',
            'uTraceColour',
            'uSpikeColour',
            'uStimColour',
            'uFlashColour',
            'uTime',
            'uFlashDuration',
        ])
            this.uniforms[name] = gl.getUniformLocation(this.program, name);

        // Two ping-pong history textures. Both share identical parameters; the
        // renderer alternates which one it writes and samples each frame.
        this.textures = [gl.createTexture(), gl.createTexture()];
        for (const texture of this.textures)
        {
            gl.bindTexture(gl.TEXTURE_2D, texture);
            // History samples are discrete columns, never interpolated. The
            // shader uses texelFetch(); NEAREST also protects any future sampled
            // access from inventing values between adjacent timestamps/channels.
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        }
        // Every in-tile fragment is calculated as its final opaque colour. Only
        // rounded corners are transparent, so fixed-function blending is wasted.
        gl.disable(gl.BLEND);
        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);
        gl.clearColor(0, 0, 0, 0);
        // This renderer owns the context exclusively. Pin state that does not
        // change when the ping-pong history texture changes.
        gl.useProgram(this.program);
        gl.bindVertexArray(this.vao);
        gl.activeTexture(gl.TEXTURE0);
        // Uniform and viewport state is lost with the context even when the
        // corresponding JavaScript values have not changed.
        this.staticUniformsDirty = true;

        if (this.textureWidth)
            this._uploadFullTexture();
    }

    _uploadFullTexture()
    {
        if (!this.active || !this.textureWidth || !this.cpuTextureData)
            return;

        const gl = this.gl;
        // Allocate RGBA16UI storage and upload the complete CPU mirror to both
        // ping-pong textures. Used after resize/history-width changes, clears and
        // context restoration—not in the hot path, which replays only the
        // recently changed columns onto whichever texture is becoming current.
        for (const texture of this.textures)
        {
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA16UI,
                this.textureWidth,
                this.channelCount,
                0,
                gl.RGBA_INTEGER,
                gl.UNSIGNED_SHORT,
                this.cpuTextureData
            );
        }
        // Both textures now match the current mirror state.
        this.textureSyncedTotal[0] = this.totalAppended;
        this.textureSyncedTotal[1] = this.totalAppended;
    }

    // Upload `count` history columns starting at `startColumn` (wrapping) from
    // the CPU mirror into the given ping-pong texture. Every channel is copied
    // for each column. Split into at most two rectangles at the ring boundary.
    _uploadColumns(textureIndex, startColumn, count)
    {
        if (!this.active || count <= 0)
            return;

        const gl = this.gl;
        const width = this.textureWidth;
        gl.bindTexture(gl.TEXTURE_2D, this.textures[textureIndex]);

        let remaining = count;
        let column = (((startColumn % width) + width) % width);
        while (remaining > 0)
        {
            const segment = Math.min(remaining, width - column);
            let uploadData = this.uploadDataByLength.get(segment);
            if (!uploadData)
            {
                uploadData = new Uint16Array(
                    this.channelCount * segment * VALUES_PER_TEXEL
                );
                this.uploadDataByLength.set(segment, uploadData);
            }

            // Gather this segment's columns for every channel into a tightly
            // packed, exact-sized buffer, then upload with default pixel-store
            // state. Exact backing buffers avoid Safari processing unused data.
            // Non-zero UNPACK_ROW_LENGTH/SKIP_PIXELS drop Safari's Metal/ANGLE
            // driver onto a slow CPU repack path on every texSubImage2D.
            for (let channel = 0; channel < this.channelCount; channel++)
            {
                const source = (channel * width + column) * VALUES_PER_TEXEL;
                const destination = channel * segment * VALUES_PER_TEXEL;
                const valueCount = segment * VALUES_PER_TEXEL;
                for (let value = 0; value < valueCount; value++)
                    uploadData[destination + value] =
                        this.cpuTextureData[source + value];
            }

            gl.texSubImage2D(
                gl.TEXTURE_2D,
                0,
                column,
                0,
                segment,
                this.channelCount,
                gl.RGBA_INTEGER,
                gl.UNSIGNED_SHORT,
                uploadData
            );

            remaining -= segment;
            column = 0;
        }
    }

    // Bring the current write/sample texture up to date before it is drawn by
    // replaying every column appended since it was last current. The other
    // texture was the one sampled last frame, so this texture is not being read
    // by the GPU and the upload cannot stall on a write-after-read hazard.
    _syncCurrentTexture()
    {
        const behind = this.totalAppended -
            this.textureSyncedTotal[this.currentTexture];
        if (behind <= 0)
            return;

        const count = Math.min(this.textureWidth, behind);
        this._uploadColumns(this.currentTexture, this.writeIndex - count, count);
        this.textureSyncedTotal[this.currentTexture] = this.totalAppended;
    }

    // Record a spike flash for a channel. Only the affected tile's start time
    // changes, and only on frames where a spike arrives; the shader handles the
    // per-frame fade from uTime.
    _startFlash(channel, timestamp)
    {
        const rectIndex = this.channelToRect[channel];
        if (rectIndex < 0)
            return;

        this.flashStartData[rectIndex] = timestamp - this.flashTimeBase;
        this.latestFlashStart = timestamp;
        this.flashDirty = true;
        this.flashNeedsClearFrame = true;
    }

    // Move the flash time origin forward and shift stored start times so each
    // tile's age relative to uTime is preserved. Keeps uTime small enough for
    // float32 to resolve the decay without visible stepping.
    _rebaseFlashTime(timestamp)
    {
        const shift = timestamp - this.flashTimeBase;
        for (let index = 0; index < this.flashStartData.length; index++)
            if (this.flashStartData[index] > FLASH_NONE + 1)
                this.flashStartData[index] -= shift;
        this.flashTimeBase = timestamp;
        this.flashDirty = true;
    }

    _uploadFlashData()
    {
        if (!this.active || !this.flashBuffer)
            return;

        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.flashBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, this.flashStartData, gl.DYNAMIC_DRAW);
        this.flashDirty = false;
    }

    configure(width, height, rects, requestedScale = 1)
    {
        if (!width || !height || rects.length === 0)
            return;

        let scale = Math.max(1, requestedScale);
        if (this.active)
        {
            // Prefer DPR/mobile-history resolution, but never request a drawing
            // buffer larger than the device's viewport/renderbuffer limits.
            const maxViewport = this.gl.getParameter(this.gl.MAX_VIEWPORT_DIMS);
            const maxRenderbuffer = this.gl.getParameter(this.gl.MAX_RENDERBUFFER_SIZE);
            scale = Math.min(
                scale,
                maxViewport[0] / width,
                maxViewport[1] / height,
                maxRenderbuffer / width,
                maxRenderbuffer / height
            );
        }

        this.scale = scale;
        this.cssWidth = width;
        this.cssHeight = height;
        this.canvas.width  = Math.max(1, Math.round(width * scale));
        this.canvas.height = Math.max(1, Math.round(height * scale));
        this.canvas.style.width  = `${width}px`;
        this.canvas.style.height = `${height}px`;
        this.staticUniformsDirty = true;

        // Each rect is one logical tile inside the atlas. Viewport coordinates
        // are physical backing pixels; display sizes stay in CSS pixels so the
        // shader can preserve the same pixel quantisation as Canvas2D.
        this.rects = rects.map((rect) =>
        {
            const left   = Math.round(rect.x * scale);
            const right  = Math.round((rect.x + rect.width) * scale);
            const top    = Math.round(rect.y * scale);
            const bottom = Math.round((rect.y + rect.height) * scale);
            return {
                ...rect,
                viewportX: left,
                viewportY: this.canvas.height - bottom,
                viewportWidth:  Math.max(1, right - left),
                viewportHeight: Math.max(1, bottom - top),
            };
        });
        this._configureDebugFpsOverlay();
        this._rebuildInstanceData();

        let textureWidth = Math.max(
            MIN_HISTORY_TEXTURE_WIDTH,
            ...this.rects.map(rect => Math.max(1, Math.round(rect.historyLength)))
        );
        if (this.active)
            textureWidth = Math.min(textureWidth, this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE));
        if (textureWidth !== this.textureWidth)
        {
            this.textureWidth = textureWidth;
            this.cpuTextureData = new Uint16Array(
                textureWidth * this.channelCount * VALUES_PER_TEXEL
            );
            // Cache exact-sized buffers by segment width. Safari has historically
            // performed work based on the backing ArrayBuffer size during WebGL
            // uploads, even when the requested texture rectangle is very small.
            // Exact buffers also keep the Linux-safe tightly packed row layout.
            this.uploadDataByLength = new Map();
            if (IS_MACOS_SAFARI)
                for (
                    let length = 1;
                    length <= SAFARI_PREWARMED_UPLOAD_WIDTH;
                    length++
                )
                    this.uploadDataByLength.set(
                        length,
                        new Uint16Array(
                            this.channelCount * length * VALUES_PER_TEXEL
                        )
                    );
            this.columnData    = new Uint16Array(this.channelCount * VALUES_PER_TEXEL);
            this.writeIndex    = 0;
            this.sampleCount   = 0;
            this.totalAppended = 0;
            this._uploadFullTexture();
        }

        if (this.active)
            this.render(performance.now());
    }

    _configureDebugFpsOverlay()
    {
        if (!this.debugCanvas || this.rects.length === 0)
            return;

        const rect = this.rects.at(-1);
        const pixelRatio = Math.max(1, window.devicePixelRatio || 1);
        this.debugPixelRatio = pixelRatio;
        this.debugCanvas.width = Math.max(1, Math.round(rect.width * pixelRatio));
        this.debugCanvas.height = Math.max(1, Math.round(rect.height * pixelRatio));
        this.debugCanvas.style.left = `${rect.x}px`;
        this.debugCanvas.style.top = `${rect.y}px`;
        this.debugCanvas.style.width = `${rect.width}px`;
        this.debugCanvas.style.height = `${rect.height}px`;
        this.debugCanvas.style.borderRadius = `${rect.cornerRadius || 0}px`;
    }

    resetDebugFpsTimestamp()
    {
        this.debugLastTimestamp = undefined;
        this.debugLastStatsTimestamp = undefined;
    }

    updateDebugFps(timestamp)
    {
        if (!this.debugContext || !this.active)
            return;

        if (this.debugLastTimestamp !== undefined)
        {
            const frameTime = timestamp - this.debugLastTimestamp;
            if (frameTime > 0 && frameTime <= 1000)
            {
                const fps = 1000 / frameTime;
                this.debugFpsHistory.push(fps);
                if (this.debugFpsHistory.length > DEBUG_FPS_HISTORY_LENGTH)
                    this.debugFpsHistory.shift();

                const previousAverage = this.debugFpsAverageHistory.at(-1) ?? fps;
                const average = previousAverage +
                    DEBUG_FPS_EMA_ALPHA * (fps - previousAverage);
                this.debugFpsAverageHistory.push(average);
                if (this.debugFpsAverageHistory.length > DEBUG_FPS_HISTORY_LENGTH)
                    this.debugFpsAverageHistory.shift();
            }
        }

        // Sorting a cloned history every animation frame makes the diagnostic
        // overlay create its own allocation and GC noise. Refresh the percentile
        // often enough for a useful display without perturbing frame cadence.
        if (
            this.debugLastStatsTimestamp === undefined ||
            timestamp - this.debugLastStatsTimestamp >=
                DEBUG_FPS_STATS_INTERVAL_MS
        )
        {
            this.debugFpsOnePercentLow =
                calculateOnePercentLowFps(this.debugFpsHistory);
            this.debugLastStatsTimestamp = timestamp;
        }

        this.debugLastTimestamp = timestamp;
        this._drawDebugFpsOverlay();
    }

    _drawDebugFpsOverlay()
    {
        const context = this.debugContext;
        const canvas  = this.debugCanvas;
        if (!context || !canvas)
            return;

        const width      = canvas.width;
        const height     = canvas.height;
        const pixelRatio = this.debugPixelRatio;
        const padding    = 3 * pixelRatio;
        const footer     = Math.min(14 * pixelRatio, height * 0.35);
        const plotX      = padding;
        const plotY      = padding;
        const plotWidth  = Math.max(1, width - (2 * padding));
        const plotHeight = Math.max(1, height - footer - (2 * padding));

        context.clearRect(0, 0, width, height);
        context.fillStyle = 'rgba(0, 0, 0, 0.78)';
        context.fillRect(0, 0, width, height);

        const maxFps = Math.max(
            60,
            ...this.debugFpsHistory,
            ...this.debugFpsAverageHistory
        );
        const plotBottom = plotY + plotHeight;
        const yForFps = (fps) => plotBottom -
            (Math.max(0, Math.min(maxFps, fps)) / maxFps) * plotHeight;

        context.strokeStyle = 'rgba(255, 255, 255, 0.3)';
        context.lineWidth = Math.max(1, pixelRatio);
        context.strokeRect(plotX, plotY, plotWidth, plotHeight);

        if (maxFps > 60)
        {
            const guideY = yForFps(60);
            context.beginPath();
            context.moveTo(plotX, guideY);
            context.lineTo(plotX + plotWidth, guideY);
            context.strokeStyle = 'rgba(255, 255, 255, 0.18)';
            context.stroke();
        }

        const drawHistory = (history, colour) =>
        {
            if (history.length < 2)
                return;

            context.beginPath();
            for (let index = 0; index < history.length; index++)
            {
                const x = plotX +
                    (index / (DEBUG_FPS_HISTORY_LENGTH - 1)) * plotWidth;
                const y = yForFps(history[index]);
                if (index === 0)
                    context.moveTo(x, y);
                else
                    context.lineTo(x, y);
            }
            context.strokeStyle = colour;
            context.lineWidth = Math.max(1, pixelRatio);
            context.lineJoin = 'bevel';
            context.stroke();
        };

        drawHistory(this.debugFpsHistory, '#00ffff');
        drawHistory(this.debugFpsAverageHistory, '#ffff00');

        const averageFps = this.debugFpsAverageHistory.at(-1) || 0;
        const onePercentLowFps = this.debugFpsOnePercentLow;
        context.fillStyle = 'white';
        context.font = `${9 * pixelRatio}px monospace`;
        context.textAlign = 'left';
        context.textBaseline = 'bottom';
        context.fillText(
            `${Math.round(averageFps)} fps [1% ${Math.round(onePercentLowFps)}fps]`,
            padding,
            height - padding
        );
    }

    setColours(colours)
    {
        for (const name of ['background', 'trace', 'spike', 'stim', 'flash'])
            if (colours[name])
                this.colours[name] = new Float32Array(colours[name]);
        this.staticUniformsDirty = true;
    }

    setFocusChannels(channels)
    {
        if (!channels || channels.length === 0)
        {
            this.focusMask = null;
            this._updateFocusData();
            this._uploadInstanceData();
            return;
        }

        this.focusMask = new Uint8Array(this.channelCount);
        for (const channel of channels)
            if (channel >= 0 && channel < this.channelCount)
                this.focusMask[channel] = 1;
        this._updateFocusData();
        this._uploadInstanceData();
    }

    _rebuildInstanceData()
    {
        this.instanceData = new Float32Array(this.rects.length * INSTANCE_FLOATS);
        for (let index = 0; index < this.rects.length; index++)
        {
            const rect = this.rects[index];
            const base = index * INSTANCE_FLOATS;
            this.instanceData[base + 0] = rect.viewportX;
            this.instanceData[base + 1] = rect.viewportY;
            this.instanceData[base + 2] = rect.width > 0 ? rect.viewportWidth : 0;
            this.instanceData[base + 3] = rect.height > 0 ? rect.viewportHeight : 0;
            this.instanceData[base + 4] = rect.width;
            this.instanceData[base + 5] = rect.height;
            this.instanceData[base + 6] = rect.cornerRadius || 0;
            this.instanceData[base + 7] = rect.spikeMarkerHeight || 6;
            this.instanceData[base + 8] = Math.max(1, Math.round(rect.historyLength));
            this.instanceData[base + 9] = rect.channel;
            this.instanceData[base + 11] = 0;
        }
        this._updateFocusData();
        this._uploadInstanceData();

        // Map channel -> instance index so a spike can address its tile's flash
        // slot directly. Reset flash state to match the rebuilt tile layout.
        this.channelToRect = new Int32Array(this.channelCount).fill(-1);
        for (let index = 0; index < this.rects.length; index++)
            this.channelToRect[this.rects[index].channel] = index;

        if (this.flashStartData.length !== this.rects.length)
            this.flashStartData = new Float32Array(this.rects.length);
        this.flashStartData.fill(FLASH_NONE);
        this.latestFlashStart = FLASH_NONE;
        this._uploadFlashData();
    }

    _updateFocusData()
    {
        for (let index = 0; index < this.rects.length; index++)
        {
            const channel = this.rects[index].channel;
            this.instanceData[index * INSTANCE_FLOATS + 10] =
                this.focusMask && !this.focusMask[channel] ? 0.35 : 1;
        }
    }

    _uploadInstanceData()
    {
        if (!this.active)
            return;

        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, this.instanceData, gl.DYNAMIC_DRAW);
    }

    append(analysisToRender, timestamp)
    {
        if (analysisToRender?.packed)
        {
            this._appendPacked(analysisToRender, timestamp);
            return;
        }

        this._appendLegacy(analysisToRender, timestamp);
    }

    _appendPacked(batch, timestamp)
    {
        const count = batch.count;
        if (!this.textureWidth || !count)
            return;

        const data         = batch.data;
        const stride       = batch.stride;
        const channelFlags = batch.channelFlags;

        // Analysis accumulated these while packing, so batch event checks stay
        // O(channels) instead of rescanning every sample for every channel.
        for (let channel = 0; channel < this.channelCount; channel++)
        {
            if (channelFlags[channel] & FLAG_SPIKE)
                this._startFlash(channel, timestamp);
        }

        // Only newest textureWidth samples can survive. Account for skipped
        // columns in destination phase so writeIndex matches full ingestion.
        let sourceColumn = Math.max(0, count - this.textureWidth);
        let destinationColumn = (this.writeIndex + sourceColumn) % this.textureWidth;
        let remaining = count - sourceColumn;

        // Only the CPU mirror is updated here. The GPU upload is deferred to
        // render(), which replays these columns onto the current ping-pong
        // texture once it is safe to write (see _syncCurrentTexture).
        // At most two segments: tail of ring, then wrapped head.
        while (remaining > 0)
        {
            const segmentLength = Math.min(
                remaining,
                this.textureWidth - destinationColumn
            );

            for (let channel = 0; channel < this.channelCount; channel++)
            {
                const sourceOffset =
                    ((channel * stride) + sourceColumn) * VALUES_PER_TEXEL;
                const destinationOffset =
                    ((channel * this.textureWidth) + destinationColumn) *
                    VALUES_PER_TEXEL;
                const valueCount = segmentLength * VALUES_PER_TEXEL;
                for (let value = 0; value < valueCount; value++)
                    this.cpuTextureData[destinationOffset + value] =
                        data[sourceOffset + value];
            }

            sourceColumn += segmentLength;
            remaining -= segmentLength;
            destinationColumn = 0;
        }

        this.writeIndex = (this.writeIndex + count) % this.textureWidth;
        this.sampleCount = Math.min(this.textureWidth, this.sampleCount + count);
        this.totalAppended += count;
    }

    // Object-based path retained for Canvas2D/context-loss compatibility.
    _appendLegacy(analysisToRender, timestamp)
    {
        if (!this.textureWidth || analysisToRender.length === 0)
            return;

        for (const analysis of analysisToRender)
        {
            for (let channel = 0; channel < this.channelCount; channel++)
            {
                const entry = analysis[channel];
                const stim  = !!entry?.hasStim;
                const spike = !!entry?.hasSpike;
                // VALID says the waveform values can be read. STIM remains an
                // independent full-height overlay even when data is out of range.
                const valid = !!entry && !entry.outOfRange;
                const offset = channel * VALUES_PER_TEXEL;
                const valueMin = valid ? clampUnit(entry.min) : 0;
                const valueMax = valid ? clampUnit(entry.max) : 0;
                let flags = 0;

                if (valid) flags |= FLAG_VALID;
                if (spike) flags |= FLAG_SPIKE;
                if (stim)  flags |= FLAG_STIM;

                this.columnData[offset + 0] = Math.round(valueMin * 65535);
                this.columnData[offset + 1] = Math.round(valueMax * 65535);
                this.columnData[offset + 2] = flags;
                this.columnData[offset + 3] = 0;

                const textureOffset =
                    ((channel * this.textureWidth) + this.writeIndex) * VALUES_PER_TEXEL;
                this.cpuTextureData[textureOffset + 0] = this.columnData[offset + 0];
                this.cpuTextureData[textureOffset + 1] = this.columnData[offset + 1];
                this.cpuTextureData[textureOffset + 2] = flags;
                this.cpuTextureData[textureOffset + 3] = 0;

                if (spike)
                    this._startFlash(channel, timestamp);
            }

            // The GPU upload is deferred to render(); only the CPU mirror is
            // updated above. Overwrite the oldest column after wrapping: the
            // shader performs the chronological remapping, so no pixels shift.
            this.writeIndex = (this.writeIndex + 1) % this.textureWidth;
            this.sampleCount = Math.min(this.textureWidth, this.sampleCount + 1);
            this.totalAppended += 1;
        }
    }

    needsRender()
    {
        // append() sets this for new spikes; render() keeps it set throughout
        // decay and clears it only after uploading the final all-zero frame.
        return this.flashNeedsClearFrame;
    }

    render(timestamp)
    {
        if (!this.active || !this.textureWidth || this.rects.length === 0)
            return;

        const gl = this.gl;
        const u  = this.uniforms;

        // Replay any columns appended since this texture was last current. The
        // other texture was the one sampled last frame, so writing this one now
        // cannot stall on the GPU still reading it (the macOS Safari hazard).
        this._syncCurrentTexture();

        // The framebuffer itself is not circular. Clear and regenerate the atlas
        // from the circular texture; this is a cheap GPU redraw, not a CPU copy.
        gl.clear(gl.COLOR_BUFFER_BIT);
        // _syncCurrentTexture() may not upload when no new samples arrived, so
        // bind the texture selected for this frame explicitly.
        gl.bindTexture(gl.TEXTURE_2D, this.textures[this.currentTexture]);

        // These values change only on layout/theme/context updates. Uniform
        // state persists between draws, so avoid resending it every data frame.
        if (this.staticUniformsDirty)
        {
            gl.uniform1i(u.uHistory, 0);
            gl.uniform1i(u.uTextureWidth, this.textureWidth);
            gl.uniform2f(u.uAtlasSize, this.canvas.width, this.canvas.height);
            gl.uniform4fv(u.uBackgroundColour, this.colours.background);
            gl.uniform4fv(u.uTraceColour, this.colours.trace);
            gl.uniform4fv(u.uSpikeColour, this.colours.spike);
            gl.uniform4fv(u.uStimColour, this.colours.stim);
            gl.uniform4fv(u.uFlashColour, this.colours.flash);
            gl.uniform1f(u.uFlashDuration, FLASH_DURATION_MS);
            gl.viewport(0, 0, this.canvas.width, this.canvas.height);
            this.staticUniformsDirty = false;
        }

        gl.uniform1i(u.uWriteIndex, this.writeIndex);
        gl.uniform1i(u.uSampleCount, this.sampleCount);

        // Keep the time origin recent so float32 retains millisecond precision in
        // the shader's (uTime - flashStart) decay; shift stored starts to
        // preserve their relative age across the rebase.
        if (timestamp - this.flashTimeBase > FLASH_REBASE_MS)
            this._rebaseFlashTime(timestamp);
        gl.uniform1f(u.uTime, timestamp - this.flashTimeBase);

        // Per-tile flash start times are uploaded only when a spike changed them,
        // not on every decay frame. The shader fades them out from uTime.
        if (this.flashDirty)
        {
            gl.bindBuffer(gl.ARRAY_BUFFER, this.flashBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, this.flashStartData, gl.DYNAMIC_DRAW);
            this.flashDirty = false;
        }

        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.rects.length);

        // Swap ping-pong textures. The texture sampled this frame will not be
        // written again until the frame after next, keeping uploads off whichever
        // texture the GPU is still reading.
        this.currentTexture ^= 1;

        // Keep animation frames coming until the most recent flash has fully
        // decayed. The latest spike is a sufficient marker: any still-visible
        // flash must have started no earlier than it.
        this.flashNeedsClearFrame =
            (timestamp - this.latestFlashStart) < FLASH_DURATION_MS;
    }

    clear()
    {
        this.writeIndex    = 0;
        this.sampleCount   = 0;
        this.totalAppended = 0;
        this.flashStartData.fill(FLASH_NONE);
        this.latestFlashStart = FLASH_NONE;
        this.flashDirty = true;
        // Force the next draw to replace any non-zero flash left by the previous
        // history before returning to the zero-upload fast path.
        this.flashNeedsClearFrame = true;
        if (this.cpuTextureData)
            this.cpuTextureData.fill(0);
        this._uploadFullTexture();

        if (this.active)
            this.gl.clear(this.gl.COLOR_BUFFER_BIT);
    }

}

/**
 * Append the atlas canvas and return its renderer. Returning null is the public
 * fallback signal: main.mjs then leaves the 64 Canvas2D tiles visible and runs
 * their original renderer unchanged.
 */
export function createActivityWebGLRenderer(grid, options = {})
{
    const canvas = document.createElement('canvas');
    canvas.className = 'mea-2d-webgl-canvas';
    canvas.hidden = true;
    canvas.setAttribute('aria-hidden', 'true');
    grid.appendChild(canvas);

    let gl;
    try
    {
        gl = canvas.getContext('webgl2', CONTEXT_OPTIONS);
    }
    catch (error)
    {
        console.warn('WebGL2 context creation failed; using Canvas2D fallback.', error);
        canvas.remove();
        return null;
    }

    if (!gl)
    {
        canvas.remove();
        return null;
    }

    try
    {
        const renderer = new ActivityWebGLRenderer(
            grid,
            canvas,
            gl,
            options.channelCount || 64,
            options.debugMode === true,
            options.onAvailabilityChange
        );
        canvas.hidden = false;
        console.log('WebGL2 2D renderer available; using WebGL path instead of Canvas2D fallback.');
        return renderer;
    }
    catch (error)
    {
        console.warn('WebGL2 2D renderer unavailable; using Canvas2D fallback.', error);
        canvas.remove();
        return null;
    }
}
