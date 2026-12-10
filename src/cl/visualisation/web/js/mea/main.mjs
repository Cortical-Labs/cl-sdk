import * as THREE from './three.module.min.js';
import { connect, getAnalysisMsPerResult, getPackedAnalysisToRender, getBufferSize, stimulate, isBuffering, setVisibleAbsUv, getUrlSearchParams, getIsPlaybackPaused, PACKED_ANALYSIS_FLAG_VALID, PACKED_ANALYSIS_FLAG_SPIKE, PACKED_ANALYSIS_FLAG_STIM } from './analysis.mjs';
import { rowColChannelLayout, showSnackbar } from './layout.mjs';

connect(); // Start analysis module connection

const urlParams = getUrlSearchParams();

// The MEA endpoint is for showing the 3D visualiser only, and needs different camera defaults (as well as a full screen toggle)
const isMeaPage = window.location.pathname == '/mea/';
const isSdkVisualiserPage = document.documentElement.dataset.visualiserHost === 'sdk' ||
    window.location.pathname === '/visualiser' ||
    window.location.pathname.startsWith('/visualiser/');

// Similar to the /vis endpoint, the ?jupyterMode=1 parameter indicates we're embedded in a Jupyter notebook.
// In Jupyter mode, click to stim is disabled, 2D mode is forced, keyboard shortcuts are disabled, and the visible range is fixed to 100uV.
// None of these updates the local storage, so the main web console UI is unaffected.
const isJupyterMode = urlParams.get('jupyterMode') === '1';

// In Jupyter mode, set fixed visible range to 100uV
if (isJupyterMode) {
    setVisibleAbsUv(100.0);
}

const focusOnChannels = urlParams.get('focusOnChannels')?.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));

const cameraPos = isMeaPage ? { x: 0, y: 130, z: 69.5 } : { x: 0, y: 145, z: 59.5 };
const lookAt    = isMeaPage ? { x: 0, y:   0, z: 32   } : { x: 0, y:   0, z: 15   };

const cameraBaseFovDeg = 90;

const zoomLevels = {
    min    : { pos: { ...cameraPos }, lookAt: { ...lookAt } },
    max    : { pos: { x: 0, y: 15, z: isSdkVisualiserPage ? 9 : 8 }, lookAt: { x: 0, y: 0, z: 4 } },
    current: { pos: { ...cameraPos }, lookAt: { ...lookAt } }
};
let currentZoom = 0.0;

function interpolate(min, max, fraction) {
    return min + (max - min) * fraction;
}

function interpolateZoom(t) {
    // t ranges from 0 (min zoom) to 1 (max zoom)
    return {
        pos: {
            x: interpolate(zoomLevels.min.pos.x, zoomLevels.max.pos.x, t),
            y: interpolate(zoomLevels.min.pos.y, zoomLevels.max.pos.y, t),
            z: interpolate(zoomLevels.min.pos.z, zoomLevels.max.pos.z, t)
        },
        lookAt: {
            x: interpolate(zoomLevels.min.lookAt.x, zoomLevels.max.lookAt.x, t),
            y: interpolate(zoomLevels.min.lookAt.y, zoomLevels.max.lookAt.y, t),
            z: interpolate(zoomLevels.min.lookAt.z, zoomLevels.max.lookAt.z, t)
        }
    };
}

const rightClickZoomLevelPercent = 85; // Percentage for right-click zoom level
const rightClickZoomLevel = interpolateZoom(rightClickZoomLevelPercent / 100);

function updateZoomFromSlider(value) {
    currentZoom = value / 100; // Convert 0-100 to 0-1
    const newZoom = interpolateZoom(currentZoom);

    // Update current zoom levels
    zoomLevels.current.pos.x    = newZoom.pos.x;
    zoomLevels.current.pos.y    = newZoom.pos.y;
    zoomLevels.current.pos.z    = newZoom.pos.z;
    zoomLevels.current.lookAt.x = newZoom.lookAt.x;
    zoomLevels.current.lookAt.y = newZoom.lookAt.y;
    zoomLevels.current.lookAt.z = newZoom.lookAt.z;

    // If currently zoomed in, update camera position immediately
    if (zoomedElectrode !== null || isFreeCameraMode) {
        navigateToElectrode(0, 0, 0); // Refresh current position with new zoom
    }
}

function showZoomControl(value = null) {
    const zoomControl = document.getElementById('zoom-control');
    if (zoomControl) {
        zoomControl.classList.remove('hide');
        zoomControl.classList.add('visible');
    }

    if (value === null)
        return;

    const zoomSlider = document.getElementById('zoom-slider');
    if (zoomSlider) {
        zoomSlider.value = value;
    }
}

function hideZoomControl() {
    const zoomControl = document.getElementById('zoom-control');
    if (zoomControl) {
        zoomControl.classList.remove('visible');
        zoomControl.classList.add('hide');
    }
}

let zoomedElectrode           = null;
let zoomedElectrodeGridPos    = null;
let currentAnimationFrameId   = null;
const zoomAnimationDurationMs = 300;

// Trackpad swipe gesture state
let   wheelDeltaX          = 0;
let   wheelDeltaY          = 0;
let   lastNavigationTime   = 0;
const navigationDebounceMs = 8;  // ~120fps for smooth movement

// Middle-click drag state (mirrors trackpad scrolling)
let isMiddleClickDragging  = false;
let middleClickStartX      = 0;
let middleClickStartY      = 0;
let middleClickLastX       = 0;
let middleClickLastY       = 0;

// Touch gesture state
let activeTouches     = [];
let lastTouchCentroid = null;
let lastTouchDistance = null;

// Free camera mode (trackpad) vs snapped mode (keyboard)
let isFreeCameraMode   = false;
let freeCameraPosition = null;   // Stores current free camera target position

// Keep track of mouse position for tooltip
let mousePos = null;

// Raycasting throttle for performance (quality-dependent)
let lastRaycastTime = 0;
let raycastThrottleMs = 33;  // Default ~30fps, updated from quality settings
let pendingRaycastUpdate = null;

// Camera zoom configuration
const defaultCameraState = {
    pos   : { ...cameraPos },
    lookAt: { ...lookAt }
};

const windowStyle = getComputedStyle(document.body);

const gridSize           = 8;
const gapSizeX           = 8;
const gapSizeZ           = 4;
const electrodeWidth     = 40;
const electrodeDepth     = 28;
const measurementPlanes  = paramToNumber('linesPerElectrode', 1, 64, 8);
const frontPlaneIndex    = measurementPlanes - 1;
const measurementHeight  = 24;
const textureWidth       = paramToNumber('measurementsPerLine', 8, 1024, 192);
const channelCount       = 64;
const spikeColour        = windowStyle.getPropertyValue('--electrode-spike-fill-colour');
const spikeOutlineColour = windowStyle.getPropertyValue('--electrode-spike-indicator-colour');
const stimColour         = windowStyle.getPropertyValue('--electrode-stim-fill-colour');
const stimOutlineColour  = windowStyle.getPropertyValue('--electrode-stim-colour');
const noSpikeColour      = windowStyle.getPropertyValue('--electrode-3d-min-max-colour');
const cellOutlineColour  = windowStyle.getPropertyValue('--electrode-3d-cell-outline-colour');

// Pre-create colour objects for reuse
const spikeColourObject        = new THREE.Color(spikeColour);
const spikeOutlineColourObject = new THREE.Color(spikeOutlineColour);
const stimColourObject         = new THREE.Color(stimColour);
const stimOutlineColourObject  = new THREE.Color(stimOutlineColour);
const noSpikeColourObject      = new THREE.Color(noSpikeColour);
const cellOutlineColourObject  = new THREE.Color(cellOutlineColour);

const DEBUG_MODE = paramToNumber('debugMode', 0, 1, 0) === 1;

// Quality presets for different hardware capabilities
// 'auto' will detect based on device, 'low', 'medium', 'high' are manual overrides
const qualityPreset = urlParams.get('quality') || 'auto';

const isMobile = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);

// Auto-detect low-end devices. Four-core desktops and high-DPI desktops are not
// automatically downgraded: high DPI is considered weak only on a mobile device
// that also reports fewer than four logical cores. Explicit `quality` always wins.
function detectLowEndDevice() {
    // Check for low core count
    const lowCoreCount = navigator.hardwareConcurrency && navigator.hardwareConcurrency < 4;

    // Check device memory (if available, Chrome only)
    const lowMemory = navigator.deviceMemory && navigator.deviceMemory <= 4;

    // Check for high DPI on potentially weak device (tablets, low-end laptops)
    const highDpiLowEnd = window.devicePixelRatio > 1.5 && (isMobile && lowCoreCount);

    return (lowCoreCount && lowMemory) || highDpiLowEnd;
}

// Quality settings based on preset
const qualitySettings = {
    potato: {
        tiltShiftEnabled : false,  // Disable all post-processing
        bloomEnabled     : false,
        blurTargetDivisor: 8,      // Minimal resolution (unused since bloom disabled)
        markerTextureSize: 192,    // Absolute minimum texture size
        maxAnisotropy    : 1,      // Disable anisotropic filtering
        tiltShiftTaps    : 3,      // Minimum taps (unused since tilt-shift disabled)
        raycastThrottleMs: 50,     // ~20fps for raycasting
        msaaSamples      : 0       // No anti-aliasing
    },
    low: {
        tiltShiftEnabled : false,
        bloomEnabled     : false,   // Disable bloom entirely for low-end devices
        blurTargetDivisor: 4,       // 1/4 resolution for blur passes
        markerTextureSize: 384,     // Smaller textures for low-end devices
        maxAnisotropy    : 1,       // Disable anisotropic filtering
        tiltShiftTaps    : 5,
        raycastThrottleMs: 33,      // ~30fps for raycasting
        msaaSamples      : 4        // Moderate MSAA
    },
    medium: {
        tiltShiftEnabled : true,
        bloomEnabled     : true,
        blurTargetDivisor: 2,      // 1/2 resolution for blur passes
        markerTextureSize: 768,
        maxAnisotropy    : 4,      // Moderate anisotropic filtering
        tiltShiftTaps    : 9,
        raycastThrottleMs: 16.67,  // ~60fps for raycasting
        msaaSamples      : 4       // Moderate MSAA
    },
    high: {
        tiltShiftEnabled : true,
        bloomEnabled     : true,
        blurTargetDivisor: 2,      // 1/2 resolution for blur passes
        markerTextureSize: 1536,
        maxAnisotropy    : 16,     // Max anisotropic filtering (capped by GPU)
        tiltShiftTaps    : 19,
        raycastThrottleMs: 8.33,   // ~120fps for raycasting (capped by screen refresh)
        msaaSamples      : 8       // Max MSAA
    }
};

// Resolve quality preset
let activeQuality;
if (qualityPreset === 'auto') {
    activeQuality = detectLowEndDevice() ? 'low' : 'high';
} else if (qualitySettings[qualityPreset]) {
    activeQuality = qualityPreset;
} else {
    activeQuality = 'high';
}

let currentQualitySettings = qualitySettings[activeQuality];
raycastThrottleMs = currentQualitySettings.raycastThrottleMs;
console.log(`MEA Visualizer: Using '${activeQuality}' quality preset`);

// Adaptive quality system - monitors FPS and auto-degrades if needed
const adaptiveQualityEnabled = paramToNumber('adaptive', 0, 1, 1) === 1; // Enabled by default
let adaptiveQualityState = {
    frameTimeHistory: [],           // Last N frame times in ms
    historySize: 60,                // ~1 second of frames at 60fps
    targetFrameTime: 16.67,         // 60fps target
    degradeThreshold: 20,           // Degrade if avg frame time > 20ms (~50fps)
    upgradeThreshold: 14,           // Upgrade if avg frame time < 14ms (~71fps)
    stableFramesNeeded: 120,        // Need 2 seconds of stable FPS before changing quality
    stableFrameCount: 0,            // Counter for stable frames
    lastQualityChange: 0,           // Timestamp of last quality change
    qualityCooldownMs: 5000,        // Wait 5 seconds between quality changes
    currentLevel: activeQuality     // Track current quality level
};

// Buffer history for plotting
const bufferHistory            = [];
const entriesHistory           = [];
const isBufferingHistory       = [];
const fpsHistory               = [];
const fpsAverageHistory        = [];
const markerCountHistory       = [];
const shiftTimeHistory         = [];
const addTimeHistory           = [];
const remainingTimeHistory     = [];
const pipelineSceneHistory     = [];   // Total GPU rendering time
const maxHistoryLength         = 512;  // Number of data points to display

// Setup colour change on prefers-color-scheme change
let isDarkMode = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
mediaQuery.addEventListener('change', (e) => {
    stopAnimation();
    isDarkMode = e.matches;
    spikeColourObject.set(windowStyle.getPropertyValue('--electrode-spike-fill-colour'));
    spikeOutlineColourObject.set(windowStyle.getPropertyValue('--electrode-spike-indicator-colour'));
    stimColourObject.set(windowStyle.getPropertyValue('--electrode-stim-fill-colour'));
    stimOutlineColourObject.set(windowStyle.getPropertyValue('--electrode-stim-colour'));
    noSpikeColourObject.set(windowStyle.getPropertyValue('--electrode-3d-min-max-colour'));
    cellOutlineColourObject.set(windowStyle.getPropertyValue('--electrode-3d-cell-outline-colour'));
    refreshWaveformColours();

    renderer.domElement.style.filter = windowStyle.getPropertyValue('--canvas-3d-filter');

    // Update packed waveform and marker colour resources.
    refreshAllMarkerColors();

    continueAnimation();
});

const halfElectrodeWidth = electrodeWidth / 2;
const halfElectrodeDepth = electrodeDepth / 2;

// Packed rendering retains every physical channel, including the four corner
// electrodes. These maps bridge channel numbers, texture rows, and grid positions.
const renderChannels = [];
const channelTextureRows = new Int16Array(channelCount).fill(-1);
const channelRows = new Int8Array(channelCount).fill(-1);
const channelCols = new Int8Array(channelCount).fill(-1);
for (let rowIndex = 0; rowIndex < gridSize; rowIndex++) {
    for (let colIndex = 0; colIndex < gridSize; colIndex++) {
        const channel = rowColChannelLayout[rowIndex][colIndex];
        channelRows[channel] = rowIndex;
        channelCols[channel] = colIndex;
    }
}
for (let channel = 0; channel < channelCount; channel++) {
    // Keep the 3D history rows channel-major, matching the packed analysis
    // buffer and the 2D renderer. There is no row compression now that all
    // physical channels are rendered.
    channelTextureRows[channel] = channel;
    renderChannels.push(channel);
}
const renderChannelCount = renderChannels.length;

const totalWidth = (gridSize * electrodeWidth) + ((gridSize - 1) * gapSizeX);
const totalDepth = (gridSize * electrodeDepth) + ((gridSize - 1) * gapSizeZ);
const left       = -totalWidth / 2;
const back       = -totalDepth / 2;

let firstTimestamp = undefined;
let lastTimestamp  = undefined;

const visualiserContainer = document.querySelector('#visualiser-container');
const rendererElement     = document.querySelector('#renderer');

const grid                   = [];
const planePositions         = [];
const markerPlaneOpacities   = new Float32Array(measurementPlanes);
const waveformPlaneOpacities = new Float32Array(measurementPlanes);
const waveformPlaneDepths    = new Float32Array(measurementPlanes);
const planeHistorySlots      = new Int32Array(measurementPlanes);
const historySlotPlanes      = new Int32Array(measurementPlanes);
const channelBrightness      = new Float32Array(channelCount).fill(1.0);
const channelFocus           = new Float32Array(channelCount).fill(1.0);

// A frame can span at most one operation per measurement plane. Reuse typed
// scratch storage instead of allocating an array of operation objects per frame.
const drawOperationPlanes    = new Uint8Array(measurementPlanes);
const drawOperationPositions = new Uint16Array(measurementPlanes);
const drawOperationAmounts   = new Uint16Array(measurementPlanes);

function refreshWaveformColours() {
    if (packedWaveformMaterial)
        packedWaveformMaterial.uniforms.waveformColour.value.set(
            noSpikeColourObject.b,
            noSpikeColourObject.g,
            noSpikeColourObject.r
        );
}

const flashBrightness = paramToNumber('flashBrightness', 1, 10, 2.3, true);
const flashDecayRate  = paramToNumber('flashDecayRate', 0, 0.999, 0.99, true);

const minBloomStrength = paramToNumber('minBloomStrength', 0, 3, 0, true);
const maxBloomStrength = paramToNumber('maxBloomStrength', 0, 6, 6, true);
const bloomThreshold   = paramToNumber('bloomThreshold', 0, 1, 0.85, true);

let drawPlane = frontPlaneIndex;
let drawPos   = 0;

let animationRequestId;
let tooltip = null;

// Renderer stats for debug overlay
let lastDrawCalls = 0;
let lastTriangles = 0;

/*
 * MEA RENDERING ARCHITECTURE
 * ==========================
 *
 * The waveform path is deliberately organised around a small, fixed draw-call
 * count. The previous renderer cloned waveform and marker meshes, materials,
 * geometry attributes, and spike uniform arrays for every row and history
 * plane. The waveform/event portion now has this draw topology, in addition to
 * any visible interaction outline and the post-processing passes:
 *
 *   1 instanced waveform mesh
 *   1 instanced spike marker mesh, when spikes exist
 *   1 instanced stimulation marker mesh, when stim events exist
 *
 * Waveform geometry and history
 * -----------------------------
 * The waveform base geometry contains `textureWidth` min/max quads. At the
 * default settings this is 192 quads. Instances identify a rendered channel
 * and logical history plane, giving 64 channels x 8 planes = 512 instances.
 * The vertex shader fetches RGBA16UI history texels and constructs final world
 * positions. Texel channels are [minimum, maximum, flags, reserved].
 *
 * History is addressed through logical planes and reusable physical slots.
 * `planeHistorySlots` maps logical plane to physical texture slot, while
 * `historySlotPlanes` provides the inverse mapping used by markers. Recycling
 * these mappings moves the ring without copying complete history planes.
 * Physical slots are tiled across rows when a single texture row would exceed
 * the GPU's maximum texture width.
 *
 * Two GPU history textures share the current CPU backing store. Only the
 * texture that was not sampled by the previous frame is updated, then the
 * selected texture index is flipped after rendering. Dirty ranges are tracked
 * for both textures because each texture must receive a change before it is
 * safe to sample on a later frame.
 *
 * Events and markers
 * ------------------
 * Waveform flash events use a small RGBA32F ring texture instead of cloned
 * `spikeData[32]` uniforms. Each row belongs to one physical slot and electrode
 * row. Texel zero stores [ring start, event count], followed by up to 32 event
 * texels containing [sample U, event time, electrode column, active flag].
 *
 * Spike and stimulation markers retain canonical CPU event lists until their
 * physical history slot is recycled. Each frame those lists are compacted into
 * the two visible marker instance buffers. Both marker types sample a shared
 * two-column atlas, including its explicitly rendered mip levels, so atlas
 * batching does not reduce marker quality.
 *
 * Conservative instance culling
 * -----------------------------
 * Three.js mesh-level frustum culling remains disabled because shader-generated
 * positions are not represented by the base geometry bounds, and one global
 * mesh can only be accepted or rejected as a whole. Instead, the CPU tests the
 * maximum possible channel-plane bounds and compacts only visible instances.
 * Bounds include maximum waveform amplitude, marker dimensions, extra world
 * padding, an expanded screen margin, and hysteresis. Only camera side planes
 * are tested. A partially visible channel-plane keeps all of its sample quads.
 * This intentionally favours rendering too much over edge popping.
 *
 * Per-frame order
 * ---------------
 *   1. Advance logical planes and recycle completed physical slots.
 *   2. Write new packed analysis and append event records.
 *   3. Update fade, depth, brightness, and focus uniform arrays.
 *   4. Compact visible waveform and marker instances.
 *   5. Upload dirty rectangles to the safe ping-pong textures.
 *   6. Draw the scene and only the enabled post-processing passes.
 *   7. Flip the texture index for the next frame.
 *
 * Post-processing fast paths
 * --------------------------
 * The scene always renders once into the MSAA target. Bloom extraction, bloom
 * blur, bloom composition, and tilt-shift passes run only when both their
 * quality setting and current strength require them. If neither effect is
 * active, a single pass-through draw resolves the MSAA target to the screen.
 * Debug draw-call and triangle statistics are accumulated across every pass.
 *
 * Runtime diagnostics
 * -------------------
 * `frustumCulling=0` disables manual instance culling. `frustumCullMargin`
 * controls the NDC entry margin and defaults to 0.2, equal to 10 percent of the
 * viewport on each edge. Visible instances use an additional 0.1 hysteresis
 * margin before they may be removed.
 */

// Marker texture atlas cache. Spike occupies the left half, stim the right.
let   markerAtlasTexture      = null;
let   packedWaveformMaterial  = null;
let   packedWaveformMesh      = null;
let   packedWaveformInstances = null;
let   packedHistoryState      = null;
let   packedEventState        = null;
const packedMarkerMaterials   = [];
const packedMarkerMeshes      = {};
const packedMarkerBuffers     = {};

// Culling state described in the architecture notes above. Visibility is keyed
// by logical plane and physical channel, not by the current compacted index.
const frustumCullingEnabled =
    paramToNumber('frustumCulling', 0, 1, 1) === 1;
const frustumCullEnterMargin =
    paramToNumber('frustumCullMargin', 0, 1, 0.2, true);
const frustumCullExitMargin = Math.min(1, frustumCullEnterMargin + 0.1);
const frustumCullWorldPadding = 4;
const packedChannelPlaneVisibility = new Uint8Array(
    channelCount * measurementPlanes
).fill(1);
const packedCullClipMatrix = new THREE.Matrix4();

// Helper function to draw marker at specific size with style parameters
// mipmapLevel: 0 = highest resolution, higher = lower resolution
function drawMarker(ctx, size, fillColor, outlineColor, beamColor, markerType, mipmapLevel = 0) {
    ctx.clearRect(0, 0, size, size);

    const centerX = size / 2;

    // At lower mipmap levels, we need to:
    // 1. Slightly increase shape size to remain visible at low resolutions
    // 2. Ensure lines are at least 1-2 pixels wide to avoid subpixel rendering issues
    // 3. Use fully opaque colors without relying on antialiasing

    // Gentle scale compensation - enough to keep shapes visible but not oversized
    const scaleCompensation = 1.0 + (mipmapLevel * 0.05);

    // Minimum line width to avoid subpixel antialiasing artifacts
    const minLineWidth = Math.max(1.0, size * 0.015);

    // Outline width scales with size but has a minimum - don't apply scale compensation
    const lightModeOutlineBias = isDarkMode ? 1.0 : 0.9;
    const outlineWidth = Math.max(minLineWidth * (isDarkMode ? 1.5 : 1.0), size * 0.015 * lightModeOutlineBias);

    // Beam width - ensure it's always at least 1.5 pixels wide for crispness
    const beamWidth = Math.max(minLineWidth * 1.5, size * 0.02 * lightModeOutlineBias);
    const beamHeight = size * 0.80;

    // Disable antialiasing at lower mipmap levels for crisper edges
    if (mipmapLevel >= 3) {
        ctx.imageSmoothingEnabled = false;
    }

    if (markerType === 'spike') {
        // Draw circle marker
        // Scale radius up slightly at lower resolutions to maintain visual prominence
        const radius = size * 0.15 * scaleCompensation;

        // Position circle at top quarter of texture
        const circleY = size * 0.25;

        // Draw beam (vertical line from bottom of circle to bottom of texture)
        // Use rounded coordinates to avoid subpixel positioning
        const beamX = Math.round(centerX - beamWidth / 2);
        const beamY = Math.round(circleY + radius - (outlineWidth / 2));
        ctx.fillStyle = beamColor;
        ctx.globalAlpha = 1.0;
        ctx.fillRect(beamX, beamY, Math.round(beamWidth), Math.round(beamHeight + (outlineWidth / 2)));

        if (!isDarkMode) {
            // Draw fill circle - use full opacity
            ctx.fillStyle = fillColor;
            ctx.globalAlpha = 1.0;
            ctx.beginPath();
            ctx.arc(Math.round(centerX), Math.round(circleY), radius, 0, Math.PI * 2);
            ctx.fill();
        }

        // Draw outline ring with thicker stroke at lower resolutions
        ctx.strokeStyle = outlineColor;
        ctx.lineWidth = outlineWidth;
        ctx.globalAlpha = 1.0;
        ctx.beginPath();
        ctx.arc(Math.round(centerX), Math.round(circleY), radius - outlineWidth / 2, 0, Math.PI * 2);
        ctx.stroke();

    } else if (markerType === 'stim') {
        // Draw diamond marker (rotated square)
        // Scale diamond up slightly at lower resolutions
        const diamondSize = size * 0.36 * scaleCompensation;

        // Pre-round key values to ensure symmetry across all mipmap levels
        // Round half-dimensions to ensure left/right and top/bottom are equidistant from center
        const halfDiamond = Math.round(diamondSize / 2);
        const roundedCenterX = Math.round(centerX);
        const roundedCenterY = Math.round(size * 0.24);

        // Derive all points from pre-rounded values for perfect symmetry
        const topY = roundedCenterY - halfDiamond;
        const bottomY = roundedCenterY + halfDiamond;
        const leftX = roundedCenterX - halfDiamond;
        const rightX = roundedCenterX + halfDiamond;

        // Draw beam (vertical line from bottom of diamond to bottom of texture)
        const beamX = Math.round(roundedCenterX - beamWidth / 2);
        const beamY = Math.floor(bottomY - (outlineWidth / 2));
        ctx.fillStyle = beamColor;
        ctx.globalAlpha = 1.0;
        ctx.fillRect(beamX, beamY, Math.round(beamWidth), Math.round(beamHeight + (outlineWidth / 2)));

        // Draw fill diamond - use full opacity
        if (!isDarkMode) {
            ctx.fillStyle = fillColor;
            ctx.globalAlpha = 1.0;
            ctx.beginPath();
            ctx.moveTo(roundedCenterX, topY);      // Top point
            ctx.lineTo(rightX, roundedCenterY);    // Right point
            ctx.lineTo(roundedCenterX, bottomY);   // Bottom point
            ctx.lineTo(leftX, roundedCenterY);     // Left point
            ctx.closePath();
            ctx.fill();
        }

        // Draw outline diamond with thicker stroke at lower resolutions
        // Inset the outline by half the stroke width to keep it inside the fill
        const inset = Math.round(outlineWidth / 2);
        const diagInset = Math.round(outlineWidth * 0.707); // 1/√2 for 45° edges

        ctx.strokeStyle = outlineColor;
        ctx.globalAlpha = 1.0;
        ctx.lineWidth = outlineWidth;
        ctx.lineJoin = 'miter';
        ctx.beginPath();
        ctx.moveTo(roundedCenterX, topY + inset);              // Top point
        ctx.lineTo(rightX - diagInset, roundedCenterY);        // Right point
        ctx.lineTo(roundedCenterX, bottomY - inset);           // Bottom point
        ctx.lineTo(leftX + diagInset, roundedCenterY);         // Left point
        ctx.closePath();
        ctx.stroke();
    }
}

function drawMarkerAtlasLevel(ctx, size, mipmapLevel) {
    const spikeBeamCol = isDarkMode ? spikeOutlineColourObject : spikeColourObject;
    const stimBeamCol  = isDarkMode ? stimOutlineColourObject : stimColourObject;

    drawMarker(
        ctx,
        size,
        spikeColourObject.getStyle(),
        spikeOutlineColourObject.getStyle(),
        spikeBeamCol.getStyle(),
        'spike',
        mipmapLevel
    );

    ctx.save();
    ctx.translate(size, 0);
    drawMarker(
        ctx,
        size,
        stimColourObject.getStyle(),
        stimOutlineColourObject.getStyle(),
        stimBeamCol.getStyle(),
        'stim',
        mipmapLevel
    );
    ctx.restore();
}

// Build one two-column sampler for both global marker meshes. Each mip level is
// redrawn rather than downsampled so beam width, outlines, and symbol proportions
// remain legible at distance. A theme or quality change replaces this texture and
// updates both materials without rebuilding geometry or marker event buffers.
function createMarkerAtlasTexture() {
    const baseSize = currentQualitySettings.markerTextureSize;  // Quality-dependent texture size
    const canvas   = document.createElement('canvas');
    canvas.width   = baseSize * 2;
    canvas.height  = baseSize;
    const ctx      = canvas.getContext('2d', { alpha: true, willReadFrequently: false });

    // Enable antialiasing for smoother edges at high resolution
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    // Draw high-resolution version (base mipmap level 0)
    drawMarkerAtlasLevel(ctx, baseSize, 0);

    const texture = new THREE.CanvasTexture(canvas);

    // Generate custom mipmaps with adjusted rendering for each level
    const mipmaps     = [];
    let   currentSize = baseSize;
    let   mipmapLevel = 0;

    while (currentSize >= 16) {
        const mipmapCanvas  = document.createElement('canvas');
        mipmapCanvas.width  = currentSize * 2;
        mipmapCanvas.height = currentSize;
        const mipmapCtx     = mipmapCanvas.getContext('2d', { alpha: true, willReadFrequently: false });

        // Enable high-quality antialiasing for higher resolution mipmaps
        // Disable for lower resolutions to get crisper pixels
        if (mipmapLevel < 3) {
            mipmapCtx.imageSmoothingEnabled = true;
            mipmapCtx.imageSmoothingQuality = 'high';
        } else {
            mipmapCtx.imageSmoothingEnabled = false;
        }

        // Pass mipmap level so drawMarker can adjust proportions
        drawMarkerAtlasLevel(mipmapCtx, currentSize, mipmapLevel);

        mipmaps.push(mipmapCanvas);

        currentSize = Math.floor(currentSize / 2);
        mipmapLevel++;
    }

    // Set the mipmaps on the texture
    texture.generateMipmaps = false; // Use our custom mipmaps
    texture.mipmaps = mipmaps;

    // Use LINEAR_MIPMAP_LINEAR for smooth transitions between mipmap levels
    // but the individual mipmaps themselves are pre-rendered with adjusted proportions
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    texture.magFilter = THREE.LinearFilter;

    // Quality-dependent anisotropic filtering (capped by GPU capability)
    const maxGpuAnisotropy = renderer.capabilities.getMaxAnisotropy();
    texture.anisotropy = Math.min(currentQualitySettings.maxAnisotropy, maxGpuAnisotropy);

    // Disable premultiplied alpha since we're rendering with full opacity
    texture.premultiplyAlpha = false;

    // Slight negative bias to favor higher-res mipmaps (crisper at distance)
    // Negative = use higher resolution mipmaps, positive = use lower resolution sooner
    // texture.mipmapBias = -1.0;

    texture.needsUpdate = true;

    return texture;
}

function refreshAllMarkerColors() {
    const previousTexture = markerAtlasTexture;
    markerAtlasTexture = createMarkerAtlasTexture();
    for (const material of packedMarkerMaterials)
        material.uniforms.markerAtlas.value = markerAtlasTexture;
    previousTexture?.dispose();
}

const maxFlashingSpikes = 32;
const eventTextureWidth = maxFlashingSpikes + 1;
const eventTextureRows = measurementPlanes * gridSize;

const minTiltShiftStrength = paramToNumber('minTiltShiftStrength', 0, 10, 0, true);
const maxTiltShiftStrength = paramToNumber('maxTiltShiftStrength', 0, 10, 3.0, true);
const tiltShiftFocusHeight = paramToNumber('tiltShiftFocusHeight', 0, 1, 0.5, true);
const tiltShiftFocusWidth  = paramToNumber('tiltShiftFocusWidth', 0, 1, 0.3, true);

const gridHalfWidth = totalWidth / 2 - halfElectrodeWidth;
const gridHalfDepth = totalDepth / 2 - halfElectrodeDepth;

const mouse = new THREE.Vector2();

let devicePixelRatio = window.devicePixelRatio || 1;

// Reusable vectors for render loop (avoid allocations per frame)
const _cameraPosition = new THREE.Vector3();
const _lookAtVector = new THREE.Vector3();
const _cameraVector = new THREE.Vector3();
const _cameraFloorVector = new THREE.Vector3(0, 0, 1);
const _electrodeWorldPos = new THREE.Vector3();

// Generate quality-dependent tilt-shift fragment shader
function generateTiltShiftFragmentShader(tapCount) {
    // Generate Gaussian weights for the specified tap count
    const halfTaps = Math.floor(tapCount / 2);
    const sigma = halfTaps / 2.5; // Adjust sigma based on tap count
    let weights = [];
    let totalWeight = 0;

    for (let i = 0; i <= halfTaps; i++) {
        const weight = Math.exp(-(i * i) / (2 * sigma * sigma));
        weights.push(weight);
        totalWeight += (i === 0) ? weight : weight * 2;
    }

    // Normalize weights
    weights = weights.map(w => (w / totalWeight).toFixed(6));

    // Generate weight array declaration
    const weightArraySize = halfTaps + 1;
    let weightDecl = `float weights[${weightArraySize}];\n`;
    for (let i = 0; i < weightArraySize; i++) {
        weightDecl += `            weights[${i}] = ${weights[i]};\n`;
    }

    return `
        uniform sampler2D tDiffuse;
        uniform vec2 resolution;
        uniform float focusHeight;
        uniform float focusWidth;
        uniform float blurStrength;
        uniform vec2 direction;
        varying vec2 vUv;

        void main() {
            // Do not apply tilt-shift if blur strength is zero
            if (blurStrength <= 0.0) {
                gl_FragColor = texture2D(tDiffuse, vUv);
                return;
            }

            // Calculate distance from focus center (vertical only)
            float distanceFromCenter = abs(vUv.y - focusHeight);

            // Calculate blur amount based on distance from focus area
            float blurAmount = smoothstep(focusWidth * 0.5, 1.0, distanceFromCenter / (1.0 - focusWidth * 0.5));
            blurAmount *= blurStrength;

            // Calculate chromatic aberration strength (correlates with blur)
            float chromaticStrength = blurAmount * 0.001;

            // Direction from center for radial chromatic aberration
            vec2 centerOffset = vUv - vec2(0.5, focusHeight);
            vec2 chromaticDirection = normalize(centerOffset);
            chromaticDirection.x *= 1.5;
            chromaticDirection.y *= 0.5;

            // Early exit for areas with minimal blur
            if (blurAmount < 0.05) {
                if (chromaticStrength > 0.00001) {
                    vec4 rSample = texture2D(tDiffuse, vUv + chromaticDirection * chromaticStrength * 0.5);
                    vec4 gSample = texture2D(tDiffuse, vUv);
                    vec4 bSample = texture2D(tDiffuse, vUv - chromaticDirection * chromaticStrength * 0.5);
                    float finalAlpha = max(max(rSample.a, gSample.a), bSample.a);
                    gl_FragColor = vec4(rSample.r, gSample.g, bSample.b, finalAlpha);
                } else {
                    gl_FragColor = texture2D(tDiffuse, vUv);
                }
                return;
            }

            // Use ${tapCount}-tap Gaussian kernel
            vec3  color       = vec3(0.0);
            float totalAlpha  = 0.0;
            float totalWeight = 0.0;

            ${weightDecl}

            float stepScale = 0.8 + blurAmount * 0.2;

            for (int i = -${halfTaps}; i <= ${halfTaps}; i++) {
                float weight = weights[abs(i)];
                vec2 offset = direction * float(i) * resolution * blurAmount * stepScale;

                vec4 rSample = texture2D(tDiffuse, vUv + offset + chromaticDirection * chromaticStrength);
                vec4 gSample = texture2D(tDiffuse, vUv + offset);
                vec4 bSample = texture2D(tDiffuse, vUv + offset - chromaticDirection * chromaticStrength);

                color += vec3(rSample.r, gSample.g, bSample.b) * weight;

                float sampleAlpha = max(max(rSample.a, gSample.a), bSample.a);
                totalAlpha += sampleAlpha * weight;
                totalWeight += weight;
            }

            gl_FragColor = vec4(color / totalWeight, totalAlpha / totalWeight);
        }
    `;
}

// Custom shader materials for tilt-shift effect (using quality-dependent tap count)
const tiltShiftShader = {
    uniforms: {
        tDiffuse    : { value: null },
        resolution  : { value: new THREE.Vector2(1.0 / (window.innerWidth * devicePixelRatio), 1.0 / (window.innerHeight * devicePixelRatio)) },
        focusHeight : { value: tiltShiftFocusHeight },
        focusWidth  : { value: tiltShiftFocusWidth },
        blurStrength: { value: minTiltShiftStrength },
        direction   : { value: new THREE.Vector2(1, 0) }
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: generateTiltShiftFragmentShader(currentQualitySettings.tiltShiftTaps)
};

// One waveform draw covers every rendered channel and logical plane. Each
// instance selects a channel/plane; the shared base geometry supplies one quad
// per history sample. Min/max positions are built directly from RGBA16UI texels.
// Plane position/fade/depth and channel brightness/focus are uniform arrays, so
// frame animation and interaction do not rewrite waveform vertex attributes.
const packedWaveformVertexShader = `
    precision highp float;
    precision highp int;
    precision highp usampler2D;

    in vec3 position;
    in float sampleIndex;
    in vec4 instanceChannel;
    in float instancePlane;

    uniform mat4 projectionMatrix;
    uniform mat4 viewMatrix;
    uniform highp usampler2D historyTexture;
    uniform int historySlotsPerRow;
    uniform int planeHistorySlots[${measurementPlanes}];
    uniform float planePositions[${measurementPlanes}];
    uniform float planeOpacities[${measurementPlanes}];
    uniform float planeDepths[${measurementPlanes}];
    uniform float channelBrightness[${channelCount}];
    uniform float channelFocus[${channelCount}];
    uniform float waveformAngle;

    flat out float vBrightness;
    flat out float vElectrodeU;
    flat out float vElectrodeIdx;
    flat out float vChannelOpacity;
    flat out float vPlaneOpacity;
    flat out float vDepthFactor;
    flat out int vEventRow;
    flat out int vSampleValid;

    void main() {
        int channel = int(instanceChannel.x + 0.5);
        int textureRow = int(instanceChannel.y + 0.5);
        int row = int(instanceChannel.z + 0.5);
        int col = int(instanceChannel.w + 0.5);
        int plane = int(instancePlane + 0.5);
        int slot = planeHistorySlots[plane];
        int slotColumn = slot % historySlotsPerRow;
        int slotRow = slot / historySlotsPerRow;
        int historySample = int(sampleIndex + 0.5);
        uvec4 packedSample = texelFetch(
            historyTexture,
            ivec2(
                slotColumn * ${textureWidth} + historySample,
                slotRow * ${renderChannelCount} + textureRow
            ),
            0
        );
        bool valid = (packedSample.b & uint(${PACKED_ANALYSIS_FLAG_VALID})) != 0u;
        vSampleValid = valid ? 1 : 0;

        float valueMin = float(packedSample.r) / 65535.0;
        float valueMax = float(packedSample.g) / 65535.0;
        float yMin = valueMin * ${measurementHeight.toFixed(1)} - ${(measurementHeight / 2).toFixed(1)};
        float yMax = valueMax * ${measurementHeight.toFixed(1)} - ${(measurementHeight / 2).toFixed(1)};
        if (abs(yMax - yMin) < 0.5 && yMax != yMin) {
            float mid = (yMin + yMax) / 4.0;
            yMax = mid + 0.125;
        }

        float electrodeX = ${left.toFixed(8)} +
            float(col) * ${(electrodeWidth + gapSizeX).toFixed(8)} +
            ${halfElectrodeWidth.toFixed(8)};
        float worldX = electrodeX + position.x * ${electrodeWidth.toFixed(8)} -
            ${halfElectrodeWidth.toFixed(8)};
        float localY = mix(yMin, yMax, position.y);
        if (!valid) {
            worldX = 0.0;
            localY = 0.0;
        }

        float cosAngle = cos(waveformAngle);
        float sinAngle = sin(waveformAngle);
        float rowBaseZ = ${back.toFixed(8)} +
            float(row) * ${(electrodeDepth + gapSizeZ).toFixed(8)} +
            ${halfElectrodeDepth.toFixed(8)};
        vec3 worldPosition = vec3(
            worldX,
            localY * cosAngle,
            rowBaseZ + planePositions[plane] - localY * sinAngle
        );

        gl_Position = projectionMatrix * viewMatrix * vec4(worldPosition, 1.0);
        vBrightness = channelBrightness[channel];
        vElectrodeU = (float(historySample) + 0.5) / ${textureWidth.toFixed(1)};
        vElectrodeIdx = float(col);
        vChannelOpacity = channelFocus[channel];
        vPlaneOpacity = planeOpacities[plane];
        vDepthFactor = planeDepths[plane];
        vEventRow = slot * ${gridSize} + row;
    }
`;

// Preserve the original depth tint and brightness flash, while reading localized
// spike flashes from the event ring texture instead of per-material uniform arrays.
const packedWaveformFragmentShader = `
    precision highp float;
    precision highp int;

    uniform sampler2D eventTexture;
    uniform vec3 waveformColour;
    uniform float time;

    flat in float vBrightness;
    flat in float vElectrodeU;
    flat in float vElectrodeIdx;
    flat in float vChannelOpacity;
    flat in float vPlaneOpacity;
    flat in float vDepthFactor;
    flat in int vEventRow;
    flat in int vSampleValid;

    out vec4 outputColour;

    void main() {
        if (vSampleValid == 0)
            discard;

        vec3 tintBase = vec3(0.0, 0.3, 0.0);
        vec3 depthTint = mix(tintBase, vec3(1.0), vDepthFactor);
        vec3 baseColor = waveformColour * depthTint +
            (0.1 * tintBase * vDepthFactor);

        float flashIntensity = max(vBrightness - 1.0, 0.0);
        vec3 flashColor = vec3(1.0) * flashIntensity * 0.2 * vDepthFactor;
        vec4 eventMeta = texelFetch(eventTexture, ivec2(0, vEventRow), 0);
        int eventStart = int(eventMeta.r + 0.5);
        int eventCount = int(eventMeta.g + 0.5);

        for (int i = 0; i < ${maxFlashingSpikes}; i++) {
            if (i >= eventCount) break;
            int eventX = 1 + ((eventStart + i) % ${maxFlashingSpikes});
            vec4 spike = texelFetch(eventTexture, ivec2(eventX, vEventRow), 0);
            if (abs(vElectrodeIdx - spike.z) > 0.5) continue;

            float timeSinceSpike = time - spike.y;
            if (timeSinceSpike < 0.0 || timeSinceSpike > 2.0) continue;

            float uvDiff = vElectrodeU - spike.x;
            float sigma = 0.0075;
            float gaussian = exp(-uvDiff * uvDiff / (2.0 * sigma * sigma));
            float timeDecay = exp(-timeSinceSpike * 16.0);
            float intensity = gaussian * timeDecay * flashIntensity * vDepthFactor;
            flashColor += vec3(1.0, 0.94, 0.7) * intensity * 8.0;
        }

        outputColour = vec4(
            baseColor + flashColor,
            vPlaneOpacity * vChannelOpacity
        );
    }
`;

// Global marker instances carry physical history slots. The inverse slot mapping
// keeps their marker attached to the correct moving logical plane after recycling.
const packedMarkerVertexShader = `
    precision highp float;
    precision highp int;

    in vec3 position;
    in vec2 uv;
    in vec4 eventData;

    uniform mat4 projectionMatrix;
    uniform mat4 viewMatrix;
    uniform int historySlotPlanes[${measurementPlanes}];
    uniform float planePositions[${measurementPlanes}];
    uniform float markerOpacities[${measurementPlanes}];
    uniform float waveformAngle;
    uniform float markerAtlasColumn;

    out vec2 vMarkerUv;
    flat out float vMarkerOpacity;

    void main() {
        float historySample = eventData.x;
        float row = eventData.y;
        float col = eventData.z;
        int slot = int(eventData.w + 0.5);
        int plane = historySlotPlanes[slot];
        float electrodeX = ${left.toFixed(8)} +
            col * ${(electrodeWidth + gapSizeX).toFixed(8)} +
            ${halfElectrodeWidth.toFixed(8)};
        float centerX = electrodeX +
            ((historySample + 0.5) / ${textureWidth.toFixed(1)}) * ${electrodeWidth.toFixed(8)} -
            ${halfElectrodeWidth.toFixed(8)};
        float localY = 3.0 + position.y;
        float cosAngle = cos(waveformAngle);
        float sinAngle = sin(waveformAngle);
        float rowBaseZ = ${back.toFixed(8)} +
            row * ${(electrodeDepth + gapSizeZ).toFixed(8)} +
            ${halfElectrodeDepth.toFixed(8)};
        vec3 worldPosition = vec3(
            centerX + position.x,
            localY * cosAngle,
            rowBaseZ + planePositions[plane] - localY * sinAngle
        );

        gl_Position = projectionMatrix * viewMatrix * vec4(worldPosition, 1.0);
        vMarkerUv = vec2((uv.x + markerAtlasColumn) * 0.5, uv.y);
        vMarkerOpacity = markerOpacities[plane];
    }
`;

const packedMarkerFragmentShader = `
    precision highp float;

    uniform sampler2D markerAtlas;
    in vec2 vMarkerUv;
    flat in float vMarkerOpacity;
    out vec4 outputColour;

    void main() {
        vec4 marker = texture(markerAtlas, vMarkerUv);
        outputColour = vec4(marker.rgb, marker.a * vMarkerOpacity);
    }
`;

// Track if WebGL is available
let webglAvailable = true;
let gl, renderer, scene, camera, raycaster, bloomRenderer;

try {
    const rendererResult = createRenderer();
    if (rendererResult) {
        ({ gl, renderer, scene, camera, raycaster, bloomRenderer } = rendererResult);
        refreshAllMarkerColors();
        start();
    } else {
        webglAvailable = false;
        showWebGLError();
    }
} catch (error) {
    console.error('Failed to initialize WebGL renderer:', error);
    webglAvailable = false;
    showWebGLError(error.message);
}

function showWebGLError(errorDetails = null) {
    // Create error message container (but don't insert yet)
    const errorContainer = document.createElement('div');
    errorContainer.id = 'webgl-error';
    errorContainer.innerHTML = `
        <div class="webgl-error-icon">
            <svg width="64" height="64" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 9V13M12 17H12.01M21 12C21 16.9706 16.9706 21 12 21C7.02944 21 3 16.9706 3 12C3 7.02944 7.02944 3 12 3C16.9706 3 21 7.02944 21 12Z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        </div>
        <h2>3D View Unavailable</h2>
        <p>WebGL could not be initialised. This may be because:</p>
        <ul>
            <li>Your browser doesn't support WebGL</li>
            <li>Hardware acceleration is disabled</li>
            <li>Your graphics drivers need updating</li>
            <li>WebGL is blocked by browser settings or extensions</li>
        </ul>
        ${errorDetails ? `<p class="webgl-error-details">Error: ${errorDetails}</p>` : ''}
        <p class="webgl-error-help">
            Try enabling hardware acceleration in your browser settings,
            or use a different browser like Chrome or Firefox.
        </p>
    `;

    function insertError() {
        // Only show the error when 3D mode is active (renderer is visible)
        if (rendererElement && (rendererElement.style.display === 'none' || rendererElement.hidden)) {
            // 3D mode is off — remove the error if it was previously shown
            document.getElementById('webgl-error')?.remove();
            return;
        }

        // Avoid inserting twice
        if (document.getElementById('webgl-error')) return;

        // Hide the renderer element
        if (rendererElement) {
            rendererElement.style.display = 'none';
        }

        // Insert into visualiser container
        if (visualiserContainer) {
            visualiserContainer.appendChild(errorContainer);
        }

        // Hide zoom control
        const zoomControl = document.getElementById('zoom-control');
        if (zoomControl) {
            zoomControl.style.display = 'none';
        }
    }

    // Show immediately if already visible (e.g. /mea/ page), otherwise wait
    // for the renderer to become visible when the user switches to 3D mode
    insertError();
    rendererElement?.addEventListener('visibilitychange', insertError);
}

// Helper function to find row and col for a given channel
function getRowColForChannel(channel) {
    for (let row = 0; row < gridSize; row++) {
        for (let col = 0; col < gridSize; col++) {
            if (rowColChannelLayout[row][col] === channel) {
                return { row, col };
            }
        }
    }
    return null;
}

// Apply focus on channels from URL parameter
function applyFocusOnChannels() {
    if (!focusOnChannels || focusOnChannels.length === 0) {
        return;
    }

    // Filter out disconnected channels and channels that don't exist
    const validChannels = focusOnChannels.filter(ch =>ch >= 0 && ch < 64);

    if (validChannels.length === 0) {
        console.warn('No valid channels to focus on:', focusOnChannels);
        return;
    }

    if (validChannels.length === 1) {
        // Single channel: zoom to 80% (same as right-click)
        const channel = validChannels[0];
        const { row, col } = getRowColForChannel(channel);

        if (row === null || col === null) {
            console.warn(`Could not find row/col for channel ${channel}`);
            return;
        }

        const electrode = grid[col][row].electrode;

        // Get electrode world position
        const electrodeWorldPos = new THREE.Vector3();
        electrode.getWorldPosition(electrodeWorldPos);

        // Calculate zoom camera position at 80%
        const zoomedCameraPos = {
            x: electrodeWorldPos.x + rightClickZoomLevel.pos.x,
            y: rightClickZoomLevel.pos.y,
            z: electrodeWorldPos.z + rightClickZoomLevel.pos.z
        };

        const zoomedLookAt = {
            x: electrodeWorldPos.x + rightClickZoomLevel.lookAt.x,
            y: rightClickZoomLevel.lookAt.y,
            z: electrodeWorldPos.z + rightClickZoomLevel.lookAt.z
        };

        // Set up zoom state
        zoomedElectrode        = electrode;
        zoomedElectrodeGridPos = { row, col };
        isFreeCameraMode       = false;
        freeCameraPosition     = null;
        zoomLevels.current     = {
            pos   : { ...rightClickZoomLevel.pos },
            lookAt: { ...rightClickZoomLevel.lookAt }
        };
        currentZoom            = 0.8;

        // Set camera position directly (no animation on initial load)
        camera.position.set(zoomedCameraPos.x, zoomedCameraPos.y, zoomedCameraPos.z);
        camera.lookAt(zoomedLookAt.x, zoomedLookAt.y, zoomedLookAt.z);

        // Set bloom and tilt-shift
        setBloomStrength(interpolate(minBloomStrength, maxBloomStrength, currentZoom));
        setTiltShiftStrength(interpolate(minTiltShiftStrength, maxTiltShiftStrength, currentZoom));

        showZoomControl(80);

        console.log(`Focused on channel ${channel} at position (${row}, ${col})`);
    } else {
        // Multiple channels: find bounding box and calculate appropriate zoom
        const positions = [];

        for (const channel of validChannels) {
            const { row, col } = getRowColForChannel(channel);

            if (row === null || col === null) {
                console.warn(`Could not find row/col for channel ${channel}`);
                continue;
            }

            const electrode = grid[col][row].electrode;
            const worldPos = new THREE.Vector3();
            electrode.getWorldPosition(worldPos);
            positions.push({ x: worldPos.x, z: worldPos.z });
        }

        if (positions.length === 0) {
            console.warn('No valid electrode positions found');
            return;
        }

        // Calculate bounding box
        let minX = Infinity, maxX = -Infinity;
        let minZ = Infinity, maxZ = -Infinity;

        for (const pos of positions) {
            minX = Math.min(minX, pos.x);
            maxX = Math.max(maxX, pos.x);
            minZ = Math.min(minZ, pos.z);
            maxZ = Math.max(maxZ, pos.z);
        }

        // Calculate center point
        const centerX = (minX + maxX) / 2;
        const centerZ = (minZ + maxZ) / 2;

        // Calculate required viewing area with some padding
        const requiredWidth = (maxX - minX) * 3;
        const requiredDepth = (maxZ - minZ) * 2.5;

        // Calculate the zoom level needed to fit the bounding box
        // We need to work backwards from the camera field of view
        // At different zoom levels, the camera sees different areas

        // The camera's field of view determines how much area is visible at a given distance
        // We need to find the zoom level where the visible area >= required area

        // Using camera FOV and position to calculate visible dimensions at y=0 plane
        const fovRadians = (cameraBaseFovDeg * Math.PI) / 180;

        // Binary search for the appropriate zoom level
        let lowZoom = 0.0;
        let highZoom = 1.0;
        let bestZoom = 0.0;
        const iterations = 20; // Binary search iterations for precision

        for (let i = 0; i < iterations; i++) {
            const testZoom = (lowZoom + highZoom) / 2;
            const testZoomState = interpolateZoom(testZoom);

            // Calculate visible area at this zoom level
            const cameraHeight = testZoomState.pos.y;
            const lookAtHeight = testZoomState.lookAt.y;
            const effectiveHeight = cameraHeight - lookAtHeight;

            // Visible height at y=0 plane
            const visibleHeight = 2 * effectiveHeight * Math.tan(fovRadians / 2);

            // Aspect ratio
            const aspect = window.innerWidth / window.innerHeight;
            const visibleWidth = visibleHeight * aspect;

            // Check if this zoom level fits our required area
            if (visibleWidth >= requiredWidth && visibleHeight >= requiredDepth) {
                // This zoom level works, try zooming in more
                bestZoom = testZoom;
                lowZoom = testZoom;
            } else {
                // Need to zoom out more
                highZoom = testZoom;
            }
        }

        if (bestZoom > 0.01) {
            // Apply the calculated zoom level
            const finalZoomState = interpolateZoom(bestZoom);

            // Set up free camera mode at the center point
            zoomedElectrode = null;
            zoomedElectrodeGridPos = null;
            isFreeCameraMode = true;
            freeCameraPosition = { x: centerX, z: centerZ };
            zoomLevels.current = {
                pos: { ...finalZoomState.pos },
                lookAt: { ...finalZoomState.lookAt }
            };
            currentZoom = bestZoom;

            // Calculate final camera position
            const finalCameraPos = {
                x: centerX + finalZoomState.pos.x,
                y: finalZoomState.pos.y,
                z: centerZ + finalZoomState.pos.z
            };

            const finalLookAt = {
                x: centerX + finalZoomState.lookAt.x,
                y: finalZoomState.lookAt.y,
                z: centerZ + finalZoomState.lookAt.z
            };

            // Set camera position directly (no animation on initial load)
            camera.position.set(finalCameraPos.x, finalCameraPos.y, finalCameraPos.z);
            camera.lookAt(finalLookAt.x, finalLookAt.y, finalLookAt.z);

            // Set bloom and tilt-shift
            setBloomStrength(interpolate(minBloomStrength, maxBloomStrength, currentZoom));
            setTiltShiftStrength(interpolate(minTiltShiftStrength, maxTiltShiftStrength, currentZoom));

            showZoomControl(bestZoom * 100);

            console.log(`Focused on ${validChannels.length} channels at center (${centerX.toFixed(1)}, ${centerZ.toFixed(1)}) with zoom ${(bestZoom * 100).toFixed(1)}%`);
        }
        else {
            console.log('Calculated zoom level is too close to default view; no zoom applied.');
        }
    }

    // Apply opacity reduction to non-focused channels
    applyChannelOpacity(validChannels);
}

// Apply opacity to channels based on focus
function applyChannelOpacity(focusedChannels) {
    const focusedSet = new Set(focusedChannels);
    const dimmedOpacity = 0.35;
    const fullOpacity = 1.0;

    for (const channel of renderChannels)
        channelFocus[channel] = focusedSet.has(channel)
            ? fullOpacity
            : dimmedOpacity;
}

function start() {
    doRendererLayout();
    window.addEventListener('resize', doRendererLayout, false);
    window.addEventListener('visualiser-layout-change', doRendererLayout, false);
    if (window.visualViewport) {
        window.visualViewport.addEventListener('resize', doRendererLayout, false);
    }
    window.addEventListener('keydown', onKeyDown, false);
    window.addEventListener('wheel', onWheel, { passive: false });
    window.addEventListener('mousedown', onMouseDown, false);
    window.addEventListener('mousemove', onMouseMove, false);
    window.addEventListener('mouseup', onMouseUp, false);
    createTooltip();
    createMea();
    applyFocusOnChannels();
    continueAnimation();

    // Listen for changes in the DPI so we can do a renderer layout
    function listenOnDevicePixelRatio() {
        function onChange() {
            doRendererLayout();
            listenOnDevicePixelRatio();
        }
        matchMedia(
            `(resolution: ${devicePixelRatio}dppx)`
        ).addEventListener("change", onChange, { once: true });
    }
    listenOnDevicePixelRatio();

    rendererElement.addEventListener(
        'visibilitychange',
        function () {
            const zoomControl = document.getElementById('zoom-control');
            if (rendererElement.style.display === 'none' || rendererElement.hidden)
            {
                stopAnimation();
                bloomRenderer.setDebugVisible(false);
                if (zoomControl)
                    zoomControl.style.display = 'none'; // Use display property to prevent animation
            }
            else
            {
                bloomRenderer.setDebugVisible(true);
                continueAnimation();
                doRendererLayout();
                if (zoomControl)
                    zoomControl.style.display = 'flex';
            }
        });

    // Initialize zoom slider
    const zoomSlider = document.getElementById('zoom-slider');

    if (zoomSlider) {
        zoomSlider.addEventListener('input', (e) => {
            const value = parseFloat(e.target.value);
            if (value <= 0)
                zoomOutToDefaultView();
            else
                updateZoomFromSlider(value);
        });
    }

    const dcOffsetCorrectionCheckbox = document.getElementById('dc-offset-correction');
    if (dcOffsetCorrectionCheckbox && urlParams.get('enableDcToggle') != null) {
        dcOffsetCorrectionCheckbox.classList.remove('hidden');
        const dcOffsetCorrectionCheckboxLabel = document.getElementById('dc-offset-correction-label');
        dcOffsetCorrectionCheckboxLabel?.classList.remove('hidden');
    }
}

function continueAnimation() {
    stopAnimation();
    resetMeaPlanePositions();
    firstTimestamp     = undefined;
    lastTimestamp      = undefined;
    animationRequestId = requestAnimationFrame(render);
}

// Adaptive quality monitoring - call this each frame with frame time
function updateAdaptiveQuality(frameTimeMs) {
    if (!adaptiveQualityEnabled) return;

    const state = adaptiveQualityState;
    const now = performance.now();

    // Add frame time to history
    state.frameTimeHistory.push(frameTimeMs);
    if (state.frameTimeHistory.length > state.historySize) {
        state.frameTimeHistory.shift();
    }

    // Need enough samples before making decisions
    if (state.frameTimeHistory.length < state.historySize) return;

    // Check cooldown
    if (now - state.lastQualityChange < state.qualityCooldownMs) return;

    // Calculate average frame time
    const avgFrameTime = state.frameTimeHistory.reduce((a, b) => a + b, 0) / state.frameTimeHistory.length;

    // Determine if we should change quality
    const qualityOrder = ['low', 'medium', 'high'];
    const currentIndex = qualityOrder.indexOf(state.currentLevel);

    let targetLevel = state.currentLevel;

    if (avgFrameTime > state.degradeThreshold && currentIndex > 0) {
        // Performance is poor, try to degrade quality
        state.stableFrameCount++;
        if (state.stableFrameCount >= state.stableFramesNeeded) {
            targetLevel = qualityOrder[currentIndex - 1];
        }
    } else if (avgFrameTime < state.upgradeThreshold && currentIndex < qualityOrder.length - 1) {
        // Performance is good, try to upgrade quality
        state.stableFrameCount++;
        if (state.stableFrameCount >= state.stableFramesNeeded) {
            targetLevel = qualityOrder[currentIndex + 1];
        }
    } else {
        // Performance is acceptable, reset stable counter
        state.stableFrameCount = 0;
    }

    // Apply quality change if needed
    if (targetLevel !== state.currentLevel) {
        console.log(`Adaptive Quality: Changing from '${state.currentLevel}' to '${targetLevel}' (avg frame time: ${avgFrameTime.toFixed(2)}ms)`);

        const previousSettings = currentQualitySettings;
        state.currentLevel = targetLevel;
        state.lastQualityChange = now;
        state.stableFrameCount = 0;
        state.frameTimeHistory = []; // Reset history after change

        // Apply new quality settings
        currentQualitySettings = qualitySettings[targetLevel];

        // Update raycast throttle for tooltip responsiveness
        raycastThrottleMs = currentQualitySettings.raycastThrottleMs;

        // Update tilt-shift enabled state (the shader tap count can't change without recreating materials)
        // But we can disable/enable tilt-shift entirely
        if (!currentQualitySettings.tiltShiftEnabled) {
            setTiltShiftStrength(0);
        }

        // Regenerate marker textures if texture size or anisotropy changed
        if (previousSettings.markerTextureSize !== currentQualitySettings.markerTextureSize ||
            previousSettings.maxAnisotropy !== currentQualitySettings.maxAnisotropy) {
            console.log(`Adaptive Quality: Regenerating marker textures (${previousSettings.markerTextureSize} -> ${currentQualitySettings.markerTextureSize})`);
            refreshAllMarkerColors();
        }
    }
}

function createPackedDataTexture(data, width, height, format, type, internalFormat) {
    const texture = new THREE.DataTexture(data, width, height, format, type);
    texture.internalFormat = internalFormat;
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.wrapS = THREE.ClampToEdgeWrapping;
    texture.wrapT = THREE.ClampToEdgeWrapping;
    texture.generateMipmaps = false;
    texture.flipY = false;
    texture.unpackAlignment = 1;
    texture.needsUpdate = true;
    return texture;
}

// Dirty bounds are kept independently for both ping-pong textures. A CPU write
// marks both copies dirty, and each copy clears its own range after upload.
function createDirtyRanges(textureCount, rangeCount, cleanStart) {
    const starts = [];
    const ends = [];
    for (let textureIndex = 0; textureIndex < textureCount; textureIndex++) {
        starts.push(new Int32Array(rangeCount).fill(cleanStart));
        ends.push(new Int32Array(rangeCount));
    }
    return { starts, ends };
}

// Allocate CPU storage, two history textures, and two event textures. Several
// physical history slots may share a texture row. A slot is always a contiguous
// `textureWidth` by `renderChannelCount` rectangle, which lets uploads remain
// rectangular even when the complete history is tiled for GPU size limits.
function initialisePackedTextureState() {
    const maxTextureSize = renderer.capabilities.maxTextureSize;
    const slotsPerRow = Math.min(
        measurementPlanes,
        Math.max(1, Math.floor(maxTextureSize / textureWidth))
    );
    const slotRowCount = Math.ceil(measurementPlanes / slotsPerRow);
    const historyTextureWidth = textureWidth * slotsPerRow;
    const historyTextureHeight = renderChannelCount * slotRowCount;
    if (historyTextureHeight > maxTextureSize)
        throw new Error(
            `Packed history texture ${historyTextureWidth}x${historyTextureHeight} ` +
            `exceeds GPU limit ${maxTextureSize}`
        );

    const historyData = new Uint16Array(
        historyTextureWidth * historyTextureHeight * 4
    );
    const eventData = new Float32Array(eventTextureWidth * eventTextureRows * 4);

    packedHistoryState = {
        data: historyData, // Canonical CPU image shared by both GPU copies.
        textures: [0, 1].map(() => createPackedDataTexture(
            historyData,
            historyTextureWidth,
            historyTextureHeight,
            THREE.RGBAIntegerFormat,
            THREE.UnsignedShortType,
            'RGBA16UI'
        )),
        currentTexture: 0, // Safe upload target and next render source.
        width: historyTextureWidth,
        height: historyTextureHeight,
        slotsPerRow,
        dirty: createDirtyRanges(2, measurementPlanes, textureWidth),
        // Exact-sized staging buffers are cached by upload width. Some WebGL
        // drivers use the backing array size when repacking texture rows, so an
        // oversized buffer can make one channel block overwrite another.
        stagingByWidth: new Map(),
    };

    packedEventState = {
        data: eventData, // Metadata and payload rows for every slot/grid row.
        textures: [0, 1].map(() => createPackedDataTexture(
            eventData,
            eventTextureWidth,
            eventTextureRows,
            THREE.RGBAFormat,
            THREE.FloatType,
            'RGBA32F'
        )),
        starts: new Uint8Array(eventTextureRows), // CPU ring start per row.
        counts: new Uint8Array(eventTextureRows), // Live event count per row.
        currentTexture: 0,
        dirty: createDirtyRanges(2, eventTextureRows, eventTextureWidth),
    };

    // Create both ping-pong texture objects before the first live frame. The
    // first marker can otherwise be the first frame that makes the renderer
    // initialise one of these shared GPU resources.
    for (const texture of packedHistoryState.textures)
        renderer.initTexture(texture);
    for (const texture of packedEventState.textures)
        renderer.initTexture(texture);
    renderer.resetState();
}

// Restore the initial one-to-one logical-plane and physical-slot mapping.
function resetPlaneHistorySlotMapping() {
    for (let plane = 0; plane < measurementPlanes; plane++) {
        planeHistorySlots[plane] = plane;
        historySlotPlanes[plane] = plane;
    }
}

// `start` is inclusive and `end` is exclusive. Marking both textures is required
// because the textures alternate between being sampled and being updated.
function markPackedRangeDirty(state, rangeIndex, start, end) {
    for (let textureIndex = 0; textureIndex < 2; textureIndex++) {
        state.dirty.starts[textureIndex][rangeIndex] = Math.min(
            state.dirty.starts[textureIndex][rangeIndex],
            start
        );
        state.dirty.ends[textureIndex][rangeIndex] = Math.max(
            state.dirty.ends[textureIndex][rangeIndex],
            end
        );
    }
}

// The first texel in every event row is ring metadata. It is kept in the same
// texture as event payloads so the fragment shader needs only one sampler.
function setEventMetadata(eventRow) {
    const metaOffset = eventRow * eventTextureWidth * 4;
    packedEventState.data[metaOffset + 0] = packedEventState.starts[eventRow];
    packedEventState.data[metaOffset + 1] = packedEventState.counts[eventRow];
    markPackedRangeDirty(packedEventState, eventRow, 0, 1);
}

// Append a waveform flash to the fixed 32-entry FIFO for one slot and grid row.
// When full, the oldest event is overwritten and the metadata start advances.
function appendPackedFlashEvent(slot, row, col, sample, elapsedTime) {
    const eventRow = slot * gridSize + row;
    let start = packedEventState.starts[eventRow];
    let count = packedEventState.counts[eventRow];

    if (count === maxFlashingSpikes) {
        start = (start + 1) % maxFlashingSpikes;
        count--;
    }

    const eventIndex = (start + count) % maxFlashingSpikes;
    const eventX = eventIndex + 1;
    const offset = (eventRow * eventTextureWidth + eventX) * 4;
    packedEventState.data[offset + 0] = (sample + 0.5) / textureWidth;
    packedEventState.data[offset + 1] = elapsedTime;
    packedEventState.data[offset + 2] = col;
    packedEventState.data[offset + 3] = 1;
    packedEventState.starts[eventRow] = start;
    packedEventState.counts[eventRow] = count + 1;
    setEventMetadata(eventRow);
    markPackedRangeDirty(packedEventState, eventRow, eventX, eventX + 1);
}

// Expiry changes ring metadata only. Stale payload texels can remain because the
// shader reads exactly `eventCount` records starting at `eventStart`.
function expirePackedFlashEvents(elapsedTime) {
    for (let eventRow = 0; eventRow < eventTextureRows; eventRow++) {
        let start = packedEventState.starts[eventRow];
        let count = packedEventState.counts[eventRow];
        const originalCount = count;

        while (count > 0) {
            const eventOffset = (
                eventRow * eventTextureWidth + 1 + start
            ) * 4;
            if (elapsedTime - packedEventState.data[eventOffset + 1] < 2.0)
                break;
            start = (start + 1) % maxFlashingSpikes;
            count--;
        }

        if (count !== originalCount) {
            packedEventState.starts[eventRow] = start;
            packedEventState.counts[eventRow] = count;
            setEventMetadata(eventRow);
        }
    }
}

// Test an axis-aligned world-space box against one homogeneous clip plane. The
// centre/extents form avoids allocating Box3, Plane, or Vector objects per test.
// `clipWFactor` expands the side plane beyond normal NDC bounds when above 1.
function packedBoundsOutsideClipPlane(
    centerX,
    centerY,
    centerZ,
    extentX,
    extentY,
    extentZ,
    clipXFactor,
    clipYFactor,
    clipWFactor
) {
    const elements = packedCullClipMatrix.elements;
    const planeX = clipXFactor * elements[0] +
        clipYFactor * elements[1] + clipWFactor * elements[3];
    const planeY = clipXFactor * elements[4] +
        clipYFactor * elements[5] + clipWFactor * elements[7];
    const planeZ = clipXFactor * elements[8] +
        clipYFactor * elements[9] + clipWFactor * elements[11];
    const planeW = clipXFactor * elements[12] +
        clipYFactor * elements[13] + clipWFactor * elements[15];
    const distance = planeX * centerX + planeY * centerY +
        planeZ * centerZ + planeW;
    const radius = Math.abs(planeX) * extentX +
        Math.abs(planeY) * extentY + Math.abs(planeZ) * extentZ;
    return distance + radius < 0;
}

// Deliberately test left, right, top, and bottom only. The MEA remains inside
// the camera near/far range, so omitting those planes is safer and conservative.
function packedBoundsIntersectCameraSides(
    centerX,
    centerY,
    centerZ,
    extentX,
    extentY,
    extentZ,
    margin
) {
    const clipWFactor = 1 + margin;
    return !packedBoundsOutsideClipPlane(
        centerX, centerY, centerZ,
        extentX, extentY, extentZ,
        1, 0, clipWFactor
    ) && !packedBoundsOutsideClipPlane(
        centerX, centerY, centerZ,
        extentX, extentY, extentZ,
        -1, 0, clipWFactor
    ) && !packedBoundsOutsideClipPlane(
        centerX, centerY, centerZ,
        extentX, extentY, extentZ,
        0, 1, clipWFactor
    ) && !packedBoundsOutsideClipPlane(
        centerX, centerY, centerZ,
        extentX, extentY, extentZ,
        0, -1, clipWFactor
    );
}

// Compact the immutable channel-plane instance list into the GPU-facing prefix.
// Previously visible instances use the larger exit margin and therefore remain
// present longer than previously hidden instances need to enter. Source order is
// retained because the waveform material is transparent.
function updatePackedInstanceVisibility(waveformAngle) {
    if (!packedWaveformInstances || !packedWaveformMesh)
        return;

    if (frustumCullingEnabled) {
        camera.updateMatrixWorld();
        packedCullClipMatrix.multiplyMatrices(
            camera.projectionMatrix,
            camera.matrixWorldInverse
        );
    }

    const sourceChannels = packedWaveformInstances.sourceChannels;
    const sourcePlanes = packedWaveformInstances.sourcePlanes;
    const renderChannels = packedWaveformInstances.channelAttribute.array;
    const renderPlanes = packedWaveformInstances.planeAttribute.array;
    const previousVisibleCount = packedWaveformInstances.visibleCount;
    // The shader can generate any value across the configured waveform height.
    // Rotate that maximum range into Y/Z, then add enough padding for the 6x6
    // marker quads and numerical error. Bounds never depend on current samples.
    const heightExtent = measurementHeight / 2;
    const extentX = halfElectrodeWidth + frustumCullWorldPadding;
    const extentY = Math.abs(Math.cos(waveformAngle)) * heightExtent +
        frustumCullWorldPadding;
    const extentZ = Math.abs(Math.sin(waveformAngle)) * heightExtent +
        frustumCullWorldPadding;
    let visibleCount = 0;
    let attributesChanged = false;

    for (let sourceIndex = 0;
        sourceIndex < packedWaveformInstances.count;
        sourceIndex++
    ) {
        const sourceChannelOffset = sourceIndex * 4;
        const channel = Math.round(sourceChannels[sourceChannelOffset]);
        const row = Math.round(sourceChannels[sourceChannelOffset + 2]);
        const col = Math.round(sourceChannels[sourceChannelOffset + 3]);
        const plane = Math.round(sourcePlanes[sourceIndex]);
        const visibilityIndex = plane * channelCount + channel;
        let visible = true;

        if (frustumCullingEnabled) {
            const centerX = left + col * (electrodeWidth + gapSizeX) +
                halfElectrodeWidth;
            const centerZ = back + row * (electrodeDepth + gapSizeZ) +
                halfElectrodeDepth + planePositions[plane];
            const margin = packedChannelPlaneVisibility[visibilityIndex]
                ? frustumCullExitMargin
                : frustumCullEnterMargin;
            visible = packedBoundsIntersectCameraSides(
                centerX,
                0,
                centerZ,
                extentX,
                extentY,
                extentZ,
                margin
            );
        }

        packedChannelPlaneVisibility[visibilityIndex] = visible ? 1 : 0;
        if (!visible)
            continue;

        const renderChannelOffset = visibleCount * 4;
        for (let component = 0; component < 4; component++) {
            const value = sourceChannels[sourceChannelOffset + component];
            if (renderChannels[renderChannelOffset + component] !== value)
                attributesChanged = true;
            renderChannels[renderChannelOffset + component] = value;
        }
        if (renderPlanes[visibleCount] !== plane)
            attributesChanged = true;
        renderPlanes[visibleCount] = plane;
        visibleCount++;
    }

    if (visibleCount !== previousVisibleCount)
        attributesChanged = true;
    packedWaveformInstances.visibleCount = visibleCount;
    packedWaveformInstances.geometry.instanceCount = visibleCount;
    packedWaveformMesh.visible = visibleCount > 0;

    if (attributesChanged && visibleCount > 0) {
        packedWaveformInstances.channelAttribute.addUpdateRange(
            0,
            visibleCount * 4
        );
        packedWaveformInstances.channelAttribute.needsUpdate = true;
        packedWaveformInstances.planeAttribute.addUpdateRange(0, visibleCount);
        packedWaveformInstances.planeAttribute.needsUpdate = true;
    }
}

// Marker `data` is the canonical event list. Do not append directly to the
// render attribute because culled events must survive and reappear later.
function appendPackedMarker(type, sample, row, col, slot) {
    const buffer = packedMarkerBuffers[type];
    if (!buffer || buffer.count >= buffer.capacity)
        return;

    const offset = buffer.count * 4;
    buffer.data[offset + 0] = sample;
    buffer.data[offset + 1] = row;
    buffer.data[offset + 2] = col;
    buffer.data[offset + 3] = slot;
    buffer.count++;
}

// A physical slot owns its markers for exactly the lifetime of that history
// slot. Stable compaction preserves the relative order of surviving markers.
function removePackedMarkersForSlot(slot) {
    for (const type of ['spike', 'stim']) {
        const buffer = packedMarkerBuffers[type];
        if (!buffer) continue;

        const data = buffer.data;
        let writeIndex = 0;
        for (let readIndex = 0; readIndex < buffer.count; readIndex++) {
            const readOffset = readIndex * 4;
            if (Math.round(data[readOffset + 3]) === slot)
                continue;
            if (writeIndex !== readIndex)
                data.copyWithin(writeIndex * 4, readOffset, readOffset + 4);
            writeIndex++;
        }

        if (writeIndex !== buffer.count) {
            buffer.count = writeIndex;
        }
    }
}

// Build the visible prefix of each marker attribute from its canonical list.
// Visibility is shared with the waveform channel-plane bounds, which already
// include marker padding. Only changed prefixes are uploaded to the GPU.
function flushPackedMarkerBuffers() {
    for (const type of ['spike', 'stim']) {
        const buffer = packedMarkerBuffers[type];
        const mesh = packedMarkerMeshes[type];
        if (!buffer || !mesh) continue;

        const renderData = buffer.attribute.array;
        let visibleCount = 0;
        let attributeChanged = false;
        for (let readIndex = 0; readIndex < buffer.count; readIndex++) {
            const readOffset = readIndex * 4;
            const row = Math.round(buffer.data[readOffset + 1]);
            const col = Math.round(buffer.data[readOffset + 2]);
            const slot = Math.round(buffer.data[readOffset + 3]);
            const plane = historySlotPlanes[slot];
            const channel = rowColChannelLayout[row][col];
            const visibilityIndex = plane * channelCount + channel;
            if (!packedChannelPlaneVisibility[visibilityIndex])
                continue;

            const renderOffset = visibleCount * 4;
            for (let component = 0; component < 4; component++) {
                const value = buffer.data[readOffset + component];
                if (renderData[renderOffset + component] !== value)
                    attributeChanged = true;
                renderData[renderOffset + component] = value;
            }
            visibleCount++;
        }

        if (visibleCount !== buffer.visibleCount)
            attributeChanged = true;
        buffer.visibleCount = visibleCount;
        buffer.geometry.instanceCount = visibleCount;
        mesh.visible = visibleCount > 0;
        if (attributeChanged && visibleCount > 0) {
            buffer.attribute.addUpdateRange(0, visibleCount * 4);
            buffer.attribute.needsUpdate = true;
        }
    }
}

// Clear every resource owned by a recycled physical slot: waveform texels,
// flash FIFO metadata, and persistent marker records.
function clearPackedHistorySlot(slot) {
    const slotColumn = slot % packedHistoryState.slotsPerRow;
    const slotRow = Math.floor(slot / packedHistoryState.slotsPerRow);
    const slotX = slotColumn * textureWidth;
    const textureY = slotRow * renderChannelCount;
    for (let textureRow = 0; textureRow < renderChannelCount; textureRow++) {
        const start = (
            (textureY + textureRow) * packedHistoryState.width + slotX
        ) * 4;
        packedHistoryState.data.fill(0, start, start + textureWidth * 4);
    }
    markPackedRangeDirty(packedHistoryState, slot, 0, textureWidth);

    for (let row = 0; row < gridSize; row++) {
        const eventRow = slot * gridSize + row;
        packedEventState.starts[eventRow] = 0;
        packedEventState.counts[eventRow] = 0;
        setEventMetadata(eventRow);
    }
    removePackedMarkersForSlot(slot);
}

// Rotate logical-to-physical mappings instead of copying plane-sized texture
// regions. The oldest physical slot is cleared and becomes the new front slot.
function recyclePackedPlaneSlots(count) {
    for (let cycle = 0; cycle < count; cycle++) {
        const recycledSlot = planeHistorySlots[0];
        planeHistorySlots.copyWithin(0, 1);
        planeHistorySlots[measurementPlanes - 1] = recycledSlot;
        clearPackedHistorySlot(recycledSlot);
    }

    for (let plane = 0; plane < measurementPlanes; plane++)
        historySlotPlanes[planeHistorySlots[plane]] = plane;
}

// Convert channel-major packed analysis into the history texture layout.
// Analysis samples are [minimum, maximum, flags, reserved] Uint16 values. The
// packed texture retains physical channel numbers in instance metadata and
// brightness/focus uniform arrays.
function writePackedAnalysis(
    operationCount,
    analysisCount,
    analysisStride,
    analysisData,
    elapsedTime
) {
    let analysisIndex = 0;

    for (let operationIndex = 0; operationIndex < operationCount; operationIndex++) {
        const plane = drawOperationPlanes[operationIndex];
        const drawStart = drawOperationPositions[operationIndex];
        const drawAmount = drawOperationAmounts[operationIndex];
        const slot = planeHistorySlots[plane];
        const slotColumn = slot % packedHistoryState.slotsPerRow;
        const slotRow = Math.floor(slot / packedHistoryState.slotsPerRow);
        const slotX = slotColumn * textureWidth;
        const textureY = slotRow * renderChannelCount;
        markPackedRangeDirty(
            packedHistoryState,
            slot,
            drawStart,
            drawStart + drawAmount
        );

        for (let drawOffset = 0; drawOffset < drawAmount; drawOffset++) {
            const drawX = drawStart + drawOffset;
            const sampleIndex = analysisIndex++;

            for (let textureRow = 0; textureRow < renderChannelCount; textureRow++) {
                const channel = renderChannels[textureRow];
                const destination = (
                    (textureY + textureRow) * packedHistoryState.width +
                    slotX + drawX
                ) * 4;

                if (sampleIndex >= analysisCount) {
                    packedHistoryState.data.fill(0, destination, destination + 4);
                    continue;
                }

                const source = ((channel * analysisStride) + sampleIndex) * 4;
                const flags = analysisData[source + 2];
                packedHistoryState.data[destination + 0] = analysisData[source + 0];
                packedHistoryState.data[destination + 1] = analysisData[source + 1];
                packedHistoryState.data[destination + 2] = flags;
                packedHistoryState.data[destination + 3] = 0;

                if (!(flags & (PACKED_ANALYSIS_FLAG_SPIKE | PACKED_ANALYSIS_FLAG_STIM)))
                    continue;

                const row = channelRows[channel];
                const col = channelCols[channel];
                if (flags & PACKED_ANALYSIS_FLAG_SPIKE) {
                    appendPackedMarker('spike', drawX, row, col, slot);
                    appendPackedFlashEvent(slot, row, col, drawX, elapsedTime);
                    channelBrightness[channel] = flashBrightness;
                }
                if (flags & PACKED_ANALYSIS_FLAG_STIM)
                    appendPackedMarker('stim', drawX, row, col, slot);
            }
        }
    }
}

function uploadPackedTextures() {
    if (!packedHistoryState || !packedEventState)
        return;

    // The current ping-pong texture was not sampled last frame. Upload one tight
    // rectangle per changed physical slot. Raw texSubImage2D avoids a full
    // DataTexture upload and avoids one upload per channel row. The staging array
    // repacks strided CPU rows into the contiguous rectangle WebGL expects.
    // Reset Three.js state afterwards because raw GL bindings bypass its cache.
    // This follows the synchronization design in activity-webgl-renderer.mjs.
    const textureIndex = packedHistoryState.currentTexture;
    const historyStarts = packedHistoryState.dirty.starts[textureIndex];
    const historyEnds = packedHistoryState.dirty.ends[textureIndex];
    const eventStarts = packedEventState.dirty.starts[textureIndex];
    const eventEnds = packedEventState.dirty.ends[textureIndex];
    let hasPendingUpload = false;
    for (let slot = 0; slot < measurementPlanes && !hasPendingUpload; slot++)
        hasPendingUpload = historyEnds[slot] > historyStarts[slot];
    for (let eventRow = 0; eventRow < eventTextureRows && !hasPendingUpload; eventRow++)
        hasPendingUpload = eventEnds[eventRow] > eventStarts[eventRow];
    if (!hasPendingUpload)
        return;

    const glContext = renderer.getContext();

    const historyTexture = packedHistoryState.textures[textureIndex];
    renderer.initTexture(historyTexture);
    const historyHandle = renderer.properties.get(historyTexture).__webglTexture;
    glContext.activeTexture(glContext.TEXTURE0);
    glContext.bindTexture(glContext.TEXTURE_2D, historyHandle);
    glContext.pixelStorei(glContext.UNPACK_ALIGNMENT, 1);
    glContext.pixelStorei(glContext.UNPACK_ROW_LENGTH, 0);
    glContext.pixelStorei(glContext.UNPACK_SKIP_PIXELS, 0);
    glContext.pixelStorei(glContext.UNPACK_SKIP_ROWS, 0);

    for (let slot = 0; slot < measurementPlanes; slot++) {
        const start = historyStarts[slot];
        const end = historyEnds[slot];
        if (end <= start) continue;

        const width = end - start;
        const valueCount = width * 4;
        let staging = packedHistoryState.stagingByWidth.get(width);
        if (!staging) {
            staging = new Uint16Array(valueCount * renderChannelCount);
            packedHistoryState.stagingByWidth.set(width, staging);
        }
        const slotColumn = slot % packedHistoryState.slotsPerRow;
        const slotRow = Math.floor(slot / packedHistoryState.slotsPerRow);
        const slotX = slotColumn * textureWidth;
        const textureY = slotRow * renderChannelCount;
        for (let textureRow = 0; textureRow < renderChannelCount; textureRow++) {
            const source = (
                (textureY + textureRow) * packedHistoryState.width +
                slotX + start
            ) * 4;
            staging.set(
                packedHistoryState.data.subarray(source, source + valueCount),
                textureRow * valueCount
            );
        }

        glContext.texSubImage2D(
            glContext.TEXTURE_2D,
            0,
            slotX + start,
            textureY,
            width,
            renderChannelCount,
            glContext.RGBA_INTEGER,
            glContext.UNSIGNED_SHORT,
            staging
        );
        historyStarts[slot] = textureWidth;
        historyEnds[slot] = 0;
    }

    const eventTexture = packedEventState.textures[textureIndex];
    renderer.initTexture(eventTexture);
    const eventHandle = renderer.properties.get(eventTexture).__webglTexture;
    glContext.bindTexture(glContext.TEXTURE_2D, eventHandle);

    for (let eventRow = 0; eventRow < eventTextureRows; eventRow++) {
        const start = eventStarts[eventRow];
        const end = eventEnds[eventRow];
        if (end <= start) continue;
        const eventData = packedEventState.data.subarray(
            (eventRow * eventTextureWidth + start) * 4,
            (eventRow * eventTextureWidth + end) * 4
        );
        glContext.texSubImage2D(
            glContext.TEXTURE_2D,
            0,
            start,
            eventRow,
            end - start,
            1,
            glContext.RGBA,
            glContext.FLOAT,
            eventData
        );
        eventStarts[eventRow] = eventTextureWidth;
        eventEnds[eventRow] = 0;
    }

    renderer.resetState();
}

// Complete all CPU-side preparation before a render: expire events, compact
// visible instances, select the safe texture pair, update dynamic uniforms, and
// upload dirty rectangles. This is also the ordering contract for marker culling.
function preparePackedSceneForRender(waveformAngle, elapsedTime) {
    expirePackedFlashEvents(elapsedTime);
    updatePackedInstanceVisibility(waveformAngle);
    flushPackedMarkerBuffers();

    const textureIndex = packedHistoryState.currentTexture;
    packedWaveformMaterial.uniforms.historyTexture.value =
        packedHistoryState.textures[textureIndex];
    packedWaveformMaterial.uniforms.eventTexture.value =
        packedEventState.textures[textureIndex];
    packedWaveformMaterial.uniforms.waveformAngle.value = waveformAngle;
    packedWaveformMaterial.uniforms.time.value = elapsedTime;
    for (const material of packedMarkerMaterials)
        material.uniforms.waveformAngle.value = waveformAngle;

    uploadPackedTextures();
}

// Flip only after all scene and post-processing passes have finished sampling
// the current texture. The new index is safe for CPU-to-GPU updates next frame.
function finishPackedTextureFrame() {
    packedHistoryState.currentTexture ^= 1;
    packedEventState.currentTexture = packedHistoryState.currentTexture;
}

// Reset CPU and GPU-visible packed state after resume or timeline restart. Full
// texture uploads are acceptable here because this is an exceptional path and
// guarantees that neither ping-pong copy can expose history from before reset.
function clearGeometries() {
    channelBrightness.fill(1.0);
    resetPlaneHistorySlotMapping();

    if (packedHistoryState) {
        packedHistoryState.data.fill(0);
        packedHistoryState.currentTexture = 0;
        for (const texture of packedHistoryState.textures)
            texture.needsUpdate = true;
        for (let textureIndex = 0; textureIndex < 2; textureIndex++) {
            packedHistoryState.dirty.starts[textureIndex].fill(textureWidth);
            packedHistoryState.dirty.ends[textureIndex].fill(0);
        }
    }

    if (packedEventState) {
        packedEventState.data.fill(0);
        packedEventState.starts.fill(0);
        packedEventState.counts.fill(0);
        packedEventState.currentTexture = 0;
        for (const texture of packedEventState.textures)
            texture.needsUpdate = true;
        for (let textureIndex = 0; textureIndex < 2; textureIndex++) {
            packedEventState.dirty.starts[textureIndex].fill(eventTextureWidth);
            packedEventState.dirty.ends[textureIndex].fill(0);
        }
    }

    for (const type of ['spike', 'stim']) {
        const buffer = packedMarkerBuffers[type];
        const mesh = packedMarkerMeshes[type];
        if (buffer) {
            buffer.count = 0;
            buffer.visibleCount = 0;
            buffer.geometry.instanceCount = 0;
        }
        if (mesh) mesh.visible = false;
    }
}

function setBloomStrength(newStrength) {
    // Clamp to valid range
    newStrength = Math.max(0, Math.min(6, newStrength));

    // Update the shader uniform
    bloomRenderer.compositeMaterial.uniforms.bloomStrength.value = newStrength * devicePixelRatio;
}

function setTiltShiftStrength(newStrength) {
    // Clamp to valid range
    newStrength = Math.max(0, Math.min(10, newStrength));

    // Update the shader uniform
    bloomRenderer.tiltShiftMaterialH.uniforms.blurStrength.value = newStrength * devicePixelRatio;
    bloomRenderer.tiltShiftMaterialV.uniforms.blurStrength.value = newStrength * devicePixelRatio;
}

function stopAnimation() {
    if (!animationRequestId)
        return;

    cancelAnimationFrame(animationRequestId);
    animationRequestId = undefined;
    clearGeometries();
    bloomRenderer.render();
}

async function onRendererMouseClick(event) {
    event.preventDefault();

    const rect = renderer.domElement.getBoundingClientRect();

    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = - ((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObjects(scene.children, true);

    // Disable click-to-stimulate in Jupyter mode
    if (isJupyterMode)
        return;

    let isStimulationEnabled = false;
    const clickToStimulateChannel = document.getElementById('click-to-stimulate');
    if (clickToStimulateChannel)
        isStimulationEnabled = clickToStimulateChannel.checked;

    if (isStimulationEnabled && intersects.length > 0) {
        let message;
        try
        {
            message = await stimulate(intersects[0].object.userData.channel);
        }
        catch (e)
        {
            console.error('Stimulation error:', e);
            return;
        }

        if (!message.success) {
            let friendlyMessage;
            if (message.message.includes("already deferred"))
                friendlyMessage = `${isMobile ? 'Tap' : 'Click'} to Stimulate is limited to 6 stims per second`;
            else if (message.message.includes("deferred"))
                // Can ignore deferred message as stim will still happen.
                return;
            else if (message.message.includes("take control"))
                friendlyMessage = "An application or notebook is using the system. Please stop active processes and try again";
            else
                friendlyMessage = `Stimulation failed with the following message: ${message.message}`;
            showSnackbar(friendlyMessage);
            console.warn('Stimulation failed:', message.message);
        }
    }
}

function enterFreeCameraMode() {
    isFreeCameraMode = true;
    if (zoomedElectrode) {
        const electrodeWorldPos = new THREE.Vector3();
        zoomedElectrode.getWorldPosition(electrodeWorldPos);
        freeCameraPosition = { x: electrodeWorldPos.x, z: electrodeWorldPos.z };
    } else {
        freeCameraPosition = {
            x: camera.position.x - zoomLevels.current.pos.x,
            z: camera.position.z - zoomLevels.current.pos.z
        };
    }
    zoomedElectrode = null;
    zoomedElectrodeGridPos = null;
}

function applyFreeCameraPan(deltaX, deltaZ) {
    freeCameraPosition.x = Math.max(-gridHalfWidth, Math.min(gridHalfWidth, freeCameraPosition.x + deltaX));
    freeCameraPosition.z = Math.max(-gridHalfDepth, Math.min(gridHalfDepth, freeCameraPosition.z + deltaZ));
    camera.position.x = freeCameraPosition.x + zoomLevels.current.pos.x;
    camera.position.y = zoomLevels.current.pos.y;
    camera.position.z = freeCameraPosition.z + zoomLevels.current.pos.z;
    camera.lookAt(
        freeCameraPosition.x + zoomLevels.current.lookAt.x,
        zoomLevels.current.lookAt.y,
        freeCameraPosition.z + zoomLevels.current.lookAt.z
    );
    if (mousePos !== null) {
        updateTooltipAndOutline(mousePos.x, mousePos.y);
    }
}

function handlePinchZoom(clientX, clientY, deltaY) {
    // If currently not zoomed in
    if (zoomedElectrode === null && !isFreeCameraMode) {
        // If deltaY is < 0, we zoom in by doing the same thing as a right click
        if (deltaY < 0) {

            zoomedElectrode        = null;
            zoomedElectrodeGridPos = null;
            isFreeCameraMode       = true;  // Start in free camera mode
            if (freeCameraPosition === null)
                freeCameraPosition = { x: 0, z: 0 };
            zoomLevels.current = {
                pos   : { ...rightClickZoomLevel.pos },
                lookAt: { ...rightClickZoomLevel.lookAt }
            };

            animateCameraTo(defaultCameraState.pos, defaultCameraState.lookAt, 0);

            showZoomControl(0);
        }

        return;
    }

    // Get current slider value
    const zoomSlider = document.getElementById('zoom-slider');
    const currentSliderValue = zoomSlider ? parseFloat(zoomSlider.value) : (currentZoom * 100);

    // Get pointer position in world space at current zoom level
    const rect = renderer.domElement.getBoundingClientRect();

    mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    camera.updateMatrixWorld();

    // Find intersection with the MEA plane (y=0)
    const planeNormal = new THREE.Vector3(0, 1, 0);
    const targetPoint = new THREE.Vector3();
    raycaster.ray.intersectPlane(new THREE.Plane(planeNormal, 0), targetPoint);

    // If the slider is at the minimum, and deltaY is > 0, we zoom out by doing the same thing as a right click
    if (currentSliderValue <= 0 && deltaY > 0) {
        zoomOutToDefaultView();
        return;
    }

    // Negative deltaY = zoom in (spread/pinch-out), positive = zoom out (pinch-in)
    const sliderDelta = -deltaY;

    // Calculate new slider value by adding delta to current value
    let newSliderValue = currentSliderValue + sliderDelta;

    // Clamp to bounds (0-100)
    newSliderValue = Math.max(0, Math.min(100, newSliderValue));

    if (newSliderValue === currentSliderValue) {
        return;
    }

    // Update the slider UI
    if (zoomSlider) {
        zoomSlider.value = newSliderValue;
    }

    // Calculate how much to shift the camera to zoom towards pointer
    if (targetPoint && isFreeCameraMode) {
        const oldZoom = interpolateZoom(currentSliderValue / 100);
        const newZoom = interpolateZoom(newSliderValue / 100);

        // The scale factor is the ratio of camera heights
        const oldScale   = oldZoom.pos.y;
        const newScale   = newZoom.pos.y;
        const scaleRatio = newScale / oldScale;

        // Calculate offset from camera to target point in the horizontal plane
        const currentCameraX = freeCameraPosition.x;
        const currentCameraZ = freeCameraPosition.z;

        const targetOffsetX = targetPoint.x - currentCameraX;
        const targetOffsetZ = targetPoint.z - currentCameraZ;

        // Adjust free camera position: new = target - (target - current) * scaleRatio
        freeCameraPosition.x = targetPoint.x - targetOffsetX * scaleRatio;
        freeCameraPosition.z = targetPoint.z - targetOffsetZ * scaleRatio;

        // Clamp to grid boundaries
        freeCameraPosition.x = Math.max(-gridHalfWidth, Math.min(gridHalfWidth, freeCameraPosition.x));
        freeCameraPosition.z = Math.max(-gridHalfDepth, Math.min(gridHalfDepth, freeCameraPosition.z));
    }

    // Apply the zoom
    updateZoomFromSlider(newSliderValue);
}

function onWheel(event) {
    // Handle pinch-to-zoom gestures (ctrlKey is true for those)
    if (event.ctrlKey) {
        event.preventDefault();
        handlePinchZoom(event.clientX, event.clientY, event.deltaY);
        return;
    }

    // Only handle trackpad swipes when zoomed in or in free camera mode
    if (zoomedElectrode === null && !isFreeCameraMode) {
        return;
    }

    // Ignore standard mouse wheel events - only process high-precision trackpad/touchpad
    // deltaMode: 0 = pixels (trackpad), 1 = lines (mouse wheel), 2 = pages
    if (event.deltaMode !== 0) {
        return;
    }

    // Prevent default scrolling
    event.preventDefault();

    // Accumulate wheel delta
    wheelDeltaX += event.deltaX;
    wheelDeltaY += event.deltaY;

    // Debounce for smooth continuous movement
    const now = performance.now();
    if (now - lastNavigationTime < navigationDebounceMs) {
        return;
    }

    // Switch to free camera mode on first trackpad movement
    if (!isFreeCameraMode) {
        enterFreeCameraMode();
    }

    // Calculate movement scale (pixels of delta to world units)
    const movementScale = 0.15; // Adjust this for sensitivity

    applyFreeCameraPan(wheelDeltaX * movementScale, wheelDeltaY * movementScale);

    lastNavigationTime = now;

    // Reset accumulated delta
    wheelDeltaX = 0;
    wheelDeltaY = 0;
}

function onMouseDown(event) {
    // Only handle middle-click (button 1)
    if (event.button !== 1) return;

    // Only handle when zoomed in or in free camera mode
    if (zoomedElectrode === null && !isFreeCameraMode) return;

    event.preventDefault();

    isMiddleClickDragging = true;
    middleClickStartX = event.clientX;
    middleClickStartY = event.clientY;
    middleClickLastX = event.clientX;
    middleClickLastY = event.clientY;

    // Change cursor to grabbing
    renderer.domElement.style.cursor = 'grabbing';
}

function onMouseMove(event) {
    if (!isMiddleClickDragging) return;

    event.preventDefault();

    // Calculate delta from last position (similar to trackpad deltaX/deltaY)
    const deltaX = event.clientX - middleClickLastX;
    const deltaY = event.clientY - middleClickLastY;

    middleClickLastX = event.clientX;
    middleClickLastY = event.clientY;

    // Skip if no movement
    if (deltaX === 0 && deltaY === 0) return;

    // Switch to free camera mode on first drag movement (same as trackpad)
    if (!isFreeCameraMode) {
        enterFreeCameraMode();
    }

    // Calculate movement scale (same as trackpad scrolling)
    const movementScale = 0.15;

    // Inverted to feel like dragging the view
    applyFreeCameraPan(-deltaX * movementScale, -deltaY * movementScale);
}

function onMouseUp(event) {
    // Only handle middle-click (button 1)
    if (event.button !== 1) return;

    if (isMiddleClickDragging) {
        isMiddleClickDragging = false;
        renderer.domElement.style.cursor = '';
    }
}

function getTouchCentroid(touches) {
    let x = 0, y = 0;
    for (const t of touches) { x += t.clientX; y += t.clientY; }
    return { x: x / touches.length, y: y / touches.length };
}

function getTouchDistance(touches) {
    const dx = touches[0].clientX - touches[1].clientX;
    const dy = touches[0].clientY - touches[1].clientY;
    return Math.sqrt(dx * dx + dy * dy);
}

function onTouchStart(event) {
    activeTouches = Array.from(event.touches);
    if (activeTouches.length === 1) {
        // Single finger: prepare for pan (only when already zoomed in)
        if (zoomedElectrode === null && !isFreeCameraMode) return;
        lastTouchCentroid = getTouchCentroid(activeTouches);
        lastTouchDistance = null;
    } else if (activeTouches.length === 2) {
        // Two fingers: prepare for pinch-zoom and pan
        lastTouchCentroid = getTouchCentroid(activeTouches);
        lastTouchDistance = getTouchDistance(activeTouches);
    }
}

function onTouchMove(event) {
    event.preventDefault();

    const touches = Array.from(event.touches);

    if (touches.length === 1 && lastTouchCentroid !== null) {
        // Single-finger pan (same behaviour as middle-click drag)
        if (zoomedElectrode === null && !isFreeCameraMode) return;

        const centroid = getTouchCentroid(touches);
        const deltaX = centroid.x - lastTouchCentroid.x;
        const deltaY = centroid.y - lastTouchCentroid.y;
        lastTouchCentroid = centroid;

        if (deltaX === 0 && deltaY === 0) return;

        if (!isFreeCameraMode) enterFreeCameraMode();

        applyFreeCameraPan(-deltaX * 0.15, -deltaY * 0.15);

    } else if (touches.length === 2) {
        const centroid = getTouchCentroid(touches);
        const distance = getTouchDistance(touches);

        if (lastTouchCentroid !== null && lastTouchDistance !== null) {
            // Pan: move camera with centroid (two-finger scroll)
            const deltaX = centroid.x - lastTouchCentroid.x;
            const deltaY = centroid.y - lastTouchCentroid.y;
            if ((deltaX !== 0 || deltaY !== 0) && (zoomedElectrode !== null || isFreeCameraMode)) {
                if (!isFreeCameraMode) enterFreeCameraMode();
                applyFreeCameraPan(-deltaX * 0.15, -deltaY * 0.15);
            }

            // Pinch zoom: distance change → deltaY equivalent for handlePinchZoom
            // positive distanceDelta = fingers moved closer = zoom out (positive deltaY)
            const distanceDelta = lastTouchDistance - distance;
            if (Math.abs(distanceDelta) > 0.5) {
                handlePinchZoom(centroid.x, centroid.y, distanceDelta * 0.3);
            }
        }

        lastTouchCentroid = centroid;
        lastTouchDistance = distance;
    }
}

function onTouchEnd(event) {
    activeTouches = Array.from(event.touches);
    if (activeTouches.length === 0) {
        lastTouchCentroid = null;
        lastTouchDistance = null;
    } else if (activeTouches.length === 1) {
        // Re-initialise for continuing single-finger pan after lifting one finger
        lastTouchCentroid = getTouchCentroid(activeTouches);
        lastTouchDistance = null;
    }
}

function toggleFullScreen() {
    if (!document.fullscreenElement) {
        document.body.requestFullscreen().catch(err => {
            console.error(`Error attempting to enable full-screen mode: ${err.message} (${err.name})`);
        });
    } else {
        document.exitFullscreen();
    }
}

function onKeyDown(event) {
    console.log(`Key down: ${event.key}`);

    // Toggle full screen with 'f' key, but only for the /mea/ endpoint
    if (event.key === 'f' && isMeaPage) {
        event.preventDefault();
        toggleFullScreen();
        return;
    }

    // Reset view with 'r' key
    if (event.key === 'r') {
        event.preventDefault();
        if (focusOnChannels && focusOnChannels.length > 0) {
            applyFocusOnChannels();
        } else {
            zoomOutToDefaultView();
        }
        return;
    }

    // Disable keyboard shortcuts in Jupyter mode (except fullscreen above)
    if (isJupyterMode)
        return;

    // Only handle arrow keys when zoomed in
    if (zoomedElectrode === null && !isFreeCameraMode) {
        return;
    }

    let deltaRow = 0;
    let deltaCol = 0;

    switch (event.key) {
        case 'ArrowUp':
        case 'w':
            deltaRow = -1;
            break;
        case 'ArrowDown':
        case 's':
            deltaRow = 1;
            break;
        case 'ArrowLeft':
        case 'a':
            deltaCol = -1;
            break;
        case 'ArrowRight':
        case 'd':
            deltaCol = 1;
            break;
        default:
            return;
    }

    event.preventDefault();

    // If in free camera mode, find nearest electrode and switch to snapped mode
    if (isFreeCameraMode) {
        // Find closest electrode to current free camera position
        let minDist    = Infinity;
        let closestRow = 0;
        let closestCol = 0;

        const rect = renderer.domElement.getBoundingClientRect();

        mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        mouse.y = - ((event.clientY - rect.top) / rect.height) * 2 + 1;

        raycaster.setFromCamera(mouse, camera);

        camera.updateMatrixWorld();

        for (let col = 0; col < gridSize; col++) {
            for (let row = 0; row < gridSize; row++) {
                const electrode = grid[col][row].electrode;
                const pos = new THREE.Vector3();
                electrode.getWorldPosition(pos);

                const dist = Math.sqrt(
                    Math.pow(pos.x - freeCameraPosition.x, 2) +
                    Math.pow(pos.z - freeCameraPosition.z, 2)
                );

                if (dist < minDist) {
                    minDist    = dist;
                    closestRow = row;
                    closestCol = col;
                }
            }
        }

        console.log(`Switching to snapped mode at row ${closestRow}, col ${closestCol}`);
        console.log(`Free camera position x=${freeCameraPosition.x}, z=${freeCameraPosition.z}`);

        // Snap to closest electrode
        zoomedElectrodeGridPos = { row: closestRow, col: closestCol };
        zoomedElectrode        = grid[closestCol][closestRow].electrode;
        isFreeCameraMode       = false;
        freeCameraPosition     = null;
    }

    navigateToElectrode(deltaRow, deltaCol);
}

function navigateToElectrode(deltaRow, deltaCol, duration = zoomAnimationDurationMs) {
    if (zoomedElectrode === null) {
        const newCameraPos = {
            x: freeCameraPosition.x + zoomLevels.current.pos.x,
            y: zoomLevels.current.pos.y,
            z: freeCameraPosition.z + zoomLevels.current.pos.z
        };

        const newLookAt = {
            x: freeCameraPosition.x + zoomLevels.current.lookAt.x,
            y: zoomLevels.current.lookAt.y,
            z: freeCameraPosition.z + zoomLevels.current.lookAt.z
        };

        animateCameraTo(newCameraPos, newLookAt, duration);
        return;
    }

    const newRow = Math.max(0, Math.min(gridSize - 1, zoomedElectrodeGridPos.row + deltaRow));
    const newCol = Math.max(0, Math.min(gridSize - 1, zoomedElectrodeGridPos.col + deltaCol));

    // Get the new electrode
    const newElectrodeData = grid[newCol][newRow];
    const newElectrode = newElectrodeData.electrode;

    // Get world position of new electrode
    const electrodeWorldPos = new THREE.Vector3();
    newElectrode.getWorldPosition(electrodeWorldPos);

    // Calculate zoom camera position
    const zoomedCameraPos = {
        x: electrodeWorldPos.x + zoomLevels.current.pos.x,
        y: zoomLevels.current.pos.y,
        z: electrodeWorldPos.z + zoomLevels.current.pos.z
    };

    const zoomedLookAt = {
        x: electrodeWorldPos.x + zoomLevels.current.lookAt.x,
        y: zoomLevels.current.lookAt.y,
        z: electrodeWorldPos.z + zoomLevels.current.lookAt.z
    };

    // Update tracked state
    zoomedElectrode = newElectrode;
    zoomedElectrodeGridPos = { row: newRow, col: newCol };

    // Animate to new position
    animateCameraTo(zoomedCameraPos, zoomedLookAt, duration);
}

function zoomOutToDefaultView() {
    zoomedElectrode        = null;
    zoomedElectrodeGridPos = null;
    isFreeCameraMode       = false;
    freeCameraPosition     = null;
    currentZoom            = 0.0;

    animateCameraTo(defaultCameraState.pos, defaultCameraState.lookAt, zoomAnimationDurationMs);
    hideZoomControl();
}

function onRendererRightClick(event) {
    event.preventDefault();

    // Allow input during animation - it will be interrupted if needed
    const rect = renderer.domElement.getBoundingClientRect();

    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);

    if (zoomedElectrode !== null || isFreeCameraMode) {
        // Already zoomed in (either snapped or free), zoom back out to default view
        zoomOutToDefaultView();
        return false;
    }

    const intersects = raycaster.intersectObjects(scene.children, true);

    if (intersects.length > 0) {
        // Zoom into the selected electrode
        const clickedElectrode = intersects[0].object;

        // Find the electrode's world position
        const electrodeWorldPos = new THREE.Vector3();

        // Traverse up to find the electrode parent object
        let targetObject = clickedElectrode;
        while (targetObject.parent && targetObject.parent.type !== 'Scene') {
            targetObject = targetObject.parent;
        }

        targetObject.getWorldPosition(electrodeWorldPos);

        // Find grid position of clicked electrode
        let foundRow = -1, foundCol = -1;
        outerLoop:
        for (let col = 0; col < gridSize; col++) {
            for (let row = 0; row < gridSize; row++) {
                if (grid[col][row].electrode === targetObject) {
                    foundRow = row;
                    foundCol = col;
                    break outerLoop;
                }
            }
        }

        // Calculate zoom camera position
        const zoomedCameraPos = {
            x: electrodeWorldPos.x + rightClickZoomLevel.pos.x,
            y: rightClickZoomLevel.pos.y,
            z: electrodeWorldPos.z + rightClickZoomLevel.pos.z
        };

        const zoomedLookAt = {
            x: electrodeWorldPos.x + rightClickZoomLevel.lookAt.x,
            y: rightClickZoomLevel.lookAt.y,
            z: electrodeWorldPos.z + rightClickZoomLevel.lookAt.z
        };

        zoomedElectrode        = targetObject;
        zoomedElectrodeGridPos = { row: foundRow, col: foundCol };
        isFreeCameraMode       = false;  // Start in snapped mode
        freeCameraPosition     = null;
        zoomLevels.current     = {
            pos   : { ...rightClickZoomLevel.pos },
            lookAt: { ...rightClickZoomLevel.lookAt }
        }
        currentZoom            = rightClickZoomLevelPercent / 100.0;

        animateCameraTo(zoomedCameraPos, zoomedLookAt, zoomAnimationDurationMs);

        showZoomControl(rightClickZoomLevelPercent);
    }

    return false;
}

function animateCameraTo(targetPosition, targetLookAt, duration = zoomAnimationDurationMs) {
    // Cancel any existing animation
    if (currentAnimationFrameId !== null) {
        cancelAnimationFrame(currentAnimationFrameId);
        currentAnimationFrameId = null;
    }

    // Use current camera position as start (handles mid-animation interruptions)
    const startPosition = {
        x: camera.position.x,
        y: camera.position.y,
        z: camera.position.z
    };

    const startBloomStrength  = bloomRenderer.compositeMaterial.uniforms.bloomStrength.value / devicePixelRatio;
    const targetBloomStrength = interpolate(minBloomStrength, maxBloomStrength, currentZoom);

    const startTiltShiftStrength  = bloomRenderer.tiltShiftMaterialH.uniforms.blurStrength.value / devicePixelRatio;
    const targetTiltShiftStrength = interpolate(minTiltShiftStrength, maxTiltShiftStrength, currentZoom);

    // Get current lookAt by calculating from camera direction
    const currentLookAt = new THREE.Vector3();
    camera.getWorldDirection(currentLookAt);
    currentLookAt.multiplyScalar(10).add(camera.position);

    const startLookAt = {
        x: currentLookAt.x,
        y: currentLookAt.y,
        z: currentLookAt.z
    };

    if (duration <= 0) {
        // Jump to target immediately
        camera.position.set(targetPosition.x, targetPosition.y, targetPosition.z);
        camera.lookAt(targetLookAt.x, targetLookAt.y, targetLookAt.z);

        setBloomStrength(targetBloomStrength);
        setTiltShiftStrength(targetTiltShiftStrength);

        return;
    }

    const startTime = performance.now();

    function animate(currentTime) {
        const elapsed  = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1.0);

        // Easing function (ease-in-out)
        const eased = progress < 0.5
            ? 2 * progress * progress
            : 1 - Math.pow(-2 * progress + 2, 2) / 2;

        // Interpolate camera position
        camera.position.x = startPosition.x + (targetPosition.x - startPosition.x) * eased;
        camera.position.y = startPosition.y + (targetPosition.y - startPosition.y) * eased;
        camera.position.z = startPosition.z + (targetPosition.z - startPosition.z) * eased;

        // Interpolate lookAt target
        const currentLookAtX = startLookAt.x + (targetLookAt.x - startLookAt.x) * eased;
        const currentLookAtY = startLookAt.y + (targetLookAt.y - startLookAt.y) * eased;
        const currentLookAtZ = startLookAt.z + (targetLookAt.z - startLookAt.z) * eased;

        camera.lookAt(currentLookAtX, currentLookAtY, currentLookAtZ);

        // Interpolate bloom strength
        const currentBloomStrength = interpolate(startBloomStrength, targetBloomStrength, eased);
        setBloomStrength(currentBloomStrength);

        // Interpolate tilt-shift strength
        const currentTiltShiftStrength = interpolate(startTiltShiftStrength, targetTiltShiftStrength, eased);
        setTiltShiftStrength(currentTiltShiftStrength);

        // Update the tooltip and outline position if hovering over an electrode
        // Force update during camera animation to keep tooltip accurate
        if (mousePos !== null) {
            updateTooltipAndOutline(mousePos.x, mousePos.y, true);
        }

        if (progress < 1.0) {
            currentAnimationFrameId = requestAnimationFrame(animate);
        } else {
            currentAnimationFrameId = null;
        }
    }

    currentAnimationFrameId = requestAnimationFrame(animate);
}

let currentMouseOverElectrode = null;

function createTooltip() {
    tooltip                       = document.createElement('div');
    tooltip.style.position        = 'absolute';
    tooltip.style.padding         = '4px 8px';
    tooltip.style.backgroundColor = 'rgba(0, 0, 0, 0.8)';
    tooltip.style.color           = 'white';
    tooltip.style.borderRadius    = '4px';
    tooltip.style.fontSize        = '12px';
    tooltip.style.pointerEvents   = 'none';
    tooltip.style.display         = 'none';
    tooltip.style.zIndex          = '1000';
    document.body.appendChild(tooltip);
}

function onRendererMouseOut(event) {
    if (currentMouseOverElectrode) {
        currentMouseOverElectrode.userData.outline.material.visible = false;
        currentMouseOverElectrode.userData.plane.material.visible = false;
        currentMouseOverElectrode = null;
    }

    if (tooltip)
        tooltip.style.display = 'none';
}

function onRendererMouseOver(event) {
    event.preventDefault();

    // Throttle raycasting for better performance (quality-dependent)
    const now = performance.now();
    if (now - lastRaycastTime < raycastThrottleMs) {
        // Store the pending update to process later
        pendingRaycastUpdate = { x: event.clientX, y: event.clientY };

        // Still update tooltip position smoothly even when raycasting is throttled
        if (currentMouseOverElectrode && tooltip) {
            tooltip.style.left = (event.clientX + 10) + 'px';
            tooltip.style.top = (event.clientY + 10) + 'px';
        }
        return;
    }

    lastRaycastTime = now;
    pendingRaycastUpdate = null;
    updateTooltipAndOutline(event.clientX, event.clientY);
}

function updateTooltipAndOutline(mouseX, mouseY, forceUpdate = false) {
    const rect = renderer.domElement.getBoundingClientRect();

    mousePos = { x: mouseX, y: mouseY };

    mouse.x = ((mouseX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((mouseY - rect.top) / rect.height) * 2 + 1;

    // Check if mouse is even within the renderer area, as that's cheaper than raycasting
    if (mouse.x < -1 || mouse.x > 1 || mouse.y < -1 || mouse.y > 1) {
        if (currentMouseOverElectrode) {
            currentMouseOverElectrode.userData.outline.material.visible = false;
            currentMouseOverElectrode.userData.plane.material.visible = false;
            currentMouseOverElectrode = null;
        }

        if (tooltip)
            tooltip.style.display = 'none';

        return;
    }

    camera.updateMatrixWorld();  // Ensure matrices are current
    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObjects(scene.children, true);

    if (intersects.length == 0) {
        if (currentMouseOverElectrode) {
            currentMouseOverElectrode.userData.outline.material.visible = false;
            currentMouseOverElectrode.userData.plane.material.visible = false;
            currentMouseOverElectrode = null;
        }

        if (tooltip)
            tooltip.style.display = 'none';

        return;
    }

    const electrode = intersects[0].object;

    if (currentMouseOverElectrode == electrode) {
        if (tooltip) {
            tooltip.style.left = (mouseX + 10) + 'px';
            tooltip.style.top = (mouseY + 10) + 'px';
        }

        return;
    }

    if (currentMouseOverElectrode) {
        currentMouseOverElectrode.userData.outline.material.visible = false;
        currentMouseOverElectrode.userData.plane.material.visible = false;
    }

    currentMouseOverElectrode = electrode;
    currentMouseOverElectrode.userData.outline.material.visible = true;

    if (tooltip && electrode.userData.channel !== undefined) {
        tooltip.textContent   = `Channel ${electrode.userData.channel}`;
        tooltip.style.display = 'block';
        tooltip.style.left    = (mouseX + 10) + 'px';
        tooltip.style.top     = (mouseY + 10) + 'px';
    }
}

function resetMeaPlanePositions() {
    for (let i = 0; i < measurementPlanes; i++)
        planePositions[i] = (((i + 1) / measurementPlanes) * electrodeDepth) - (halfElectrodeDepth);

    drawPlane = frontPlaneIndex;
    drawPos = 0;
}

// Compile and bind both marker pipelines before the first event can make a
// marker mesh visible. Keeping the warm-up instance fully transparent avoids
// changing the initial image while still exercising the same VAO and attribute
// setup as a real marker.
function prewarmPackedRenderer() {
    markerPlaneOpacities.fill(0);

    for (const type of ['spike', 'stim']) {
        const buffer = packedMarkerBuffers[type];
        const mesh = packedMarkerMeshes[type];
        buffer.attribute.array.fill(0, 0, 4);
        buffer.attribute.needsUpdate = true;
        buffer.geometry.instanceCount = 1;
        mesh.visible = true;
    }

    renderer.render(scene, camera);

    for (const type of ['spike', 'stim']) {
        const buffer = packedMarkerBuffers[type];
        const mesh = packedMarkerMeshes[type];
        buffer.attribute.array.fill(0, 0, 4);
        buffer.geometry.instanceCount = 0;
        mesh.visible = false;
    }
    renderer.resetState();
}

function createMea() {
    initialisePackedTextureState();
    resetPlaneHistorySlotMapping();

    // Shared base: one indexed min/max quad per horizontal history sample. The
    // base X coordinate is normalized within an electrode; Y and final world
    // position are generated from history texels by the vertex shader.
    const waveformPositions = new Float32Array(textureWidth * 4 * 3);
    const waveformSamples = new Float32Array(textureWidth * 4);
    const waveformIndices = new Uint16Array(textureWidth * 6);
    for (let sample = 0; sample < textureWidth; sample++) {
        const vertex = sample * 4;
        const position = vertex * 3;
        const xMin = sample / textureWidth;
        const xMax = (sample + 1) / textureWidth;
        waveformPositions.set([
            xMin, 0, 0,
            xMax, 0, 0,
            xMax, 1, 0,
            xMin, 1, 0,
        ], position);
        waveformSamples.fill(sample, vertex, vertex + 4);

        const index = sample * 6;
        waveformIndices.set([
            vertex + 0, vertex + 1, vertex + 2,
            vertex + 0, vertex + 2, vertex + 3,
        ], index);
    }

    const waveformGeometry = new THREE.InstancedBufferGeometry();
    waveformGeometry.setIndex(new THREE.BufferAttribute(waveformIndices, 1));
    waveformGeometry.setAttribute(
        'position',
        new THREE.BufferAttribute(waveformPositions, 3)
    );
    waveformGeometry.setAttribute(
        'sampleIndex',
        new THREE.BufferAttribute(waveformSamples, 1)
    );

    // Static source instances cover each channel and logical plane.
    // instanceChannel stores [physical channel, texture row, grid row, grid col].
    // The mutable GPU attributes start as a copy and are compacted by culling.
    const waveformInstanceCount = renderChannelCount * measurementPlanes;
    const sourceInstanceChannels = new Float32Array(waveformInstanceCount * 4);
    const sourceInstancePlanes = new Float32Array(waveformInstanceCount);
    let instanceIndex = 0;
    for (let row = 0; row < gridSize; row++) {
        for (let plane = 0; plane < measurementPlanes; plane++) {
            for (let col = 0; col < gridSize; col++) {
                const channel = rowColChannelLayout[row][col];
                sourceInstanceChannels.set([
                    channel,
                    channelTextureRows[channel],
                    row,
                    col,
                ], instanceIndex * 4);
                sourceInstancePlanes[instanceIndex] = plane;
                instanceIndex++;
            }
        }
    }
    const waveformChannelAttribute = new THREE.InstancedBufferAttribute(
        sourceInstanceChannels.slice(),
        4
    );
    const waveformPlaneAttribute = new THREE.InstancedBufferAttribute(
        sourceInstancePlanes.slice(),
        1
    );
    waveformChannelAttribute.setUsage(THREE.DynamicDrawUsage);
    waveformPlaneAttribute.setUsage(THREE.DynamicDrawUsage);
    waveformGeometry.setAttribute(
        'instanceChannel',
        waveformChannelAttribute
    );
    waveformGeometry.setAttribute(
        'instancePlane',
        waveformPlaneAttribute
    );
    waveformGeometry.instanceCount = waveformInstanceCount;
    waveformGeometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 500);
    packedWaveformInstances = {
        geometry: waveformGeometry,
        sourceChannels: sourceInstanceChannels, // Immutable complete ordering.
        sourcePlanes: sourceInstancePlanes,
        channelAttribute: waveformChannelAttribute, // GPU-visible prefix.
        planeAttribute: waveformPlaneAttribute,
        count: waveformInstanceCount,               // Total possible instances.
        visibleCount: waveformInstanceCount,        // Current instanceCount.
    };

    packedWaveformMaterial = new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: packedWaveformVertexShader,
        fragmentShader: packedWaveformFragmentShader,
        uniforms: {
            historyTexture: { value: packedHistoryState.textures[0] },
            eventTexture: { value: packedEventState.textures[0] },
            historySlotsPerRow: { value: packedHistoryState.slotsPerRow },
            planeHistorySlots: { value: planeHistorySlots },
            planePositions: { value: planePositions },
            planeOpacities: { value: waveformPlaneOpacities },
            planeDepths: { value: waveformPlaneDepths },
            channelBrightness: { value: channelBrightness },
            channelFocus: { value: channelFocus },
            waveformColour: {
                value: new THREE.Vector3(
                    noSpikeColourObject.b,
                    noSpikeColourObject.g,
                    noSpikeColourObject.r
                )
            },
            waveformAngle: { value: 0 },
            time: { value: 0 },
        },
        transparent: true,
        blending: THREE.NormalBlending,
        depthWrite: false,
        side: THREE.FrontSide,
    });
    packedWaveformMesh = new THREE.Mesh(waveformGeometry, packedWaveformMaterial);
    // The shader positions instances outside the base geometry bounds. Manual
    // conservative instance compaction above replaces mesh-level culling.
    packedWaveformMesh.frustumCulled = false;
    packedWaveformMesh.renderOrder = 0;
    scene.add(packedWaveformMesh);

    // Markers retain canonical CPU event lists, while the GPU-facing attributes
    // contain visible events only. eventData is [sample, row, column, physical
    // slot]. The vertex shader resolves the slot back to its current logical
    // plane and builds its world position without per-instance matrices.
    const markerCapacity = renderChannelCount * measurementPlanes * textureWidth;
    const markerBaseGeometry = new THREE.PlaneGeometry(6, 6);
    for (const [type, atlasColumn] of [['spike', 0], ['stim', 1]]) {
        const geometry = new THREE.InstancedBufferGeometry();
        geometry.copy(markerBaseGeometry);
        const markerData = new Float32Array(markerCapacity * 4);
        const eventAttribute = new THREE.InstancedBufferAttribute(
            new Float32Array(markerCapacity * 4),
            4
        );
        eventAttribute.setUsage(THREE.DynamicDrawUsage);
        geometry.setAttribute('eventData', eventAttribute);
        geometry.instanceCount = 0;
        geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 500);

        const material = new THREE.RawShaderMaterial({
            glslVersion: THREE.GLSL3,
            vertexShader: packedMarkerVertexShader,
            fragmentShader: packedMarkerFragmentShader,
            uniforms: {
                markerAtlas: { value: markerAtlasTexture },
                historySlotPlanes: { value: historySlotPlanes },
                planePositions: { value: planePositions },
                markerOpacities: { value: markerPlaneOpacities },
                waveformAngle: { value: 0 },
                markerAtlasColumn: { value: atlasColumn },
            },
            transparent: true,
            depthWrite: false,
            side: THREE.FrontSide,
            blending: THREE.CustomBlending,
            blendSrc: THREE.SrcAlphaFactor,
            blendDst: THREE.OneMinusSrcAlphaFactor,
            blendSrcAlpha: THREE.OneFactor,
            blendDstAlpha: THREE.OneFactor,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.frustumCulled = false;
        mesh.renderOrder = atlasColumn + 1;
        mesh.visible = false;
        scene.add(mesh);

        packedMarkerMaterials.push(material);
        packedMarkerMeshes[type] = mesh;
        packedMarkerBuffers[type] = {
            geometry,
            attribute: eventAttribute, // GPU-visible compacted prefix.
            data: markerData,          // Canonical events, including off-screen.
            capacity: markerCapacity,
            count: 0,                  // Canonical event count.
            visibleCount: 0,           // Current geometry.instanceCount.
        };
    }
    markerBaseGeometry.dispose();

    // Create electrode grid for raycasting/interaction (simplified - no waveform geometry)
    for (let colIndex = 0; colIndex < gridSize; colIndex++) {
        const column = [];
        grid[colIndex] = column;

        for (let rowIndex = 0; rowIndex < gridSize; rowIndex++) {
            const electrodeGeometry = new THREE.PlaneGeometry(electrodeWidth + gapSizeX, electrodeDepth);
            electrodeGeometry.rotateX(-Math.PI / 2);

            const outlineMaterial = new THREE.MeshBasicMaterial({ color: cellOutlineColourObject });
            const outline = new THREE.LineSegments(new THREE.EdgesGeometry(electrodeGeometry), outlineMaterial);

            const planeMaterial = new THREE.MeshBasicMaterial({
                color      : 0xffffff,
                opacity    : 0.15,
                transparent: true,
                blending   : THREE.AdditiveBlending,
            });
            const plane = new THREE.Mesh(electrodeGeometry, planeMaterial);

            outlineMaterial.visible = false;
            planeMaterial.visible = false;
            plane.layers.set(1);
            plane.depthWrite = false;
            plane.renderOrder = 1000 + rowIndex * 100000;

            plane.userData = {
                channel: rowColChannelLayout[rowIndex][colIndex],
                outline: outline,
                plane  : plane
            };

            const electrode = new THREE.Object3D();
            electrode.add(outline);
            electrode.add(plane);

            const xPos = left + (colIndex * (electrodeWidth + gapSizeX)) + (halfElectrodeWidth);
            const zPos = back + (rowIndex * (electrodeDepth + gapSizeZ)) + (halfElectrodeDepth);

            electrode.position.set(xPos, 0, zPos);
            scene.add(electrode);
            column[rowIndex] = { electrode };
        }
    }

    resetMeaPlanePositions();
    prewarmPackedRenderer();

    renderer.domElement.style.filter = windowStyle.getPropertyValue('--canvas-3d-filter');
    renderer.domElement.style.touchAction = 'none';

    renderer.domElement.addEventListener('click', onRendererMouseClick, false);
    renderer.domElement.addEventListener('contextmenu', onRendererRightClick, false);
    renderer.domElement.addEventListener('mousemove', onRendererMouseOver, false);
    renderer.domElement.addEventListener('mouseout', onRendererMouseOut, false);
    renderer.domElement.addEventListener('touchstart', onTouchStart, { passive: false });
    renderer.domElement.addEventListener('touchmove', onTouchMove, { passive: false });
    renderer.domElement.addEventListener('touchend', onTouchEnd, { passive: false });
}

function render(timestamp) {
    if (rendererElement.style.display === 'none' || rendererElement.hidden) {
        stopAnimation();
        return;
    }

    const elapsedTime = (timestamp - firstTimestamp) * 0.001;

    // Timing measurements for debug mode
    const renderStartTime = DEBUG_MODE ? performance.now() : 0;
    let shiftEndTime = 0;
    let addEndTime = 0;

    animationRequestId = requestAnimationFrame(render);

    // Track FPS
    if (DEBUG_MODE && lastTimestamp !== undefined) {
        const frameTime = timestamp - lastTimestamp;
        const fps = 1000 / frameTime;
        fpsHistory.push(fps);
        if (fpsHistory.length > maxHistoryLength) {
            fpsHistory.shift();
        }

        // Calculate exponential moving average FPS (using frame time for stability)
        // EMA smoothing factor: lower = more smoothing (0.05 = ~20 frame smoothing)
        const emaAlpha = 0.05;
        const lastAvgFps = fpsAverageHistory.length > 0 ? fpsAverageHistory[fpsAverageHistory.length - 1] : fps;
        const avgFps = lastAvgFps + emaAlpha * (fps - lastAvgFps);
        fpsAverageHistory.push(avgFps);
        if (fpsAverageHistory.length > maxHistoryLength) {
            fpsAverageHistory.shift();
        }
    }

    const analysisMsPerResult = getAnalysisMsPerResult();
    if (!analysisMsPerResult)
        return;

    if (firstTimestamp === undefined) {
        if (isBuffering())
            return;

        firstTimestamp = timestamp;
        lastTimestamp = timestamp;
        return;
    }

    const relativeTimestamp = timestamp - lastTimestamp;
    lastTimestamp = timestamp;

    const depthPerMs = electrodeDepth / (textureWidth * measurementPlanes * analysisMsPerResult)
    let planesCompleted = 0

    // Reset packed history before the pause check when playback resumes.
    if (window.resuming === true) {
        window.resuming = false;
        clearGeometries();
        resetMeaPlanePositions();
        return;
    }

    if (window.paused !== true && !getIsPlaybackPaused()) {
        for (let i = 0; i < measurementPlanes; i++)
            planePositions[i] -= depthPerMs * relativeTimestamp;

        while (planePositions[0] < 0 - halfElectrodeDepth) {
            let position = planePositions.shift();
            position += electrodeDepth;
            planePositions.push(position);

            planesCompleted++;
            drawPlane--;
        }

        if (drawPlane < 0) {
            continueAnimation();
            return;
        }
    }

    if (DEBUG_MODE) {
        shiftEndTime = performance.now();
    }

    let frontJourneyProgress = (halfElectrodeDepth - planePositions[frontPlaneIndex]) / (electrodeDepth / measurementPlanes);
    if (frontJourneyProgress < 0.0) {
        console.error(`Front measurement progress is out of range at ${frontJourneyProgress}`);
        frontJourneyProgress = 0.0;
    }
    if (frontJourneyProgress > 1.0) {
        console.error(`Front measurement progress is out of range at ${frontJourneyProgress}`);
        frontJourneyProgress = 1.0;
    }

    const drawUpToPos         = Math.round(textureWidth * frontJourneyProgress);
    const maxAnalysisToRender = ((frontPlaneIndex - drawPlane) * textureWidth) + drawUpToPos - drawPos;

    if (DEBUG_MODE)
    {
        entriesHistory.push(maxAnalysisToRender);
        if (entriesHistory.length > maxHistoryLength) {
            entriesHistory.shift();
        }

        bufferHistory.push(getBufferSize());
        if (bufferHistory.length > maxHistoryLength) {
            bufferHistory.shift();
        }
    }

    // The analysis module owns and reuses this channel-major Uint16Array. Read
    // it synchronously: retaining it beyond this frame would observe later data.
    const analysisToRender = getPackedAnalysisToRender(maxAnalysisToRender);
    const analysisCount    = analysisToRender.count;
    const analysisStride   = analysisToRender.stride;
    const analysisData     = analysisToRender.data;
    const analysisMissing  = maxAnalysisToRender - analysisCount;

    if (DEBUG_MODE)
    {
        // Get buffering state history AFTER fetching analysis to render
        isBufferingHistory.push(isBuffering());
        if (isBufferingHistory.length > maxHistoryLength) {
            isBufferingHistory.shift();
        }
    }

    if (window.paused === true) {
        updatePackedInstanceVisibility(
            packedWaveformMaterial.uniforms.waveformAngle.value
        );
        flushPackedMarkerBuffers();
        bloomRenderer.render();
        return;
    }

    let operationCount = 0;
    let amountToDraw = analysisCount + analysisMissing;

    while (amountToDraw > 0 && drawPlane < measurementPlanes) {
        const thisDrawAmount = Math.min(amountToDraw, textureWidth - drawPos);
        drawOperationPlanes[operationCount] = drawPlane;
        drawOperationPositions[operationCount] = drawPos;
        drawOperationAmounts[operationCount] = thisDrawAmount;
        operationCount++;
        amountToDraw -= thisDrawAmount;
        drawPos += thisDrawAmount;

        if (drawPos >= textureWidth) {
            drawPlane++;
            drawPos = 0;
        }
    }

    // We always use the 'global' camera position, not the zoomed in version so the perspective is consistent.
    // Use cached vectors to avoid allocations per frame
    _cameraPosition.set(cameraPos.x, cameraPos.y, cameraPos.z);
    _lookAtVector.set(lookAt.x, lookAt.y, lookAt.z);
    _cameraVector.copy(_cameraPosition).sub(_lookAtVector).normalize();
    // _cameraFloorVector is already set to (0, 0, 1) at initialization
    const angleInRadians = _cameraVector.angleTo(_cameraFloorVector);

    recyclePackedPlaneSlots(planesCompleted);
    writePackedAnalysis(
        operationCount,
        analysisCount,
        analysisStride,
        analysisData,
        elapsedTime
    );

    // Brightness now lives in one 64-float uniform array, so every visible
    // sample reacts without touching hundreds of thousands of vertices.
    if (analysisCount > 0) {
        const brightnessDecay = Math.pow(flashDecayRate, analysisCount);
        for (const channel of renderChannels) {
            if (channelBrightness[channel] > 1.0) {
                channelBrightness[channel] *= brightnessDecay;
                if (channelBrightness[channel] < 1.0)
                    channelBrightness[channel] = 1.0;
            }
        }
    }

    const markerFadeOutPeriod = 2 * (electrodeDepth / measurementPlanes);
    const markerFadeOutEnd    = 1 * (electrodeDepth / measurementPlanes);
    const waveformFadeOutPeriod = 2 * (electrodeDepth / measurementPlanes);
    for (let planeIndex = 0; planeIndex < measurementPlanes; planeIndex++) {
        const planePosition = planePositions[planeIndex];
        markerPlaneOpacities[planeIndex] = Math.max(
            0,
            planePosition > 0 - halfElectrodeDepth + markerFadeOutPeriod
                ? 1.0
                : (planePosition + halfElectrodeDepth - markerFadeOutEnd) /
                    (markerFadeOutPeriod - markerFadeOutEnd)
        );
        waveformPlaneOpacities[planeIndex] = Math.max(
            0,
            planePosition > 0 - halfElectrodeDepth + waveformFadeOutPeriod
                ? 1.0
                : (planePosition + halfElectrodeDepth) / waveformFadeOutPeriod
        );
        waveformPlaneDepths[planeIndex] = Math.max(
            0,
            Math.min(1, (planePosition + halfElectrodeDepth) / electrodeDepth)
        );
    }

    preparePackedSceneForRender(angleInRadians, elapsedTime);

    if (DEBUG_MODE) {
        addEndTime = performance.now();
        const totalMarkers = packedMarkerBuffers.spike.visibleCount +
            packedMarkerBuffers.stim.visibleCount;
        markerCountHistory.push(totalMarkers);
        if (markerCountHistory.length > maxHistoryLength) {
            markerCountHistory.shift();
        }
    }

    if (DEBUG_MODE) {
        const renderEndTime   = performance.now();
        const totalRenderTime = renderEndTime - renderStartTime;
        const shiftTime       = shiftEndTime - renderStartTime;
        const addTime         = addEndTime - shiftEndTime;
        const remainingTime   = renderEndTime - addEndTime;

        shiftTimeHistory.push(shiftTime);
        if (shiftTimeHistory.length > maxHistoryLength) {
            shiftTimeHistory.shift();
        }

        addTimeHistory.push(addTime);
        if (addTimeHistory.length > maxHistoryLength) {
            addTimeHistory.shift();
        }

        remainingTimeHistory.push(remainingTime);
        if (remainingTimeHistory.length > maxHistoryLength) {
            remainingTimeHistory.shift();
        }
    }

    // Process any pending raycast update that was throttled
    if (pendingRaycastUpdate !== null) {
        const now = performance.now();
        if (now - lastRaycastTime >= raycastThrottleMs) {
            lastRaycastTime = now;
            updateTooltipAndOutline(pendingRaycastUpdate.x, pendingRaycastUpdate.y, true);
            pendingRaycastUpdate = null;
        }
    }

    bloomRenderer.render();
    finishPackedTextureFrame();

    // lastTimestamp was advanced above, so reuse the captured frame delta.
    updateAdaptiveQuality(relativeTimestamp);
}

function doRendererLayout() {
    // Guard against WebGL not being available
    if (!webglAvailable || !renderer || !bloomRenderer || !camera) {
        return;
    }

    const currentBloomStrength = bloomRenderer.compositeMaterial.uniforms.bloomStrength.value / devicePixelRatio;
    const currentTiltShiftStrength = bloomRenderer.tiltShiftMaterialH.uniforms.blurStrength.value / devicePixelRatio;

    devicePixelRatio = window.devicePixelRatio || 1;

    let width  = Math.floor(rendererElement.clientWidth || document.body.clientWidth);
    let height = Math.floor(Math.max(
        window.innerHeight || 0,
        rendererElement.clientHeight || 0,
        document.documentElement.clientHeight || 0,
        document.body.clientHeight || 0
    ));

    renderer.setPixelRatio(devicePixelRatio);
    renderer.setSize(width, height);
    bloomRenderer.setSize(width, height);
    if (DEBUG_MODE)
        console.log(`Renderer size: ${width} x ${height}, pixel ratio: ${devicePixelRatio}`);

    const aspect = width / height;
    const horizontalFovRadians = cameraBaseFovDeg * (Math.PI / 180);
    // The original intended aspect ratio is 16:9 (i.e. 9/16 = 0.5625), so we adjust the vertical FOV accordingly to preserve horizontal FOV
    const verticalFovRadians = 2 * Math.atan(Math.tan(horizontalFovRadians / 2) / (aspect * 0.5625));
    camera.fov = Math.max(cameraBaseFovDeg, verticalFovRadians * (180 / Math.PI));
    if (DEBUG_MODE)
        console.log(`Camera FOV set to ${camera.fov} degrees for aspect ratio ${aspect}`);

    camera.aspect = aspect;
    camera.updateProjectionMatrix();

    setBloomStrength(currentBloomStrength);
    setTiltShiftStrength(currentTiltShiftStrength);
}

function createRenderer() {
    // Check for WebGL support first
    if (!window.WebGLRenderingContext) {
        console.error('WebGL is not supported by this browser');
        throw new Error('WebGL not supported');
    }

    // Test if WebGL context can actually be created
    const testCanvas = document.createElement('canvas');
    const testGl = testCanvas.getContext('webgl2') || testCanvas.getContext('webgl') || testCanvas.getContext('experimental-webgl');
    if (!testGl) {
        console.error('WebGL context could not be created. Hardware acceleration may be disabled.');
        throw new Error('WebGL context creation failed');
    }

    const width  = visualiserContainer?.clientWidth || 1;
    const height = Math.max(
        window.innerHeight || 0,
        visualiserContainer?.clientHeight || 0,
        document.documentElement.clientHeight || 0
    ) || 1;

    let renderer;
    try {
        renderer = new THREE.WebGLRenderer({
            antialias      : false,
            powerPreference: 'high-performance',
            alpha          : true,
            precision      : 'lowp',
            stencil        : false,
            depth          : false,
        });
    } catch (e) {
        console.error('Failed to create WebGL renderer:', e);
        throw e;
    }

    // Check if renderer was created successfully
    if (!renderer || !renderer.getContext()) {
        console.error('WebGL renderer creation failed - no context available');
        if (renderer) renderer.dispose();
        throw new Error('WebGL renderer creation failed: no context available');
    }

    renderer.setSize(width, height, false);
    renderer.setPixelRatio(devicePixelRatio);

    const gl = renderer.getContext();

    // Verify the context is valid and not lost
    if (gl.isContextLost()) {
        console.error('WebGL context was lost immediately after creation');
        renderer.dispose();
        throw new Error('WebGL context was lost');
    }

    const scene = new THREE.Scene();
    scene.sortObjects = true;  // Enable sorting for better transparency rendering
    const camera =
        new THREE.PerspectiveCamera(
            cameraBaseFovDeg,
            width / height,
            0.1,
            1000
        );

    camera.position.set(cameraPos.x, cameraPos.y, cameraPos.z);
    camera.lookAt(lookAt.x, lookAt.y, lookAt.z);
    camera.layers.enable(1);

    const raycaster = new THREE.Raycaster();
    raycaster.layers.enable(1);
    raycaster.layers.set(1);

    // Create bloom renderer
    const bloomRenderer = createBloomRenderer(renderer, scene, camera, width, height);

    rendererElement.appendChild(renderer.domElement);

    return { gl, renderer, scene, camera, raycaster, bloomRenderer };
}

function drawPlot(debugCtx, pixelRatio, plotX, plotY, plotWidth, plotHeight, dataHistory, label, color, options = {}) {
    const {
        showBufferingRegions = false,
        bufferingHistory = null,
        multiLine = false,
        colors = [color],
        labels = [label]
    } = options;

    // Plot background
    debugCtx.fillStyle = 'rgba(0, 0, 0, 0.5)';
    debugCtx.fillRect(plotX, plotY, plotWidth, plotHeight);

    // Find max value for scaling (for multi-line, check all datasets)
    let maxValue = 1;
    if (multiLine) {
        for (const data of dataHistory) {
            maxValue = Math.max(maxValue, ...data);
        }
    } else {
        maxValue = Math.max(...dataHistory, 1);
    }

    // Fill buffering regions with red background
    if (showBufferingRegions && bufferingHistory && bufferingHistory.length > 1) {
        let inBufferingRegion = false;
        let regionStartIndex = 0;

        for (let i = 0; i < bufferingHistory.length; i++) {
            if (bufferingHistory[i] && !inBufferingRegion) {
                inBufferingRegion = true;
                regionStartIndex = i;
            }
            else if (!bufferingHistory[i] && inBufferingRegion) {
                inBufferingRegion = false;
                const startX = plotX + (regionStartIndex / maxHistoryLength) * plotWidth;
                const endX = plotX + (i / maxHistoryLength) * plotWidth;
                debugCtx.fillStyle = 'rgba(255, 0, 0, 0.3)';
                debugCtx.fillRect(startX, plotY, endX - startX, plotHeight);
            }
        }

        if (inBufferingRegion) {
            const startX = plotX + (regionStartIndex / maxHistoryLength) * plotWidth;
            const endX = plotX + plotWidth;
            debugCtx.fillStyle = 'rgba(255, 0, 0, 0.3)';
            debugCtx.fillRect(startX, plotY, endX - startX, plotHeight);
        }
    }

    // Draw plot lines
    const datasets = multiLine ? dataHistory : [dataHistory];
    const lineColors = multiLine ? colors : [color];

    for (let datasetIndex = 0; datasetIndex < datasets.length; datasetIndex++) {
        const data = datasets[datasetIndex];
        if (data.length > 1) {
            debugCtx.strokeStyle = lineColors[datasetIndex];
            debugCtx.lineWidth = 1 * pixelRatio;
            debugCtx.lineCap = 'bevel';
            debugCtx.lineJoin = 'bevel';
            debugCtx.beginPath();

            for (let i = 0; i < data.length; i++) {
                const plotXPos = plotX + (i / maxHistoryLength) * plotWidth;
                const plotYPos = plotY + plotHeight - (data[i] / maxValue) * plotHeight;

                if (i === 0) {
                    debugCtx.moveTo(plotXPos, plotYPos);
                } else {
                    debugCtx.lineTo(plotXPos, plotYPos);
                }
            }

            debugCtx.stroke();
        }
    }

    // Draw plot axes and labels
    debugCtx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    debugCtx.lineWidth = 1 * pixelRatio;
    debugCtx.strokeRect(plotX, plotY, plotWidth, plotHeight);

    // Y-axis labels
    debugCtx.fillStyle = 'white';
    debugCtx.font = `${10 * pixelRatio}px monospace`;
    debugCtx.textAlign = 'right';
    debugCtx.fillText(`${Math.round(maxValue)}`, plotX - 5 * pixelRatio, plotY - 7 * pixelRatio);
    debugCtx.fillText('0', plotX - 5 * pixelRatio, plotY + plotHeight - 10 * pixelRatio);

    // Label(s)
    debugCtx.textAlign = 'left';
    if (multiLine) {
        for (let i = 0; i < labels.length; i++) {
            debugCtx.fillStyle = lineColors[i];
            debugCtx.fillText(labels[i], plotX + 5 * pixelRatio, plotY + plotHeight - 15 * pixelRatio - (i * 12 * pixelRatio));
        }
    } else {
        debugCtx.fillStyle = 'white';
        debugCtx.fillText(label, plotX + 5 * pixelRatio, plotY + plotHeight - 15 * pixelRatio);
    }
}

function createBloomRenderer(renderer, scene, camera, width, height) {
    const pixelRatio = renderer.getPixelRatio();

    // Create a separate 2D canvas for text overlay and plot
    const debugCanvas = document.createElement('canvas');

    debugCanvas.style.position      = 'absolute';
    debugCanvas.style.top           = '0';
    debugCanvas.style.left          = '0';
    debugCanvas.style.pointerEvents = 'none';
    debugCanvas.style.zIndex        = '10000';

    debugCanvas.width        = width * pixelRatio;
    debugCanvas.height       = height * pixelRatio;
    debugCanvas.style.width  = `${width}px`;
    debugCanvas.style.height = `${height}px`;
    const debugCtx = debugCanvas.getContext('2d');

    // Keep body-level stacking, but match the 3D renderer's initial visibility.
    if (DEBUG_MODE) {
        debugCanvas.style.display =
            rendererElement.style.display === 'none' || rendererElement.hidden
                ? 'none'
                : 'block';
        document.body.appendChild(debugCanvas);
    }

    const targetType = THREE.UnsignedByteType;

    // Render targets with hiDPI support
    const msaaSamples = currentQualitySettings.msaaSamples ?? 8;  // Default to 8 if not specified
    const renderTarget = new THREE.WebGLRenderTarget(width * pixelRatio, height * pixelRatio, {
        samples  : Math.min(msaaSamples, renderer.capabilities.maxSamples),   // Quality-dependent MSAA
        type     : targetType,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter
    });
    const blurDivisor = currentQualitySettings.blurTargetDivisor;
    const brightTarget = new THREE.WebGLRenderTarget((width / blurDivisor) * pixelRatio, (height / blurDivisor) * pixelRatio, {
        type: targetType
    });
    const blurTarget1 = new THREE.WebGLRenderTarget((width / blurDivisor) * pixelRatio, (height / blurDivisor) * pixelRatio, {
        type: targetType
    });
    const blurTarget2 = new THREE.WebGLRenderTarget((width / blurDivisor) * pixelRatio, (height / blurDivisor) * pixelRatio, {
        type: targetType
    });
    const tiltShiftTarget = new THREE.WebGLRenderTarget(width * pixelRatio, height * pixelRatio, {
        type: targetType
    });
    const tiltShiftTemp = new THREE.WebGLRenderTarget(width * pixelRatio, height * pixelRatio, {
        type: targetType
    });

    // Brightness extraction shader - extract bright RGB regardless of alpha
    const brightPassShader = {
        uniforms: {
            tDiffuse: { value: null },
            luminosityThreshold: { value: bloomThreshold }
        },
        vertexShader: `
            varying vec2 vUv;
            void main() {
                vUv = uv;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: `
            uniform sampler2D tDiffuse;
            uniform float luminosityThreshold;
            varying vec2 vUv;

            void main() {
                vec4 texel = texture2D(tDiffuse, vUv);
                // Extract bright areas based on RGB luminosity only
                float luminosity = dot(texel.rgb, vec3(0.299, 0.587, 0.114));
                float brightness = smoothstep(luminosityThreshold, luminosityThreshold + 0.1, luminosity);
                // Output bright color with full opacity so bloom can spread
                gl_FragColor = vec4(texel.rgb * brightness, 1.0);
            }
        `
    };

    // Blur shader - preserve RGB, ignore alpha
    const blurShader = {
        uniforms: {
            tDiffuse  : { value: null },
            resolution: { value: new THREE.Vector2(1.0 / ((width / blurDivisor) * pixelRatio), 1.0 / ((height / blurDivisor) * pixelRatio)) },
            direction : { value: new THREE.Vector2(1, 0) }
        },
        vertexShader: `
            varying vec2 vUv;
            void main() {
                vUv = uv;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: `
            uniform sampler2D tDiffuse;
            uniform vec2 resolution;
            uniform vec2 direction;
            varying vec2 vUv;

            void main() {
                vec2 offset = direction * resolution;
                vec3 color = vec3(0.0);
                color += texture2D(tDiffuse, vUv - offset * 3.0).rgb * 0.015625;
                color += texture2D(tDiffuse, vUv - offset * 2.0).rgb * 0.09375;
                color += texture2D(tDiffuse, vUv - offset).rgb * 0.234375;
                color += texture2D(tDiffuse, vUv).rgb * 0.3125;
                color += texture2D(tDiffuse, vUv + offset).rgb * 0.234375;
                color += texture2D(tDiffuse, vUv + offset * 2.0).rgb * 0.09375;
                color += texture2D(tDiffuse, vUv + offset * 3.0).rgb * 0.015625;
                gl_FragColor = vec4(color, 1.0);
            }
        `
    };

    // Composite shader with alpha override for bloom
    const compositeShader = {
        uniforms: {
            tDiffuse     : { value: null },
            tBloom       : { value: null },
            bloomStrength: { value: minBloomStrength }
        },
        vertexShader: `
            varying vec2 vUv;
            void main() {
                vUv = uv;
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: `
            uniform sampler2D tDiffuse;
            uniform sampler2D tBloom;
            uniform float bloomStrength;
            varying vec2 vUv;

            void main() {
                vec4 original = texture2D(tDiffuse, vUv);
                vec3 bloom = texture2D(tBloom, vUv).rgb;

                // Add bloom to color
                vec3 color = original.rgb + bloom * bloomStrength;

                // Calculate bloom contribution to alpha
                float bloomLuminosity = dot(bloom, vec3(0.299, 0.587, 0.114));
                float bloomAlpha = bloomLuminosity * bloomStrength;

                // Use maximum of original alpha and bloom alpha
                float finalAlpha = max(original.a, bloomAlpha);

                gl_FragColor = vec4(color, finalAlpha);
            }
        `
    };

    // Create full-screen quads for each pass
    const quadGeometry = new THREE.PlaneGeometry(2, 2);

    const brightPassMaterial = new THREE.ShaderMaterial(brightPassShader);
    const brightPassQuad     = new THREE.Mesh(quadGeometry, brightPassMaterial);
    const brightPassScene    = new THREE.Scene();
    brightPassScene.add(brightPassQuad);

    const blurPassMaterial1 = new THREE.ShaderMaterial(blurShader);
    const blurPassQuad1     = new THREE.Mesh(quadGeometry, blurPassMaterial1);
    const blurPassScene1    = new THREE.Scene();
    blurPassScene1.add(blurPassQuad1);

    const blurPassMaterial2 = new THREE.ShaderMaterial({
        ...blurShader,
        uniforms: {
            tDiffuse  : { value: null },
            resolution: { value: new THREE.Vector2(1.0 / ((width / blurDivisor) * pixelRatio), 1.0 / ((height / blurDivisor) * pixelRatio)) },
            direction : { value: new THREE.Vector2(0, 1) }
        }
    });
    const blurPassQuad2  = new THREE.Mesh(quadGeometry, blurPassMaterial2);
    const blurPassScene2 = new THREE.Scene();
    blurPassScene2.add(blurPassQuad2);

    const compositeMaterial = new THREE.ShaderMaterial(compositeShader);
    const compositeQuad     = new THREE.Mesh(quadGeometry, compositeMaterial);
    const compositeScene    = new THREE.Scene();
    compositeScene.add(compositeQuad);

    const tiltShiftMaterialH = new THREE.ShaderMaterial(tiltShiftShader);
    const tiltShiftQuadH     = new THREE.Mesh(quadGeometry, tiltShiftMaterialH);
    const tiltShiftSceneH    = new THREE.Scene();
    tiltShiftSceneH.add(tiltShiftQuadH);

    const tiltShiftMaterialV = new THREE.ShaderMaterial({
        ...tiltShiftShader,
        uniforms: {
            tDiffuse    : { value: null },
            resolution  : { value: new THREE.Vector2(1.0 / (width * pixelRatio), 1.0 / (height * pixelRatio)) },
            focusHeight : { value: tiltShiftFocusHeight },
            focusWidth  : { value: tiltShiftFocusWidth },
            blurStrength: { value: minTiltShiftStrength },
            direction   : { value: new THREE.Vector2(0, 1) }
        }
    });
    const tiltShiftQuadV  = new THREE.Mesh(quadGeometry, tiltShiftMaterialV);
    const tiltShiftSceneV = new THREE.Scene();
    tiltShiftSceneV.add(tiltShiftQuadV);

    const orthoCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    let totalDrawCalls = 0;
    let totalTriangles = 0;

    function renderPass(target, clearColor, clearAlpha, passScene, passCamera) {
        renderer.setRenderTarget(target);
        renderer.setClearColor(clearColor, clearAlpha);
        renderer.clear();
        renderer.render(passScene, passCamera);

        if (DEBUG_MODE) {
            totalDrawCalls += renderer.info.render.calls;
            totalTriangles += renderer.info.render.triangles;
        }
    }

    return {
        render: function() {
            // Store original clear color and alpha
            const originalClearColor = renderer.getClearColor(new THREE.Color());
            const originalClearAlpha = renderer.getClearAlpha();
            const pipelineStart = DEBUG_MODE ? performance.now() : 0;

            // Post-processing pass table, excluding the scene render:
            //
            //   bloom  tilt   passes
            //   off    off    1 pass-through resolve
            //   on     off    bright, blur H, blur V, composite
            //   off    on     tilt H, tilt V
            //   on     on     bright, blur H, blur V, composite, tilt H, tilt V
            //
            // Strength checks matter because camera zoom can reduce an enabled
            // effect to zero. In that case its passes must also be skipped.
            const bloomActive = currentQualitySettings.bloomEnabled &&
                compositeMaterial.uniforms.bloomStrength.value > 0;
            const tiltShiftActive = currentQualitySettings.tiltShiftEnabled &&
                tiltShiftMaterialH.uniforms.blurStrength.value > 0;

            totalDrawCalls = 0;
            totalTriangles = 0;

            // Always retain the MSAA render target. It is also the source for
            // post-processing and the final pass-through path.
            renderPass(renderTarget, 0x000000, 0, scene, camera);

            if (bloomActive) {
                brightPassMaterial.uniforms.tDiffuse.value = renderTarget.texture;
                renderPass(brightTarget, 0x000000, 0, brightPassScene, orthoCamera);

                blurPassMaterial1.uniforms.tDiffuse.value = brightTarget.texture;
                renderPass(blurTarget1, 0x000000, 0, blurPassScene1, orthoCamera);

                blurPassMaterial2.uniforms.tDiffuse.value = blurTarget1.texture;
                renderPass(blurTarget2, 0x000000, 0, blurPassScene2, orthoCamera);

                compositeMaterial.uniforms.tDiffuse.value = renderTarget.texture;
                compositeMaterial.uniforms.tBloom.value = blurTarget2.texture;
                renderPass(
                    tiltShiftActive ? tiltShiftTarget : null,
                    tiltShiftActive ? 0x000000 : originalClearColor,
                    tiltShiftActive ? 0 : originalClearAlpha,
                    compositeScene,
                    orthoCamera
                );
            }

            if (tiltShiftActive) {
                tiltShiftMaterialH.uniforms.tDiffuse.value = bloomActive
                    ? tiltShiftTarget.texture
                    : renderTarget.texture;
                renderPass(tiltShiftTemp, 0x000000, 0, tiltShiftSceneH, orthoCamera);

                tiltShiftMaterialV.uniforms.tDiffuse.value = tiltShiftTemp.texture;
                renderPass(
                    null,
                    originalClearColor,
                    originalClearAlpha,
                    tiltShiftSceneV,
                    orthoCamera
                );
            } else if (!bloomActive) {
                // Preserve the requested strength while using this shader as a
                // one-draw pass-through for the MSAA target.
                const tiltShiftStrength = tiltShiftMaterialV.uniforms.blurStrength.value;
                tiltShiftMaterialV.uniforms.tDiffuse.value = renderTarget.texture;
                tiltShiftMaterialV.uniforms.blurStrength.value = 0;
                renderPass(
                    null,
                    originalClearColor,
                    originalClearAlpha,
                    tiltShiftSceneV,
                    orthoCamera
                );
                tiltShiftMaterialV.uniforms.blurStrength.value = tiltShiftStrength;
            }

            if (DEBUG_MODE) {
                lastDrawCalls = totalDrawCalls;
                lastTriangles = totalTriangles;
                pipelineSceneHistory.push(performance.now() - pipelineStart);
                if (pipelineSceneHistory.length > maxHistoryLength)
                    pipelineSceneHistory.shift();

                this.renderDebugOverlay();
            }
        },

        // Debug overlay rendering extracted to a separate function for reuse
        renderDebugOverlay: function() {
            // Get current pixel ratio from renderer (not the stale closure variable)
            // This ensures the debug overlay scales correctly when DPI changes
            const currentPixelRatio = renderer.getPixelRatio();

            debugCtx.clearRect(0, 0, debugCanvas.width, debugCanvas.height);

            const fontSize = 14 * currentPixelRatio;
            debugCtx.font = `${fontSize}px monospace`;
            debugCtx.fillStyle = 'white';
            debugCtx.textAlign = 'left';
            debugCtx.textBaseline = 'top';

            const adaptiveStatus = adaptiveQualityEnabled ? ` (adaptive: ${adaptiveQualityState.currentLevel})` : ' (fixed)';
            const bloomStatus = currentQualitySettings.bloomEnabled ? '' : ' [no bloom]';
            const avgFps = fpsAverageHistory.at(-1) ? Math.round(fpsAverageHistory.at(-1)) : 0;
            const text = `Quality: ${activeQuality}${adaptiveStatus}${bloomStatus}, Requested: ${entriesHistory.at(-1) || 0}, Buffer: ${bufferHistory.at(-1) || 0}${isBufferingHistory.at(-1) ? ' (Buffering...)' : ''}, FPS: ${avgFps}, Markers: ${markerCountHistory.at(-1) || 0}, Draws: ${lastDrawCalls}, Tris: ${lastTriangles}`;
            const padding = 15 * currentPixelRatio;
            const x = padding;
            const y = padding;

            // Background for text
            const metrics = debugCtx.measureText(text);
            const textWidth = metrics.width;
            const textHeight = fontSize * 1.2;
            debugCtx.fillStyle = 'rgba(0, 0, 0, 0.5)';
            debugCtx.fillRect(x, y, textWidth + padding * 2, textHeight);

            // Text
            debugCtx.fillStyle = isBufferingHistory.at(-1) ? 'red' : 'white';
            debugCtx.fillText(text, x + padding, y);

            // Plot dimensions
            const plotWidth = 300 * currentPixelRatio;
            const plotHeight = 80 * currentPixelRatio;
            const plotSpacing = 5 * currentPixelRatio;

            // Draw Buffer Size plot
            const bufferPlotX = 2 * x;
            const bufferPlotY = y + textHeight + padding;
            drawPlot(debugCtx, currentPixelRatio, bufferPlotX, bufferPlotY, plotWidth, plotHeight, bufferHistory, 'Buffer', '#00ff00', {
                showBufferingRegions: true,
                bufferingHistory: isBufferingHistory
            });

            // Draw Last Entries plot
            const entriesPlotX = 2 * x;
            const entriesPlotY = bufferPlotY + plotHeight + plotSpacing;
            drawPlot(debugCtx, currentPixelRatio, entriesPlotX, entriesPlotY, plotWidth, plotHeight, entriesHistory, 'Requested', '#ff9900', {
                showBufferingRegions: true,
                bufferingHistory: isBufferingHistory
            });

            // Draw FPS plot (raw and smoothed average)
            const fpsPlotX = 2 * x;
            const fpsPlotY = entriesPlotY + plotHeight + plotSpacing;
            drawPlot(debugCtx, currentPixelRatio, fpsPlotX, fpsPlotY, plotWidth, plotHeight,
                [fpsHistory, fpsAverageHistory],
                'FPS',
                '#00ffff',
                {
                    multiLine: true,
                    colors: ['#00ffff', '#ffff00'],
                    labels: ['Raw', 'Avg']
                }
            );

            // Draw Marker Count plot
            const markerPlotX = 2 * x;
            const markerPlotY = fpsPlotY + plotHeight + plotSpacing;
            drawPlot(debugCtx, currentPixelRatio, markerPlotX, markerPlotY, plotWidth, plotHeight, markerCountHistory, 'Markers', '#ff00ff');

            // Draw Render Timing plot (multi-line)
            const timingPlotX = 2 * x;
            const timingPlotY = markerPlotY + plotHeight + plotSpacing;
            drawPlot(debugCtx, currentPixelRatio, timingPlotX, timingPlotY, plotWidth, plotHeight,
                [shiftTimeHistory, addTimeHistory, remainingTimeHistory],
                'Timing (ms)',
                '#ffff00',
                {
                    multiLine: true,
                    colors: ['#ff0000', '#00ff00', '#0000ff'],
                    labels: ['Shift', 'Add', 'Remaining']
                }
            );

            // Draw GPU Timing plot (single line - total rendering time)
            const pipelinePlotX = 2 * x;
            const pipelinePlotY = timingPlotY + plotHeight + plotSpacing;
            drawPlot(debugCtx, currentPixelRatio, pipelinePlotX, pipelinePlotY, plotWidth, plotHeight,
                pipelineSceneHistory,
                'GPU (ms)',
                '#ff00ff'
            );
        },
        setSize: function(w, h) {
            const pixelRatio = renderer.getPixelRatio();
            renderTarget.setSize(w * pixelRatio, h * pixelRatio);
            brightTarget.setSize((w / blurDivisor) * pixelRatio, (h / blurDivisor) * pixelRatio);
            blurTarget1.setSize((w / blurDivisor) * pixelRatio, (h / blurDivisor) * pixelRatio);
            blurTarget2.setSize((w / blurDivisor) * pixelRatio, (h / blurDivisor) * pixelRatio);
            tiltShiftTarget.setSize(w * pixelRatio, h * pixelRatio);
            tiltShiftTemp.setSize(w * pixelRatio, h * pixelRatio);
            blurPassMaterial1.uniforms.resolution.value.set(1.0 / ((w / blurDivisor) * pixelRatio), 1.0 / ((h / blurDivisor) * pixelRatio));
            blurPassMaterial2.uniforms.resolution.value.set(1.0 / ((w / blurDivisor) * pixelRatio), 1.0 / ((h / blurDivisor) * pixelRatio));
            tiltShiftMaterialH.uniforms.resolution.value.set(1.0 / (w * pixelRatio), 1.0 / (h * pixelRatio));
            tiltShiftMaterialV.uniforms.resolution.value.set(1.0 / (w * pixelRatio), 1.0 / (h * pixelRatio));

            if (!DEBUG_MODE)
                return;

            debugCanvas.width        = w * pixelRatio;
            debugCanvas.height       = h * pixelRatio;
            debugCanvas.style.width  = `${w}px`;
            debugCanvas.style.height = `${h}px`;
        },
        setDebugVisible: function(visible) {
            if (DEBUG_MODE)
                debugCanvas.style.display = visible ? 'block' : 'none';
        },
        compositeMaterial : compositeMaterial,
        brightPassMaterial: brightPassMaterial,
        tiltShiftMaterialH: tiltShiftMaterialH,
        tiltShiftMaterialV: tiltShiftMaterialV,
    };
}

function paramToNumber(name, min, max, defaultValue, allowFloat = false) {
    let value = urlParams.get(name);
    if (!value)
        return defaultValue;

    if (allowFloat)
        value = parseFloat(value);
    else
        value = parseInt(value);
    if (isNaN(value))
        return defaultValue;

    if (value < min || value > max)
        return defaultValue;

    return value;
}
