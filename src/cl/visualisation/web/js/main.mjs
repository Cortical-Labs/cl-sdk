import { connect, setVisibleAbsUv, getVisibleAbsUv, getAnalysisToRender, getPackedAnalysisToRender, getAnalysisMsPerResult, getIsPlaybackPaused, stimulate, reset, setDcOffsetCorrection, getDcOffsetCorrection, setHideCrosstalk, getHideCrosstalk, getUrlSearchParams, flushAnalysisBuffer, isBuffering, PACKED_ANALYSIS_FLAG_VALID, PACKED_ANALYSIS_FLAG_SPIKE, PACKED_ANALYSIS_FLAG_STIM } from './mea/analysis.mjs';
import { rowColChannelLayout, showSnackbar } from './mea/layout.mjs';
import { createChannelDetailController } from './mea/channel-detail-controller.mjs';
import { createActivityWebGLRenderer } from './activity-webgl-renderer.mjs';
import { initVisualiserLayout } from './responsive-layout.mjs';

// Keep CSS tooltips beside the pointer. Shared here so every host gets the same
// behaviour without carrying its own inline script.
const tooltipStyle = document.createElement('style');
document.head.appendChild(tooltipStyle);
document.addEventListener('mousemove', (event) =>
{
    if (!document.querySelector('[data-tooltip]:hover'))
        return;

    tooltipStyle.textContent = `
        [data-tooltip]:hover:after {
            left: ${event.clientX + 15}px !important;
            top: ${event.clientY + 15}px !important;
            bottom: auto !important;
        }
    `;
});

connect(); // Start analysis module connection

//
// Set up page event handlers
//

const minVisibleRangeAbs = 20;
const maxVisibleRangeAbs = 6400;

const urlParams = getUrlSearchParams();

// Diagnostic/compatibility override. The normal path still selects WebGL2 when
// available; ?renderer=canvas skips context creation and uses Canvas2D directly.
const forceCanvasRenderer = urlParams.get('renderer') === 'canvas';
const debugMode = parseInt(urlParams.get('debugMode') || '0', 10) === 1;

// Check if we're in Jupyter mode via the query parameter.
// In Jupyter mode, user controls are hidden, click to stim is disabled, keyboard shortcuts are disabled, and the visible range is fixed to 100uV.
// None of these updates the local storage, so the main web console UI is unaffected.
const isJupyterMode = urlParams.get('jupyterMode') === '1';

const isSideBarMode = urlParams.get('sidebarMode') === '1';
const plotMode      = urlParams.get('plotMode') || '2d';

const focusOnChannels = urlParams.get('focusOnChannels')?.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));

const headerElement = document.querySelector('header');
if (isJupyterMode && headerElement)
{
    headerElement.style.display = 'none';
    headerElement.hidden = true;
}

const isMobile = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);

// When embedded in an iframe (e.g. the signal page), the parent relays how far
// this iframe extends below the visible viewport so the snackbar can lift clear
// of the iOS floating address bar / home indicator. env() is always 0 inside an
// iframe, so this is the only way to know the real safe-area offset here.
window.addEventListener('message', (event) =>
{
    const data = event.data;
    if (data && data.type === 'vis:bottom-inset' && typeof data.value === 'number')
    {
        const px = Math.max(0, data.value);
        document.documentElement.style.setProperty('--snackbar-bottom-inset', px + 'px');
    }
});

document.onkeydown =
    event =>
    {
        // Disable keyboard shortcuts in Jupyter mode
        if (isJupyterMode)
            return;

        // Check if the pressed key is the spacebar
        if (event.code === 'Space')
        {
            const target = event.target;
            const isInteractiveElement =
                target.isContentEditable ||
                ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(target.tagName) ||
                target.hasAttribute('tabindex');

            if (isInteractiveElement)
                return;

            // Prevent default page scrolling
            event.preventDefault();

            // Pause / resume the rendering
            pause_toggle();
        }
    };

async function stimulateChannel(channel) {
    if (isJupyterMode)
        return;

    let message;
    try
    {
        message = await stimulate(channel);
    }
    catch (e)
    {
        // This can fail if we don't get a response within the timeout, just log and ignore for now.
        console.error('Error stimulating channel:', e);
        return;
    }

    if (!message.success)
    {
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

async function resetDevice() {
    if (isResettingDevice)
        return;

    if (isJupyterMode)
        return;

    isResettingDevice = true;
    const resetButton = document.querySelector("#reset");
    resetButton.disabled = true;

    try {
        let message;
        try
        {
            message = await reset();
        }
        catch (e)
        {
            console.error('Error resetting device:', e);
            showSnackbar(`Error resetting device: ${e.message}`);
            return;
        }

        if (message.success)
            return;

        let friendlyMessage;
        if (message.message.includes('take control'))
            friendlyMessage = "The system is currently in use by another process.";
        else
            friendlyMessage = `Reset failed due to the following error: ${message.message}.`;

        if (!confirm(`${friendlyMessage}\nWould you like to force the reset?\n\nThis will terminate any active applications or Jupyter sessions accessing the device.`))
            return;

        try
        {
            message = await reset(true);
        }
        catch (e)
        {
            console.error('Error forcing reset:', e);
            showSnackbar(`Error forcing reset: ${e.message}`);
            return;
        }

        if (!message.success) {
            showSnackbar(`Forced reset failed with the following error: ${message.message}`);
        }
    } finally {
        isResettingDevice = false;
        resetButton.disabled = false;
    }
}

document.querySelector("#pause_toggle").onclick     = () => pause_toggle();
document.querySelector("#reset").addEventListener('click', async () => await resetDevice());
document.querySelector("#stimulate").addEventListener('click', async () => await stimulateChannel(selectedChannel));
document.querySelector("#enter-dark-mode").onclick  = () => setTheme('dark');
document.querySelector("#enter-light-mode").onclick = () => setTheme('light');

// Make paused states globally visible so that the 3D renderer can see them
window.paused   = false;
window.resuming = false;
const pause_toggle_button = document.querySelector("#pause_toggle");

let visibleAbsUv = 50.0;

function pause_toggle()
{
    window.paused = !window.paused;

    if (window.paused)
    {
        pause_toggle_button.innerHTML = 'Resume';
        window.paused   = true;
        window.resuming = false;
    }
    else
    {
        pause_toggle_button.innerHTML = 'Pause';
        window.paused   = false;
        window.resuming = true;
    }
}

let selectedChannel;
let isResettingDevice = false;

async function selectChannel(channel)
{
    selectedChannel = channel;
    document.querySelector("#stimulate").innerHTML = 'Stimulate Channel ' + selectedChannel;

    // Disable click-to-stimulate in Jupyter mode
    if (!isJupyterMode && document.querySelector("#click-to-stimulate").checked && !window.paused)
        await stimulateChannel(selectedChannel);
};

// selectChannel(27);
selectedChannel = 27;

function setupVisibleRangeControl()
{
    const uiControls          = document.querySelector('#visibleRangeDiv');
    const uiVisibleRangeIn    = document.querySelector('#visible_range_in');
    const uiVisibleRangeValue = document.querySelector('#visible_range_value');
    const uiVisibleRangeInput = document.querySelector('#visible_range_input');
    const uiVisibleRangeForm  = document.querySelector('#visible_range_form');

    if (isJupyterMode)
    {
        setVisibleAbsUv(100.0);
        return;
    }

    const minLog = Math.log(minVisibleRangeAbs);
    const maxLog = Math.log(maxVisibleRangeAbs);
    const scale  = (maxLog - minLog) / (maxVisibleRangeAbs - minVisibleRangeAbs);

    uiVisibleRangeIn.min = minVisibleRangeAbs;
    uiVisibleRangeIn.max = maxVisibleRangeAbs;

    function updateUi()
    {
        visibleAbsUv = getVisibleAbsUv();
        uiVisibleRangeIn.value = (Math.log(visibleAbsUv) - minLog) / scale + minVisibleRangeAbs;
        uiVisibleRangeValue.textContent = visibleAbsUv.toFixed(2);
        uiVisibleRangeInput.value = visibleAbsUv.toFixed(2);
    }

    function setRangeFromUiSlider()
    {
        const uV = Math.exp(minLog + scale * (uiVisibleRangeIn.value - minVisibleRangeAbs));
        // console.log("From UI: " + uV);
        setVisibleAbsUv(uV);
        updateUi();
    }

    function setRangeFromUiForm() {
        const uV = parseFloat(uiVisibleRangeInput.value);
        if (!isNaN(uV)) {
            setVisibleAbsUv(uV);
            updateUi();
        }
    }

    function setRangeFromStorage()
    {
        uiVisibleRangeIn.value          = (Math.log(getVisibleAbsUv()) - minLog) / scale + minVisibleRangeAbs;
        // console.log("From Storage: " + getVisibleAbsUv());
        updateUi();
    }

    uiVisibleRangeIn.addEventListener('input', setRangeFromUiSlider, false);

    window.addEventListener(
        'pageshow',
        (event) =>
        {
            setRangeFromStorage();

            uiControls.style.removeProperty('display');
        });

    window.addEventListener(
        'storage',
        (event) =>
        {
            // Sync the whole UI if any other tab changes the local storage
            if (event.storageArea === localStorage)
            {
                setRangeFromStorage();
            }
        });

    uiVisibleRangeForm.addEventListener('submit', (event) => {
        event.preventDefault();
        setRangeFromUiForm();
        });

    // The modules load via async import(), so the initial pageshow has usually
    // already fired by now. Apply the stored range directly so the slider is
    // populated and revealed on first load, not only after a bfcache restore.
    setRangeFromStorage();
    uiControls.style.removeProperty('display');
}

function setupDcOffsetCorrectionControl()
{
    const uiDcOffsetCorrection = document.querySelector('#dc-offset-correction');

    function updateUi()
    {
        uiDcOffsetCorrection.checked = getDcOffsetCorrection();
    }

    function setFromUi()
    {
        const isEnabled = uiDcOffsetCorrection.checked;
        setDcOffsetCorrection(isEnabled);
        updateUi();
    }

    function setFromStorage()
    {
        const isEnabled = getDcOffsetCorrection();
        updateUi();
    }

    uiDcOffsetCorrection.onchange =
        () =>
        {
            setFromUi();
        };

    // Apply stored state directly: async import() means the initial pageshow has
    // usually already fired before this listener is registered.
    setFromStorage();

    window.addEventListener(
        'pageshow',
        (event) =>
        {
            setFromStorage();
        });

    window.addEventListener(
        'storage',
        (event) =>
        {
            // Sync the whole UI if any other tab changes the local storage
            if (event.storageArea === localStorage)
            {
                setFromStorage();
            }
        });
}

function setupHideCrosstalkControl()
{
    // const uiHideCrosstalk = document.querySelector('#hide-crosstalk');

    // function updateUi()
    // {
    //     uiHideCrosstalk.checked = getHideCrosstalk();
    // }

    // function setFromUi()
    // {
    //     const isEnabled = uiHideCrosstalk.checked;
    //     setHideCrosstalk(isEnabled);
    //     updateUi();
    // }

    // function setFromStorage()
    // {
    //     const isEnabled = getHideCrosstalk(); // Yuck - get updates from local storage
    //     updateUi();
    // }

    // uiHideCrosstalk.onchange =
    //     () =>
    //     {
    //         setFromUi();
    //     };

    // window.addEventListener(
    //     'pageshow',
    //     (event) =>
    //     {
    //         setFromStorage();
    //     });

    // window.addEventListener(
    //     'storage',
    //     (event) =>
    //     {
    //         // Sync the whole UI if any other tab changes the local storage
    //         if (event.storageArea === localStorage)
    //         {
    //             setFromStorage();
    //         }
    //     });

    // Disable crosstalk by default for now
    setHideCrosstalk(true);
}

function setupClickToStimulateControl()
{
    const uiClickToStimulate = document.querySelector('#click-to-stimulate');

    function updateUi()
    {
        uiClickToStimulate.checked = localStorage.getItem('click-to-stimulate') === 'true';
    }

    function setFromUi()
    {
        const isEnabled = uiClickToStimulate.checked;
        localStorage.setItem('click-to-stimulate', isEnabled ? 'true' : 'false');
        updateUi();
    }

    function setFromStorage()
    {
        const isEnabled = localStorage.getItem('click-to-stimulate') === 'true';
        updateUi();
    }

    uiClickToStimulate.onchange =
        () =>
        {
            setFromUi();
        };

    // Apply stored state directly: async import() means the initial pageshow has
    // usually already fired before this listener is registered.
    setFromStorage();

    window.addEventListener(
        'pageshow',
        (event) =>
        {
            setFromStorage();
        });

    window.addEventListener(
        'storage',
        (event) =>
        {
            // Sync the whole UI if any other tab changes the local storage
            if (event.storageArea === localStorage)
            {
                setFromStorage();
            }
        });
}

function setupPlotModeControl()
{
    const uiPlotMode = document.querySelector('#plot-mode');

    // Jupyter mode is selected by the plotMode query parameter.
    if (isJupyterMode)
    {
        return;
    }

    function updateUi()
    {
        uiPlotMode.checked = localStorage.getItem('plot-mode') === '3d';

        // Toggle the 2D/3D display depending on the setting
        if (uiPlotMode.checked)
        {
            meaGrid.style.display  = 'none';
            meaGrid.hidden = true;
            renderer.style.display = 'flex';
            renderer.hidden = false;

            // Stop 2D animation and start 3D
            meaGrid.dispatchEvent(new Event('visibilitychange'));
            renderer.dispatchEvent(new Event('visibilitychange'));
        }
        else
        {
            renderer.style.display = 'none';
            renderer.hidden = true;
            meaGrid.style.display  = 'grid';
            meaGrid.hidden = false;

            // Clear 3D textures, stop 3D animation and start 2D
            renderer.dispatchEvent(new Event('visibilitychange'));
            meaGrid.dispatchEvent(new Event('visibilitychange'));
        }
    }

    function setFromUi()
    {
        const isEnabled = uiPlotMode.checked;
        localStorage.setItem('plot-mode', isEnabled ? '3d' : '2d');
        updateUi();
    }

    function setFromStorage()
    {
        updateUi();
    }

    uiPlotMode.onchange =
        () =>
        {
            setFromUi();
        };

    window.addEventListener(
        'pageshow',
        (event) =>
        {
            setFromStorage();
        });

    // The modules are loaded via async import(), so pageshow has usually already
    // fired by the time this listener is registered. Apply the stored mode once
    // directly. queueMicrotask defers until the module body has defined meaGrid
    // and renderer (declared later at module scope), avoiding a TDZ reference.
    queueMicrotask(setFromStorage);

    // We don't currently sync plot mode between tabs, as it would be disruptive
    // window.addEventListener(
    //     'storage',
    //     (event) =>
    //     {
    //         // Sync the whole UI if any other tab changes the local storage
    //         if (event.storageArea === localStorage)
    //         {
    //             setFromStorage();
    //         }
    //     });
}

setupVisibleRangeControl();
setupDcOffsetCorrectionControl();
setupHideCrosstalkControl();
setupClickToStimulateControl();
setupPlotModeControl();

//
// Rendering
//

function parseRgb(colorString)
{
    if (!colorString) return null;

    // Create a temporary element to resolve the color
    const d = document.createElement("div");
    d.style.color = colorString;
    document.body.appendChild(d);
    const computedColor = getComputedStyle(d).color;
    document.body.removeChild(d);

    const match = computedColor.match(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
    if (match)
    {
        return {
            r: parseInt(match[1], 10),
            g: parseInt(match[2], 10),
            b: parseInt(match[3], 10)
        };
    }
    return null;
}

function setTheme(mode)
{
    document.querySelector("html").setAttribute("data-theme", mode);

    const oldMinMaxColour = minMaxColour;
    const oldSpikeColour  = spikeColour;
    const oldStimColour   = stimColour;

    updateColoursFromTheme();

    localStorage.setItem('theme', mode);

    // WebGL keeps the samples as values, so a theme change only updates shader
    // uniforms. The Canvas2D fallback still has to recolour its stored bitmap.
    if (activityWebGLRenderer?.active)
        return;

    const oldMinMaxRgb = parseRgb(oldMinMaxColour);
    const oldSpikeRgb  = parseRgb(oldSpikeColour);
    const oldStimRgb   = parseRgb(oldStimColour);
    const newMinMaxRgb = parseRgb(minMaxColour);
    const newSpikeRgb  = parseRgb(spikeColour);
    const newStimRgb   = parseRgb(stimColour);

    if (!oldMinMaxRgb && !oldStimRgb && !oldSpikeRgb) return;

    for (let i = 0; i < contextAll.length; i++)
    {
        const context = contextAll[i];
        const canvas = canvasAll[i];

        if (canvas.width === 0 || canvas.height === 0) continue;

        const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
        const data = imageData.data;

        for (let p = 0; p < data.length; p += 4)
        {
            const r = data[p];
            const g = data[p + 1];
            const b = data[p + 2];
            const a = data[p + 3];

            if (a === 0) continue;

            // Heuristic to find pixels matching a color, accounting for anti-aliasing
            // This works by checking which color channels are active.
            const isMinMax = oldMinMaxRgb && (r > 0 === oldMinMaxRgb.r > 0) && (g > 0 === oldMinMaxRgb.g > 0) && (b > 0 === oldMinMaxRgb.b > 0);
            const isStim = oldStimRgb && (r > 0 === oldStimRgb.r > 0) && (g > 0 === oldStimRgb.g > 0) && (b > 0 === oldStimRgb.b > 0);
            const isSpike = oldSpikeRgb && (r > 0 === oldSpikeRgb.r > 0) && (g > 0 === oldSpikeRgb.g > 0) && (b > 0 === oldSpikeRgb.b > 0);

            if (isMinMax)
            {
                data[p]     = newMinMaxRgb.r;
                data[p + 1] = newMinMaxRgb.g;
                data[p + 2] = newMinMaxRgb.b;
            }
            else if (isSpike)
            {
                data[p]     = newSpikeRgb.r;
                data[p + 1] = newSpikeRgb.g;
                data[p + 2] = newSpikeRgb.b;
            }
            else if (isStim)
            {
                data[p]     = newStimRgb.r;
                data[p + 1] = newStimRgb.g;
                data[p + 2] = newStimRgb.b;
            }
        }
        context.putImageData(imageData, 0, 0);
    }
}

let minMaxColour;
let spikeColour;
let stimColour;
const canvasAll  = [];
const contextAll = [];
let activityWebGLRenderer = null;

// Setup colour change on prefers-color-scheme change
let isDarkMode = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
mediaQuery.addEventListener('change', (e) => {
    isDarkMode = e.matches;
    updateColoursFromTheme();
    if (!activityWebGLRenderer?.active)
        window.resuming = true;
});

function updateColoursFromTheme()
{
    const style = getComputedStyle(document.documentElement);

    minMaxColour  = style.getPropertyValue('--electrode-min-max-colour');
    spikeColour   = style.getPropertyValue(isDarkMode ? '--electrode-spike-indicator-colour' : '--electrode-spike-fill-colour');
    stimColour    = style.getPropertyValue(isDarkMode ? '--electrode-stim-colour' : '--electrode-stim-fill-colour');
    updateActivityWebGLColours(style);
}

function colourAsWebGL(value, fallback)
{
    const colour = parseRgb(value);
    return colour
        ? [colour.r / 255, colour.g / 255, colour.b / 255, 1]
        : fallback;
}

function updateActivityWebGLColours(style = getComputedStyle(document.documentElement))
{
    if (!activityWebGLRenderer)
        return;

    activityWebGLRenderer.setColours({
        background: colourAsWebGL(
            style.getPropertyValue('--electrode-background-colour'), [0, 0, 0, 1]
        ),
        trace: colourAsWebGL(minMaxColour, [1, 1, 1, 1]),
        spike: colourAsWebGL(spikeColour, [0, 1, 0, 1]),
        stim: colourAsWebGL(stimColour, [0, 1, 1, 1]),
        flash: colourAsWebGL(
            style.getPropertyValue('--electrode-spike-flash-colour'), [0.25, 0.25, 0.25, 1]
        ),
    });
    if (activityWebGLRenderer.active)
        activityWebGLRenderer.render(performance.now());
}

if (localStorage.getItem('theme'))
    setTheme(localStorage.getItem('theme'));
else
    updateColoursFromTheme();

const rowCount      = rowColChannelLayout.length;
const colCount      = rowColChannelLayout[0].length;
const channelCount  = rowCount * colCount;

// Create unwrapped channel -> canvas index
const channelCanvasLayout = new Array(64);

// Create canvas index -> channel
const canvasIndexToChannel = new Array(64);

for (let row = 0; row < rowCount; row++)
    for (let col = 0; col < colCount; col++)
    {
        if (rowColChannelLayout[row].length != colCount)
            throw `row ${row} has colCount of ${rowColChannelLayout[row].length}, expecting ${colCount}`;

        const channel       = rowColChannelLayout[row][col];
        const channelIndex  = (row * rowCount) + col;

        if (channelCanvasLayout[channel] !== undefined)
            throw `duplicate layout data at row ${row} col ${col}`;
        else
        {
            channelCanvasLayout[channel]        = channelIndex;
            canvasIndexToChannel[channelIndex]  = channel;
        }
    }

const meaGrid       = document.getElementById('mea-grid');
const renderer      = document.getElementById('renderer');

if (isJupyterMode) {
    const use3d = plotMode === '3d';
    renderer.style.display = use3d ? 'flex' : 'none';
    renderer.hidden = !use3d;
    meaGrid.style.display = use3d ? 'none' : 'grid';
    meaGrid.hidden = use3d;
    renderer.dispatchEvent(new Event('visibilitychange'));
    meaGrid.dispatchEvent(new Event('visibilitychange'));

    if (isSideBarMode && !use3d) {
        // In sidebar mode, the external border acts as the outer border, so remove internal padding
        meaGrid.style.padding = '0';
    }
}

/*
 * The grid deliberately keeps two renderer layers:
 *
 *   1. These 64 tile canvases are the Canvas2D compatibility renderer. Their
 *      parent divs also provide the persistent interaction/border/glow layer.
 *   2. createActivityWebGLRenderer() below appends one additional atlas canvas
 *      which covers the whole grid and normally does all signal rendering.
 *
 * Therefore a WebGL-capable browser shows 65 canvas elements in DevTools. The
 * 64 electrode canvases are hidden by `.webgl-2d`, reduced to 1x1 backing stores,
 * and are not touched by the hot render path. They remain ready so unsupported
 * browsers—or a runtime WebGL context loss—can switch to Canvas2D immediately.
 */
for (let i = 0; i < channelCount; i++)
{
    const canvas = document.createElement('canvas');
    canvas.id = 'electrode_' + i;

    // The Canvas2D fallback scrolls by reading and replacing its bitmap every
    // frame. Keep that bitmap software-backed: Safari performs very poorly when
    // a GPU-backed canvas is copied onto itself, and may stall on the implicit
    // GPU readback. The WebGL atlas does not use these contexts.
    const context = canvas.getContext('2d', { willReadFrequently: true });

    // We're rendering pixel perfect
    context.imageSmoothingEnabled = false;

    canvasAll.push(canvas);
    contextAll.push(context);

    const channel = canvasIndexToChannel[i];

    // Long-press (touch/pen only) opens the expanded single-channel view.
    // A normal tap still selects / stimulates the channel.
    let pressTimer     = null;
    let pressStart     = null;
    let longPressFired = false;

    const cancelPress = () =>
    {
        if (pressTimer)
        {
            clearTimeout(pressTimer);
            pressTimer = null;
        }
        pressStart = null;
    };

    const div = document.createElement('div');
    div.dataset.tooltip = 'Channel ' + channel;

    // Bind interaction to the tile, not the fallback canvas. The canvas is
    // hidden while WebGL2 draws the atlas beneath the transparent tile layer.
    div.addEventListener('click', async (event) =>
    {
        if (longPressFired)
        {
            // Swallow the click that follows a long-press so we don't stimulate.
            longPressFired = false;
            event.preventDefault();
            event.stopPropagation();
            return;
        }
        await selectChannel(channel);
    });

    div.addEventListener('pointerdown', (event) =>
    {
        if (event.pointerType === 'mouse')
            return;

        longPressFired = false;
        pressStart     = { x: event.clientX, y: event.clientY };
        pressTimer     = setTimeout(() =>
        {
            pressTimer     = null;
            longPressFired = true;
            if (navigator.vibrate)
                navigator.vibrate(10);
            if (detailController)
                detailController.open(i, div);
        }, 450);
    });

    div.addEventListener('pointermove', (event) =>
    {
        if (!pressStart)
            return;
        if (Math.hypot(event.clientX - pressStart.x, event.clientY - pressStart.y) > 10)
            cancelPress();
    });

    div.addEventListener('pointerup', cancelPress);
    div.addEventListener('pointercancel', cancelPress);
    div.addEventListener('pointerleave', cancelPress);
    div.addEventListener('contextmenu', (event) => event.preventDefault());

    // Remove the one-shot glow/flash classes once their animation finishes.
    // Otherwise the class lingers and the browser re-runs the animation when the
    // grid is hidden (3D view) and shown again, flashing previously-active tiles.
    div.addEventListener('animationend', () =>
        div.classList.remove('stim-glow', 'spike-glow'));
    canvas.addEventListener('animationend', () =>
        canvas.classList.remove('spike-flash'));

    div.appendChild(canvas);
    meaGrid.appendChild(div);
}

function setActivityWebGLAvailable(available)
{
    // CSS makes the atlas visible and the 64 fallback canvases invisible, or
    // reverses that choice without rebuilding the tile/interaction DOM.
    meaGrid.classList.toggle('webgl-2d', available);

    // If a context is lost at runtime, reveal a clean Canvas2D renderer on the
    // next frame. Samples continue accumulating in the CPU ring for restoration.
    if (!available)
        window.resuming = true;
}

// This factory appends the single `.mea-2d-webgl-canvas`. It returns null if
// WebGL2 cannot be created, including browsers using a major software fallback.
// A forced Canvas2D session skips the factory so no WebGL context/resources are
// created and the object-based analysis path remains active from the beginning.
if (!forceCanvasRenderer)
{
    activityWebGLRenderer = createActivityWebGLRenderer(meaGrid, {
        channelCount,
        debugMode,
        onAvailabilityChange: setActivityWebGLAvailable,
    });
}
else
{
    console.log('Canvas2D renderer forced by ?renderer=canvas.');
}
setActivityWebGLAvailable(!!activityWebGLRenderer?.active);
activityWebGLRenderer?.setFocusChannels(focusOnChannels);
updateActivityWebGLColours();
if (activityWebGLRenderer?.active)
{
    // Hidden fallbacks do not need 64 default 300x150 backing allocations.
    for (const canvas of canvasAll)
    {
        canvas.width = 1;
        canvas.height = 1;
    }
}

function getRenderedRangeHeight(min, max, canvasHeight)
{
    // Quantise the range itself. Rounding both endpoints made subpixel ranges
    // alternate between one and two pixels when row heights differed by 1px.
    return Math.min(
        canvasHeight,
        Math.max(1, Math.ceil((max - min) * canvasHeight))
    );
}

function getRenderedRangeY(min, max, canvasHeight, rangeHeight)
{
    // Anchor zero to an integer pixel before quantising signal displacement.
    // Mapping the centre directly puts zero on a half-pixel for even heights,
    // making otherwise-flat traces flicker between adjacent rows.
    const zeroY       = Math.floor((canvasHeight - 1) / 2);
    const rangeCentre = (min + max) / 2;
    const centreY     = zeroY + Math.round((0.5 - rangeCentre) * canvasHeight);
    const rangeY      = centreY - Math.floor((rangeHeight - 1) / 2);
    return Math.max(
        0,
        Math.min(
            canvasHeight - rangeHeight,
            rangeY
        )
    );
}

function scrollCanvas(context, canvas, pixelCount, canvasWidth, canvasHeight)
{
    if (pixelCount <= 0)
        return;

    if (pixelCount >= canvasWidth)
    {
        context.clearRect(0, 0, canvasWidth, canvasHeight);
        return;
    }

    // This is deliberately a CPU bitmap move. Combined with
    // `willReadFrequently`, it avoids Safari's expensive/irregular GPU
    // emulation for overlapping drawImage(canvas, ...) self-copies.
    const imageData = context.getImageData(
        pixelCount,
        0,
        canvasWidth - pixelCount,
        canvasHeight
    );
    context.clearRect(canvasWidth - pixelCount, 0, pixelCount, canvasHeight);
    context.putImageData(imageData, 0, 0);
}

//
// Expanded single-channel detail view (opened by long-press on a tile)
//

const detailOverlay    = document.getElementById('channel-detail-overlay');
const detailCard       = document.getElementById('channel-detail-card');
const detailCardNext   = document.getElementById('channel-detail-card-next');
const detailViewport   = document.getElementById('channel-detail-viewport');
const detailCanvas     = document.getElementById('channel-detail-canvas');
const detailCanvasNext = document.getElementById('channel-detail-canvas-next');
const detailTitle      = document.getElementById('channel-detail-title');
const detailTitleNext  = document.getElementById('channel-detail-title-next');
const detailClose      = document.getElementById('channel-detail-close');
const detailCtx        = detailCanvas ? detailCanvas.getContext('2d') : null;
const detailCtxNext    = detailCanvasNext ? detailCanvasNext.getContext('2d') : null;

let detailOpen          = false;
let expandedCanvasIndex = null;
let detailResized       = false;
let detailSwipeActive   = false;
let detailW             = 0;
let detailH             = 0;
let detailController    = null;

// Grid-aware neighbour lookup. Returns null when there is no neighbour in the
// requested direction (i.e. we are at an edge), so swipes can be blocked.
function neighbourCanvasIndex(index, axis, dir)
{
    const col = index % colCount;
    const row = Math.floor(index / colCount);

    if (axis === 'x')
    {
        const nCol = col + dir;
        if (nCol < 0 || nCol >= colCount)
            return null;
        return row * colCount + nCol;
    }

    const nRow = row + dir;
    if (nRow < 0 || nRow >= rowCount)
        return null;
    return nRow * colCount + col;
}

if (detailOverlay)
{
    detailController = createChannelDetailController({
        overlay:      detailOverlay,
        card:         detailCard,
        cardNext:     detailCardNext,
        viewport:     detailViewport,
        canvas:       detailCanvas,
        canvasNext:   detailCanvasNext,
        closeBtn:     detailClose,
        titleText:    (idx) => 'Channel ' + canvasIndexToChannel[idx],
        neighbour:    neighbourCanvasIndex,
        tileEl:       (idx) => (idx >= 0 && idx < meaGrid.children.length) ? meaGrid.children[idx] : null,
        // Sizing is done lazily in renderChannelDetail(); just flag it here.
        sizeCanvases: () => { detailResized = true; },
        // Deliberately present an empty incoming channel while swiping. Copying
        // the compact grid tile into this much larger live canvas stretched
        // renderer-only pixels (most visibly WebGL spike-flash backgrounds),
        // which then became part of the bitmap history and scrolled left.
        drawSnapshot: (which) =>
        {
            const ctx = which === 'next' ? detailCtxNext : detailCtx;
            if (!ctx)
                return;
            ctx.clearRect(0, 0, detailW, detailH);
        },
        handoff:      () =>
        {
            if (!detailCtx)
                return;
            // The committed channel starts with a fresh history; new samples
            // enter from the right once the controller unfreezes live rendering.
            detailCtx.clearRect(0, 0, detailW, detailH);
        },
        setTitle:     (text)   => { detailTitle.textContent = text; },
        setTitleNext: (text)   => { detailTitleNext.textContent = text; },
        setActive:    (idx)    => { expandedCanvasIndex = idx; },
        setSwiping:   (frozen) => { detailSwipeActive = frozen; },
        setOpen:      (open)   => { detailOpen = open; },
        onTap:        (idx)    => selectChannel(canvasIndexToChannel[idx]),
        seedOnOpen:   false,
    });
}

function drawDetailColumns(ctx, channel, analysisToRender)
{
    const packed = !!analysisToRender.packed;
    const len = packed ? analysisToRender.count : analysisToRender.length;
    if (len <= 0)
        return;

    scrollCanvas(ctx, ctx.canvas, len, detailW, detailH);

    ctx.fillStyle   = minMaxColour;
    ctx.strokeStyle = spikeColour;
    ctx.globalAlpha = 1.0;

    const markerH = Math.max(6, Math.round(detailH / 16));

    for (let i = 0; i < len; i++)
    {
        const drawX = detailW - len + i;
        let min;
        let max;
        let visible;
        let hasStim;
        let hasSpike;

        if (packed)
        {
            const offset = ((channel * analysisToRender.stride) + i) * 4;
            const flags  = analysisToRender.data[offset + 2];
            min      = analysisToRender.data[offset + 0] / 65535;
            max      = analysisToRender.data[offset + 1] / 65535;
            hasSpike = !!(flags & PACKED_ANALYSIS_FLAG_SPIKE);
            hasStim  = !!(flags & PACKED_ANALYSIS_FLAG_STIM);
            visible  = !!(flags & PACKED_ANALYSIS_FLAG_VALID) || hasStim;
        }
        else
        {
            const entry = analysisToRender[i][channel];
            min      = entry.min;
            max      = entry.max;
            visible  = !entry.outOfRange || entry.hasStim;
            hasSpike = entry.hasSpike;
            hasStim  = entry.hasStim;
        }

        if (visible)
        {
            let renderHeight = getRenderedRangeHeight(min, max, detailH);
            let renderY      = getRenderedRangeY(min, max, detailH, renderHeight);

            if (hasStim)
            {
                ctx.fillStyle = stimColour;
                renderY      = 0;
                renderHeight = detailH;
            }

            ctx.fillRect(drawX, renderY, 1, renderHeight);

            if (hasStim)
                ctx.fillStyle = minMaxColour;
        }

        if (hasSpike)
        {
            ctx.beginPath();
            ctx.moveTo(drawX, detailH - 1 - markerH);
            ctx.lineTo(drawX, detailH);
            ctx.lineTo(drawX - 2, detailH);
            ctx.lineTo(drawX, detailH - 1 - markerH);
            ctx.stroke();
        }
    }
}

function renderChannelDetail(analysisToRender)
{
    if (!detailOpen || !detailCtx || expandedCanvasIndex === null)
        return;

    if (detailResized)
    {
        // clientWidth/Height give the layout size unaffected by the FLIP
        // open animation's transform (getBoundingClientRect would not).
        detailW = Math.max(1, detailCanvas.clientWidth);
        detailH = Math.max(1, detailCanvas.clientHeight);

        detailCanvas.width      = detailW;
        detailCanvas.height     = detailH;
        detailCanvasNext.width  = detailW;
        detailCanvasNext.height = detailH;

        detailCtx.imageSmoothingEnabled = false;
        if (detailCtxNext)
            detailCtxNext.imageSmoothingEnabled = false;
        detailCtx.clearRect(0, 0, detailW, detailH);
        if (detailCtxNext)
            detailCtxNext.clearRect(0, 0, detailW, detailH);
        detailResized = false;
    }

    if (window.resuming)
    {
        detailCtx.clearRect(0, 0, detailW, detailH);
        if (detailCtxNext)
            detailCtxNext.clearRect(0, 0, detailW, detailH);
    }

    if (window.paused)
        return;

    // Freeze outgoing trace while swipe moves cards. Incoming channel stays
    // blank until commit, then starts collecting fresh samples.
    if (detailSwipeActive)
        return;

    drawDetailColumns(detailCtx, canvasIndexToChannel[expandedCanvasIndex], analysisToRender);
}

let firstTimestamp;
let lastTimestamp;

let animationRequestId;
let nextMobileFrameDeadline;

const mobileRendererMedia = window.matchMedia(
    '(any-hover: none) and (any-pointer: coarse)'
);

const mobileFrameIntervalMs = 1000 / 60;

// Start the animation loop
continueAnimation();

meaGrid.addEventListener(
    'visibilitychange',
    function()
    {
        if (meaGrid.style.display === 'none' || meaGrid.hidden)
        {
            console.log("Stopping 2D animation");
            stopAnimation();
            if (detailController)
                detailController.close();
        }
        else
        {
            console.log("Starting 2D animation");

            // Strip any leftover glow/flash classes before the grid is shown.
            // If a tile was hidden mid-animation its 'animationend' never fired,
            // so the class would still be present and the browser would re-run
            // the animation on show, flashing previously-active tiles.
            for (const tile of meaGrid.children)
            {
                tile.classList.remove('stim-glow', 'spike-glow');
                const tileCanvas = tile.firstElementChild;
                if (tileCanvas)
                    tileCanvas.classList.remove('spike-flash');
            }

            window.resuming = true;
            continueAnimation();
        }
    }
);

function continueAnimation()
{
    stopAnimation();

    nextMobileFrameDeadline = undefined;
    if (debugMode)
        activityWebGLRenderer?.resetDebugFpsTimestamp();
    animationRequestId = requestAnimationFrame(render);
}

function stopAnimation()
{
    if (!animationRequestId)
        return;

    cancelAnimationFrame(animationRequestId);
    animationRequestId = undefined;
}

//
// Pixel-perfect 2D grid sizing
//
// Fractional `fr` tracks cannot map exactly to integer canvas backing sizes.
// Sharing one rounded size across every canvas either clips edge pixels or
// scales some canvases under `image-rendering: pixelated`. Use integer display
// tracks whose sum preserves the full grid size. Normal backing sizes match the
// tile content. Virtual mobile mode raises backing resolution on both axes for
// sharpness, while signal ranges remain quantised to display pixels. Display
// tracks may therefore differ by at most 1px.
//
let gridColumnWidths        = [];
let gridRowHeights          = [];
let canvasColumnWidths      = [];
let canvasDisplayRowHeights = [];
let canvasBackingHeights    = [];

function distributePixels(totalPixels, trackCount)
{
    const trackPixels = [];

    // Round cumulative boundaries so remainder pixels are spread through the
    // grid instead of collecting in one row or column.
    for (let i = 0; i < trackCount; i++)
    {
        const start = Math.round(i       * totalPixels / trackCount);
        const end   = Math.round((i + 1) * totalPixels / trackCount);
        trackPixels.push(end - start);
    }

    return trackPixels;
}

function layoutGridTracks(width, height)
{
    const gridStyle = getComputedStyle(meaGrid);
    const gridPixel = (property) => parseFloat(gridStyle[property]) || 0;

    // Explicit tracks cover the content area only; padding, borders, and gaps
    // must be removed before remainder pixels are distributed.
    const borderBoxWidth = gridStyle.boxSizing === 'border-box'
        ? gridPixel('paddingLeft') + gridPixel('paddingRight') +
          gridPixel('borderLeftWidth') + gridPixel('borderRightWidth')
        : 0;
    const borderBoxHeight = gridStyle.boxSizing === 'border-box'
        ? gridPixel('paddingTop') + gridPixel('paddingBottom') +
          gridPixel('borderTopWidth') + gridPixel('borderBottomWidth')
        : 0;
    const trackWidth = Math.max(0, Math.round(
        width - borderBoxWidth - (gridPixel('columnGap') * (colCount - 1))
    ));
    const trackHeight = Math.max(0, Math.round(
        height - borderBoxHeight - (gridPixel('rowGap') * (rowCount - 1))
    ));

    gridColumnWidths = distributePixels(trackWidth, colCount);
    gridRowHeights   = distributePixels(trackHeight, rowCount);

    meaGrid.style.gridTemplateColumns = gridColumnWidths.map(size => `${size}px`).join(' ');
    meaGrid.style.gridTemplateRows    = gridRowHeights.map(size => `${size}px`).join(' ');

    // Grid tracks size each tile's outer box. Canvas percentages resolve
    // against the tile content box, so remove mobile borders/padding/margins.
    const tileStyle = getComputedStyle(meaGrid.firstElementChild);
    const tilePixel = (property) => parseFloat(tileStyle[property]) || 0;
    const tileWidthInset =
        tilePixel('marginLeft') + tilePixel('marginRight') +
        tilePixel('borderLeftWidth') + tilePixel('borderRightWidth') +
        tilePixel('paddingLeft') + tilePixel('paddingRight');
    const tileHeightInset =
        tilePixel('marginTop') + tilePixel('marginBottom') +
        tilePixel('borderTopWidth') + tilePixel('borderBottomWidth') +
        tilePixel('paddingTop') + tilePixel('paddingBottom');
    const displayColumnWidths = gridColumnWidths.map(
        size => Math.max(0, Math.round(size - tileWidthInset))
    );

    canvasDisplayRowHeights = gridRowHeights.map(
        size => Math.max(0, Math.round(size - tileHeightInset))
    );

    const configuredGridWidth = parseFloat(
        gridStyle.getPropertyValue('--mea-2d-virtual-grid-width')
    );
    const virtualColumnWidth = Number.isFinite(configuredGridWidth) && configuredGridWidth > 0
        ? Math.ceil(configuredGridWidth / colCount)
        : 0;

    // Virtual width retains more history on narrow screens.
    canvasColumnWidths = displayColumnWidths.map(
        size => Math.max(size, virtualColumnWidth)
    );

    // Match vertical backing scale to virtual horizontal scale for Retina
    // sharpness. Rendering still quantises amplitude against display height
    // before mapping that band into this larger backing canvas.
    canvasBackingHeights = new Array(channelCount);
    for (let canvasIndex = 0; canvasIndex < channelCount; canvasIndex++)
    {
        const column        = canvasIndex % colCount;
        const row           = Math.floor(canvasIndex / colCount);
        const displayWidth  = displayColumnWidths[column];
        const displayHeight = canvasDisplayRowHeights[row];
        const backingWidth  = canvasColumnWidths[column];
        canvasBackingHeights[canvasIndex] = displayWidth
            ? Math.ceil(displayHeight * (backingWidth / displayWidth))
            : 0;
    }

    for (const canvas of canvasAll)
        canvas.style.height = virtualColumnWidth ? '100%' : '';

    if (activityWebGLRenderer)
    {
        const gridLeft = gridPixel('paddingLeft');
        const gridTop  = gridPixel('paddingTop');
        const columnGap = gridPixel('columnGap');
        const rowGap    = gridPixel('rowGap');
        const tileLeftInset =
            tilePixel('marginLeft') + tilePixel('borderLeftWidth') + tilePixel('paddingLeft');
        const tileTopInset =
            tilePixel('marginTop') + tilePixel('borderTopWidth') + tilePixel('paddingTop');
        const tileCornerRadius = Math.max(
            0,
            tilePixel('borderTopLeftRadius') -
            Math.max(tilePixel('borderLeftWidth'), tilePixel('borderTopWidth'))
        );
        const columnStarts = [];
        const rowStarts = [];
        let cursor = gridLeft;
        for (let col = 0; col < colCount; col++)
        {
            columnStarts.push(cursor);
            cursor += gridColumnWidths[col] + columnGap;
        }
        cursor = gridTop;
        for (let row = 0; row < rowCount; row++)
        {
            rowStarts.push(cursor);
            cursor += gridRowHeights[row] + rowGap;
        }

        const rects = canvasAll.map((canvas, canvasIndex) =>
        {
            const col = canvasIndex % colCount;
            const row = Math.floor(canvasIndex / colCount);
            return {
                x: columnStarts[col] + tileLeftInset,
                y: rowStarts[row] + tileTopInset,
                width: displayColumnWidths[col],
                height: canvasDisplayRowHeights[row],
                historyLength: canvasColumnWidths[col],
                channel: canvasIndexToChannel[canvasIndex],
                cornerRadius: tileCornerRadius,
                spikeMarkerHeight: canvasBackingHeights[canvasIndex]
                    ? 6 * canvasDisplayRowHeights[row] / canvasBackingHeights[canvasIndex]
                    : 6,
            };
        });
        const historyScale = Math.max(
            1,
            ...displayColumnWidths.map((displayWidth, col) =>
                displayWidth ? canvasColumnWidths[col] / displayWidth : 1
            )
        );

        // The atlas must cover physical display pixels for crisp HiDPI output.
        // Mobile's virtual history can require a still higher scale so every
        // stored sample remains one physical texel instead of being discarded.
        activityWebGLRenderer.configure(
            width,
            height,
            rects,
            Math.max(window.devicePixelRatio || 1, historyScale)
        );
    }
}

//
// Wake Lock Management
//

let wakeLock = null;

async function requestWakeLock() {
    if ('wakeLock' in navigator) {
        try {
            wakeLock = await navigator.wakeLock.request('screen');
            console.log('Wake lock acquired');

            wakeLock.addEventListener('release', () => {
                console.log('Wake lock released');
            });
        } catch (err) {
            console.error(`Failed to acquire wake lock: ${err.name}, ${err.message}`);
        }
    } else {
        console.warn('Wake Lock API not supported in this browser');
    }
}

async function releaseWakeLock() {
    if (wakeLock !== null) {
        try {
            await wakeLock.release();
            wakeLock = null;
        } catch (err) {
            console.error(`Failed to release wake lock: ${err.name}, ${err.message}`);
        }
    }
}

// Request wake lock when page becomes visible
document.addEventListener('visibilitychange', async () => {
    if (document.visibilityState === 'visible') {
        await requestWakeLock();
    } else {
        await releaseWakeLock();
    }
});

// Initial wake lock request when the page loads
requestWakeLock();

function parseRatio(value)
{
    const [a, b] = value.split('/').map(s => Number(s.trim()));
    return a / b;
}

function doLayout()
{
    detailResized = true;

    const mainEl            = document.querySelector('main');
    const headerEl          = document.querySelector('header');
    const headerHeight      = headerEl ? headerEl.clientHeight : 0;
    meaGrid.style.marginTop = headerHeight + 'px';

    const sidePadding = parseFloat(getComputedStyle(meaGrid).getPropertyValue('--mea-2d-side-padding')) || 0;
    const mainWidth   = Math.floor(mainEl.clientWidth - (2 * sidePadding));
    const mainHeight  = Math.floor(mainEl.clientHeight - headerHeight);

    const aspectRatio = parseRatio(getComputedStyle(meaGrid).getPropertyValue('--mea-2d-virtual-grid-aspect-ratio')) || (16 / 9);

    const widthBasedOnHeight = Math.floor(mainHeight * aspectRatio);

    let height;
    let width;
    if (mainWidth >= widthBasedOnHeight)
    {
        width  = widthBasedOnHeight;
        height = Math.floor(mainHeight);
    }
    else
    {
        width  = mainWidth;
        height = Math.floor(mainWidth / aspectRatio);
    }


    meaGrid.style.width   = width + 'px';
    meaGrid.style.height  = height + 'px';
    layoutGridTracks(width, height);
}

let devicePixelRatioMediaQuery;

function armDevicePixelRatioWatcher()
{
    if (!window.matchMedia)
        return;

    // A resolution media query changes when browser zoom changes or the window
    // moves between monitors. Recreate it for the new DPR after every change;
    // relying on resize alone misses this transition in some browsers.
    if (devicePixelRatioMediaQuery)
    {
        if (devicePixelRatioMediaQuery.removeEventListener)
            devicePixelRatioMediaQuery.removeEventListener(
                'change',
                handleDevicePixelRatioChange
            );
        else
            devicePixelRatioMediaQuery.removeListener(handleDevicePixelRatioChange);
    }

    devicePixelRatioMediaQuery = window.matchMedia(
        `(resolution: ${window.devicePixelRatio || 1}dppx)`
    );
    if (devicePixelRatioMediaQuery.addEventListener)
        devicePixelRatioMediaQuery.addEventListener(
            'change',
            handleDevicePixelRatioChange
        );
    else
        devicePixelRatioMediaQuery.addListener(handleDevicePixelRatioChange);
}

function handleDevicePixelRatioChange()
{
    armDevicePixelRatioWatcher();
    doLayout();
}

armDevicePixelRatioWatcher();
window.addEventListener('visualiser-layout-change', doLayout);
initVisualiserLayout();
doLayout();
window.addEventListener('resize', doLayout);

function render(timestamp)
{
    if (meaGrid.style.display === 'none' || meaGrid.hidden)
        return;

    // Continue rendering
    animationRequestId = requestAnimationFrame(render);

    if (mobileRendererMedia.matches)
    {
        // Pace against a fixed deadline instead of the previous frame's finish
        // time. This avoids timing drift and caps GPU work at 60fps on mobile.
        // Desktop browsers follow their native rAF cadence, including adaptive
        // ProMotion rates that cannot be evenly resampled to a synthetic 60Hz.
        if (nextMobileFrameDeadline === undefined)
            nextMobileFrameDeadline = timestamp;
        if (timestamp < nextMobileFrameDeadline - 1)
            return;

        nextMobileFrameDeadline += mobileFrameIntervalMs;
        if (timestamp - nextMobileFrameDeadline > mobileFrameIntervalMs)
            nextMobileFrameDeadline = timestamp + mobileFrameIntervalMs;
    }
    else
    {
        nextMobileFrameDeadline = undefined;
    }

    if (debugMode)
        activityWebGLRenderer?.updateDebugFps(timestamp);

    const analysisMsPerResult = getAnalysisMsPerResult();
    if (!analysisMsPerResult)
        return;

    if (firstTimestamp === undefined)
    {
        firstTimestamp = timestamp;
        lastTimestamp  = timestamp
        return;
    }

    // The 3D renderer already waits for analysis.mjs to build its jitter
    // cushion. Honour the same state here. Resetting the playback clock while
    // waiting prevents the first frame after refill from immediately draining
    // the newly accumulated samples in a catch-up batch.
    if (isBuffering() && !window.resuming)
    {
        lastTimestamp = timestamp;
        if (activityWebGLRenderer?.active && activityWebGLRenderer.needsRender())
            activityWebGLRenderer.render(timestamp);
        return;
    }

    // Determine how many pixels to shift the rendering by, based on the time delta
    let pixelDelta = Math.floor((timestamp - lastTimestamp) / analysisMsPerResult);

    // Simulator playback pauses server-side. Freeze existing history while
    // still allowing a transient WebGL flash to finish fading.
    if (getIsPlaybackPaused())
    {
        lastTimestamp = timestamp;
        if (activityWebGLRenderer?.active && activityWebGLRenderer.needsRender())
            activityWebGLRenderer.render(timestamp);
        return;
    }

    if (window.resuming)
    {
        // After being hidden (e.g. while in 3D view) the analysis buffer holds a
        // backlog. Drawing it all in this catch-up frame would flash every
        // previously-active channel, so drop it and start from fresh data.
        flushAnalysisBuffer();
        pixelDelta    = 0;
        lastTimestamp = timestamp;
    }
    else
    {
        lastTimestamp += pixelDelta * analysisMsPerResult;
    }

    const usePackedAnalysis = !!activityWebGLRenderer?.active;
    const analysisToRender = usePackedAnalysis
        ? getPackedAnalysisToRender(pixelDelta)
        : getAnalysisToRender(pixelDelta);
    const analysisLength = usePackedAnalysis
        ? analysisToRender.count
        : analysisToRender.length;
    const webGLNeedsRender = activityWebGLRenderer?.active &&
        activityWebGLRenderer.needsRender();

    if (analysisLength === 0 && !window.resuming && !webGLNeedsRender)
        return;

    if (window.paused)
    {
        // Pausing freezes signal history, not transient UI animation. Continue
        // cheap atlas-only frames until the current spike flash reaches zero.
        if (webGLNeedsRender)
            activityWebGLRenderer.render(timestamp);
        return;
    }

    if (window.resuming)
        activityWebGLRenderer?.clear();

    // In WebGL mode append() writes CPU history and uploads all new columns in
    // one or two batches. During context loss it updates only the mirror,
    // allowing restoration to rebuild the GPU texture from recent samples.
    activityWebGLRenderer?.append(analysisToRender, timestamp);

    // Context may disappear between batch selection and upload. Skip one frame;
    // next frame selects object output for now-visible Canvas2D fallback.
    if (usePackedAnalysis && !activityWebGLRenderer.active)
        return;

    if (activityWebGLRenderer?.active)
    {
        if (!window.resuming && mobileRendererMedia.matches)
        {
            for (let channel = 0; channel < channelCount; channel++)
            {
                const flags = analysisToRender.channelFlags[channel];
                const triggerStimEffect =
                    !!(flags & PACKED_ANALYSIS_FLAG_STIM);
                const triggerSpikeEffect =
                    !!(flags & PACKED_ANALYSIS_FLAG_SPIKE);

                if (!triggerStimEffect && !triggerSpikeEffect)
                    continue;

                const tile = canvasAll[channelCanvasLayout[channel]].parentElement;
                if (triggerSpikeEffect && tile && !tile.classList.contains('spike-glow'))
                    tile.classList.add('spike-glow');
                if (triggerStimEffect && tile && !tile.classList.contains('stim-glow'))
                    tile.classList.add('stim-glow');
            }
        }

        // The WebGL atlas is the exclusive hot path. render() redraws all tiles
        // from the circular texture on the GPU; this return is what prevents the
        // 64 Canvas2D bitmap-scroll loop below from running at the same time.
        activityWebGLRenderer.render(timestamp);
        renderChannelDetail(analysisToRender);

        if (window.resuming)
            window.resuming = false;
        return;
    }

    for (let channel = 0; channel < channelCount; channel++)
    {
        const canvasIndex   = channelCanvasLayout[channel];
        const canvas        = canvasAll[canvasIndex];
        const context       = contextAll[canvasIndex];
        const canvasColumn  = canvasIndex % colCount;
        const canvasRow     = Math.floor(canvasIndex / colCount);

        const displayHeight = canvasDisplayRowHeights[canvasRow];
        const canvasWidth   = canvasColumnWidths[canvasColumn];
        const canvasHeight  = canvasBackingHeights[canvasIndex];

        if (!canvasWidth || !canvasHeight)
            continue;

        if (window.resuming)
        {
            // Clear the previous data when resuming
            context.clearRect(0, 0, canvasWidth, canvasHeight);
        }

        if (canvas.width != canvasWidth || canvas.height != canvasHeight)
        {
            canvas.width = canvasWidth;
            canvas.height = canvasHeight;
            context.imageSmoothingEnabled = false;

            context.clearRect(0, 0, canvasWidth, canvasHeight);
        }

        scrollCanvas(context, canvas, analysisToRender.length, canvasWidth, canvasHeight);

        // Prepare for drawing vertical min max lines with fills
        context.fillStyle   = minMaxColour;
        context.strokeStyle = spikeColour;

        const alpha = (focusOnChannels && !focusOnChannels.includes(channel)) ? 0.35 : 1.0;
        context.globalAlpha = alpha;
        let triggerStimEffect  = false;
        let triggerSpikeEffect = false;

        for (let i = 0; i < analysisToRender.length; i++)
        {
            const drawX = canvasWidth - analysisToRender.length + i;
            const entry = analysisToRender[i][channel];

            if (!entry.outOfRange || entry.hasStim)
            {
                // Quantise in display pixels so virtual backing resolution does
                // not expose subpixel noise, then scale for sharp presentation.
                let renderHeight = getRenderedRangeHeight(entry.min, entry.max, displayHeight);
                let renderY      = getRenderedRangeY(entry.min, entry.max, displayHeight, renderHeight);
                if (canvasHeight !== displayHeight)
                {
                    const renderEnd = Math.round(
                        (renderY + renderHeight) * canvasHeight / displayHeight
                    );
                    renderY = Math.round(renderY * canvasHeight / displayHeight);
                    renderHeight = Math.max(1, renderEnd - renderY);
                }

                if (entry.hasStim)
                {
                    context.fillStyle = stimColour;
                    context.globalAlpha = 1.0;
                    // Simulate stim artefact by drawing a full height line
                    renderY      = 0;
                    renderHeight = canvasHeight;

                    if (!window.resuming)
                        triggerStimEffect = true;
                }

                // Draw min->max line
                context.fillRect(
                    drawX,
                    renderY,
                    1,                      // width
                    renderHeight
                );

                if (entry.hasStim) {
                    context.fillStyle = minMaxColour;
                    context.globalAlpha = alpha;
                }
            }

            // Highlight detected spikes
            if (entry.hasSpike)
            {
                context.globalAlpha = 1.0;
                context.beginPath();
                context.moveTo(drawX, canvasHeight - 1 - 6);
                context.lineTo(drawX, canvasHeight);
                context.lineTo(drawX - 2, canvasHeight);
                context.lineTo(drawX, canvasHeight - 1 - 6);
                context.stroke();

                if (!window.resuming)
                    triggerSpikeEffect = true;

                context.globalAlpha = alpha;
            }
        }

        // Coalesce all 5ms entries into at most one animation restart per tile
        // per rendered frame. Restarting is intentional: otherwise a second
        // spike arriving during the CSS animation produces no visible flash.
        if (triggerStimEffect || triggerSpikeEffect)
        {
            const tile = canvas.parentElement;

            if (triggerSpikeEffect)
            {
                canvas.classList.remove('spike-flash');
                requestAnimationFrame(() => canvas.classList.add('spike-flash'));

                if (mobileRendererMedia.matches && tile)
                {
                    tile.classList.remove('spike-glow');
                    requestAnimationFrame(() => tile.classList.add('spike-glow'));
                }
            }

            if (triggerStimEffect && mobileRendererMedia.matches &&
                tile)
            {
                tile.classList.remove('stim-glow');
                requestAnimationFrame(() => tile.classList.add('stim-glow'));
            }
        }
    }

    renderChannelDetail(analysisToRender);

    if (window.resuming)
        window.resuming = false;
}
