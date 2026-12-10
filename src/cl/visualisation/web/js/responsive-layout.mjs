const layoutAttribute = 'visualiserLayout';
const layoutEvent = 'visualiser-layout-change';
const fitHysteresisPx = 8;

function stripDuplicateIds(element) {
    element.removeAttribute('id');
    element.querySelectorAll('[id]').forEach((child) => child.removeAttribute('id'));
}

function createLayoutMeasurer(header) {
    const measurer = document.createElement('div');
    measurer.className = 'visualiser-layout-measurer';
    measurer.setAttribute('aria-hidden', 'true');
    measurer.innerHTML = header.innerHTML;
    stripDuplicateIds(measurer);
    document.body.appendChild(measurer);
    return measurer;
}

function updateLayoutMeasurer(header, measurer) {
    measurer.innerHTML = header.innerHTML;
    stripDuplicateIds(measurer);
}

function setVisualiserLayout(mode) {
    const root = document.documentElement;
    if (root.dataset[layoutAttribute] === mode)
        return false;

    root.dataset[layoutAttribute] = mode;
    window.dispatchEvent(new CustomEvent(layoutEvent, {
        detail: { mode }
    }));
    return true;
}

export function initVisualiserLayout() {
    const header = document.querySelector('header');
    if (!header || header.hidden || getComputedStyle(header).display === 'none')
        return;

    const measurer = createLayoutMeasurer(header);
    let updateFrame = null;

    const update = () => {
        updateFrame = null;
        updateLayoutMeasurer(header, measurer);

        const availableWidth = document.documentElement.clientWidth;
        const requiredWidth = Math.ceil(measurer.getBoundingClientRect().width);
        const currentMode = document.documentElement.dataset[layoutAttribute];

        const shouldUseCompactMode = currentMode === 'compact'
            ? requiredWidth > availableWidth - fitHysteresisPx
            : requiredWidth > availableWidth;

        setVisualiserLayout(shouldUseCompactMode ? 'compact' : 'wide');
    };

    const scheduleUpdate = () => {
        if (updateFrame !== null)
            return;
        updateFrame = requestAnimationFrame(update);
    };

    const resizeObserver = new ResizeObserver(scheduleUpdate);
    resizeObserver.observe(document.documentElement);
    resizeObserver.observe(header);

    const mutationObserver = new MutationObserver(scheduleUpdate);
    mutationObserver.observe(header, {
        childList: true,
        characterData: true,
        subtree: true
    });

    window.addEventListener('resize', scheduleUpdate);
    window.visualViewport?.addEventListener('resize', scheduleUpdate);
    document.fonts?.addEventListener('loadingdone', scheduleUpdate);
    document.fonts?.ready.then(scheduleUpdate);

    update();
}
