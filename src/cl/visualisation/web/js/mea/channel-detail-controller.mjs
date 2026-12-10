//
// Shared controller for the mobile "expanded single channel" detail overlay,
// used by both the 2D visualiser (main.mjs) and the spikes dashboard
// (dashboard/spikes.mjs).
//
// It owns the long-press FLIP open animation, the finger-tracking swipe that
// navigates between neighbouring channels (two whole cards ride the finger -
// the outgoing card slides away and fades out while the incoming card slides in
// from off-page and fades in) and dismissal.
//
// Everything page-specific - how to find neighbours and tiles, label a channel,
// snapshot a tile, size the canvases, hand off pixels and mirror live-render
// state into each page's own flags - is supplied through the options object, so
// each page keeps its own rendering loop untouched.
//

const SWIPE_TRANSITION = 'transform 0.22s ease, opacity 0.22s ease';

// Extra spacing between the outgoing and incoming cards so they start fully
// clear of one another (the cards are larger than the swipe viewport).
const CARD_GAP = 28;

export function createChannelDetailController(opts)
{
    const {
        overlay     ,              // backdrop element (tap outside closes)
        card        ,              // the live card that grows out of the tile and tracks the finger
        cardNext    ,              // the incoming card that slides in from off-page during a swipe
        viewport    ,              // swipe-capturing area inside the live card
        canvas      ,              // current (live) detail canvas
        canvasNext  ,              // incoming channel canvas (static during a swipe)
        closeBtn    ,              // close button inside the card header
        titleText   ,              // (pos) -> string label for the channel at pos
        neighbour   ,              // (pos, axis, dir) -> neighbouring pos, or null at an edge
        tileEl      ,              // (pos) -> originating grid tile element (for the FLIP)
        sizeCanvases,              // () -> size both detail canvases for the current layout
        drawSnapshot,              // (which:'current'|'next', pos) -> draw a static preview
        handoff     ,              // () -> copy the incoming canvas pixels onto the live one
        setTitle    ,              // (text) -> write the live card title
        setTitleNext = () => {},   // (text) -> write the incoming card title
        setActive    = () => {},   // (pos|null) -> mirror the live-render target
        setSwiping   = () => {},   // (bool)     -> freeze/resume the live render
        setOpen      = () => {},   // (bool)     -> mirror the open state
        onTap        = () => {},   // (pos)      -> tap with no directional movement
        seedOnOpen   = false,      // seed the live canvas with a snapshot on open
    } = opts;

    let pos            = null;   // currently expanded position
    let incoming       = null;   // neighbour being swiped towards, or null
    let isOpen         = false;
    let closeTimer     = null;
    let drag           = null;   // { x, y, axis, dir, vpW, vpH }
    let swipeAnimating = false;

    function updateTitle()
    {
        if (pos !== null)
            setTitle(titleText(pos));
    }

    function resetLayers()
    {
        // Live card back to centre/visible; incoming card parked off to one side
        // and hidden until the next swipe.
        card.style.transition     = 'none';
        card.style.transform      = '';
        card.style.opacity        = '';
        cardNext.style.transition = 'none';
        cardNext.style.transform  = '';
        cardNext.style.opacity    = '0';
    }

    function open(targetPos, fromTile)
    {
        // Cancel any in-flight close animation/cleanup.
        if (closeTimer)
        {
            clearTimeout(closeTimer);
            closeTimer = null;
        }
        overlay.style.transition = '';
        overlay.style.opacity    = '';

        pos      = targetPos;
        incoming = null;
        isOpen   = true;
        setOpen(true);
        setSwiping(false);
        setActive(null);          // pause the live mirror until sized / seeded

        overlay.classList.add('open');
        overlay.setAttribute('aria-hidden', 'false');

        sizeCanvases();
        resetLayers();
        if (seedOnOpen)
            drawSnapshot('current', pos);
        updateTitle();
        setActive(pos);

        // FLIP: animate the card growing out of the tapped tile.
        if (fromTile)
        {
            const first = fromTile.getBoundingClientRect();
            const last  = card.getBoundingClientRect();
            const sx    = first.width  / last.width;
            const sy    = first.height / last.height;
            const tx    = (first.left + first.width  / 2) - (last.left + last.width  / 2);
            const ty    = (first.top  + first.height / 2) - (last.top  + last.height / 2);

            card.style.transition      = 'none';
            card.style.transformOrigin = 'center center';
            card.style.transform       = `translate(${tx}px, ${ty}px) scale(${sx}, ${sy})`;
            card.style.opacity         = '0.5';

            // Force a reflow so the starting transform is committed before animating.
            void card.getBoundingClientRect();

            card.style.transition = 'transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.22s ease';
            card.style.transform  = '';
            card.style.opacity    = '';
        }
    }

    function close()
    {
        if (!isOpen)
            return;
        isOpen = false;
        setOpen(false);

        // Reverse FLIP: shrink the card back towards the tile of the channel
        // currently on display (which may differ from the one it opened from
        // after swiping), mirroring the long-press zoom-in.
        const toTile = pos !== null ? tileEl(pos) : null;
        if (toTile)
        {
            const first = card.getBoundingClientRect();
            const last  = toTile.getBoundingClientRect();
            if (first.width > 0 && last.width > 0)
            {
                const sx = last.width  / first.width;
                const sy = last.height / first.height;
                const tx = (last.left + last.width  / 2) - (first.left + first.width  / 2);
                const ty = (last.top  + last.height / 2) - (first.top  + first.height / 2);

                card.style.transition      = 'transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.28s ease';
                card.style.transformOrigin = 'center center';
                card.style.transform       = `translate(${tx}px, ${ty}px) scale(${sx}, ${sy})`;
                card.style.opacity         = '0.5';
            }
        }

        overlay.style.transition = 'opacity 0.28s ease';
        overlay.style.opacity    = '0';
        overlay.setAttribute('aria-hidden', 'true');

        setActive(null);
        setSwiping(false);
        incoming = null;

        closeTimer = setTimeout(() =>
        {
            closeTimer = null;
            overlay.classList.remove('open');
            overlay.style.transition   = '';
            overlay.style.opacity      = '';
            card.style.transition      = '';
            card.style.transform       = '';
            card.style.opacity         = '';
            card.style.transformOrigin = '';
            resetLayers();
            pos = null;
        }, 300);
    }

    function setIncoming(targetPos)
    {
        if (targetPos === incoming)
            return;
        incoming = targetPos;
        // Static (frozen) preview of the incoming channel so the neighbour card
        // doesn't scroll while the swipe animates.
        drawSnapshot('next', targetPos);
        setTitleNext(titleText(targetPos));
    }

    function applyDrag(axis, primary, dir, span, progress)
    {
        const a = axis === 'x' ? 'X' : 'Y';
        // Carousel of whole cards: the outgoing card slides away with the finger
        // while fading out, and the incoming card slides in from the leading
        // edge (off-page) while fading in, landing centred when the swipe
        // completes. The cards are spaced by their own size (plus a gap) so they
        // start fully clear of one another instead of overlapping.
        card.style.transition     = 'none';
        cardNext.style.transition = 'none';
        card.style.transform      = `translate${a}(${primary}px)`;
        card.style.opacity        = String(1 - progress);
        cardNext.style.transform  = `translate${a}(${primary + dir * span}px)`;
        cardNext.style.opacity    = String(progress);
    }

    function finishDrag(commit)
    {
        const axis = drag.axis;
        const a    = axis === 'x' ? 'X' : 'Y';
        const dir  = drag.dir;
        const span = (axis === 'x' ? drag.cardW : drag.cardH) + CARD_GAP;

        swipeAnimating = true;
        card.style.transition     = SWIPE_TRANSITION;
        cardNext.style.transition = SWIPE_TRANSITION;

        // Settle the carousel: on commit the outgoing card finishes sliding off
        // (faded out) and the incoming one lands centred (faded in); on cancel
        // both slide back to where they started.
        if (commit)
        {
            card.style.transform     = `translate${a}(${-dir * span}px)`;
            card.style.opacity       = '0';
            cardNext.style.transform = `translate${a}(0px)`;
            cardNext.style.opacity   = '1';
        }
        else
        {
            card.style.transform     = `translate${a}(0px)`;
            card.style.opacity       = '1';
            cardNext.style.transform = `translate${a}(${dir * span}px)`;
            cardNext.style.opacity   = '0';
        }

        setTimeout(() =>
        {
            if (commit && incoming !== null)
            {
                pos = incoming;
                setActive(pos);
                handoff();          // hand the neighbour pixels to the live layer
                updateTitle();
            }
            incoming = null;
            resetLayers();
            swipeAnimating = false;
            setSwiping(false);
        }, 230);
    }

    viewport.addEventListener('pointerdown', (event) =>
    {
        if (swipeAnimating || !isOpen)
            return;
        drag = {
            x: event.clientX,
            y: event.clientY,
            axis: null,
            dir: 0,
            vpW: viewport.clientWidth,
            vpH: viewport.clientHeight,
            cardW: card.offsetWidth,
            cardH: card.offsetHeight,
        };
        viewport.setPointerCapture(event.pointerId);
    });

    viewport.addEventListener('pointermove', (event) =>
    {
        if (!drag || swipeAnimating)
            return;

        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;

        if (!drag.axis)
        {
            if (Math.hypot(dx, dy) < 12)
                return;
            drag.axis = Math.abs(dx) > Math.abs(dy) ? 'x' : 'y';
            setSwiping(true);
        }

        const primary = drag.axis === 'x' ? dx : dy;
        const size    = drag.axis === 'x' ? drag.vpW : drag.vpH;
        const dir     = primary < 0 ? 1 : -1;
        drag.dir      = dir;

        const target = neighbour(pos, drag.axis, dir);

        if (target === null)
        {
            // At an edge in this direction: resist by nudging the whole card.
            incoming = null;
            const a = drag.axis === 'x' ? 'X' : 'Y';
            card.style.transition     = 'none';
            card.style.transform      = `translate${a}(${primary * 0.18}px)`;
            card.style.opacity        = '1';
            cardNext.style.transition = 'none';
            cardNext.style.transform  = '';
            cardNext.style.opacity    = '0';
            return;
        }

        setIncoming(target);
        const progress = Math.min(1, Math.abs(primary) / size);
        const span     = (drag.axis === 'x' ? drag.cardW : drag.cardH) + CARD_GAP;
        applyDrag(drag.axis, primary, dir, span, progress);
    });

    viewport.addEventListener('pointerup', (event) =>
    {
        if (!drag || swipeAnimating)
        {
            drag = null;
            return;
        }

        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;

        if (!drag.axis)
        {
            // No directional movement: treat as a tap.
            if (Math.abs(dx) < 10 && Math.abs(dy) < 10 && pos !== null)
                onTap(pos);
            drag = null;
            return;
        }

        const primary  = drag.axis === 'x' ? dx : dy;
        const size     = drag.axis === 'x' ? drag.vpW : drag.vpH;
        const progress = Math.abs(primary) / size;
        finishDrag(incoming !== null && progress > 0.3);
        drag = null;
    });

    viewport.addEventListener('pointercancel', () =>
    {
        if (drag && drag.axis)
            finishDrag(false);
        drag = null;
    });

    overlay.addEventListener('click', (event) =>
    {
        // Tap on the backdrop (outside the card) closes the view.
        if (event.target === overlay)
            close();
    });

    closeBtn.addEventListener('click', close);

    document.addEventListener('keydown', (event) =>
    {
        if (isOpen && event.key === 'Escape')
            close();
    });

    return {
        open,
        close,
        isOpen: () => isOpen,
        getPos: () => pos,
    };
}
