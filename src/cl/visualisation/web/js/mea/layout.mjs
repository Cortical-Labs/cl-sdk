//
// Physical [row][col] == channel
//
// Generate the standardised layout.
// We'll want this to be mea layout aware when that is a thing.
//
// We should also migrate to a [col][row] format to match other
// areas of the system.
//

export const rowColChannelLayout = [];

for (let row = 0; row < 8; row++)
{
    const channels = [];
    for (let col = 0; col < 8; col++)
        channels.push(col * 8 + row);

    rowColChannelLayout.push(channels);
}

// Snackbar notification system
let snackbarTimeoutId = null;

const SNACKBAR_TIMEOUT_MS = 2000; // Time before snackbar starts to fade out

export function showSnackbar(message) {
    const container = document.querySelector('#snackbar-container');

    // Clear any existing timeout
    if (snackbarTimeoutId) {
        clearTimeout(snackbarTimeoutId);
    }

    // Check if snackbar already exists
    let snackbar = container.querySelector('.snackbar');

    if (snackbar) {
        // Reuse existing snackbar - just update text and remove fade-out class
        snackbar.classList.remove('fade-out');
        snackbar.textContent = message;
    } else {
        // Create new snackbar element
        snackbar = document.createElement('div');
        snackbar.className = 'snackbar';
        snackbar.textContent = message;
        container.appendChild(snackbar);
    }

    // Schedule fade out and removal after SNACKBAR_TIMEOUT_MS
    snackbarTimeoutId = setTimeout(() => {
        snackbar.classList.add('fade-out');
        setTimeout(() => {
            snackbar.remove();
            snackbarTimeoutId = null;
        }, 300); // Wait for fade-out animation to complete
    }, SNACKBAR_TIMEOUT_MS);
}
