window.addEventListener("keydown", (event) => {
    switch (event.key) {
        case "Escape":
            exitAllSingleFieldForms();
            closeAllEditModals();
            break;
        }
    },
    true,
);

function exitAllSingleFieldForms() {
    const editables = document.querySelectorAll('.single-field .editable');
    const forms = document.querySelectorAll('.single-field form');
    for (let i = 0; i < editables.length; i++) {
        editables[i].classList.remove('hidden');
        forms[i].classList.add('hidden');
    }
}

window.addEventListener('DOMContentLoaded', () => {
    initSingleFieldForms();
    initFieldMultis();
    initEditModals();
});

export function parseDurationSecondsInput(value) {
    const trimmedValue = value.trim();

    // Try hh:mm:ss or mm:ss or h:mm:ss format first
    const colonMatch = trimmedValue.match(/^(\d+):(\d{1,2})(?::(\d{1,2}))?$/);

    if (colonMatch) {
        if (colonMatch[3] !== undefined) {
            // hh:mm:ss format
            const hours = parseInt(colonMatch[1]);
            const minutes = parseInt(colonMatch[2]);
            const seconds = parseInt(colonMatch[3]);
            return hours * 3600 + minutes * 60 + seconds;
        }

        // mm:ss format
        const minutes = parseInt(colonMatch[1]);
        const seconds = parseInt(colonMatch[2]);
        return minutes * 60 + seconds;
    }

    // Try existing format: "5m", "1h 30m", "1h 30m 20s"
    const durationMatch = trimmedValue.match(/^(?:(\d+)\s*(?:h|hr|hours?)\s*)?(?:(\d+)\s*(?:m|min|minutes?)\s*)?(?:(\d+)\s*(?:s|sec|seconds?))?$/i);

    if (durationMatch && (durationMatch[1] || durationMatch[2] || durationMatch[3])) {
        const hours = parseInt(durationMatch[1] || 0);
        const minutes = parseInt(durationMatch[2] || 0);
        const seconds = parseInt(durationMatch[3] || 0);
        return hours * 3600 + minutes * 60 + seconds;
    }

    // Try parsing as plain seconds (must be purely numeric)
    if (/^\d+$/.test(trimmedValue)) {
        return parseInt(trimmedValue);
    }

    return NaN;
}

export function formatDurationSeconds(totalSeconds) {
    const parsedValue = Math.max(0, Math.floor(totalSeconds));
    const h = Math.floor(parsedValue / 3600);
    const m = Math.floor((parsedValue % 3600) / 60);
    const s = parsedValue % 60;

    if (h > 0 && m > 0 && s > 0) {
        return `${h}h ${m}m ${s}s`;
    } else if (h > 0 && m > 0) {
        return `${h}h ${m}m`;
    } else if (h > 0 && s > 0) {
        return `${h}h ${s}s`;
    } else if (m > 0 && s > 0) {
        return `${m}m ${s}s`;
    } else if (h > 0) {
        return `${h}h`;
    } else if (m > 0) {
        return `${m}m`;
    }
    return `${s}s`;
}

export function initSingleFieldForms() {
    const containers = document.querySelectorAll('.single-field');
    for (const container of Array.from(containers)) {

        // Skip containers that have already been initialized
        if (container.dataset.initialized === 'true') {
            continue;
        }
        container.dataset.initialized = 'true';

        const editable = container.querySelector('.editable');
        const display = editable.querySelector('.value');
        const form = container.querySelector('form');
        const cancelButton = container.querySelector('.cancel');
        const input = form.querySelector('input, select, textarea');
        const formError = container.querySelector('.form-error');

        // note(jake): 2025-06-06
        // Remove success class after its animation finishes so it doesn't
        // accidentally get triggered again if the element is modified.
        editable.addEventListener('animationend', (e) => {
            editable.classList.remove('success');
        });

        if (cancelButton) {
            cancelButton.addEventListener('click', (e) => {
                e.preventDefault();
                editable.classList.remove('hidden');
                form.classList.add('hidden');
                formError.textContent = "";
            });
        }
        else {
            // If there's no cancel button, allow clicking outside the form to cancel.
            document.addEventListener('click', (e) => {
                if (!container.contains(e.target) && !form.classList.contains('hidden')) {
                    editable.classList.remove('hidden');
                    form.classList.add('hidden');
                    formError.textContent = "";
                }
            });
        }

        editable.addEventListener('click', () => {

            // Prevent editing when controller is disabled (OFF state)
            if (editable.dataset.disabled === 'true') {
                return;
            }

            // note(jake): 2025-06-05
            // Close all other single-field-forms.
            const otherEditables = document.querySelectorAll('.single-field .editable');
            const otherForms = document.querySelectorAll('.single-field form');
            for (let i = 0; i < otherEditables.length; i++) {
                if (otherEditables[i] !== editable) {
                    otherEditables[i].classList.remove('hidden');
                    otherForms[i].classList.add('hidden');
                }
            }

            input.classList.remove('invalid');
            editable.classList.add('hidden');
            form.classList.remove('hidden');

            // For duration fields, populate with formatted display value instead of raw seconds
            if (form.dataset.fieldType === 'duration-seconds') {
                input.value = display.textContent.trim();
            } else {
                input.value = editable.textContent.trim();
            }

            input.focus();
            input.select();
        });

        // Handle ON/OFF toggle clicks for setpoint controllers
        const toggleContainer = editable.querySelector('.on-off-toggle');
        if (toggleContainer) {
            const onIcon = toggleContainer.querySelector('.on');
            const offIcon = toggleContainer.querySelector('.off');

            // Determine setpoint type and default values
            const inputName = input.name;
            let offValue, defaultOnValue;

            if (inputName === 'temperature') {
                offValue = 0.0;
                defaultOnValue = 37;
            } else if (inputName === 'co2') {
                offValue = 100.0;
                defaultOnValue = 5;
            } else if (inputName === 'o2') {
                offValue = 100.0;
                defaultOnValue = 19.6;
            }

            // Helper function to toggle setpoint
            const toggleSetPoint = async (newValue) => {
                // Mark toggle as pending (but don't block SSE updates with 'pending' flag)
                display.dataset.togglePending = 'true';

                // Add visual feedback that toggle is in progress
                editable.classList.add('toggling');
                editable.setAttribute('disabled', 'disabled');
                toggleContainer.style.opacity = '0.5';

                const formData = new FormData();
                formData.append(inputName, newValue);

                try {
                    const res = await fetch(form.action, {
                        method: form.method || 'POST',
                        body: formData
                    });

                    if (res.status >= 200 && res.status < 400) {
                        // Allow SSE update to come through - it will re-enable the button
                        display.dataset.lastUpdated = new Date().getTime();
                    } else {
                        console.error('Failed to toggle setpoint:', res.status);
                        // On error, restore interactivity immediately
                        delete display.dataset.togglePending;
                        editable.classList.remove('toggling');
                        editable.removeAttribute('disabled');
                        toggleContainer.style.opacity = '';
                    }
                } catch (error) {
                    // On network error, restore interactivity
                    console.error('Toggle request failed:', error);
                    delete display.dataset.togglePending;
                    editable.classList.remove('toggling');
                    editable.removeAttribute('disabled');
                    toggleContainer.style.opacity = '';
                }
            };

            // Click handler for ON icon (turn off)
            if (onIcon) {
                onIcon.addEventListener('click', async (e) => {
                    e.stopPropagation(); // Prevent editable button click
                    if (offValue !== undefined) {
                        await toggleSetPoint(offValue);
                    }
                });
            }

            // Click handler for OFF icon (turn on with default)
            if (offIcon) {
                offIcon.addEventListener('click', async (e) => {
                    e.stopPropagation(); // Prevent editable button click
                    if (defaultOnValue !== undefined) {
                        await toggleSetPoint(defaultOnValue);
                    }
                });
            }
        }

        form.addEventListener('submit', async (e) => {

            e.preventDefault();

            const restoreInteractivity = () => {
                // note(jake): 2025-06-06
                // Enable inputs again. The form is display: "none" so it's non
                // interactive but ready to be used again once it's revealed.
                input.removeAttribute('disabled');
                if (cancelButton)
                    cancelButton.removeAttribute('disabled');
                e.submitter.removeAttribute('disabled');
            }

            // Validate that the user isn't manually setting an OFF value
            const inputName = input.name;
            const inputValue = parseFloat(input.value);

            if (inputName === 'temperature' && inputValue === 0.0) {
                input.classList.add('invalid');
                formError.textContent = "Cannot set temperature to 0.0 (use the OFF toggle instead).";
                return;
            } else if (inputName === 'co2' && inputValue === 100.0) {
                input.classList.add('invalid');
                formError.textContent = "Cannot set CO2 to 100.0 (use the OFF toggle instead).";
                return;
            } else if (inputName === 'o2' && inputValue === 100.0) {
                input.classList.add('invalid');
                formError.textContent = "Cannot set O2 to 100.0 (use the OFF toggle instead).";
                return;
            }

            // note(jake): 2025-06-06
            // Send form data in the request body with proper Content-Type
            form.classList.add('submitting');

            // Handle JSON body forms (for PATCH/PUT requests)
            let requestBody;
            let contentType;
            let displayValue = input.value;

            // note(jake): 2025-06-06
            // We must disable inputs AFTER we have read the form data,
            // otherwise disabled inputs will not be included in the FormData.
            const formData = new FormData(form);

            input.setAttribute('disabled', 'disabled');
            if (cancelButton) cancelButton.setAttribute('disabled', 'disabled');
            e.submitter.setAttribute('disabled', 'disabled');

            // Block SSE updates to this field while waiting for server response
            display.dataset.pending = 'true';

            if (form.dataset.jsonBody === 'true') {
                const fieldName = form.dataset.fieldName;
                const fieldType = form.dataset.fieldType;
                const rawValue = form.dataset.rawValue;

                let parsedValue;

                // Parse duration format (e.g., "5m", "1h 30m", "1h 30m 20s", "90") into seconds
                // Supports: h/hr/hours, m/min/minutes, s/sec/seconds
                // Also supports: hh:mm:ss, mm:ss, or h:mm:ss formats
                if (fieldType === 'duration-seconds') {
                    parsedValue = parseDurationSecondsInput(input.value);
                    if (isNaN(parsedValue) || parsedValue < 0) {
                        input.classList.add('invalid');
                        formError.textContent = "Invalid duration. Use format like '5m', '1h 30m', '1:30:00', '5:30', or '90' (seconds).";
                        restoreInteractivity();
                        return;
                    }

                    displayValue = formatDurationSeconds(parsedValue);
                } else {
                    parsedValue = input.value;
                }

                requestBody = JSON.stringify({ [fieldName]: parsedValue });
                contentType = 'application/json';
            } else {
                requestBody = formData;
                contentType = undefined; // Let browser set it for FormData
            }

            const commitSuccessfulUpdate = () => {
                formError.textContent = "";
                display.textContent = displayValue;
                display.dataset.lastUpdated = new Date().getTime();
                editable.classList.remove('success');
                requestAnimationFrame(() => {
                    editable.classList.add('success');
                });

                // Update raw value if it's a duration field
                if (form.dataset.fieldType === 'duration-seconds') {
                    const parsedValue = parseInt(JSON.parse(requestBody)[form.dataset.fieldName]);
                    form.dataset.rawValue = parsedValue;
                }

                // Dispatch custom event for successful form submission
                // This allows other modules to react to field updates (e.g., recalculating estimated times)
                const fieldUpdateEvent = new CustomEvent('singleFieldUpdated', {
                    bubbles: true,
                    detail: {
                        form: form,
                        fieldName: form.dataset.fieldName,
                        fieldType: form.dataset.fieldType,
                        newValue: form.dataset.fieldType === 'duration-seconds' ? parseInt(form.dataset.rawValue) : input.value,
                        displayValue: displayValue
                    }
                });
                form.dispatchEvent(fieldUpdateEvent);
            };

            if (form.dataset.localOnly === 'true') {
                delete display.dataset.pending;
                commitSuccessfulUpdate();
                form.classList.add('hidden');
                editable.classList.remove('hidden');
                restoreInteractivity();
                form.classList.remove('submitting');
                return;
            }

            // Use data-http-method if available, otherwise fall back to form.method
            const httpMethod = (form.dataset.httpMethod || form.method || 'POST').toUpperCase();

            const fetchOptions = {
                method: httpMethod,
                headers: contentType ? { 'Content-Type': contentType } : {},
            };

            // Only add body for methods that support it (not GET or HEAD)
            if (httpMethod !== 'GET' && httpMethod !== 'HEAD') {
                fetchOptions.body = requestBody;
            }

            const res = await fetch(form.action, fetchOptions);

            // Clear pending flag now that we have a response
            delete display.dataset.pending;

            if (res.status >= 400) {
                input.classList.add('invalid');
                restoreInteractivity();
                if (res.status >= 500) {
                    formError.textContent = "Server error.";
                } else {
                    const errorData = await res.json().catch(() => ({}));
                    formError.textContent = errorData.error || "Invalid input.";
                }
                return;
            } else {
                commitSuccessfulUpdate();
            }

            // note(jake): 2025-06-06
            // Success or failure, exit the form.
            form.classList.add('hidden');
            editable.classList.remove('hidden');

            restoreInteractivity();

            form.classList.remove('submitting');
        });
    }
}

function initFieldMultis() {
    const fieldMultis = document.querySelectorAll('.field-multi');
    for (const fieldMulti of Array.from(fieldMultis)) {

        const addButton = fieldMulti.querySelector('.add-field');
        addButton.addEventListener('click', () => {
            fieldMultiAdd(fieldMulti);
        });

        const removeButtons = fieldMulti.querySelectorAll('.remove-field');
        for (const removeButton of Array.from(removeButtons)) {
            removeButton.addEventListener('click', () => {
                fieldMultiRemove(removeButton);
            });
        }
    }
}

function fieldMultiAdd(fieldMulti) {
    const fields = fieldMulti.querySelector('.field-rows');
    const field = fieldMulti.querySelector('.field-row');
    const newField = field.cloneNode(true);
    const input = newField.querySelector('input');
    const removeButton = newField.querySelector('.remove-field');
    removeButton.addEventListener('click', () => {
        fieldMultiRemove(removeButton);
    });
    input.value = "";
    fields.appendChild(newField);
}

function fieldMultiRemove(button) {
    const fieldRow = button.closest('.field-row');
    if (fieldRow) {
        fieldRow.remove();
    }
}

// --- Edit Modal Functions ---

function closeAllEditModals() {
    const overlays = document.querySelectorAll('.edit-modal-overlay');
    for (const overlay of overlays) {
        closeEditModal(overlay);
    }
}

function closeEditModal(overlay) {
    overlay.classList.add('hidden');
    const form = overlay.querySelector('.edit-modal-form');
    if (form) {
        const input = form.querySelector('input');
        const formError = form.querySelector('.form-error');
        const submitButton = form.querySelector('button[type="submit"]');
        if (input) {
            input.classList.remove('invalid');
        }
        if (formError) formError.textContent = '';
        if (submitButton) submitButton.removeAttribute('disabled');
    }
}

function initEditModals() {
    const editButtons = document.querySelectorAll('.edit-field-btn');
    if (editButtons.length === 0) return;

    // Open modal on pencil button click
    for (const btn of editButtons) {
        btn.addEventListener('click', () => {
            const modal = document.getElementById(btn.dataset.modal);
            if (!modal) return;

            modal.classList.remove('hidden');

            const form = modal.querySelector('.edit-modal-form');
            const input = form.querySelector('input[type="number"], input[type="text"]');
            const displayTarget = document.getElementById(form.dataset.displayTarget);
            const toggle = modal.querySelector('.setpoint-toggle input');

            // Pre-fill input with current value
            if (displayTarget) {
                const rawValue = displayTarget.dataset.rawValue;
                if (rawValue !== undefined && rawValue !== '') {
                    input.value = rawValue;
                } else {
                    // No raw value means disabled state or empty — don't pre-fill
                    input.value = '';
                }
            }

            // If there's a toggle, set form state based on toggle
            if (toggle) {
                if (!toggle.checked) {
                    input.value = '';
                    input.setAttribute('disabled', 'disabled');
                } else {
                    input.removeAttribute('disabled');
                }
            }

            if (!input.disabled) {
                input.focus();
                input.select();
            }
        });
    }

    // Close modal on close button click
    const closeButtons = document.querySelectorAll('.edit-modal-close');
    for (const btn of closeButtons) {
        btn.addEventListener('click', () => {
            closeEditModal(btn.closest('.edit-modal-overlay'));
        });
    }

    // Close modal on cancel button click
    const cancelButtons = document.querySelectorAll('.edit-modal-cancel');
    for (const btn of cancelButtons) {
        btn.addEventListener('click', () => {
            closeEditModal(btn.closest('.edit-modal-overlay'));
        });
    }

    // Close modal on overlay click (not on modal content)
    const overlays = document.querySelectorAll('.edit-modal-overlay');
    for (const overlay of overlays) {
        overlay.addEventListener('click', (e) => {
            if (e.target === overlay) {
                closeEditModal(overlay);
            }
        });
    }

    // Handle setpoint toggle changes
    const toggles = document.querySelectorAll('.setpoint-toggle');
    for (const toggleLabel of toggles) {
        const checkbox = toggleLabel.querySelector('input');
        const setpoint = toggleLabel.dataset.setpoint;
        const offValue = parseFloat(toggleLabel.dataset.offValue);
        const defaultOnValue = parseFloat(toggleLabel.dataset.defaultOnValue);

        checkbox.addEventListener('change', (e) => {
            const modal = toggleLabel.closest('.edit-modal-overlay');
            const form = modal.querySelector('.edit-modal-form');
            const input = form.querySelector('input[type="number"]');

            if (!e.target.checked) {
                // Turning OFF - just update UI; submission happens via Save
                input.value = '';
                input.setAttribute('disabled', 'disabled');
            } else {
                // Turning ON - enable form, pre-fill with default
                input.removeAttribute('disabled');
                input.value = defaultOnValue;
                input.focus();
                input.select();
            }
        });
    }

    // Handle modal form submissions
    const forms = document.querySelectorAll('.edit-modal-form');
    for (const form of forms) {
        form.addEventListener('submit', async (e) => {
            e.preventDefault();

            const overlay = form.closest('.edit-modal-overlay');
            const input = form.querySelector('input[type="number"], input[type="text"]');
            const formError = form.querySelector('.form-error');
            const submitButton = form.querySelector('button[type="submit"]');
            const displayTarget = document.getElementById(form.dataset.displayTarget);

            const inputName = input.name;
            const toggleLabel = form.closest('.edit-modal-body')?.querySelector('.setpoint-toggle');
            const toggle = toggleLabel?.querySelector('input');
            const isToggleOff = toggle && !toggle.checked;

            let submittedValue;
            if (isToggleOff) {
                // Submit the off-value from the toggle's data attribute
                submittedValue = toggleLabel.dataset.offValue;
                input.classList.remove('invalid');
                formError.textContent = '';
            } else {
                // Validate and use the typed input value
                const inputValue = parseFloat(input.value);

                if (inputName === 'temperature' && inputValue === 0.0) {
                    input.classList.add('invalid');
                    formError.textContent = "Cannot set to 0 (use the toggle instead).";
                    return;
                } else if (inputName === 'co2' && inputValue === 100.0) {
                    input.classList.add('invalid');
                    formError.textContent = "Cannot set to 100 (use the toggle instead).";
                    return;
                } else if (inputName === 'o2' && inputValue === 100.0) {
                    input.classList.add('invalid');
                    formError.textContent = "Cannot set to 100 (use the toggle instead).";
                    return;
                }

                input.classList.remove('invalid');
                formError.textContent = '';
                submittedValue = input.value;
            }

            // Disable form during submission
            input.setAttribute('disabled', 'disabled');
            submitButton.setAttribute('disabled', 'disabled');

            // Block SSE updates
            if (displayTarget) {
                displayTarget.dataset.pending = 'true';
            }

            const formData = new FormData();
            formData.append(inputName, submittedValue);

            const httpMethod = (form.dataset.httpMethod || form.method || 'POST').toUpperCase();

            const fetchOptions = {
                method: httpMethod,
            };

            if (httpMethod !== 'GET' && httpMethod !== 'HEAD') {
                fetchOptions.body = formData;
            }

            try {
                const res = await fetch(form.action, fetchOptions);

                if (displayTarget) {
                    delete displayTarget.dataset.pending;
                }

                if (res.status >= 400) {
                    input.classList.add('invalid');
                    input.removeAttribute('disabled');
                    submitButton.removeAttribute('disabled');
                    if (res.status >= 500) {
                        formError.textContent = "Server error.";
                    } else {
                        const errorData = await res.json().catch(() => ({}));
                        formError.textContent = errorData.error || "Invalid input.";
                    }
                    return;
                }

                // Success
                if (displayTarget) {
                    displayTarget.dataset.lastUpdated = new Date().getTime();
                }

                input.removeAttribute('disabled');
                submitButton.removeAttribute('disabled');
                closeEditModal(overlay);
            } catch (error) {
                console.error('Form submission failed:', error);
                if (displayTarget) {
                    delete displayTarget.dataset.pending;
                }
                input.removeAttribute('disabled');
                submitButton.removeAttribute('disabled');
                formError.textContent = "Network error. Please try again.";
            }
        });
    }
}
