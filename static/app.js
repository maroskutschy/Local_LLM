const scriptTag = document.currentScript;
const defaultModel = scriptTag.dataset.defaultModel;
const defaultAgentWorkspace = scriptTag.dataset.defaultAgentWorkspace;

const modelSelect = document.getElementById("model");
const promptBox = document.getElementById("prompt");
const sendButton = document.getElementById("send");
const newConversationButton = document.getElementById("new-conversation");
const conversationListEl = document.getElementById("conversation-list");
const chatBox = document.getElementById("chat");
const documentListEl = document.getElementById("document-list");
const reindexButton = document.getElementById("reindex");
const backupButton = document.getElementById("backup-button");
const backupStatusEl = document.getElementById("backup-status");
const useRagCheckbox = document.getElementById("use-rag");
const selectAllDocsButton = document.getElementById("select-all-docs");
const deselectAllDocsButton = document.getElementById("deselect-all-docs");
const chatSystemPromptBox = document.getElementById("chat-system-prompt");
const chatTemperatureInput = document.getElementById("chat-temperature");
const chatSeedInput = document.getElementById("chat-seed");
const debugSetupEl = document.getElementById("debug-setup");
const debugModelSelect = document.getElementById("debug-model");
const debugPromptBox = document.getElementById("debug-prompt");
const debugStartButton = document.getElementById("debug-start");
const debugSystemPromptBox = document.getElementById("debug-system-prompt");
const debugTemperatureInput = document.getElementById("debug-temperature");
const debugSeedInput = document.getElementById("debug-seed");
const debugStepsEl = document.getElementById("debug-steps");
const debugStatusEl = document.getElementById("debug-status");
const debugBackButton = document.getElementById("debug-back");
const debugNextButton = document.getElementById("debug-next");
const debugSkipLayersButton = document.getElementById("debug-skip-layers");
const debugStopButton = document.getElementById("debug-stop");
const debugFullscreenEnterButton = document.getElementById("debug-fullscreen-enter");
const debugFullscreenExitButton = document.getElementById("debug-fullscreen-exit");

const tabButtons = document.querySelectorAll(".tab");
const agentLogEl = document.getElementById("agent-log");
const agentPromptBox = document.getElementById("agent-prompt");
const agentRunButton = document.getElementById("agent-run");
const newAgentTaskButton = document.getElementById("new-agent-task");
const agentSessionListEl = document.getElementById("agent-session-list");
const agentWorkspaceInput = document.getElementById("agent-workspace");
const agentSystemPromptBox = document.getElementById("agent-system-prompt");

let messages = [];
let currentConversationId = null;

let agentSteps = [];
let currentAgentSessionId = null;
let agentInitialized = false;
let showThinking = false;

let selectedDocuments = new Set();
let knownDocumentNames = new Set();
let lastDocuments = [];

let debugSessionId = null;
let debugHistory = [];
let debugHistoryIndex = -1;

function parseNumberOrNull(value) {
    const trimmed = (value || "").trim();
    if (trimmed === "") {
        return null;
    }
    const num = Number(trimmed);
    return Number.isNaN(num) ? null : num;
}

function renderMessages() {
    chatBox.innerHTML = "";
    for (const msg of messages) {
        const bubble = document.createElement("div");
        bubble.className = `bubble ${msg.role}`;
        bubble.textContent = msg.content;
        chatBox.appendChild(bubble);

        if (msg.sources && msg.sources.length > 0) {
            const sources = document.createElement("div");
            sources.className = "sources";
            sources.textContent = "Sources: " + msg.sources.join(", ");
            chatBox.appendChild(sources);
        }
    }
    chatBox.scrollTop = chatBox.scrollHeight;
}

function addMessage(role, content) {
    messages.push({ role, content });
    renderMessages();
}

function showError(content) {
    const bubble = document.createElement("div");
    bubble.className = "bubble error";
    bubble.textContent = content;
    chatBox.appendChild(bubble);
    chatBox.scrollTop = chatBox.scrollHeight;
}

async function loadModels() {
    try {
        const res = await fetch("/api/models");
        const data = await res.json();
        const models = data.models || [];

        modelSelect.innerHTML = "";
        for (const name of models) {
            const option = document.createElement("option");
            option.value = name;
            option.textContent = name;
            modelSelect.appendChild(option);
        }

        if (models.includes(defaultModel)) {
            modelSelect.value = defaultModel;
        }
    } catch (err) {
        const option = document.createElement("option");
        option.value = defaultModel;
        option.textContent = defaultModel;
        modelSelect.appendChild(option);
    }
}

async function renderConversationList() {
    const res = await fetch("/api/conversations");
    const data = await res.json();
    const conversations = data.conversations || [];

    conversationListEl.innerHTML = "";
    for (const conv of conversations) {
        const item = document.createElement("div");
        item.className = "conversation-item" + (conv.id === currentConversationId ? " active" : "");

        const title = document.createElement("span");
        title.className = "conversation-title";
        title.textContent = conv.title;
        title.addEventListener("click", () => loadConversation(conv.id));

        const deleteBtn = document.createElement("button");
        deleteBtn.className = "conversation-delete";
        deleteBtn.textContent = "×";
        deleteBtn.addEventListener("click", async (e) => {
            e.stopPropagation();
            await fetch(`/api/conversations/${conv.id}`, { method: "DELETE" });
            if (conv.id === currentConversationId) {
                await startNewConversation();
            } else {
                await renderConversationList();
            }
        });

        item.appendChild(title);
        item.appendChild(deleteBtn);
        conversationListEl.appendChild(item);
    }

    return conversations;
}

async function loadConversation(id) {
    const res = await fetch(`/api/conversations/${id}`);
    if (!res.ok) {
        return;
    }
    const conversation = await res.json();

    currentConversationId = conversation.id;
    messages = conversation.messages;
    if (conversation.model) {
        modelSelect.value = conversation.model;
    }
    chatSystemPromptBox.value = conversation.system_prompt || "";
    chatTemperatureInput.value = conversation.temperature ?? "";
    chatSeedInput.value = conversation.seed ?? "";
    renderMessages();
    await renderConversationList();
}

async function startNewConversation() {
    const res = await fetch("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            model: modelSelect.value || defaultModel,
            systemPrompt: chatSystemPromptBox.value.trim(),
            temperature: parseNumberOrNull(chatTemperatureInput.value),
            seed: parseNumberOrNull(chatSeedInput.value),
        }),
    });
    const conversation = await res.json();

    currentConversationId = conversation.id;
    messages = [];
    renderMessages();
    await renderConversationList();
}

async function saveConversation() {
    if (!currentConversationId) {
        return;
    }
    await fetch(`/api/conversations/${currentConversationId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            messages,
            model: modelSelect.value,
            systemPrompt: chatSystemPromptBox.value.trim(),
            temperature: parseNumberOrNull(chatTemperatureInput.value),
            seed: parseNumberOrNull(chatSeedInput.value),
        }),
    });
    await renderConversationList();
}

function renderDocumentListFromState() {
    documentListEl.innerHTML = "";
    if (lastDocuments.length === 0) {
        const empty = document.createElement("div");
        empty.className = "document-empty";
        empty.textContent = "Drop files into documents/";
        documentListEl.appendChild(empty);
        return;
    }

    for (const doc of lastDocuments) {
        const item = document.createElement("div");
        item.className = "document-item" + (doc.supported ? "" : " unsupported");

        if (doc.supported) {
            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.checked = selectedDocuments.has(doc.name);
            checkbox.addEventListener("change", () => {
                if (checkbox.checked) {
                    selectedDocuments.add(doc.name);
                } else {
                    selectedDocuments.delete(doc.name);
                }
            });
            item.appendChild(checkbox);
        }

        const name = document.createElement("span");
        name.className = "document-name";
        name.textContent = doc.name;
        item.appendChild(name);

        const status = document.createElement("span");
        status.className = "document-status";
        if (!doc.supported) {
            status.textContent = "unsupported";
        } else if (doc.indexed) {
            status.textContent = `${doc.chunks} chunks`;
        } else {
            status.textContent = "not indexed";
        }
        item.appendChild(status);

        documentListEl.appendChild(item);
    }
}

async function renderDocumentList() {
    const res = await fetch("/api/documents");
    const data = await res.json();
    const documents = data.documents || [];

    // New documents default to NOT selected; documents that disappeared (e.g.
    // after a reindex) are dropped from the selection.
    knownDocumentNames = new Set(documents.filter((d) => d.supported).map((d) => d.name));
    for (const name of [...selectedDocuments]) {
        if (!knownDocumentNames.has(name)) {
            selectedDocuments.delete(name);
        }
    }

    lastDocuments = documents;
    renderDocumentListFromState();
}

function selectAllDocuments() {
    for (const name of knownDocumentNames) {
        selectedDocuments.add(name);
    }
    renderDocumentListFromState();
}

function deselectAllDocuments() {
    selectedDocuments.clear();
    renderDocumentListFromState();
}

async function reindexDocuments() {
    reindexButton.disabled = true;
    reindexButton.textContent = "Indexing...";
    try {
        await fetch("/api/documents/reindex", { method: "POST" });
        await renderDocumentList();
    } finally {
        reindexButton.disabled = false;
        reindexButton.textContent = "Reindex";
    }
}

async function createBackup() {
    backupButton.disabled = true;
    backupButton.textContent = "Backing up...";
    backupStatusEl.textContent = "";
    try {
        const res = await fetch("/api/backup", { method: "POST" });
        const data = await res.json();
        if (!res.ok || data.error) {
            throw new Error(data.error || "Backup failed.");
        }
        backupStatusEl.textContent = `Saved to Downloads: ${data.filename} (${data.size_mb} MB)`;
    } catch (err) {
        backupStatusEl.textContent = "Backup failed: " + err.message;
    } finally {
        backupButton.disabled = false;
        backupButton.textContent = "Backup project";
    }
}

function buildNoteParts(parts) {
    // Renders a sentence made of plain-text and highlighted-number segments
    // - e.g. a worked example quoting a few real numbers inline, kept on its
    // own line instead of buried inside a longer paragraph. part.highlight
    // can be `true` (the default gold, same as a highlighted table cell) or
    // a color name string (e.g. "orange") to use a second highlight color -
    // handy when a note needs to tell its own key phrases apart from a gold
    // "real value from a table cell" highlight used elsewhere on the card.
    const p = document.createElement("p");
    p.className = "debug-explanation";
    for (const part of parts) {
        if (part.highlight) {
            const span = document.createElement("span");
            span.className = "debug-inline-highlight" + (
                typeof part.highlight === "string" ? `--${part.highlight}` : ""
            );
            span.textContent = part.text;
            p.appendChild(span);
        } else {
            p.appendChild(document.createTextNode(part.text));
        }
    }
    return p;
}

function buildDebugTable(tableData) {
    const table = document.createElement("table");
    table.className = "debug-table";
    if (tableData.label_cols === 1) {
        table.classList.add("debug-table--single-label");
    }

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const h of tableData.headers) {
        const th = document.createElement("th");
        th.textContent = h;
        headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    table.appendChild(thead);

    const highlightCells = tableData.highlight_cells || [];
    const tbody = document.createElement("tbody");
    tableData.rows.forEach((row, rowIndex) => {
        const tr = document.createElement("tr");
        if (tableData.highlight_row_first === rowIndex || tableData.highlight_row_last === rowIndex) {
            tr.classList.add("debug-row-highlight");
        }
        row.forEach((cell, colIndex) => {
            const td = document.createElement("td");
            td.textContent = cell;
            const match = highlightCells.find(([r, c]) => r === rowIndex && c === colIndex);
            if (match) {
                const color = match[2];
                td.classList.add(color ? `debug-cell-highlight--${color}` : "debug-cell-highlight");
            }
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    const wrapper = document.createElement("div");
    wrapper.className = "debug-table-wrapper";
    wrapper.appendChild(table);
    return wrapper;
}

function renderDebugStep(step) {
    debugStepsEl.innerHTML = "";

    const card = document.createElement("div");
    card.className = "debug-step";

    const title = document.createElement("h3");
    title.textContent = step.title || step.phase;
    card.appendChild(title);

    if (step.token !== undefined && step.id !== undefined && step.phase !== "sampled_token") {
        const p = document.createElement("p");
        p.className = "debug-meta";
        p.textContent = `This row is for token: "${step.token}" (id ${step.id})`;
        card.appendChild(p);
    }

    if (step.table) {
        card.appendChild(buildDebugTable(step.table));
    }

    if (step.shape) {
        const [batch, numTokens, hidden] = step.shape;
        const p = document.createElement("p");
        p.className = "debug-meta";
        p.textContent =
            `Vector shape: [${step.shape.join(", ")}]  →  ` +
            `${batch} batch (always 1 here) x ${numTokens} token${numTokens === 1 ? "" : "s"} in this step x ` +
            `${hidden} numbers per token`;
        card.appendChild(p);
    }

    if (step.formula) {
        const pre = document.createElement("pre");
        pre.className = "debug-formula";
        pre.textContent = step.formula;
        card.appendChild(pre);
    }

    if (step.phase === "sampled_token") {
        const p = document.createElement("p");
        p.className = "debug-token";
        p.textContent = `Chosen token: "${step.token}" (id ${step.id})`;
        card.appendChild(p);

        const p2 = document.createElement("p");
        p2.className = "debug-meta";
        p2.textContent = "Generated text so far: " + step.generated_text_so_far;
        card.appendChild(p2);
    }

    if (step.explanation) {
        const p = document.createElement("p");
        p.className = "debug-explanation";
        p.textContent = step.explanation;
        card.appendChild(p);
    }

    if (step.note_parts) {
        card.appendChild(buildNoteParts(step.note_parts));
    }

    if (step.weight_previews) {
        for (const wp of step.weight_previews) {
            const subTitle = document.createElement("h4");
            subTitle.textContent = wp.title;
            card.appendChild(subTitle);
            card.appendChild(buildDebugTable(wp.table));

            const note = document.createElement("p");
            note.className = "debug-explanation";
            // Most weight_previews entries are real fixed WEIGHTS (same note
            // for all of them); a few (like a per-token terms matrix) carry
            // their own wp.note instead, since that generic sentence would
            // be wrong for them.
            note.textContent = wp.note || "These are the real WEIGHTS - fixed numbers, the same no matter which token is being processed (unlike every token table above, rows/columns here are just numbered internal units, not tokens).";
            card.appendChild(note);
            if (wp.note_parts) {
                card.appendChild(buildNoteParts(wp.note_parts));
            }
        }
    }

    if (step.breakdown) {
        const subTitle = document.createElement("h4");
        subTitle.textContent = step.breakdown.title;
        card.appendChild(subTitle);

        card.appendChild(buildDebugTable(step.breakdown.table));

        const note = document.createElement("p");
        note.className = "debug-explanation";
        note.textContent = step.breakdown.note;
        card.appendChild(note);
        if (step.breakdown.note_parts) {
            card.appendChild(buildNoteParts(step.breakdown.note_parts));
        }
    }

    if (step.breakdowns_extra) {
        for (const extra of step.breakdowns_extra) {
            const subTitle = document.createElement("h4");
            subTitle.textContent = extra.title;
            card.appendChild(subTitle);

            card.appendChild(buildDebugTable(extra.table));

            if (extra.note) {
                const note = document.createElement("p");
                note.className = "debug-explanation";
                note.textContent = extra.note;
                card.appendChild(note);
            }
            if (extra.note_parts) {
                card.appendChild(buildNoteParts(extra.note_parts));
            }
        }
    }

    // A table that belongs at the very END of the card, after everything
    // above (e.g. the main per-token result table, shown last on purpose
    // because the weight matrix and un-summed terms shown above it are
    // what actually produce it, so seeing them first matches the real
    // order of computation).
    if (step.trailing_table) {
        const subTitle = document.createElement("h4");
        subTitle.textContent = step.trailing_table.title;
        card.appendChild(subTitle);
        card.appendChild(buildDebugTable(step.trailing_table.table));
        if (step.trailing_table.shape) {
            const [batch, numTokens, hidden] = step.trailing_table.shape;
            const p = document.createElement("p");
            p.className = "debug-meta";
            p.textContent =
                `Vector shape: [${step.trailing_table.shape.join(", ")}]  →  ` +
                `${batch} batch (always 1 here) x ${numTokens} token${numTokens === 1 ? "" : "s"} in this step x ` +
                `${hidden} numbers per token`;
            card.appendChild(p);
        }
    }

    debugStepsEl.appendChild(card);
}

function showDebugError(message) {
    debugStepsEl.innerHTML = "";
    const card = document.createElement("div");
    card.className = "debug-step";
    card.style.borderColor = "#803030";
    card.style.color = "#ff8080";
    card.textContent = message;
    debugStepsEl.appendChild(card);
    debugNextButton.disabled = true;
    debugBackButton.disabled = true;
    debugSkipLayersButton.disabled = true;
    debugStopButton.disabled = true;
}

function updateDebugNavButtons() {
    debugBackButton.disabled = debugHistoryIndex <= 0;
    const currentStep = debugHistory[debugHistoryIndex];
    const atEnd = debugHistoryIndex === debugHistory.length - 1;
    const onSkippableLayerSlide = currentStep && (
        currentStep.phase === "embedding" ||
        ((currentStep.phase === "layer_norm" || currentStep.phase === "q_proj" || currentStep.phase === "k_proj" || currentStep.phase === "v_proj" || currentStep.phase === "q_split" || currentStep.phase === "k_split" || currentStep.phase === "v_split" || currentStep.phase === "q_norm" || currentStep.phase === "k_norm" || currentStep.phase === "q_rope" || currentStep.phase === "k_rope" || currentStep.phase === "attention_qkv" || currentStep.phase === "layer_main" || currentStep.phase === "attn_adds" || currentStep.phase === "a_sum" || currentStep.phase === "a_norm" || currentStep.phase === "mlp_adds" || currentStep.phase === "layer_summary") && !currentStep.is_last_layer)
    );
    debugSkipLayersButton.disabled = !(debugSessionId && atEnd && onSkippableLayerSlide);
}

function showHistoryStep(index) {
    debugHistoryIndex = index;
    renderDebugStep(debugHistory[index]);
    debugStatusEl.textContent = `Step ${index + 1} of ${debugHistory.length}${debugSessionId ? "" : " (finished)"}`;
    updateDebugNavButtons();
}

function enterDebugFullscreen() {
    const stage = document.getElementById("debug-stage");
    document.body.classList.add("debug-fullscreen");
    if (stage && stage.requestFullscreen) {
        stage.requestFullscreen().catch(() => {});
    }
}

function exitDebugFullscreen() {
    document.body.classList.remove("debug-fullscreen");
    if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
    }
}

// Pressing Esc exits the browser's native fullscreen directly (not via our
// button) - keep our own CSS class in sync either way.
document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement) {
        document.body.classList.remove("debug-fullscreen");
    }
});

let debugModelsLoaded = false;

async function loadDebugModels() {
    if (debugModelsLoaded) {
        return;
    }
    debugModelsLoaded = true;
    try {
        const res = await fetch("/api/debug/models");
        const data = await res.json();
        const models = data.models || [];
        debugModelSelect.innerHTML = "";
        for (const m of models) {
            const option = document.createElement("option");
            option.value = m.key;
            option.textContent = m.label;
            debugModelSelect.appendChild(option);
        }
        if (models.length === 0) {
            const option = document.createElement("option");
            option.value = "";
            option.textContent = "No MLX model downloaded yet";
            debugModelSelect.appendChild(option);
        }
    } catch (err) {
        debugModelsLoaded = false;
    }
}

async function startDebugSession(prompt) {
    debugHistory = [];
    debugHistoryIndex = -1;
    debugStepsEl.innerHTML = "";
    debugNextButton.disabled = true;
    debugBackButton.disabled = true;
    debugSkipLayersButton.disabled = true;
    debugStopButton.disabled = true;
    debugFullscreenEnterButton.disabled = true;
    debugSetupEl.classList.add("hidden");
    debugStatusEl.textContent = "Loading model via MLX (first run can take a while) ...";

    try {
        const res = await fetch("/api/debug/start", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                prompt,
                model: debugModelSelect.value,
                temperature: parseNumberOrNull(debugTemperatureInput.value),
                seed: parseNumberOrNull(debugSeedInput.value),
                systemPrompt: debugSystemPromptBox.value.trim(),
                useRag: useRagCheckbox.checked,
                documents: Array.from(selectedDocuments),
            }),
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || "Request failed.");
        }
        const data = await res.json();
        debugSessionId = data.session_id;
        debugHistory.push(data.step);
        showHistoryStep(0);
        debugNextButton.disabled = false;
        debugStopButton.disabled = false;
        debugFullscreenEnterButton.disabled = false;
    } catch (err) {
        debugStatusEl.textContent = "";
        debugSetupEl.classList.remove("hidden");
        showDebugError(err.message);
    }
}

function debugBack() {
    if (debugHistoryIndex > 0) {
        showHistoryStep(debugHistoryIndex - 1);
    }
}

async function debugNext() {
    if (debugHistoryIndex < debugHistory.length - 1) {
        showHistoryStep(debugHistoryIndex + 1);
        return;
    }
    if (!debugSessionId) {
        return;
    }
    debugNextButton.disabled = true;

    try {
        const res = await fetch("/api/debug/next", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: debugSessionId }),
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || "Request failed.");
        }
        const data = await res.json();

        if (data.done) {
            debugStatusEl.textContent = "Done - the model finished generating.";
            debugStopButton.disabled = true;
            debugSessionId = null;
            debugSetupEl.classList.remove("hidden");
            updateDebugNavButtons();
            return;
        }

        debugHistory.push(data.step);
        showHistoryStep(debugHistory.length - 1);
        if (data.step && data.step.phase === "sampled_token" && data.step.is_final) {
            debugStatusEl.textContent = "Done - the model finished generating.";
            debugStopButton.disabled = true;
            debugSessionId = null;
            debugSetupEl.classList.remove("hidden");
            updateDebugNavButtons();
        } else {
            debugNextButton.disabled = false;
        }
    } catch (err) {
        showDebugError(err.message);
    }
}

async function debugSkipLayers() {
    if (!debugSessionId) {
        return;
    }
    debugSkipLayersButton.disabled = true;
    debugNextButton.disabled = true;

    try {
        const res = await fetch("/api/debug/skip_layers", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: debugSessionId }),
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || "Request failed.");
        }
        const data = await res.json();

        if (data.done) {
            debugStatusEl.textContent = "Done - the model finished generating.";
            debugStopButton.disabled = true;
            debugSessionId = null;
            debugSetupEl.classList.remove("hidden");
            updateDebugNavButtons();
            return;
        }

        debugHistory.push(data.step);
        showHistoryStep(debugHistory.length - 1);
        debugNextButton.disabled = false;
    } catch (err) {
        showDebugError(err.message);
    }
}

async function debugStop() {
    if (!debugSessionId) {
        return;
    }
    const sessionId = debugSessionId;
    debugSessionId = null;
    debugNextButton.disabled = true;
    debugBackButton.disabled = true;
    debugSkipLayersButton.disabled = true;
    debugStopButton.disabled = true;
    debugStatusEl.textContent = "Finishing without the step-by-step breakdown ...";

    try {
        const res = await fetch("/api/debug/stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId }),
        });
        const data = await res.json();
        debugStatusEl.textContent = "";
        debugSetupEl.classList.remove("hidden");
        if (data.error) {
            showDebugError(data.error);
            return;
        }
        debugStepsEl.innerHTML = "";
        const el = document.createElement("div");
        el.className = "bubble assistant";
        el.textContent = data.text || "(empty response)";
        debugStepsEl.appendChild(el);
    } catch (err) {
        debugStatusEl.textContent = "";
        debugSetupEl.classList.remove("hidden");
        showDebugError(err.message);
    }
}

async function sendPrompt() {
    const prompt = promptBox.value.trim();
    if (!prompt) {
        return;
    }

    addMessage("user", prompt);
    promptBox.value = "";

    sendButton.disabled = true;
    sendButton.textContent = "Thinking...";

    const historyToSend = messages.slice();
    const assistantIndex = messages.length;
    messages.push({ role: "assistant", content: "" });
    renderMessages();

    try {
        const res = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                messages: historyToSend,
                model: modelSelect.value,
                useRag: useRagCheckbox.checked,
                documents: Array.from(selectedDocuments),
                systemPrompt: chatSystemPromptBox.value.trim(),
                temperature: parseNumberOrNull(chatTemperatureInput.value),
                seed: parseNumberOrNull(chatSeedInput.value),
            }),
        });

        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || "Request failed.");
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) {
                break;
            }

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.trim()) {
                    continue;
                }
                const chunk = JSON.parse(line);
                if (chunk.error) {
                    throw new Error(chunk.error);
                }
                if (chunk.content) {
                    messages[assistantIndex].content += chunk.content;
                    renderMessages();
                }
                if (chunk.sources) {
                    messages[assistantIndex].sources = chunk.sources;
                    renderMessages();
                }
            }
        }

        await saveConversation();
    } catch (err) {
        messages.splice(assistantIndex, 1);
        renderMessages();
        showError(err.message);
    } finally {
        sendButton.disabled = false;
        sendButton.textContent = "Send";
    }
}

function switchTab(name) {
    for (const btn of tabButtons) {
        btn.classList.toggle("active", btn.dataset.tab === name);
    }
    document.getElementById("panel-chat").classList.toggle("active", name === "chat");
    document.getElementById("panel-agent").classList.toggle("active", name === "agent");
    document.getElementById("panel-debug").classList.toggle("active", name === "debug");
    document.getElementById("sidebar-chat").classList.toggle("active", name === "chat");
    document.getElementById("sidebar-agent").classList.toggle("active", name === "agent");
    document.body.classList.toggle("debug-wide", name === "debug");
    if (name !== "debug") {
        exitDebugFullscreen();
    }
}

async function activateTab(name) {
    switchTab(name);
    if (name === "debug") {
        await loadDebugModels();
    }
    if (name === "agent" && !agentInitialized) {
        agentInitialized = true;
        const sessions = await renderAgentSessionList();
        if (sessions.length > 0) {
            await loadAgentSession(sessions[0].id);
        } else {
            await startNewAgentTask();
        }
    }
}

function formatToolArgs(args) {
    if (!args || typeof args !== "object") {
        return "";
    }
    if (args.path) {
        return args.path;
    }
    return JSON.stringify(args);
}

function renderAgentLog() {
    agentLogEl.innerHTML = "";

    for (const step of agentSteps) {
        if (step.kind === "prompt") {
            const el = document.createElement("div");
            el.className = "agent-step";
            el.textContent = step.text;
            agentLogEl.appendChild(el);
        } else if (step.kind === "tool_call") {
            const args = formatToolArgs(step.args);
            const el = document.createElement("div");
            el.className = "agent-step";
            el.innerHTML = `<span class="tool-name">${step.name}</span>${args ? "(" + args + ")" : ""}`;
            agentLogEl.appendChild(el);
        } else if (step.kind === "tool_result") {
            const el = document.createElement("div");
            el.className = "agent-step" + (step.error ? " result error" : " result");
            el.textContent = step.output || "(no output)";
            agentLogEl.appendChild(el);
        } else if (step.kind === "text") {
            const el = document.createElement("div");
            el.className = "bubble assistant";
            el.textContent = step.text;
            agentLogEl.appendChild(el);
        } else if (step.kind === "error") {
            const el = document.createElement("div");
            el.className = "agent-step result error";
            el.textContent = step.text;
            agentLogEl.appendChild(el);
        } else if (step.kind === "sources") {
            const el = document.createElement("div");
            el.className = "sources";
            el.textContent = "Sources: " + step.sources.join(", ");
            agentLogEl.appendChild(el);
        }
    }

    if (showThinking) {
        const el = document.createElement("div");
        el.className = "agent-thinking pulsing";
        el.textContent = "Agent is thinking";
        agentLogEl.appendChild(el);
    }

    agentLogEl.scrollTop = agentLogEl.scrollHeight;
}

async function renderAgentSessionList() {
    const res = await fetch("/api/agent-sessions");
    const data = await res.json();
    const sessions = data.sessions || [];

    agentSessionListEl.innerHTML = "";
    for (const sess of sessions) {
        const item = document.createElement("div");
        item.className = "conversation-item" + (sess.id === currentAgentSessionId ? " active" : "");

        const title = document.createElement("span");
        title.className = "conversation-title";
        title.textContent = sess.title;
        title.addEventListener("click", () => loadAgentSession(sess.id));

        const deleteBtn = document.createElement("button");
        deleteBtn.className = "conversation-delete";
        deleteBtn.textContent = "×";
        deleteBtn.addEventListener("click", async (e) => {
            e.stopPropagation();
            await fetch(`/api/agent-sessions/${sess.id}`, { method: "DELETE" });
            if (sess.id === currentAgentSessionId) {
                await startNewAgentTask();
            } else {
                await renderAgentSessionList();
            }
        });

        item.appendChild(title);
        item.appendChild(deleteBtn);
        agentSessionListEl.appendChild(item);
    }

    return sessions;
}

async function loadAgentSession(id) {
    const res = await fetch(`/api/agent-sessions/${id}`);
    if (!res.ok) {
        return;
    }
    const session = await res.json();

    currentAgentSessionId = session.id;
    agentSteps = session.steps || [];
    agentWorkspaceInput.value = session.workspace_dir || defaultAgentWorkspace;
    agentSystemPromptBox.value = session.system_prompt || "";
    showThinking = false;
    renderAgentLog();
    await renderAgentSessionList();
}

async function startNewAgentTask() {
    const workspaceDir = agentWorkspaceInput.value.trim() || defaultAgentWorkspace;
    const res = await fetch("/api/agent-sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            workspace_dir: workspaceDir,
            system_prompt: agentSystemPromptBox.value.trim(),
        }),
    });
    const session = await res.json();

    currentAgentSessionId = session.id;
    agentSteps = [];
    agentWorkspaceInput.value = session.workspace_dir;
    showThinking = false;
    renderAgentLog();
    await renderAgentSessionList();
}

async function saveAgentSession() {
    if (!currentAgentSessionId) {
        return;
    }
    await fetch(`/api/agent-sessions/${currentAgentSessionId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            steps: agentSteps,
            workspace_dir: agentWorkspaceInput.value.trim(),
            system_prompt: agentSystemPromptBox.value.trim(),
        }),
    });
    await renderAgentSessionList();
}

async function runAgent() {
    const prompt = agentPromptBox.value.trim();
    if (!prompt) {
        return;
    }

    if (!currentAgentSessionId) {
        await startNewAgentTask();
    }

    agentSteps.push({ kind: "prompt", text: prompt });
    agentPromptBox.value = "";

    agentRunButton.disabled = true;
    agentRunButton.textContent = "Running...";

    try {
        const res = await fetch("/api/agent", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                prompt,
                workspace_dir: agentWorkspaceInput.value.trim(),
                useRag: useRagCheckbox.checked,
                documents: Array.from(selectedDocuments),
                systemPrompt: agentSystemPromptBox.value.trim(),
            }),
        });

        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || "Request failed.");
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) {
                break;
            }

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.trim()) {
                    continue;
                }
                const event = JSON.parse(line);
                const lastStep = agentSteps[agentSteps.length - 1];

                if (event.type === "thinking") {
                    showThinking = true;
                } else if (event.type === "tool_call") {
                    showThinking = false;
                    agentSteps.push({ kind: "tool_call", name: event.name, args: event.arguments });
                } else if (event.type === "tool_result") {
                    showThinking = false;
                    agentSteps.push({
                        kind: "tool_result",
                        name: event.name,
                        output: event.output,
                        error: !!event.error,
                    });
                } else if (event.type === "text") {
                    showThinking = false;
                    if (lastStep && lastStep.kind === "text") {
                        lastStep.text += event.delta;
                    } else {
                        agentSteps.push({ kind: "text", text: event.delta });
                    }
                } else if (event.type === "error") {
                    showThinking = false;
                    agentSteps.push({ kind: "error", text: event.message });
                } else if (event.type === "sources") {
                    agentSteps.push({ kind: "sources", sources: event.sources });
                }
                renderAgentLog();
            }
        }

        await saveAgentSession();
    } catch (err) {
        showThinking = false;
        agentSteps.push({ kind: "error", text: err.message });
        renderAgentLog();
        await saveAgentSession();
    } finally {
        agentRunButton.disabled = false;
        agentRunButton.textContent = "Run";
    }
}

sendButton.addEventListener("click", sendPrompt);
newConversationButton.addEventListener("click", startNewConversation);
reindexButton.addEventListener("click", reindexDocuments);
backupButton.addEventListener("click", createBackup);
promptBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        sendPrompt();
    }
});
agentRunButton.addEventListener("click", runAgent);
agentPromptBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        runAgent();
    }
});
newAgentTaskButton.addEventListener("click", startNewAgentTask);
debugStartButton.addEventListener("click", () => {
    const prompt = debugPromptBox.value.trim();
    if (!prompt) {
        return;
    }
    debugPromptBox.value = "";
    startDebugSession(prompt);
});
debugPromptBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        debugStartButton.click();
    }
});
debugBackButton.addEventListener("click", debugBack);
debugNextButton.addEventListener("click", debugNext);
debugSkipLayersButton.addEventListener("click", debugSkipLayers);
debugStopButton.addEventListener("click", debugStop);
debugFullscreenEnterButton.addEventListener("click", enterDebugFullscreen);
debugFullscreenExitButton.addEventListener("click", exitDebugFullscreen);
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && document.body.classList.contains("debug-fullscreen")) {
        exitDebugFullscreen();
    }
});
selectAllDocsButton.addEventListener("click", selectAllDocuments);
deselectAllDocsButton.addEventListener("click", deselectAllDocuments);
for (const btn of tabButtons) {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
}

async function init() {
    await loadModels();
    await renderDocumentList();
    const conversations = await renderConversationList();

    if (conversations.length > 0) {
        await loadConversation(conversations[0].id);
    } else {
        await startNewConversation();
    }
}

init();
