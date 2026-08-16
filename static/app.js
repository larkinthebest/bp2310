let isWaiting = false;
let chatHistory = [];
let currentChatId = null;
let welcomeHtml = "";
let ingestionPollId = null;
let messageCounter = 0;

document.addEventListener("DOMContentLoaded", () => {
    welcomeHtml = document.getElementById("chatContainer").innerHTML;
    initTheme();
    loadChats();
    loadFiles();

    const input = document.getElementById("chatInput");
    input.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            sendMessage();
        }
    });
    input.addEventListener("input", () => {
        autoResizeInput();
        updateSendButtonState();
    });
    document.getElementById("fileUploadInput").addEventListener("change", handleFileUpload);

    const lightbox = document.getElementById("lightbox");
    lightbox.addEventListener("click", (event) => {
        if (event.target === lightbox) closeLightbox();
    });
    updateSendButtonState();
});

function initTheme() {
    const saved = localStorage.getItem("sports-ai-theme");
    const prefersLight = window.matchMedia?.("(prefers-color-scheme: light)").matches;
    applyTheme(saved || (prefersLight ? "light" : "dark"));
}

function toggleTheme() {
    const current = document.documentElement.dataset.theme || "light";
    applyTheme(current === "dark" ? "light" : "dark");
}

function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("sports-ai-theme", theme);
    const icon = document.getElementById("themeIcon");
    const label = document.getElementById("themeLabel");
    if (icon) {
        icon.innerHTML = theme === "dark"
            ? '<path d="M20 15.2A8.2 8.2 0 0 1 8.8 4a8.2 8.2 0 1 0 11.2 11.2Z"/>'
            : '<path d="M12 3v2m0 14v2M3 12h2m14 0h2M5.64 5.64l1.42 1.42m9.88 9.88 1.42 1.42m0-12.72-1.42 1.42M7.06 16.94l-1.42 1.42"/><circle cx="12" cy="12" r="4"/>';
    }
    if (label) label.textContent = theme === "dark" ? "Dark" : "Light";
}

function openSidebar() {
    document.body.classList.add("sidebar-open");
}

function closeSidebar() {
    document.body.classList.remove("sidebar-open");
}

function autoResizeInput() {
    const input = document.getElementById("chatInput");
    input.style.height = "auto";
    input.style.overflowY = input.scrollHeight > 150 ? "auto" : "hidden";
    input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
}

function updateSendButtonState() {
    const input = document.getElementById("chatInput");
    const button = document.getElementById("btnSend");
    const selectedCount = document.querySelectorAll(".file-checkbox:checked:not(:disabled)").length;
    button.disabled = isWaiting || !input.value.trim() || selectedCount === 0;
}

function updateSelectionHint() {
    const all = document.querySelectorAll(".file-checkbox:not(:disabled)");
    const checked = document.querySelectorAll(".file-checkbox:checked:not(:disabled)");
    const hint = document.getElementById("selectionHint");
    const summary = document.getElementById("sourceSummary");
    const selectAll = document.getElementById("selectAll");

    selectAll.checked = all.length > 0 && checked.length === all.length;
    selectAll.indeterminate = checked.length > 0 && checked.length < all.length;
    selectAll.disabled = all.length === 0;

    summary.textContent = all.length
        ? `${all.length} indexed · ${checked.length} selected`
        : "No indexed files";
    if (checked.length > 0) {
        hint.textContent = `${checked.length} source${checked.length === 1 ? "" : "s"} selected`;
        hint.classList.add("ready");
    } else {
        hint.textContent = all.length ? "Select at least one indexed source" : "Upload a source to begin";
        hint.classList.remove("ready");
    }
    updateSendButtonState();
}

function usePrompt(text) {
    const input = document.getElementById("chatInput");
    input.value = text;
    input.focus();
    autoResizeInput();
    updateSendButtonState();
}

function welcomeMarkup() {
    return welcomeHtml;
}

async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    let data = {};
    try {
        data = await response.json();
    } catch {
        data = {};
    }
    if (!response.ok) {
        const detail = Array.isArray(data.detail)
            ? data.detail.map((item) => item?.msg || String(item)).join(" · ")
            : data.detail;
        const message = detail || data.answer || data.error || `Request failed (${response.status})`;
        const error = new Error(message);
        error.status = response.status;
        error.data = data;
        throw error;
    }
    return data;
}

async function loadChats() {
    const list = document.getElementById("chatList");
    try {
        const data = await fetchJson("/api/chats");
        list.replaceChildren();
        if (!data.chats?.length) {
            list.innerHTML = '<div class="chat-list-empty">No analyses yet. Start with a question.</div>';
            return;
        }
        for (const chat of data.chats) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = `chat-item${chat.id === currentChatId ? " active" : ""}`;
            button.title = chat.title || "Untitled analysis";

            const title = document.createElement("span");
            title.className = "chat-title";
            title.textContent = chat.title || "Untitled analysis";

            const preview = document.createElement("span");
            preview.className = "chat-preview";
            preview.textContent = (chat.preview || "Empty analysis").slice(0, 80);

            button.append(title, preview);
            button.addEventListener("click", () => loadChat(chat.id));
            list.appendChild(button);
        }
    } catch (error) {
        console.error("Failed to load chats:", error);
        list.innerHTML = '<div class="chat-list-empty">Could not load recent analyses.</div>';
    }
}

async function ensureChat(titleFromQuestion = "") {
    if (currentChatId) return currentChatId;
    const data = await fetchJson("/api/chats", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: titleFromQuestion.slice(0, 80) || "Untitled analysis" }),
    });
    currentChatId = data.id;
    document.getElementById("activeChatTitle").textContent = data.title || titleFromQuestion.slice(0, 80);
    await loadChats();
    return currentChatId;
}

async function loadChat(chatId) {
    if (isWaiting) return;
    try {
        const data = await fetchJson(`/api/chats/${encodeURIComponent(chatId)}`);
        currentChatId = data.id;
        chatHistory = (data.messages || []).map((message) => ({
            role: message.role,
            content: message.content,
        }));
        document.getElementById("activeChatTitle").textContent = data.title || "Untitled analysis";
        renderChatMessages(data.messages || []);
        await loadChats();
        closeSidebar();
    } catch (error) {
        console.error("Failed to load chat:", error);
    }
}

function renderChatMessages(messages) {
    const container = document.getElementById("chatContainer");
    container.innerHTML = messages.length ? "" : welcomeMarkup();
    for (const message of messages) {
        if (message.role === "user") {
            addUserMessage(message.content);
        } else {
            addAIMessage({
                answer: message.content,
                sources: message.sources || [],
                frames: message.frames || [],
            });
        }
    }
}

function newChat() {
    if (isWaiting) return;
    currentChatId = null;
    chatHistory = [];
    document.getElementById("activeChatTitle").textContent = "Untitled analysis";
    document.getElementById("chatContainer").innerHTML = welcomeMarkup();
    document.getElementById("chatInput").focus();
    loadChats();
    closeSidebar();
}

function getSelectedFiles() {
    return Array.from(document.querySelectorAll(".file-checkbox:checked:not(:disabled)"))
        .map((checkbox) => checkbox.dataset.filename);
}

function toggleSelectAll() {
    const selectAll = document.getElementById("selectAll");
    document.querySelectorAll(".file-checkbox:not(:disabled)").forEach((checkbox) => {
        checkbox.checked = selectAll.checked;
    });
    updateSelectionHint();
}

function updateSelectAll() {
    updateSelectionHint();
}

async function loadFiles() {
    const list = document.getElementById("fileList");
    try {
        const data = await fetchJson("/api/files");
        list.replaceChildren();
        if (!data.files?.length) {
            list.innerHTML = '<div class="file-list-empty">Your source library is empty. Add a match video to begin.</div>';
            updateSelectionHint();
            return;
        }

        for (const file of data.files) {
            const item = document.createElement("div");
            item.className = "file-item";

            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.className = "file-checkbox";
            checkbox.dataset.filename = file.name;
            checkbox.checked = Boolean(file.processed);
            checkbox.disabled = !file.processed;
            checkbox.setAttribute("aria-label", `Use ${file.name}`);
            checkbox.addEventListener("change", updateSelectionHint);

            const dot = document.createElement("span");
            dot.className = `file-dot ${file.processed ? "processed" : "pending"}`;
            dot.title = file.processed ? "Indexed" : "Waiting for indexing";

            const name = document.createElement("span");
            name.className = "file-name";
            name.title = file.name;
            name.textContent = file.name;

            const remove = document.createElement("button");
            remove.type = "button";
            remove.className = "btn-delete-file";
            remove.title = `Delete ${file.name}`;
            remove.setAttribute("aria-label", `Delete ${file.name}`);
            remove.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3m-8 0 1 13h8l1-13M10 11v5m4-5v5"/></svg>';
            remove.addEventListener("click", () => deleteFile(file.name));

            item.append(checkbox, dot, name, remove);
            list.appendChild(item);
        }
        updateSelectionHint();
    } catch (error) {
        console.error("Failed to load files:", error);
        list.innerHTML = '<div class="file-list-empty">Could not load the source library.</div>';
        updateSelectionHint();
    }
}

function setIngestionUi({ message = "", percent = 0, running = false, error = false } = {}) {
    const button = document.getElementById("btnIngest");
    const status = document.getElementById("ingestStatus");
    const progress = document.getElementById("ingestProgress");
    const bar = document.getElementById("ingestProgressBar");

    status.textContent = message;
    status.classList.toggle("error", error);
    progress.hidden = !running;
    bar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
    button.disabled = running;
    button.textContent = running ? "Indexing…" : "Choose files";
}

async function handleFileUpload(event) {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;

    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));
    setIngestionUi({
        message: `Uploading ${files.length} file${files.length === 1 ? "" : "s"}…`,
        percent: 8,
        running: true,
    });

    try {
        const data = await fetchJson("/api/upload", { method: "POST", body: formData });
        await loadFiles();
        if (data.ingesting?.length) {
            setIngestionUi({
                message: `Preparing ${data.ingesting.length} file${data.ingesting.length === 1 ? "" : "s"} for search…`,
                percent: 12,
                running: true,
            });
            pollIngestion();
        } else {
            setIngestionUi({ message: "Upload complete.", percent: 100, running: false });
        }
    } catch (error) {
        setIngestionUi({
            message: error.message || "Upload failed.",
            running: false,
            error: true,
        });
    } finally {
        event.target.value = "";
    }
}

function pollIngestion() {
    if (ingestionPollId) window.clearInterval(ingestionPollId);

    const poll = async () => {
        try {
            const data = await fetchJson("/api/ingest/status");
            if (data.running) {
                const detail = data.current ? `${data.progress} · ${data.current}` : data.progress;
                setIngestionUi({
                    message: detail || "Indexing sources…",
                    percent: data.percent || 15,
                    running: true,
                });
                return;
            }

            if (ingestionPollId) window.clearInterval(ingestionPollId);
            ingestionPollId = null;
            const failed = data.results?.failed || 0;
            const succeeded = data.results?.succeeded || 0;
            setIngestionUi({
                message: failed
                    ? `${succeeded} indexed · ${failed} failed`
                    : `${succeeded} source${succeeded === 1 ? "" : "s"} ready for analysis`,
                percent: 100,
                running: false,
                error: failed > 0,
            });
            await loadFiles();
        } catch (error) {
            if (ingestionPollId) window.clearInterval(ingestionPollId);
            ingestionPollId = null;
            setIngestionUi({
                message: "Lost connection while checking indexing status.",
                running: false,
                error: true,
            });
        }
    };

    poll();
    ingestionPollId = window.setInterval(poll, 1500);
}

async function deleteFile(filename) {
    if (!window.confirm(`Delete "${filename}" and its indexed data?`)) return;
    try {
        await fetchJson(`/api/files/${encodeURIComponent(filename)}`, { method: "DELETE" });
        setIngestionUi({ message: `${filename} deleted.`, running: false });
        await loadFiles();
    } catch (error) {
        setIngestionUi({
            message: error.message || "Could not delete the source.",
            running: false,
            error: true,
        });
    }
}

async function sendMessage() {
    const input = document.getElementById("chatInput");
    const question = input.value.trim();
    const selectedFiles = getSelectedFiles();
    if (!question || isWaiting || !selectedFiles.length) return;

    isWaiting = true;
    updateSendButtonState();
    const priorHistory = chatHistory.slice(-10);
    let loadingElement = null;

    try {
        const chatId = await ensureChat(question);
        document.getElementById("welcome")?.remove();
        addUserMessage(question);
        chatHistory.push({ role: "user", content: question });
        input.value = "";
        autoResizeInput();
        loadingElement = addLoadingMessage();

        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                chat_id: chatId,
                question,
                selected_files: selectedFiles,
                history: priorHistory,
            }),
        });
        let data = {};
        try {
            data = await response.json();
        } catch {
            data = { answer: "The server returned an unreadable response." };
        }
        if (!response.ok) data.is_error = true;

        loadingElement.remove();
        loadingElement = null;
        addAIMessage(data);
        chatHistory.push({
            role: "assistant",
            content: data.answer || data.error || "Unable to answer.",
        });
        await loadChats();
    } catch (error) {
        loadingElement?.remove();
        addAIMessage({
            answer: error.message || "Network or server error. Check the backend logs and API keys.",
            sources: [],
            frames: [],
            is_error: true,
        });
    } finally {
        isWaiting = false;
        updateSendButtonState();
        input.focus();
    }
}

function addUserMessage(text) {
    const container = document.getElementById("chatContainer");
    const message = document.createElement("div");
    message.className = "message message-user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    message.appendChild(bubble);
    container.appendChild(message);
    scrollToBottom();
}

function addLoadingMessage() {
    const container = document.getElementById("chatContainer");
    const message = document.createElement("div");
    message.className = "message message-ai";
    message.innerHTML = `
        <div class="ai-header">
            <div class="ai-avatar">S</div>
            <div class="ai-name">Sports AI is reviewing the evidence</div>
        </div>
        <div class="loading-shell" aria-label="Generating answer">
            <span class="loading-line"></span>
            <span class="loading-line"></span>
            <span class="loading-line"></span>
        </div>
    `;
    container.appendChild(message);
    scrollToBottom();
    return message;
}

function formatInlineMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(
        /\[Frame:\s*(\d+(?:\.\d+)?)s?(?:\s*[-–]\s*(\d+(?:\.\d+)?)s?)?\]/gi,
        (_match, start, end) => {
            const label = end
                ? `${formatTimestamp(Number(start))}–${formatTimestamp(Number(end))}`
                : formatTimestamp(Number(start));
            return `<button type="button" class="frame-badge" data-timestamp="${start}">Frame · ${label}</button>`;
        },
    );
    html = html.replace(/\[Audio:\s*(\d+(?:\.\d+)?)s?\]/gi, (_match, timestamp) => (
        `<span class="frame-badge">Audio · ${formatTimestamp(Number(timestamp))}</span>`
    ));
    return html;
}

function renderAnswerMarkdown(answer) {
    const lines = String(answer || "").replace(/\r/g, "").split("\n");
    const blocks = [];
    let listType = null;
    let listItems = [];

    const flushList = () => {
        if (!listItems.length) return;
        blocks.push(`<${listType}>${listItems.map((item) => `<li>${formatInlineMarkdown(item)}</li>`).join("")}</${listType}>`);
        listItems = [];
        listType = null;
    };

    for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
            flushList();
            continue;
        }
        const bullet = line.match(/^[-*•]\s+(.+)/);
        const numbered = line.match(/^\d+[.)]\s+(.+)/);
        if (bullet || numbered) {
            const nextType = bullet ? "ul" : "ol";
            if (listType && listType !== nextType) flushList();
            listType = nextType;
            listItems.push((bullet || numbered)[1]);
            continue;
        }
        flushList();
        const heading = line.match(/^#{1,4}\s+(.+)/);
        if (heading) {
            blocks.push(`<h3>${formatInlineMarkdown(heading[1])}</h3>`);
        } else {
            blocks.push(`<p>${formatInlineMarkdown(line)}</p>`);
        }
    }
    flushList();
    return blocks.join("");
}

function addAIMessage(data = {}) {
    const container = document.getElementById("chatContainer");
    const message = document.createElement("article");
    const messageId = `msg-${Date.now()}-${messageCounter++}`;
    const answer = String(data.answer || data.error || "No answer was returned.");
    const frames = Array.isArray(data.frames) ? data.frames : [];
    const sources = Array.isArray(data.sources) ? data.sources : [];

    message.className = "message message-ai";
    message.id = messageId;
    message.dataset.frames = JSON.stringify(frames);

    const sourcesHtml = sources.length
        ? `<div class="ai-sources"><span class="source-label">Evidence</span>${sources.map((source) => `<span>${escapeHtml(source)}</span>`).join("")}</div>`
        : "";

    const validFrames = frames.filter((frame) => frame?.image_base64);
    const framesHtml = validFrames.length
        ? `<div class="frame-gallery">
            <div class="frame-gallery-title">Relevant video evidence · open a frame to play from that moment</div>
            <div class="frame-grid">
                ${validFrames.map((frame, index) => `
                    <button type="button" class="frame-card" data-frame-index="${index}">
                        <img src="data:image/jpeg;base64,${frame.image_base64}" alt="Video frame at ${escapeHtml(formatTimestamp(Number(frame.timestamp)))}" loading="lazy">
                        <span class="frame-card-info">
                            <span class="frame-timestamp">${escapeHtml(formatTimestamp(Number(frame.timestamp)))}</span>
                            <span class="frame-source">${escapeHtml(frame.source || "Video")}</span>
                            <span class="frame-caption">${escapeHtml(frame.caption || "Visual evidence")}</span>
                        </span>
                    </button>
                `).join("")}
            </div>
        </div>`
        : "";

    message.innerHTML = `
        <div class="ai-header">
            <div class="ai-avatar">S</div>
            <div class="ai-name">Sports AI</div>
        </div>
        <div class="ai-answer ${data.is_error ? "error" : ""}">
            ${renderAnswerMarkdown(answer)}
            ${sourcesHtml}
        </div>
        ${framesHtml}
    `;

    message.querySelectorAll(".frame-badge[data-timestamp]").forEach((badge) => {
        badge.addEventListener("click", () => highlightFrame(messageId, Number(badge.dataset.timestamp)));
    });
    message.querySelectorAll(".frame-card").forEach((card) => {
        card.addEventListener("click", () => {
            const frame = validFrames[Number(card.dataset.frameIndex)];
            if (frame) openVideoLightbox(frame.source, Number(frame.timestamp), frame.caption);
        });
    });

    container.appendChild(message);
    scrollToBottom();
}

function highlightFrame(messageId, timestamp) {
    const message = document.getElementById(messageId);
    if (!message) return;

    let frames = [];
    try {
        frames = JSON.parse(message.dataset.frames || "[]");
    } catch {
        frames = [];
    }
    const closest = frames.reduce((best, frame) => {
        if (!best) return frame;
        return Math.abs(Number(frame.timestamp) - timestamp) < Math.abs(Number(best.timestamp) - timestamp)
            ? frame
            : best;
    }, null);

    if (closest && isVideoFile(closest.source)) {
        openVideoLightbox(closest.source, timestamp, closest.caption);
        return;
    }

    const cards = Array.from(message.querySelectorAll(".frame-card"));
    const closestCard = cards.reduce((best, card) => {
        const frame = frames[Number(card.dataset.frameIndex)];
        if (!frame) return best;
        if (!best) return { card, frame };
        return Math.abs(Number(frame.timestamp) - timestamp) < Math.abs(Number(best.frame.timestamp) - timestamp)
            ? { card, frame }
            : best;
    }, null);
    if (closestCard) {
        closestCard.card.scrollIntoView({ behavior: "smooth", block: "center" });
        closestCard.card.classList.add("highlight");
        window.setTimeout(() => closestCard.card.classList.remove("highlight"), 1600);
    }
}

function openVideoLightbox(source, timestamp, caption) {
    const lightbox = document.getElementById("lightbox");
    const content = document.getElementById("lightboxContent");
    const requestedTime = Number.isFinite(timestamp) ? Math.max(0, timestamp) : 0;
    const videoUrl = `/api/video/${encodeURIComponent(source)}`;
    content.innerHTML = `
        <video id="lightboxVideo" controls autoplay playsinline preload="metadata" src="${escapeHtml(videoUrl)}">
            Your browser does not support video playback.
        </video>
        <div class="lightbox-caption">
            <div class="lightbox-meta">${escapeHtml(formatTimestamp(requestedTime))} · ${escapeHtml(source || "Video")}</div>
            ${escapeHtml(caption || "Visual evidence")}
        </div>
    `;
    if (!lightbox.open) lightbox.showModal();
    const video = document.getElementById("lightboxVideo");
    video.addEventListener("loadedmetadata", () => {
        const lastPlayableMoment = Math.max(0, video.duration - 0.1);
        video.currentTime = Math.min(requestedTime, lastPlayableMoment);
    }, { once: true });
}

function openImageLightbox(imageBase64, timestamp, source, caption) {
    const lightbox = document.getElementById("lightbox");
    document.getElementById("lightboxContent").innerHTML = `
        <img src="data:image/jpeg;base64,${imageBase64}" alt="Video evidence">
        <div class="lightbox-caption">
            <div class="lightbox-meta">${escapeHtml(formatTimestamp(timestamp))} · ${escapeHtml(source || "Image")}</div>
            ${escapeHtml(caption || "Visual evidence")}
        </div>
    `;
    if (!lightbox.open) lightbox.showModal();
}

function closeLightbox() {
    const lightbox = document.getElementById("lightbox");
    document.getElementById("lightboxVideo")?.pause();
    if (lightbox.open) lightbox.close();
}

function isVideoFile(filename = "") {
    return /\.(mp4|avi|mov|mkv|webm)$/i.test(filename);
}

function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = String(value ?? "");
    return div.innerHTML;
}

function formatTimestamp(seconds) {
    const safeSeconds = Number.isFinite(Number(seconds)) ? Math.max(0, Number(seconds)) : 0;
    const hours = Math.floor(safeSeconds / 3600);
    const minutes = Math.floor((safeSeconds % 3600) / 60);
    const remaining = Math.floor(safeSeconds % 60);
    if (hours) {
        return `${hours}:${minutes.toString().padStart(2, "0")}:${remaining.toString().padStart(2, "0")}`;
    }
    return `${minutes}:${remaining.toString().padStart(2, "0")}`;
}

function scrollToBottom() {
    const container = document.getElementById("chatContainer");
    window.requestAnimationFrame(() => {
        container.scrollTop = container.scrollHeight;
    });
}
