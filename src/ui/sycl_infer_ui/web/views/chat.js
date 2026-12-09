import { api } from "../api.js";
import { badge, esc } from "../lib/dom.js";
import { getAll, getAllByIndex, put, del } from "../lib/db.js";
import { renderMarkdown } from "../lib/markdown.js";
import { parseFrame, sseFrames } from "../lib/sse.js";
import { fmtMs, fmtTokens, uid } from "../lib/stats.js";

const settings = () => ({ autoRun: false, autoContinue: true, imageKeep: 4,
    ...JSON.parse(localStorage.getItem("si-ui-settings") || "{}") });

export async function mountChat(el, { query } = {}) {
    let stopped = false;
    let conversations = [];
    let messages = [];
    let models = [];
    let tools = [];
    let current = null;
    let generating = null;
    let search = "";
    let pendingFiles = [];
    let saveTimer = null;
    let toolRounds = 0;

    const wantedModel = query?.get("model") || "";

    el.innerHTML = `<div class="chat-shell">
      <aside class="convos">
        <div class="convos-head">
          <button class="btn primary" id="new-chat">+ 新建会话</button>
          <input id="conv-search" placeholder="搜索会话" autocomplete="off">
        </div>
        <div id="conv-list" class="conv-list"></div>
      </aside>
      <section class="thread">
        <header class="thread-head">
          <div class="row">
            <select id="model-select" class="model-select"></select>
            <span id="ctx-gauge" class="chip"></span>
            <button class="btn small" id="inspector-toggle">参数/工具</button>
          </div>
          <div class="muted small" id="thread-sub">选择或新建一个会话</div>
        </header>
        <div id="messages" class="messages"></div>
        <div class="composer">
          <div id="pending-files" class="pending-files"></div>
          <div class="composer-row">
            <label class="btn icon" id="attach-btn" for="file-input" title="添加图片/音频/视频">附件</label>
            <input id="file-input" class="file-input" type="file" accept="image/*,audio/*,video/*" multiple>
            <textarea id="input" rows="1" placeholder="输入消息… (Enter 发送，Shift+Enter 换行)"></textarea>
            <button class="btn primary" id="send-btn">发送</button>
          </div>
          <div class="composer-foot muted small">
            <label><input type="checkbox" id="thinking-toggle"> 思考</label>
            <span id="composer-hint"></span>
          </div>
        </div>
      </section>
      <aside class="inspector">
        <div class="tabs"><button class="tab active" data-tab="params">参数</button><button class="tab" data-tab="tools">工具</button></div>
        <div id="inspector-params" class="inspector-body"></div>
        <div id="inspector-tools" class="inspector-body" hidden></div>
      </aside>
    </div>`;

    const $ = (sel) => el.querySelector(sel);
    const messagesEl = $("#messages");
    const inputEl = $("#input");
    const sendBtn = $("#send-btn");

    try {
        models = await api("/ui/api/models");
    } catch (err) {
        messagesEl.innerHTML = `<div class="banner bad">无法读取模型列表：${esc(err.message)}</div>`;
    }
    try {
        tools = await api("/ui/api/tools");
    } catch { tools = []; }

    conversations = (await getAll("conversations")).sort((a, b) =>
        (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || b.updatedAt - a.updatedAt);

    renderModelSelect();
    renderSidebar();
    renderInspector();

    let initial = conversations[0] || null;
    if (wantedModel) {
        initial = conversations.find((c) => c.model === wantedModel) || null;
    }
    if (initial) await selectConversation(initial.id);
    else renderThread();

    // ---------------------------------------------------------------- sidebar
    function renderSidebar() {
        const list = $("#conv-list");
        const filtered = conversations.filter((c) =>
            !search || (c.title || "").toLowerCase().includes(search.toLowerCase()));
        list.innerHTML = filtered.length ? filtered.map((c) => `
          <div class="convo ${current?.id === c.id ? "active" : ""}" data-id="${esc(c.id)}">
            <div class="convo-main">
              <div class="convo-title">${c.pinned ? "<span class=\"pin\">PIN</span>" : ""}${esc(c.title || "新会话")}</div>
              <div class="convo-sub">${esc(c.model || "")} · ${new Date(c.updatedAt).toLocaleString("zh-CN", { hour12: false })}</div>
            </div>
            <div class="convo-actions">
              <button data-act="pin" title="置顶">${c.pinned ? "取消" : "置顶"}</button>
              <button data-act="rename" title="重命名">重命名</button>
              <button data-act="delete" class="danger" title="删除">删除</button>
            </div>
          </div>`).join("") : `<p class="muted pad">${search ? "没有匹配的会话" : "还没有会话"}</p>`;
    }

    $("#conv-search").addEventListener("input", (e) => { search = e.target.value; renderSidebar(); });
    $("#new-chat").addEventListener("click", () => newConversation());
    $("#conv-list").addEventListener("click", async (e) => {
        const item = e.target.closest(".convo");
        if (!item) return;
        const id = item.dataset.id;
        const act = e.target.closest("button")?.dataset.act;
        const conv = conversations.find((c) => c.id === id);
        if (!conv) return;
        if (act === "delete") {
            if (!confirm(`删除会话「${conv.title || "新会话"}」？`)) return;
            for (const m of await getAllByIndex("messages", "conversationId", id)) await del("messages", m.id);
            await del("conversations", id);
            conversations = conversations.filter((c) => c.id !== id);
            if (current?.id === id) { current = null; messages = []; renderThread(); }
            renderSidebar();
        } else if (act === "rename") {
            const title = prompt("会话名称", conv.title || "");
            if (title == null) return;
            conv.title = title.trim() || conv.title;
            conv.updatedAt = Date.now();
            await put("conversations", conv);
            renderSidebar();
        } else if (act === "pin") {
            conv.pinned = !conv.pinned;
            await put("conversations", conv);
            conversations.sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || b.updatedAt - a.updatedAt);
            renderSidebar();
        } else {
            await selectConversation(id);
        }
    });

    async function newConversation() {
        const model = $("#model-select").value || models.find((m) => m.state === "up")?.id || models[0]?.id || "";
        const conv = {
            id: uid("c"), title: "", createdAt: Date.now(), updatedAt: Date.now(),
            pinned: false, model, systemPrompt: "",
            params: { temperature: 0.7, top_p: 0.8, max_tokens: 2048, thinking: true },
            toolNames: [],
        };
        await put("conversations", conv);
        conversations.unshift(conv);
        await selectConversation(conv.id);
        inputEl.focus();
    }

    async function selectConversation(id) {
        current = conversations.find((c) => c.id === id) || null;
        if (!current) return;
        messages = (await getAllByIndex("messages", "conversationId", id))
            .sort((a, b) => a.createdAt - b.createdAt);
        if ($("#model-select")) $("#model-select").value = current.model || "";
        $("#thinking-toggle").checked = current.params?.thinking !== false;
        renderSidebar();
        renderInspector();
        renderThread();
    }

    // ---------------------------------------------------------------- thread
    function renderModelSelect() {
        const sel = $("#model-select");
        sel.innerHTML = models.length
            ? models.map((m) => `<option value="${esc(m.id)}" ${m.state !== "up" ? "disabled" : ""}>${esc(m.id)}${m.state !== "up" ? " (" + esc(m.state) + ")" : ""}</option>`).join("")
            : `<option value="">没有模型</option>`;
        sel.addEventListener("change", async () => {
            if (!current) return;
            current.model = sel.value;
            current.updatedAt = Date.now();
            await put("conversations", current);
            renderContextGauge();
        });
    }

    function renderContextGauge() {
        const m = models.find((x) => x.id === (current?.model || $("#model-select").value));
        const nCtx = m?.model?.n_ctx;
        const last = [...messages].reverse().find((x) => x.usage);
        const used = last ? (last.usage.prompt_tokens || 0) + (last.usage.completion_tokens || 0) : null;
        $("#ctx-gauge").textContent = nCtx
            ? `上下文 ${used == null ? "≈" : "≈ " + fmtTokens(used)} / ${fmtTokens(nCtx)}`
            : "上下文 --";
        $("#ctx-gauge").className = "chip " + (nCtx && used && used / nCtx > 0.9 ? "bad" : nCtx && used && used / nCtx > 0.8 ? "warn" : "");
    }

    function renderThread() {
        $("#thread-sub").textContent = current
            ? `${messages.length} 条消息 · 模型 ${current.model || "未选择"}`
            : "选择或新建一个会话";
        messagesEl.innerHTML = messages.length
            ? messages.map((m) => messageHtml(m)).join("")
            : `<div class="empty-chat">
                 <h2>${current ? "开始对话" : "新建一个会话"}</h2>
                 <p class="muted">支持流式输出、思考过程、工具调用与图文消息。</p>
               </div>`;
        for (const m of messages) {
            if (m.role === "assistant") renderToolCards(m);
        }
        renderContextGauge();
        scrollToBottom(true);
    }

    function messageHtml(m) {
        if (m.role === "user") {
            const parts = (m.parts || []).map((p) => {
                if (p.type === "text") return `<div class="user-text">${esc(p.text).replace(/\n/g, "<br>")}</div>`;
                if (p.type === "image") return `<img class="attachment-img" src="${p.dataUrl}" alt="${esc(p.name || "image")}">`;
                if (p.type === "audio") return `<audio controls src="${p.dataUrl}"></audio>`;
                if (p.type === "video") return `<video controls src="${p.dataUrl}"></video>`;
                return "";
            }).join("");
            return `<article class="msg user" data-id="${esc(m.id)}"><div class="msg-body">${parts}</div></article>`;
        }
        if (m.role === "tool") {
            return `<article class="msg tool" data-id="${esc(m.id)}">
              <div class="msg-head">工具结果 · ${esc(m.name || m.toolCallId || "")}</div>
              <pre class="tool-result">${esc(m.content || "")}</pre></article>`;
        }
        const reasoning = (m.parts || []).find((p) => p.type === "reasoning")?.text || "";
        const text = (m.parts || []).filter((p) => p.type === "text").map((p) => p.text).join("");
        return `<article class="msg assistant" data-id="${esc(m.id)}">
          <div class="msg-head"><span class="role">assistant</span>${m.hook ? `<span class="chip">hook: ${esc(m.hook)}</span>` : ""}</div>
          ${m.error ? `<div class="banner bad">${esc(m.error)}</div>` : ""}
          ${reasoning ? `<details class="reasoning" ${m.streaming ? "open" : ""}>
            <summary>${m.streaming ? "思考中…" : `思考了 ${((m.timings?.reasoning_ms || 0) / 1000).toFixed(1)} s`}</summary>
            <div class="reasoning-text">${esc(reasoning)}</div></details>` : ""}
          <div class="md">${renderMarkdown(text)}</div>
          <div class="tool-calls"></div>
          <div class="msg-stats">${statsLine(m)}</div>
        </article>`;
    }

    function statsLine(m) {
        const u = m.usage || {};
        const t = m.timings || {};
        const parts = [];
        if (t.ttft_ms != null) parts.push(`TTFT ${(t.ttft_ms / 1000).toFixed(2)} s`);
        if (t.prefill_tps != null) parts.push(`prefill ≈ ${t.prefill_tps.toFixed(0)} tok/s`);
        if (t.decode_tps != null) parts.push(`decode ${t.decode_tps.toFixed(1)} tok/s`);
        if (u.prompt_tokens != null) parts.push(`${u.prompt_tokens} → ${u.completion_tokens} tok`);
        const cached = u.prompt_tokens_details?.cached_tokens ?? u.prompt_cache_hit_tokens;
        if (cached != null && u.prompt_tokens) parts.push(`缓存 ${cached} (${((cached / u.prompt_tokens) * 100).toFixed(0)}%)`);
        if (m.finishReason) parts.push(m.finishReason);
        return parts.join(" · ");
    }

    function scrollToBottom(force = false) {
        const near = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 160;
        if (force || near) messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    // ---------------------------------------------------------------- inspector
    function renderInspector() {
        const p = current?.params || {};
        $("#inspector-params").innerHTML = `
          <label class="field">temperature<input type="number" step="0.05" id="p-temperature" value="${p.temperature ?? 0.7}"></label>
          <label class="field">top_p<input type="number" step="0.05" id="p-topp" value="${p.top_p ?? 0.8}"></label>
          <label class="field">top_k<input type="number" id="p-topk" value="${p.top_k ?? ""}" placeholder="模型默认"></label>
          <label class="field">max_tokens<input type="number" id="p-max" value="${p.max_tokens ?? 2048}"></label>
          <label class="field">seed<input type="number" id="p-seed" value="${p.seed ?? ""}" placeholder="随机"></label>
          <label class="field">system prompt<textarea id="p-system" rows="4">${esc(current?.systemPrompt || "")}</textarea></label>
          <p class="muted small">未填写的字段使用模型 profile 的默认预设。</p>`;
        for (const id of ["#p-temperature", "#p-topp", "#p-topk", "#p-max", "#p-seed"]) {
            $(id).addEventListener("change", saveParams);
        }
        $("#p-system").addEventListener("input", () => {
            if (!current) return;
            current.systemPrompt = $("#p-system").value;
            scheduleConversationSave();
        });

        const selected = new Set(current?.toolNames || []);
        $("#inspector-tools").innerHTML = tools.length ? tools.map((t) => `
          <label class="tool-check">
            <input type="checkbox" data-tool="${esc(t.name)}" ${selected.has(t.name) ? "checked" : ""} ${t.approval === "deny" ? "disabled" : ""}>
            <span><b>${esc(t.name)}</b> <span class="chip">${esc(t.source)}${t.server ? ":" + esc(t.server) : ""}</span>
              <span class="muted small">${esc(t.description || "")}</span></span>
          </label>`).join("") : `<p class="muted">没有配置工具。</p>`;
        $("#inspector-tools").querySelectorAll("input[data-tool]").forEach((cb) => {
            cb.addEventListener("change", async () => {
                if (!current) return;
                const set = new Set(current.toolNames || []);
                if (cb.checked) set.add(cb.dataset.tool); else set.delete(cb.dataset.tool);
                current.toolNames = [...set];
                scheduleConversationSave();
            });
        });
    }

    function saveParams() {
        if (!current) return;
        const num = (v) => v === "" ? undefined : Number(v);
        current.params = {
            temperature: num($("#p-temperature").value),
            top_p: num($("#p-topp").value),
            top_k: num($("#p-topk").value),
            max_tokens: num($("#p-max").value),
            seed: num($("#p-seed").value),
            thinking: $("#thinking-toggle").checked,
        };
        scheduleConversationSave();
    }

    function scheduleConversationSave() {
        if (!current) return;
        current.updatedAt = Date.now();
        clearTimeout(saveTimer);
        saveTimer = setTimeout(() => put("conversations", current), 250);
    }

    $("#thinking-toggle").addEventListener("change", saveParams);
    $("#inspector-toggle").addEventListener("click", () => {
        el.querySelector(".chat-shell").classList.toggle("show-inspector");
    });
    const chatShell = el.querySelector(".chat-shell");
    function closeInspectorOnOutsideClick(e) {
        if (!chatShell.classList.contains("show-inspector")) return;
        if (e.target.closest(".inspector") || e.target.closest("#inspector-toggle")) return;
        chatShell.classList.remove("show-inspector");
    }
    function closeInspectorOnEscape(e) {
        if (e.key === "Escape") chatShell.classList.remove("show-inspector");
    }
    document.addEventListener("click", closeInspectorOnOutsideClick);
    document.addEventListener("keydown", closeInspectorOnEscape);
    el.querySelectorAll(".tabs .tab").forEach((tab) => {
        tab.addEventListener("click", () => {
            el.querySelectorAll(".tabs .tab").forEach((t) => t.classList.toggle("active", t === tab));
            $("#inspector-params").hidden = tab.dataset.tab !== "params";
            $("#inspector-tools").hidden = tab.dataset.tab !== "tools";
        });
    });

    // ---------------------------------------------------------------- files
    // A <label for> drives the file input natively.  A hidden input clicked
    // from JS is blocked by some browsers, which is why the button is a label.
    $("#file-input").addEventListener("change", async (e) => {
        for (const f of e.target.files) await addFile(f);
        e.target.value = "";
    });
    function kindOf(file) {
        const t = file.type || "";
        if (t.startsWith("image/")) return "image";
        if (t.startsWith("audio/")) return "audio";
        if (t.startsWith("video/")) return "video";
        const ext = (file.name.split(".").pop() || "").toLowerCase();
        if (["png", "jpg", "jpeg", "gif", "webp", "bmp"].includes(ext)) return "image";
        if (["wav", "mp3", "ogg", "flac", "m4a"].includes(ext)) return "audio";
        if (["mp4", "webm", "mov", "mkv"].includes(ext)) return "video";
        return null;
    }
    const MIME = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", gif: "image/gif",
        webp: "image/webp", bmp: "image/bmp", wav: "audio/wav", mp3: "audio/mpeg",
        ogg: "audio/ogg", flac: "audio/flac", m4a: "audio/mp4", mp4: "video/mp4",
        webm: "video/webm", mov: "video/quicktime", mkv: "video/x-matroska" };
    async function addFile(file) {
        const kind = kindOf(file);
        if (!kind) return;
        if (file.size > 20 * 1024 * 1024) { alert("单个附件不能超过 20 MiB"); return; }
        const total = pendingFiles.reduce((a, p) => a + p.size, 0) + file.size;
        if (total > 48 * 1024 * 1024) { alert("单次请求的附件总量不能超过 48 MiB"); return; }
        const dataUrl = await new Promise((resolve) => {
            const r = new FileReader();
            r.onload = () => resolve(r.result);
            r.readAsDataURL(file);
        });
        const ext = (file.name.split(".").pop() || "").toLowerCase();
        const mime = file.type || MIME[ext] || "application/octet-stream";
        pendingFiles.push({ type: kind, mime, name: file.name, size: file.size, dataUrl });
        renderPendingFiles();
    }
    inputEl.addEventListener("paste", async (e) => {
        const files = [...(e.clipboardData?.files || [])];
        if (!files.length) return;
        e.preventDefault();
        for (const f of files) await addFile(f);
    });
    const composer = el.querySelector(".composer");
    composer.addEventListener("dragover", (e) => { e.preventDefault(); composer.classList.add("drag"); });
    composer.addEventListener("dragleave", () => composer.classList.remove("drag"));
    composer.addEventListener("drop", async (e) => {
        e.preventDefault();
        composer.classList.remove("drag");
        for (const f of e.dataTransfer?.files || []) await addFile(f);
    });
    function renderPendingFiles() {
        $("#pending-files").innerHTML = pendingFiles.map((p, i) => `
          <span class="pending-file">${esc(p.name)} <button data-i="${i}">×</button></span>`).join("");
        $("#pending-files").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
            pendingFiles.splice(Number(b.dataset.i), 1);
            renderPendingFiles();
        }));
    }

    inputEl.addEventListener("input", () => {
        inputEl.rows = Math.min(6, Math.max(1, inputEl.value.split("\n").length));
    });
    inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
    });
    sendBtn.addEventListener("click", () => (generating ? stopGeneration() : send()));

    // ---------------------------------------------------------------- sending
    async function buildToolSpecs() {
        const names = new Set(current?.toolNames || []);
        return tools.filter((t) => names.has(t.name)).map((t) => ({
            type: "function",
            function: { name: t.name, description: t.description || "", parameters: t.parameters || { type: "object", properties: {} } },
        }));
    }

    function dataUrlBase64(dataUrl) {
        const i = dataUrl.indexOf(",");
        return { head: dataUrl.slice(0, i), data: dataUrl.slice(i + 1) };
    }

    function audioFormat(mime) {
        const sub = (mime || "").split("/")[1]?.split(";")[0] || "wav";
        return { mpeg: "mp3", "x-m4a": "m4a", mp4: "m4a", "x-wav": "wav", wave: "wav" }[sub] || sub;
    }

    async function buildMessages() {
        const out = [];
        if (current?.systemPrompt) out.push({ role: "system", content: current.systemPrompt });
        let imagesLeft = Math.max(0, Number(settings().imageKeep ?? 4));
        const reversed = [...messages].reverse();
        const keep = new Set();
        for (const m of reversed) {
            for (const p of [...(m.parts || [])].reverse()) {
                if (p.type === "image") {
                    if (imagesLeft > 0) { keep.add(p); imagesLeft--; }
                }
            }
        }
        for (const m of messages) {
            if (m.role === "user") {
                const parts = [];
                let hasMedia = false;
                for (const p of m.parts || []) {
                    if (p.type === "text") parts.push({ type: "text", text: p.text });
                    else if (p.type === "image") {
                        if (!keep.has(p)) { parts.push({ type: "text", text: "[image omitted to save context]" }); continue; }
                        hasMedia = true;
                        parts.push({ type: "image_url", image_url: { url: p.dataUrl } });
                    } else if (p.type === "video") {
                        hasMedia = true;
                        parts.push({ type: "video_url", video_url: { url: p.dataUrl } });
                    } else if (p.type === "audio") {
                        hasMedia = true;
                        const b = dataUrlBase64(p.dataUrl);
                        parts.push({ type: "input_audio", input_audio: { data: b.data, format: audioFormat(p.mime) } });
                    }
                }
                out.push({ role: "user", content: hasMedia ? parts : parts.map((x) => x.text).join("") });
            } else if (m.role === "assistant") {
                const text = (m.parts || []).filter((p) => p.type === "text").map((p) => p.text).join("");
                const msg = { role: "assistant", content: text || null };
                const calls = (m.toolCalls || []).filter((c) => c.id);
                if (calls.length) {
                    msg.tool_calls = calls.map((c) => ({
                        id: c.id, type: "function",
                        function: { name: c.name, arguments: c.arguments || "{}" },
                    }));
                }
                out.push(msg);
            } else if (m.role === "tool") {
                out.push({ role: "tool", tool_call_id: m.toolCallId, content: m.content || "" });
            }
        }
        return out;
    }

    async function send() {
        if (!current) { await newConversation(); }
        if (!current || generating) return;
        toolRounds = 0;
        const text = inputEl.value.trim();
        const parts = [];
        if (text) parts.push({ type: "text", text });
        for (const f of pendingFiles) parts.push(f);
        if (!parts.length) return;
        const userMsg = { id: uid("m"), conversationId: current.id, role: "user", parts, createdAt: Date.now() };
        pendingFiles = [];
        renderPendingFiles();
        inputEl.value = "";
        inputEl.rows = 1;
        await put("messages", userMsg);
        messages.push(userMsg);
        if (!current.title) {
            current.title = (text || parts[0]?.name || "多模态消息").slice(0, 48);
        }
        current.updatedAt = Date.now();
        await put("conversations", current);
        renderSidebar();
        renderThread();
        await runGeneration();
    }

    async function runGeneration() {
        if (!current || generating) return;
        const conv = current;
        const assistant = {
            id: uid("m"), conversationId: conv.id, role: "assistant",
            parts: [{ type: "reasoning", text: "" }, { type: "text", text: "" }],
            toolCalls: [], usage: null, timings: {}, finishReason: "", createdAt: Date.now(),
            model: conv.model, streaming: true,
        };
        messages.push(assistant);
        renderThread();
        const article = messagesEl.querySelector(`[data-id="${assistant.id}"]`);
        const contentEl = article?.querySelector(".md");
        const reasonEl = article?.querySelector(".reasoning-text");
        const reasonBox = article?.querySelector(".reasoning");
        const statsEl = article?.querySelector(".msg-stats");
        const controller = new AbortController();
        generating = { controller, assistant };
        sendBtn.textContent = "停止";
        sendBtn.classList.add("danger");

        let firstToken = null;
        let lastToken = null;
        let textEvents = 0;
        let reasonStart = null;
        let reasonEnd = null;
        let started = performance.now();
        let lastRender = 0;
        let raf = 0;
        const schedule = () => {
            if (raf) return;
            raf = requestAnimationFrame(() => {
                raf = 0;
                const now = performance.now();
                if (now - lastRender < 90) return;
                lastRender = now;
                if (contentEl) contentEl.innerHTML = renderMarkdown(assistant.parts[1].text);
                if (reasonEl) reasonEl.textContent = assistant.parts[0].text;
                scrollToBottom();
            });
        };

        try {
            const body = {
                model: conv.model,
                messages: await buildMessages(),
                stream: true,
                stream_options: { include_usage: true },
                ...conv.params,
            };
            delete body.thinking;
            if (conv.params?.thinking === false) body.enable_thinking = false;
            const toolSpecs = await buildToolSpecs();
            if (toolSpecs.length) body.tools = toolSpecs;

            const res = await fetch("/ui/api/chat/completions", {
                method: "POST",
                headers: { "Content-Type": "application/json", "X-UI-Client": "chat" },
                body: JSON.stringify(body),
                signal: controller.signal,
            });
            const hookHeader = res.headers.get("X-UI-Hooks");
            if (hookHeader) assistant.hook = hookHeader;
            if (!res.ok) {
                let msg = `HTTP ${res.status}`;
                try { const j = await res.json(); msg = j.detail || j.error?.message || msg; } catch { /* ignore */ }
                throw new Error(msg);
            }
            for await (const raw of sseFrames(res.body)) {
                const frame = parseFrame(raw);
                if (frame.done) break;
                if (frame.data?.error) throw new Error(frame.data.error.message || String(frame.data.error));
                if (frame.data?.usage) assistant.usage = frame.data.usage;
                const choices = frame.data?.choices;
                if (!Array.isArray(choices)) continue;
                for (const c of choices) {
                    const d = c.delta || {};
                    if (d.reasoning_content) {
                        if (reasonStart == null) reasonStart = performance.now();
                        reasonEnd = performance.now();
                        assistant.parts[0].text += d.reasoning_content;
                    }
                    if (d.content) assistant.parts[1].text += d.content;
                    if (d.reasoning_content || d.content) textEvents += 1;
                    if (d.reasoning_content || d.content || d.tool_calls) {
                        if (firstToken == null) firstToken = performance.now();
                        lastToken = performance.now();
                    }
                    for (const tc of d.tool_calls || []) {
                        const idx = tc.index ?? 0;
                        const call = assistant.toolCalls[idx] ||= { id: "", name: "", arguments: "", status: "pending" };
                        if (tc.id) call.id = tc.id;
                        if (tc.function?.name) call.name += tc.function.name;
                        if (tc.function?.arguments) call.arguments += tc.function.arguments;
                    }
                    if (c.finish_reason) assistant.finishReason = c.finish_reason;
                }
                schedule();
            }
        } catch (err) {
            if (err.name === "AbortError") assistant.finishReason = "stopped";
            else { assistant.error = err.message || String(err); assistant.finishReason = "error"; }
        } finally {
            if (raf) cancelAnimationFrame(raf);
            assistant.streaming = false;
            (assistant.toolCalls || []).forEach((c, i) => { if (!c.id) c.id = `call_${assistant.id}_${i}`; });
            assistant.timings = computeTimings(started, firstToken, lastToken, assistant.usage, textEvents);
            assistant.timings.reasoning_ms = reasonStart != null && reasonEnd != null ? reasonEnd - reasonStart : 0;
            if (reasonBox) reasonBox.open = false;
            if (reasonBox) reasonBox.querySelector("summary").textContent =
                `思考了 ${((assistant.timings.reasoning_ms || 0) / 1000).toFixed(1)} s`;
            await put("messages", assistant);
            conv.updatedAt = Date.now();
            await put("conversations", conv);
            generating = null;
            sendBtn.textContent = "发送";
            sendBtn.classList.remove("danger");
            renderThread();
            maybeAutoRun();
        }
    }

    function computeTimings(started, firstToken, lastToken, usage, textEvents) {
        const t = {};
        if (firstToken != null) t.ttft_ms = firstToken - started;
        if (firstToken != null && lastToken != null && usage?.completion_tokens >= 2 && textEvents >= 2) {
            const secs = (lastToken - firstToken) / 1000;
            // A tool-call-only answer has all of its "tokens" in one frame; the
            // span is then ~0 and the rate would be meaningless (millions tok/s).
            if (secs >= 0.02) t.decode_tps = (usage.completion_tokens - 1) / secs;
        }
        if (firstToken != null && usage?.prompt_tokens) {
            t.prefill_tps = usage.prompt_tokens / Math.max((firstToken - started) / 1000, 1e-6);
        }
        t.reasoning_ms = 0;
        return t;
    }

    function stopGeneration() {
        generating?.controller.abort();
    }

    // ---------------------------------------------------------------- tool loop
    function renderToolCards(msg) {
        const article = messagesEl.querySelector(`[data-id="${msg.id}"]`);
        const box = article?.querySelector(".tool-calls");
        if (!box || !(msg.toolCalls || []).length) return;
        box.innerHTML = msg.toolCalls.map((c, i) => toolCardHtml(c, msg, i)).join("");
    }

    function toolCardHtml(call, msg, idx) {
        const spec = tools.find((t) => t.name === call.name);
        const statusClass = call.status === "ok" ? "ok" : call.status === "error" || call.status === "denied" ? "bad" : "warn";
        return `<div class="tool-card" data-msg="${esc(msg.id)}" data-idx="${idx}">
          <div class="row spread">
            <div><b>${esc(call.name || "tool")}</b>
              <span class="chip">${esc(spec?.source || "unknown")}${spec?.server ? ":" + esc(spec.server) : ""}</span>
              <span class="badge ${statusClass}">${esc(call.status || "pending")}</span></div>
            <div class="row">
              <button class="btn small" data-act="run" ${call.status !== "pending" ? "disabled" : ""}>运行</button>
              <button class="btn small danger" data-act="deny" ${call.status !== "pending" ? "disabled" : ""}>拒绝</button>
              <button class="btn small" data-act="edit">参数</button>
            </div>
          </div>
          <pre class="args">${esc(prettyJson(call.arguments))}</pre>
          <textarea class="args-edit" hidden>${esc(call.arguments || "{}")}</textarea>
          ${call.result != null ? `<pre class="tool-result">${esc(call.result)}</pre>` : ""}
          ${call.status === "error" || call.status === "denied" ? `<div class="row">
              <textarea class="manual-result" placeholder="手工填写工具结果（可留空）"></textarea>
              <button class="btn small" data-act="manual">作为结果发送</button>
            </div>` : ""}
        </div>`;
    }

    function prettyJson(s) {
        try { return JSON.stringify(JSON.parse(s), null, 2); } catch { return s || ""; }
    }

    messagesEl.addEventListener("click", async (e) => {
        const btn = e.target.closest("button[data-act]");
        if (!btn) return;
        const card = btn.closest(".tool-card");
        if (!card) return;
        const msg = messages.find((m) => m.id === card.dataset.msg);
        if (!msg) return;
        const idx = Number(card.dataset.idx);
        const call = msg.toolCalls?.[idx];
        if (!call) return;
        const act = btn.dataset.act;
        if (act === "edit") {
            const ta = card.querySelector(".args-edit");
            ta.hidden = !ta.hidden;
        } else if (act === "run") {
            await runTool(msg, idx);
        } else if (act === "deny") {
            await denyTool(msg, idx);
        } else if (act === "manual") {
            const content = card.querySelector(".manual-result").value;
            await appendToolResult(msg, call, content || "(no result)", "ok");
        }
    });

    async function runTool(msg, idx) {
        const call = msg.toolCalls[idx];
        const card = messagesEl.querySelector(`.tool-card[data-msg="${msg.id}"][data-idx="${idx}"]`);
        const edited = card?.querySelector(".args-edit");
        if (edited && !edited.hidden) call.arguments = edited.value;
        let args;
        try { args = JSON.parse(call.arguments || "{}"); } catch (err) {
            call.status = "error"; call.result = "invalid JSON arguments: " + err.message;
            await put("messages", msg); renderToolCards(msg); return;
        }
        call.status = "running";
        renderToolCards(msg);
        try {
            const res = await api("/ui/api/tools/exec", {
                method: "POST",
                body: { name: call.name, arguments: args, conversation_id: current?.id || "", call_id: call.id || "" },
            });
            call.result = res.content ?? "";
            call.status = res.is_error ? "error" : "ok";
            await appendToolResult(msg, call, call.result, call.status);
        } catch (err) {
            call.status = "error";
            call.result = err.message || String(err);
            await put("messages", msg);
            renderToolCards(msg);
        }
    }

    async function denyTool(msg, idx) {
        const call = msg.toolCalls[idx];
        call.status = "denied";
        await appendToolResult(msg, call, "The user denied this tool call.", "denied");
    }

    async function appendToolResult(msg, call, content, status) {
        call.status = status;
        await put("messages", msg);
        const toolMsg = {
            id: uid("m"), conversationId: current?.id || "", role: "tool",
            toolCallId: call.id || "", name: call.name, content: content || "",
            createdAt: Date.now(),
        };
        await put("messages", toolMsg);
        messages.push(toolMsg);
        renderThread();
        maybeContinue(msg);
    }

    function maybeAutoRun() {
        const last = [...messages].reverse().find((m) => m.role === "assistant");
        if (!last || !(last.toolCalls || []).length) return;
        const s = settings();
        (last.toolCalls || []).forEach((c, i) => {
            const spec = tools.find((t) => t.name === c.name);
            if (c.status !== "pending") return;
            if (spec?.approval === "auto" || (s.autoRun && spec?.approval !== "deny")) runTool(last, i);
        });
    }

    function maybeContinue(msg) {
        const pending = (msg.toolCalls || []).some((c) => ["pending", "running"].includes(c.status));
        if (!pending && settings().autoContinue && !generating) {
            if (toolRounds >= 8) return;
            toolRounds += 1;
            runGeneration();
        }
    }

    // ---------------------------------------------------------------- cleanup
    return () => {
        stopped = true;
        generating?.controller.abort();
        clearTimeout(saveTimer);
        document.removeEventListener("click", closeInspectorOnOutsideClick);
        document.removeEventListener("keydown", closeInspectorOnEscape);
    };
}
