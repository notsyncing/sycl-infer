import { api, stream } from "$lib/api";
import { del, getAll, getAllByIndex, put } from "$lib/db";
import { parseFrame, sseFrames } from "$lib/sse";
import { uid } from "$lib/stats";
import type {
    ChatMessage,
    ChatParams,
    Conversation,
    HookDiff,
    MediaPart,
    Part,
    ToolCall,
    ToolSpec,
    ToolStatus,
    UiSettings,
    Worker,
} from "$lib/types";

function settings(): UiSettings {
    try {
        return {
            autoRun: false,
            autoContinue: true,
            imageKeep: 4,
            ...JSON.parse(localStorage.getItem("si-ui-settings") || "{}"),
        };
    } catch {
        return { autoRun: false, autoContinue: true, imageKeep: 4 };
    }
}

function sortConversations(a: Conversation, b: Conversation): number {
    return (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || b.updatedAt - a.updatedAt;
}

function kindOf(mime: string): MediaPart["type"] | null {
    if (mime.startsWith("image/")) return "image";
    if (mime.startsWith("audio/")) return "audio";
    if (mime.startsWith("video/")) return "video";
    return null;
}

function audioFormat(mime: string): string {
    const sub = (mime || "").split("/")[1]?.split(";")[0] || "wav";
    const map: Record<string, string> = { mpeg: "mp3", "x-m4a": "m4a", mp4: "m4a", "x-wav": "wav", wave: "wav" };
    return map[sub] || sub;
}

function dataUrlBase64(dataUrl: string): string {
    const i = dataUrl.indexOf(",");
    return dataUrl.slice(i + 1);
}

// Non-streamed replies carry the per-hook diffs in a header (base64url JSON).
function decodeHookDiffs(header: string | null): HookDiff[] {
    if (!header) return [];
    try {
        const b64 = header.replace(/-/g, "+").replace(/_/g, "/");
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const parsed = JSON.parse(new TextDecoder().decode(bytes));
        return Array.isArray(parsed) ? parsed : [];
    } catch {
        return [];
    }
}

const MAX_FILE = 20 * 1024 * 1024;
const MAX_TOTAL = 48 * 1024 * 1024;

export class ChatStore {
    models = $state<Worker[]>([]);
    tools = $state<ToolSpec[]>([]);
    conversations = $state<Conversation[]>([]);
    messages = $state<ChatMessage[]>([]);
    current = $state<Conversation | null>(null);
    generating = $state<{ controller: AbortController; assistantId: string } | null>(null);
    search = $state("");
    inspectorOpen = $state(false);
    inspectorTab = $state<"params" | "tools">("params");
    ready = $state(false);
    modelsError = $state("");
    saveError = $state("");
    // The composer's controls are usable before the first conversation
    // exists; their values seed that conversation instead of being dropped.
    defaults = $state<ChatParams>({ temperature: 0.7, top_p: 0.8, max_tokens: 2048, thinking: true });
    pendingModel = $state("");

    private saveTimer: ReturnType<typeof setTimeout> | undefined;
    private sending = false;
    private genPromise: Promise<void> | null = null;
    private toolRounds = 0;
    private disposed = false;

    filtered = $derived(
        this.conversations.filter(
            (c) => !this.search || (c.title || "").toLowerCase().includes(this.search.toLowerCase())
        )
    );

    lastUsage = $derived.by(() => {
        for (let i = this.messages.length - 1; i >= 0; i--) {
            const m = this.messages[i];
            if (m.usage) return { prompt: m.usage.prompt_tokens || 0, completion: m.usage.completion_tokens || 0 };
        }
        return null;
    });

    modelInfo = $derived(this.models.find((m) => m.id === this.model));

    get model(): string {
        return this.current?.model || this.pendingModel;
    }

    get params(): ChatParams {
        return this.current?.params || this.defaults;
    }

    get thinking(): boolean {
        return this.params.thinking !== false;
    }

    status = $derived(this.generating ? "streaming" : "ready");

    async init(wantedModel = ""): Promise<void> {
        try {
            this.models = await api<Worker[]>("/ui/api/models");
            this.modelsError = "";
        } catch (err) {
            this.modelsError = err instanceof Error ? err.message : String(err);
        }
        try {
            this.tools = await api<ToolSpec[]>("/ui/api/tools");
        } catch {
            this.tools = [];
        }
        const conversations = await getAll<Conversation>("conversations");
        this.conversations = conversations.sort(sortConversations);
        if (wantedModel) {
            const existing = this.conversations.find((c) => c.model === wantedModel);
            if (existing) await this.selectConversation(existing.id);
            else await this.newConversation(wantedModel);
        } else if (this.conversations[0]) {
            await this.selectConversation(this.conversations[0].id);
        }
        this.ready = true;
    }

    // ---------------------------------------------------------------- persistence

    private async saveConversation(conv: Conversation): Promise<void> {
        try {
            await put("conversations", $state.snapshot(conv));
        } catch (err) {
            this.saveError = err instanceof Error ? err.message : String(err);
        }
    }

    private async saveMessage(msg: ChatMessage): Promise<void> {
        try {
            await put("messages", $state.snapshot(msg));
        } catch (err) {
            this.saveError = err instanceof Error ? err.message : String(err);
        }
    }

    scheduleConversationSave(): void {
        if (!this.current) return;
        this.current.updatedAt = Date.now();
        const conv = this.current;
        clearTimeout(this.saveTimer);
        this.saveTimer = setTimeout(() => void this.saveConversation(conv), 250);
    }

    // ---------------------------------------------------------------- conversations

    async newConversation(modelOverride = ""): Promise<void> {
        if (this.generating) {
            this.stop();
            await this.genPromise;
        }
        const model =
            modelOverride ||
            this.pendingModel ||
            this.current?.model ||
            this.models.find((m) => m.state === "up")?.id ||
            this.models[0]?.id ||
            "";
        const conv: Conversation = {
            id: uid("c"),
            title: "",
            createdAt: Date.now(),
            updatedAt: Date.now(),
            pinned: false,
            model,
            systemPrompt: "",
            params: { ...this.defaults },
            toolNames: [],
        };
        await this.saveConversation(conv);
        this.conversations = [conv, ...this.conversations];
        this.messages = [];
        this.current = this.conversations[0];
    }

    async selectConversation(id: string): Promise<void> {
        if (this.generating) {
            this.stop();
            await this.genPromise;
        }
        const conv = this.conversations.find((c) => c.id === id);
        if (!conv) return;
        this.current = conv;
        const messages = await getAllByIndex<ChatMessage>("messages", "conversationId", id);
        this.messages = messages.sort((a, b) => a.createdAt - b.createdAt);
    }

    async deleteConversation(id: string): Promise<void> {
        const conv = this.conversations.find((c) => c.id === id);
        if (!conv) return;
        if (!confirm(`删除会话「${conv.title || "新会话"}」？`)) return;
        if (this.generating && this.current?.id === id) {
            this.stop();
            await this.genPromise;
        }
        for (const m of await getAllByIndex<ChatMessage>("messages", "conversationId", id)) {
            await del("messages", m.id);
        }
        await del("conversations", id);
        this.conversations = this.conversations.filter((c) => c.id !== id);
        if (this.current?.id === id) {
            this.current = null;
            this.messages = [];
        }
    }

    async renameConversation(id: string): Promise<void> {
        const conv = this.conversations.find((c) => c.id === id);
        if (!conv) return;
        const title = prompt("会话名称", conv.title || "");
        if (title == null) return;
        conv.title = title.trim() || conv.title;
        conv.updatedAt = Date.now();
        await this.saveConversation(conv);
    }

    async togglePin(id: string): Promise<void> {
        const conv = this.conversations.find((c) => c.id === id);
        if (!conv) return;
        conv.pinned = !conv.pinned;
        await this.saveConversation(conv);
        this.conversations = [...this.conversations].sort(sortConversations);
    }

    async setModel(model: string): Promise<void> {
        if (!this.current) {
            this.pendingModel = model;
            return;
        }
        this.current.model = model;
        await this.saveConversation(this.current);
    }

    updateParams(patch: Partial<ChatParams>): void {
        if (!this.current) {
            this.defaults = { ...this.defaults, ...patch };
            return;
        }
        this.current.params = { ...this.current.params, ...patch };
        this.scheduleConversationSave();
    }

    toggleToolName(name: string, on: boolean): void {
        if (!this.current) return;
        const set = new Set(this.current.toolNames);
        if (on) set.add(name);
        else set.delete(name);
        this.current.toolNames = [...set];
        this.scheduleConversationSave();
    }

    // ---------------------------------------------------------------- sending

    async send(text: string, files: { url: string; mediaType: string; filename?: string; size?: number }[]): Promise<void> {
        // `generating` is only set after the first IndexedDB writes below, so
        // a fast second Enter needs its own synchronous guard.
        if (this.sending || this.generating) return;
        this.sending = true;
        try {
            await this._send(text, files);
        } finally {
            this.sending = false;
        }
    }

    private async _send(text: string, files: { url: string; mediaType: string; filename?: string; size?: number }[]): Promise<void> {
        if (!this.current) await this.newConversation();
        if (!this.current || this.generating) return;

        const parts: Part[] = [];
        if (text.trim()) parts.push({ type: "text", text: text.trim() });
        let total = 0;
        for (const f of files) {
            const kind = kindOf(f.mediaType);
            if (!kind) continue;
            total += f.size || 0;
            if ((f.size || 0) > MAX_FILE) {
                this.saveError = "单个附件不能超过 20 MiB";
                return;
            }
            parts.push({ type: kind, dataUrl: f.url, mime: f.mediaType, name: f.filename || kind, size: f.size || 0 });
        }
        if (total > MAX_TOTAL) {
            this.saveError = "单次请求的附件总量不能超过 48 MiB";
            return;
        }
        if (!parts.length) return;

        this.toolRounds = 0;
        const userMsg: ChatMessage = {
            id: uid("m"),
            conversationId: this.current.id,
            role: "user",
            parts,
            createdAt: Date.now(),
        };
        await this.saveMessage(userMsg);
        this.messages.push(userMsg);
        if (!this.current.title) {
            const firstText = parts.find((p) => p.type === "text") as { text: string } | undefined;
            const firstName = parts.find((p) => p.type !== "text") as MediaPart | undefined;
            this.current.title = (firstText?.text || firstName?.name || "多模态消息").slice(0, 48);
        }
        this.current.updatedAt = Date.now();
        await this.saveConversation(this.current);
        await this.runGeneration();
    }

    private buildToolSpecs() {
        const names = new Set(this.current?.toolNames || []);
        return this.tools
            .filter((t) => names.has(t.name))
            .map((t) => ({
                type: "function",
                function: {
                    name: t.name,
                    description: t.description || "",
                    parameters: t.parameters || { type: "object", properties: {} },
                },
            }));
    }

    private buildMessages() {
        const out: Record<string, unknown>[] = [];
        if (this.current?.systemPrompt) out.push({ role: "system", content: this.current.systemPrompt });
        let imagesLeft = Math.max(0, Number(settings().imageKeep ?? 4));
        const keep = new Set<Part>();
        for (const m of [...this.messages].reverse()) {
            for (const p of [...(m.parts || [])].reverse()) {
                if (p.type === "image" && imagesLeft > 0) {
                    keep.add(p);
                    imagesLeft--;
                }
            }
        }
        for (const m of this.messages) {
            if (m.role === "user") {
                const parts: Record<string, unknown>[] = [];
                let hasMedia = false;
                for (const p of m.parts || []) {
                    if (p.type === "text") parts.push({ type: "text", text: p.text });
                    else if (p.type === "image") {
                        if (!keep.has(p)) {
                            parts.push({ type: "text", text: "[image omitted to save context]" });
                            continue;
                        }
                        hasMedia = true;
                        parts.push({ type: "image_url", image_url: { url: p.dataUrl } });
                    } else if (p.type === "video") {
                        hasMedia = true;
                        parts.push({ type: "video_url", video_url: { url: p.dataUrl } });
                    } else if (p.type === "audio") {
                        hasMedia = true;
                        parts.push({
                            type: "input_audio",
                            input_audio: { data: dataUrlBase64(p.dataUrl), format: audioFormat(p.mime) },
                        });
                    }
                }
                out.push({
                    role: "user",
                    content: hasMedia ? parts : parts.map((x) => x.text).join(""),
                });
            } else if (m.role === "assistant") {
                const text = (m.parts || []).filter((p) => p.type === "text").map((p) => (p as { text: string }).text).join("");
                const msg: Record<string, unknown> = { role: "assistant", content: text || null };
                const calls = (m.toolCalls || []).filter((c) => c.id);
                if (calls.length) {
                    msg.tool_calls = calls.map((c) => ({
                        id: c.id,
                        type: "function",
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

    async runGeneration(): Promise<void> {
        if (!this.current || this.generating) return;
        const conv = this.current;
        // Snapshot the history first: the streaming placeholder pushed below
        // must not become part of its own request.
        const requestMessages = this.buildMessages();
        const assistant: ChatMessage = {
            id: uid("m"),
            conversationId: conv.id,
            role: "assistant",
            parts: [
                { type: "reasoning", text: "" },
                { type: "text", text: "" },
            ],
            toolCalls: [],
            usage: null,
            timings: {},
            finishReason: "",
            createdAt: Date.now(),
            model: conv.model,
            streaming: true,
        };
        this.messages.push(assistant);
        const live = this.messages[this.messages.length - 1];

        const controller = new AbortController();
        this.generating = { controller, assistantId: live.id };

        let text = "";
        let reasoning = "";
        let firstToken: number | null = null;
        let lastToken: number | null = null;
        let textEvents = 0;
        let reasonStart: number | null = null;
        let reasonEnd: number | null = null;
        const started = performance.now();
        let raf = 0;
        const flush = () => {
            raf = 0;
            const parts = live.parts;
            if (!parts) return;
            if (parts[0]?.type === "reasoning") parts[0].text = reasoning;
            if (parts[1]?.type === "text") parts[1].text = text;
        };
        const schedule = () => {
            if (!raf) raf = requestAnimationFrame(flush);
        };

        const promise = (async () => {
            try {
                const params: Record<string, unknown> = { ...conv.params };
                const thinking = params.thinking;
                delete params.thinking;
                const body: Record<string, unknown> = {
                    model: conv.model,
                    messages: requestMessages,
                    stream: true,
                    stream_options: { include_usage: true },
                    ...params,
                };
                if (thinking !== undefined) body.enable_thinking = thinking !== false;
                const toolSpecs = this.buildToolSpecs();
                if (toolSpecs.length) body.tools = toolSpecs;

                const res = await stream("/ui/api/chat/completions", body, controller.signal);
                const hookHeader = res.headers.get("X-UI-Hooks");
                if (hookHeader) live.hook = hookHeader;
                if (!res.ok) {
                    let msg = `HTTP ${res.status}`;
                    try {
                        const j = await res.json();
                        msg = j.detail || j.error?.message || msg;
                    } catch {
                        /* ignore */
                    }
                    throw new Error(msg);
                }
                if (!res.body) throw new Error("empty response body");
                const headerDiffs = decodeHookDiffs(res.headers.get("X-UI-Hook-Diffs"));
                if (headerDiffs.length) live.hookDiffs = headerDiffs;

                for await (const raw of sseFrames(res.body)) {
                    const frame = parseFrame(raw);
                    if (frame.done) break;
                    if (frame.event === "ui-hooks" && Array.isArray(frame.data?.hooks)) {
                        live.hookDiffs = frame.data.hooks;
                        continue;
                    }
                    if (frame.data?.error) throw new Error(frame.data.error.message || String(frame.data.error));
                    if (frame.data?.usage) live.usage = frame.data.usage;
                    const choices = frame.data?.choices;
                    if (!Array.isArray(choices)) continue;
                    for (const c of choices) {
                        const d = c.delta || {};
                        if (d.reasoning_content) {
                            if (reasonStart == null) reasonStart = performance.now();
                            reasonEnd = performance.now();
                            reasoning += d.reasoning_content;
                        }
                        if (d.content) text += d.content;
                        if (d.reasoning_content || d.content) textEvents += 1;
                        if (d.reasoning_content || d.content || d.tool_calls) {
                            if (firstToken == null) firstToken = performance.now();
                            lastToken = performance.now();
                        }
                        for (const tc of d.tool_calls || []) {
                            const idx = tc.index ?? 0;
                            live.toolCalls ||= [];
                            const call: ToolCall = (live.toolCalls[idx] ||= {
                                id: "",
                                name: "",
                                arguments: "",
                                status: "pending",
                            });
                            if (tc.id) call.id = tc.id;
                            if (tc.function?.name) call.name += tc.function.name;
                            if (tc.function?.arguments) call.arguments += tc.function.arguments;
                        }
                        if (c.finish_reason) live.finishReason = c.finish_reason;
                    }
                    schedule();
                }
            } catch (err) {
                if (err instanceof DOMException && err.name === "AbortError") live.finishReason = "stopped";
                else {
                    live.error = err instanceof Error ? err.message : String(err);
                    live.finishReason = "error";
                }
            } finally {
                if (raf) cancelAnimationFrame(raf);
                flush();
                live.streaming = false;
                if (!live.error && !text && !reasoning && !(live.toolCalls || []).length
                    && live.finishReason !== "stopped") {
                    live.error = `模型没有返回内容（finish: ${live.finishReason || "?"}）`;
                }
                (live.toolCalls || []).forEach((c, i) => {
                    if (!c.id) c.id = `call_${live.id}_${i}`;
                });
                const timings = this.computeTimings(started, firstToken, lastToken, live.usage, textEvents);
                timings.reasoning_ms = reasonStart != null && reasonEnd != null ? reasonEnd - reasonStart : 0;
                live.timings = timings;
                await this.saveMessage(live);
                conv.updatedAt = Date.now();
                await this.saveConversation(conv);
                this.generating = null;
                this.genPromise = null;
                this.maybeAutoRun();
            }
        })();
        this.genPromise = promise;
        await promise;
    }

    private computeTimings(
        started: number,
        firstToken: number | null,
        lastToken: number | null,
        usage: ChatMessage["usage"],
        textEvents: number
    ): NonNullable<ChatMessage["timings"]> {
        const t: NonNullable<ChatMessage["timings"]> = {};
        if (firstToken != null) t.ttft_ms = firstToken - started;
        if (firstToken != null && lastToken != null && (usage?.completion_tokens || 0) >= 2 && textEvents >= 2) {
            const secs = (lastToken - firstToken) / 1000;
            // A tool-call-only answer has all of its "tokens" in one frame; the
            // span is then ~0 and the rate would be meaningless (millions tok/s).
            if (secs >= 0.02) t.decode_tps = ((usage?.completion_tokens || 0) - 1) / secs;
        }
        if (firstToken != null && usage?.prompt_tokens) {
            t.prefill_tps = usage.prompt_tokens / Math.max((firstToken - started) / 1000, 1e-6);
        }
        t.reasoning_ms = 0;
        return t;
    }

    stop(): void {
        this.generating?.controller.abort();
    }

    // ---------------------------------------------------------------- tools

    async runTool(messageId: string, idx: number, editedArgs?: string): Promise<void> {
        const msg = this.messages.find((m) => m.id === messageId);
        const call = msg?.toolCalls?.[idx];
        if (!msg || !call) return;
        if (editedArgs !== undefined) call.arguments = editedArgs;
        let args: Record<string, unknown>;
        try {
            args = JSON.parse(call.arguments || "{}");
        } catch (err) {
            call.status = "error";
            call.result = "invalid JSON arguments: " + (err instanceof Error ? err.message : String(err));
            await this.saveMessage(msg);
            return;
        }
        call.status = "running";
        try {
            const res = await api<{ content?: string; is_error?: boolean }>("/ui/api/tools/exec", {
                method: "POST",
                body: {
                    name: call.name,
                    arguments: args,
                    conversation_id: this.current?.id || "",
                    call_id: call.id || "",
                },
            });
            call.result = res.content ?? "";
            call.status = res.is_error ? "error" : "ok";
            await this.appendToolResult(msg, call, call.result, call.status);
        } catch (err) {
            call.status = "error";
            call.result = err instanceof Error ? err.message : String(err);
            await this.saveMessage(msg);
        }
    }

    async denyTool(messageId: string, idx: number): Promise<void> {
        const msg = this.messages.find((m) => m.id === messageId);
        const call = msg?.toolCalls?.[idx];
        if (!msg || !call) return;
        call.status = "denied";
        await this.appendToolResult(msg, call, "The user denied this tool call.", "denied");
    }

    async manualToolResult(messageId: string, idx: number, content: string): Promise<void> {
        const msg = this.messages.find((m) => m.id === messageId);
        const call = msg?.toolCalls?.[idx];
        if (!msg || !call) return;
        await this.appendToolResult(msg, call, content || "(no result)", "ok");
    }

    private async appendToolResult(msg: ChatMessage, call: ToolCall, content: string, status: ToolStatus): Promise<void> {
        call.status = status;
        await this.saveMessage(msg);
        const toolMsg: ChatMessage = {
            id: uid("m"),
            conversationId: this.current?.id || "",
            role: "tool",
            toolCallId: call.id || "",
            name: call.name,
            content: content || "",
            createdAt: Date.now(),
        };
        await put("messages", $state.snapshot(toolMsg));
        this.messages.push(toolMsg);
        this.maybeContinue(msg);
    }

    private maybeAutoRun(): void {
        const last = [...this.messages].reverse().find((m) => m.role === "assistant");
        if (!last || !(last.toolCalls || []).length) return;
        const s = settings();
        (last.toolCalls || []).forEach((c, i) => {
            const spec = this.tools.find((t) => t.name === c.name);
            if (c.status !== "pending") return;
            if (spec?.approval === "auto" || (s.autoRun && spec?.approval !== "deny")) {
                void this.runTool(last.id, i);
            }
        });
    }

    private maybeContinue(msg: ChatMessage): void {
        const pending = (msg.toolCalls || []).some((c) => ["pending", "running"].includes(c.status));
        if (!pending && settings().autoContinue && !this.generating) {
            if (this.toolRounds >= 8) return;
            this.toolRounds += 1;
            void this.runGeneration();
        }
    }

    toolSpecFor(name: string): ToolSpec | undefined {
        return this.tools.find((t) => t.name === name);
    }

    dispose(): void {
        this.disposed = true;
        this.stop();
        clearTimeout(this.saveTimer);
    }

    get isDisposed(): boolean {
        return this.disposed;
    }
}
