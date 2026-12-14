// Shared types for the UI API payloads and the browser-side chat store.

export interface ControlDevice {
    index?: number;
    name?: string;
    used_bytes?: number;
    total_vram_bytes?: number;
}

export interface ControlKv {
    used_bytes?: number;
    cap_bytes?: number;
    used_blocks?: number;
    pool_blocks?: number;
}

export interface ControlPrefixCache {
    vram_bytes?: number;
    ram_records?: number;
    disk_records?: number;
}

export interface SequenceProgress {
    id?: number;
    tag?: string;
    slot?: number;
    prompt_tokens?: number;
    prefill_done?: number;
    generated?: number;
    cached?: number;
    phase?: string;
    age_ms?: number;
}

export interface ControlReport {
    reachable?: boolean;
    error?: string;
    devices?: ControlDevice[];
    kv?: ControlKv;
    prefix_cache?: ControlPrefixCache;
    inflight?: number;
    uptime_s?: number;
    rss_bytes?: number;
    sequences?: SequenceProgress[];
}

export interface Worker {
    id: string;
    advertised_id?: string;
    state: string;
    device_group: string;
    backend?: string;
    http?: string;
    pid?: number | null;
    remote?: boolean;
    restarts?: number;
    last_error?: string;
    control?: ControlReport;
    model?: {
        id?: string;
        n_ctx?: number;
        n_vocab?: number;
        n_layer?: number;
    };
    budget?: {
        vram_mb?: number;
        kv_cap_mb?: number;
        max_slots?: number;
    };
}

export interface UsageSummary {
    requests?: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    cached_tokens?: number;
    cache_hit_rate?: number | null;
    errors?: number;
    error_rate?: number | null;
    avg_prefill_tps?: number | null;
    avg_decode_tps?: number | null;
    avg_ttft_ms?: number | null;
}

export interface UsageSeriesPoint {
    t?: number;
    requests: number;
    prompt_tokens: number;
    completion_tokens: number;
    cached_tokens?: number;
}

export interface UsageResponse {
    window: { seconds: number; summary: UsageSummary };
    lifetime: UsageSummary;
    per_model?: Record<string, UsageSummary>;
    series: UsageSeriesPoint[];
}

export interface Overview {
    router?: {
        reachable?: boolean;
        error?: string;
        device_groups?: Record<string, { committed_mb?: number; declared_device_mb?: number }>;
    };
    workers?: Worker[];
    usage?: { window?: UsageSummary; lifetime?: UsageSummary };
    tools?: {
        counts?: Record<string, number>;
        mcp_servers?: Record<string, string>;
    };
}

export interface RequestRecord {
    id: string;
    t0: number;
    model: string;
    path: string;
    stream?: boolean;
    status: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    cached_tokens?: number;
    ttft_ms?: number | null;
    duration_ms?: number;
    decode_tps?: number | null;
    prefill_tps?: number | null;
    finish_reason?: string;
    source?: string;
    hook_ms?: number;
    error?: string | null;
    client_ip?: string;
    forwarded_for?: string;
}

// One row of /ui/api/inflight: a request the UI is carrying right now, joined
// with the worker's scheduler progress (or a worker sequence from another
// client, marked external).
export interface InFlightRow {
    id: string;
    t0?: number | null;
    elapsed_ms?: number;
    age_ms?: number;
    model: string;
    path: string;
    stream?: boolean;
    source: string;
    client_ip: string;
    forwarded_for: string;
    completion_tokens?: number;
    first_token_ms?: number | null;
    phase: string;
    prompt_tokens?: number;
    prefill_done?: number;
    prefill_pct?: number | null;
    generated?: number;
    cached_tokens?: number;
    worker?: string;
    worker_sequences?: number;
    external?: boolean;
}

export interface ToolSpec {
    name: string;
    source: string;
    server?: string;
    description?: string;
    parameters?: Record<string, unknown>;
    approval?: string;
}

export interface McpServer {
    name: string;
    transport: string;
    status: string;
    tools: number;
    reconnects: number;
    error?: string;
}

export interface HookFileInfo {
    path: string;
    exists: boolean;
    mtime: number | null;
    size: number | null;
}

export interface HookDeclared {
    hooks: string[];
    tools: string[];
}

export interface HookSpec {
    name: string;
    path: string;
    events: string[];
    mode: string;
    order: number;
    match_model: string[];
    match_path: string[];
    timeout_ms: number;
    file: HookFileInfo;
    declared: HookDeclared;
    last_error: string;
    refreshed_at: string | null;
}

export interface HookRefreshResult {
    name: string;
    path: string;
    mode: string;
    ok: boolean;
    declared: HookDeclared;
    error: string;
}

export interface UiConfig {
    version?: string;
    router_url?: string;
    listen?: string;
    models?: string[];
    control_plane?: boolean;
    v1_proxy?: boolean;
    requires_token?: boolean;
    tools?: unknown;
}

// ---------------------------------------------------------------- chat

export interface TextPart { type: "text"; text: string }
export interface ReasoningPart { type: "reasoning"; text: string }
export interface MediaPart {
    type: "image" | "audio" | "video";
    dataUrl: string;
    mime: string;
    name: string;
    size: number;
}
export type Part = TextPart | ReasoningPart | MediaPart;

export type ToolStatus = "pending" | "running" | "ok" | "error" | "denied";

export interface ToolCall {
    id: string;
    name: string;
    arguments: string;
    status: ToolStatus;
    result?: string;
}

export interface HookDiff {
    name: string;
    ms?: number;
    diff?: string;
    error?: string;
}

export interface ChatParams {
    temperature?: number;
    top_p?: number;
    top_k?: number;
    max_tokens?: number;
    seed?: number;
    thinking?: boolean;
}

export interface ChatMessage {
    id: string;
    conversationId: string;
    role: "user" | "assistant" | "tool";
    parts?: Part[];
    toolCalls?: ToolCall[];
    content?: string;
    toolCallId?: string;
    name?: string;
    usage?: {
        prompt_tokens?: number;
        completion_tokens?: number;
        prompt_tokens_details?: { cached_tokens?: number };
        prompt_cache_hit_tokens?: number;
    } | null;
    timings?: {
        ttft_ms?: number;
        prefill_tps?: number;
        decode_tps?: number;
        reasoning_ms?: number;
    };
    finishReason?: string;
    model?: string;
    streaming?: boolean;
    error?: string;
    hook?: string;
    hookDiffs?: HookDiff[];
    createdAt: number;
}

export interface Conversation {
    id: string;
    title: string;
    createdAt: number;
    updatedAt: number;
    pinned: boolean;
    model: string;
    systemPrompt: string;
    params: ChatParams;
    toolNames: string[];
}

export interface UiSettings {
    autoRun?: boolean;
    autoContinue?: boolean;
    imageKeep?: number;
}
