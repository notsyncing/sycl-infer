export function fmtInt(n: number | null | undefined): string {
    if (n == null) return "--";
    return Number(n).toLocaleString("en-US");
}

export function fmtTokens(n: number | null | undefined): string {
    if (n == null) return "--";
    n = Number(n);
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " k";
    return String(n);
}

export function fmtBytes(n: number | null | undefined): string {
    if (n == null) return "--";
    n = Number(n);
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return n.toFixed(i === 0 ? 0 : 1) + " " + units[i];
}

export function fmtRate(x: number | null | undefined): string {
    return x == null ? "--" : Number(x).toFixed(1) + " tok/s";
}

export function fmtPct(x: number | null | undefined): string {
    return x == null ? "--" : (Number(x) * 100).toFixed(1) + " %";
}

export function fmtMs(ms: number | null | undefined): string {
    if (ms == null) return "--";
    if (ms < 1000) return Number(ms).toFixed(0) + " ms";
    return (ms / 1000).toFixed(2) + " s";
}

export function fmtDuration(seconds: number | null | undefined): string {
    if (seconds == null) return "--";
    const s = Math.floor(seconds);
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (d) return `${d}d ${h}h`;
    if (h) return `${h}h ${m}m`;
    if (m) return `${m}m ${s % 60}s`;
    return `${s}s`;
}

export function fmtTime(epochSeconds: number | null | undefined): string {
    if (!epochSeconds) return "--";
    return new Date(epochSeconds * 1000).toLocaleTimeString("zh-CN", { hour12: false });
}

export function hitRate(r: { prompt_tokens?: number; cached_tokens?: number } | null | undefined): number | null {
    if (!r || !r.prompt_tokens) return null;
    return (r.cached_tokens || 0) / r.prompt_tokens;
}

export function uid(prefix = "id"): string {
    return prefix + "-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
}
