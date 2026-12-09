export function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
}

export function badge(state) {
    const s = String(state || "unknown").toLowerCase();
    let kind = "muted";
    if (["up", "ready", "ok"].includes(s)) kind = "ok";
    else if (["loading", "starting", "restarting", "degraded", "starting"].includes(s)) kind = "warn";
    else if (["down", "failed", "error", "stopping"].includes(s)) kind = "bad";
    return `<span class="badge ${kind}">${esc(s)}</span>`;
}

export function bytesBar(used, total) {
    if (!total) return "";
    const pct = Math.max(0, Math.min(100, (Number(used) / Number(total)) * 100));
    return `<progress max="100" value="${pct.toFixed(1)}"></progress>`;
}
