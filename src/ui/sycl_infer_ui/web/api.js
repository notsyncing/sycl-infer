const TOKEN_KEY = "sycl-ui-token";

export function getToken() {
    return sessionStorage.getItem(TOKEN_KEY) || "";
}

export function setToken(token) {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
}

export class ApiError extends Error {
    constructor(status, message, body) {
        super(message);
        this.name = "ApiError";
        this.status = status;
        this.body = body;
    }
}

export async function api(path, opts = {}) {
    const headers = new Headers(opts.headers || {});
    if (!headers.has("Content-Type") && opts.body !== undefined) {
        headers.set("Content-Type", "application/json");
    }
    const token = getToken();
    if (token) headers.set("Authorization", "Bearer " + token);
    let body = opts.body;
    if (body !== undefined && typeof body !== "string") body = JSON.stringify(body);
    const res = await fetch(path, { ...opts, headers, body });
    if (!res.ok) {
        let parsed = null;
        let msg = res.statusText || `HTTP ${res.status}`;
        try {
            parsed = await res.json();
            msg = parsed?.detail || parsed?.error?.message || msg;
        } catch { /* not JSON */ }
        throw new ApiError(res.status, msg, parsed);
    }
    if (opts.raw) return res;
    const ct = res.headers.get("content-type") || "";
    return ct.includes("json") ? res.json() : res.text();
}

export async function stream(path, body, signal) {
    const headers = new Headers({ "Content-Type": "application/json" });
    const token = getToken();
    if (token) headers.set("Authorization", "Bearer " + token);
    return fetch(path, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal,
    });
}
