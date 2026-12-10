const TOKEN_KEY = "sycl-ui-token";

export function getToken(): string {
    return sessionStorage.getItem(TOKEN_KEY) || "";
}

export function setToken(token: string): void {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
}

export class ApiError extends Error {
    status: number;
    body: unknown;

    constructor(status: number, message: string, body: unknown) {
        super(message);
        this.name = "ApiError";
        this.status = status;
        this.body = body;
    }
}

export interface ApiOptions extends Omit<RequestInit, "body"> {
    body?: unknown;
    raw?: boolean;
}

export async function api<T = unknown>(path: string, opts: ApiOptions = {}): Promise<T> {
    const headers = new Headers(opts.headers || {});
    if (!headers.has("Content-Type") && opts.body !== undefined) {
        headers.set("Content-Type", "application/json");
    }
    const token = getToken();
    if (token) headers.set("Authorization", "Bearer " + token);
    let body = opts.body;
    if (body !== undefined && typeof body !== "string") body = JSON.stringify(body);
    const res = await fetch(path, { ...opts, headers, body: body as BodyInit | undefined });
    if (!res.ok) {
        let parsed: any = null;
        let msg = res.statusText || `HTTP ${res.status}`;
        try {
            parsed = await res.json();
            msg = parsed?.detail || parsed?.error?.message || msg;
        } catch {
            /* not JSON */
        }
        throw new ApiError(res.status, msg, parsed);
    }
    if (opts.raw) return res as unknown as T;
    const ct = res.headers.get("content-type") || "";
    return (ct.includes("json") ? res.json() : res.text()) as Promise<T>;
}

export async function stream(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
    const headers = new Headers({ "Content-Type": "application/json", "X-UI-Client": "chat" });
    const token = getToken();
    if (token) headers.set("Authorization", "Bearer " + token);
    return fetch(path, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal,
    });
}
