// Incremental SSE framing. The server frames end with a blank line; both LF
// and CRLF are accepted, and a frame may be split across any number of chunks.

function findFrame(buf: string): { end: number } | null {
    const lf = buf.indexOf("\n\n");
    const crlf = buf.indexOf("\r\n\r\n");
    if (crlf >= 0 && (lf < 0 || crlf <= lf)) return { end: crlf + 4 };
    if (lf >= 0) return { end: lf + 2 };
    return null;
}

export async function* sseFrames(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    try {
        for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            for (;;) {
                const frame = findFrame(buf);
                if (!frame) break;
                const raw = buf.slice(0, frame.end);
                buf = buf.slice(frame.end);
                yield raw;
            }
        }
        buf += decoder.decode();
        if (buf.trim()) yield buf;
    } finally {
        try { reader.releaseLock(); } catch { /* already released */ }
    }
}

export interface ParsedFrame {
    event: string;
    raw: string;
    data: any;
    done?: boolean;
    parseError?: string;
}

export function parseFrame(raw: string): ParsedFrame {
    const lines = raw.split(/\r?\n/);
    const data: string[] = [];
    let event = "";
    for (const line of lines) {
        if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        else if (line.startsWith("event:")) event = line.slice(6).trim();
    }
    if (!data.length) return { event, raw, data: null };
    const payload = data.join("\n");
    if (payload.trim() === "[DONE]") return { event, raw, done: true, data: null };
    try {
        return { event, raw, data: JSON.parse(payload) };
    } catch {
        return { event, raw, data: null, parseError: payload };
    }
}
