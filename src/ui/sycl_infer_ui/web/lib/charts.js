// Tiny SVG chart helpers: no chart library, no canvas, no inline styles.

export function sparkline(values, { width = 120, height = 28, color = "currentColor" } = {}) {
    const vals = values.length ? values.map((v) => Number(v) || 0) : [0];
    const max = Math.max(...vals, 1);
    const step = vals.length > 1 ? width / (vals.length - 1) : width;
    const pts = vals.map((v, i) => `${(i * step).toFixed(2)},${(height - (v / max) * (height - 2) - 1).toFixed(2)}`);
    const d = `M${pts.join(" L")}`;
    return `<svg class="spark" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.5"/></svg>`;
}

export function bars(values, { width = 240, height = 48, color = "currentColor" } = {}) {
    const vals = values.length ? values.map((v) => Number(v) || 0) : [0];
    const max = Math.max(...vals, 1);
    const bw = width / vals.length;
    const rects = vals.map((v, i) => {
        const h = (v / max) * (height - 2);
        return `<rect x="${(i * bw + 0.5).toFixed(2)}" y="${(height - h - 1).toFixed(2)}" width="${Math.max(bw - 1, 1).toFixed(2)}" height="${h.toFixed(2)}" fill="${color}"/>`;
    });
    return `<svg class="bars" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true">${rects.join("")}</svg>`;
}
