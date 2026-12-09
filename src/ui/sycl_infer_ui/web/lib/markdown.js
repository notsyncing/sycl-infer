import { DOMPurify, marked } from "../vendor.mjs";

let hooked = false;
function setup() {
    if (hooked) return;
    hooked = true;
    DOMPurify.addHook("afterSanitizeAttributes", (node) => {
        if (node.tagName === "A") {
            node.setAttribute("target", "_blank");
            node.setAttribute("rel", "noopener noreferrer");
        }
    });
}

export function renderMarkdown(text) {
    setup();
    const html = marked.parse(text || "", { gfm: true, breaks: true, async: false });
    return DOMPurify.sanitize(html, {
        USE_PROFILES: { html: true },
        FORBID_TAGS: ["img", "video", "audio", "iframe", "form", "input", "button", "style"],
        FORBID_ATTR: ["style"],
    });
}

export function escapeText(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}
