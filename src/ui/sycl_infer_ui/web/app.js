import { api, ApiError, getToken, setToken } from "./api.js";
import { startRouter } from "./router.js";
import { applyTheme, getTheme, setTheme } from "./lib/theme.js";
import { mountDashboard } from "./views/dashboard.js";
import { mountModels } from "./views/models.js";
import { mountChat } from "./views/chat.js";
import { mountSettings } from "./views/settings.js";

const view = document.getElementById("view");

applyTheme();
const themeBtn = document.getElementById("theme-toggle");
function updateThemeButton() {
    themeBtn.textContent = getTheme() === "dark" ? "浅色" : "深色";
}
themeBtn.addEventListener("click", () => setTheme(getTheme() === "dark" ? "light" : "dark"));
window.addEventListener("themechange", updateThemeButton);
updateThemeButton();

const routes = [
    { re: /^\/dashboard$/, view: mountDashboard, nav: "dashboard" },
    { re: /^\/models$/, view: mountModels, nav: "models" },
    { re: /^\/chat$/, view: mountChat, nav: "chat" },
    { re: /^\/settings$/, view: mountSettings, nav: "settings" },
];

startRouter(view, routes);

const chip = document.getElementById("router-chip");
async function pollHealth() {
    try {
        const h = await api("/health");
        chip.textContent = h.router_reachable ? "router: up" : "router: unreachable";
        chip.className = "chip " + (h.router_reachable ? "ok" : "bad");
    } catch {
        chip.textContent = "router: ?";
        chip.className = "chip bad";
    }
}
pollHealth();
setInterval(pollHealth, 3000);

export function toast(message, kind = "") {
    const el = document.getElementById("toast");
    el.textContent = message;
    el.className = "toast " + kind;
    el.hidden = false;
    clearTimeout(el._t);
    el._t = setTimeout(() => { el.hidden = true; }, 4000);
}

export { api, ApiError, getToken, setToken };
