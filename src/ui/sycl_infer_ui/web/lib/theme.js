const KEY = "si-ui-theme";

export function getTheme() {
    return localStorage.getItem(KEY) === "dark" ? "dark" : "light";
}

export function applyTheme() {
    document.documentElement.dataset.theme = getTheme();
    window.dispatchEvent(new CustomEvent("themechange", { detail: getTheme() }));
}

export function setTheme(theme) {
    localStorage.setItem(KEY, theme === "dark" ? "dark" : "light");
    applyTheme();
}
