export function startRouter(container, routes) {
    let current = { cleanup: null };
    async function render() {
        const raw = location.hash.replace(/^#/, "") || "/dashboard";
        const [path, queryString] = raw.split("?");
        const query = new URLSearchParams(queryString || "");
        const route = routes.find((r) => r.re.test(path)) || routes[0];
        if (current.cleanup) {
            try { await current.cleanup(); } catch { /* a view must not block navigation */ }
        }
        container.innerHTML = "";
        document.querySelectorAll("[data-nav]").forEach((a) => {
            a.classList.toggle("active", a.dataset.nav === route.nav);
        });
        const cleanup = await route.view(container, { query, path });
        current = { cleanup: typeof cleanup === "function" ? cleanup : null };
    }
    window.addEventListener("hashchange", render);
    render();
}
