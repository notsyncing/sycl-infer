export interface Route {
    path: string;
    query: URLSearchParams;
}

function parse(): Route {
    const raw = location.hash.replace(/^#/, "") || "/dashboard";
    const [path, queryString] = raw.split("?");
    return { path: path || "/dashboard", query: new URLSearchParams(queryString || "") };
}

class Router {
    route = $state<Route>(parse());

    start(): () => void {
        const update = () => {
            this.route = parse();
        };
        window.addEventListener("hashchange", update);
        update();
        return () => window.removeEventListener("hashchange", update);
    }

    navigate(path: string, query?: Record<string, string>): void {
        const qs = query ? "?" + new URLSearchParams(query).toString() : "";
        location.hash = "#" + path + qs;
    }
}

export const router = new Router();
