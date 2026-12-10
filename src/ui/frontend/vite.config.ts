import path from "node:path";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

export default defineConfig({
    plugins: [svelte()],
    resolve: {
        alias: {
            $lib: path.resolve("./src/lib"),
        },
    },
    build: {
        outDir: "../sycl_infer_ui/web",
        emptyOutDir: true,
        assetsDir: "assets",
    },
    server: {
        port: 5173,
        proxy: {
            "/ui/api": "http://127.0.0.1:9090",
            "/health": "http://127.0.0.1:9090",
            "/v1": "http://127.0.0.1:9090",
        },
    },
});
