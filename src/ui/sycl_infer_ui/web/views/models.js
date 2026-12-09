import { api } from "../api.js";
import { badge, bytesBar, esc } from "../lib/dom.js";
import { fmtBytes, fmtDuration, fmtInt } from "../lib/stats.js";

export async function mountModels(el) {
    let stopped = false;
    let timer = null;
    let loading = false;

    el.innerHTML = `<section class="page">
      <div class="page-head"><div><h1>模型与 Worker</h1>
        <p class="muted">生命周期由 router 管理；这里只读。</p></div>
        <button id="models-refresh" class="btn">刷新</button></div>
      <div id="models-banner"></div>
      <div id="models-list" class="model-grid"></div>
      <div class="grid2">
        <div class="panel"><h2>工具</h2><div id="tools-list"></div></div>
        <div class="panel"><h2>MCP Servers</h2><div id="mcp-list"></div></div>
      </div>
      <div class="panel"><h2>Hooks</h2><div id="hooks-list"></div></div>
    </section>`;

    el.querySelector("#models-refresh").addEventListener("click", () => load());

    async function load() {
        if (loading || stopped) return;
        loading = true;
        try {
            const [models, tools, mcp, hooks, cfg] = await Promise.all([
                api("/ui/api/models"),
                api("/ui/api/tools"),
                api("/ui/api/mcp").catch(() => ({ servers: [], tools: [] })),
                api("/ui/api/hooks").catch(() => []),
                api("/ui/api/config").catch(() => ({})),
            ]);
            if (!stopped) render(models, tools, mcp, hooks, cfg);
        } catch (err) {
            if (!stopped) {
                el.querySelector("#models-banner").innerHTML =
                    `<div class="banner bad">加载失败：${esc(err.message)}</div>`;
            }
        } finally {
            loading = false;
        }
    }

    function render(models, tools, mcp, hooks, cfg) {
        el.querySelector("#models-banner").innerHTML = models.length
            ? ""
            : `<div class="banner warn">router 没有返回模型。检查 router 是否运行、地址是否为 ${esc(cfg.router_url || "配置的地址")}。</div>`;

        el.querySelector("#models-list").innerHTML = models.map((w) => {
            const ctl = w.control || {};
            const devices = ctl.devices || [];
            const used = devices.reduce((a, d) => a + Number(d.used_bytes || 0), 0);
            const total = devices.reduce((a, d) => a + Number(d.total_vram_bytes || 0), 0);
            const kv = ctl.kv || {};
            const pc = ctl.prefix_cache || {};
            const model = w.model || {};
            return `<article class="model-card">
              <header class="row spread">
                <div><h3>${esc(w.id)}</h3><div class="muted small">${esc(w.http || "无 HTTP 地址")} · pid ${esc(w.pid ?? "--")}${w.remote ? " · remote" : ""}</div></div>
                ${badge(w.state)}
              </header>
              <dl class="kv">
                <dt>worker 内部 id</dt><dd>${esc(w.advertised_id || model.id || "--")}</dd>
                <dt>backend / 设备组</dt><dd>${esc(w.backend)} / ${esc(w.device_group)}</dd>
                <dt>上下文</dt><dd>${fmtInt(model.n_ctx)} · vocab ${fmtInt(model.n_vocab)} · layers ${fmtInt(model.n_layer)}</dd>
                <dt>显存</dt><dd>${total ? `${fmtBytes(used)} / ${fmtBytes(total)} ${bytesBar(used, total)}` : "--"}<div class="muted small">预算 ${fmtInt(w.budget?.vram_mb)} MiB · KV 上限 ${fmtInt(w.budget?.kv_cap_mb)} MiB · slots ${fmtInt(w.budget?.max_slots)}</div></dd>
                <dt>KV</dt><dd>${kv.cap_bytes ? `${fmtBytes(kv.used_bytes)} / ${fmtBytes(kv.cap_bytes)} ${bytesBar(kv.used_bytes, kv.cap_bytes)}<div class="muted small">${fmtInt(kv.used_blocks)} / ${fmtInt(kv.pool_blocks)} blocks</div>` : "--"}</dd>
                <dt>前缀缓存</dt><dd>${ctl.reachable ? `${fmtBytes(pc.vram_bytes)} VRAM · ${fmtInt(pc.ram_records)} RAM · ${fmtInt(pc.disk_records)} disk` : `<span class="muted">控制面不可用${ctl.error ? "：" + esc(ctl.error) : ""}</span>`}</dd>
                <dt>运行</dt><dd>${ctl.reachable ? `uptime ${fmtDuration(ctl.uptime_s)} · inflight ${fmtInt(ctl.inflight)} · RSS ${fmtBytes(ctl.rss_bytes)}` : "--"}</dd>
                <dt>重启 / 最后错误</dt><dd>${fmtInt(w.restarts)} ${w.last_error ? `<div class="err small">${esc(w.last_error)}</div>` : ""}</dd>
              </dl>
              <footer class="row">
                <a class="btn" href="#/chat?model=${encodeURIComponent(w.id)}">在聊天中使用</a>
              </footer>
            </article>`;
        }).join("");

        const bySource = {};
        for (const t of tools) (bySource[t.source] ||= []).push(t);
        el.querySelector("#tools-list").innerHTML = Object.keys(bySource).length
            ? Object.entries(bySource).map(([src, list]) => `<div class="tool-group">
                <h3>${esc(src)} <span class="muted">(${list.length})</span></h3>
                ${list.map((t) => `<div class="tool-row"><div><b>${esc(t.name)}</b>${t.server ? ` <span class="chip">${esc(t.server)}</span>` : ""}
                  <div class="muted small">${esc(t.description || "")}</div></div>${badge(t.approval)}</div>`).join("")}
              </div>`).join("")
            : `<p class="muted">没有可用工具。</p>`;

        el.querySelector("#mcp-list").innerHTML = (mcp.servers || []).length
            ? `<table><thead><tr><th>Server</th><th>Transport</th><th>状态</th><th>工具</th><th>重连</th><th>错误</th></tr></thead><tbody>
              ${mcp.servers.map((s) => `<tr><td><b>${esc(s.name)}</b></td><td>${esc(s.transport)}</td>
                <td>${badge(s.status)}</td><td>${fmtInt(s.tools)}</td><td>${fmtInt(s.reconnects)}</td>
                <td class="err">${esc(s.error || "")}</td></tr>`).join("")}</tbody></table>`
            : `<p class="muted">没有配置 MCP server。</p>`;

        el.querySelector("#hooks-list").innerHTML = hooks.length
            ? `<table><thead><tr><th>名称</th><th>事件</th><th>模式</th><th>顺序</th><th>匹配</th></tr></thead><tbody>
              ${hooks.map((h) => `<tr><td><b>${esc(h.name)}</b></td><td>${esc((h.events || []).join(", "))}</td>
                <td>${esc(h.mode)}</td><td>${fmtInt(h.order)}</td>
                <td>${esc([...(h.match_model || []), ...(h.match_path || [])].join(", ") || "全部 completion 请求")}</td></tr>`).join("")}</tbody></table>`
            : `<p class="muted">没有配置 hook。</p>`;
    }

    await load();
    timer = setInterval(() => {
        if (document.visibilityState === "visible") load();
    }, 3000);

    return () => {
        stopped = true;
        clearInterval(timer);
    };
}
