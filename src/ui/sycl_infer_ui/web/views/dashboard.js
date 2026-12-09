import { api } from "../api.js";
import { badge, bytesBar, esc } from "../lib/dom.js";
import { sparkline } from "../lib/charts.js";
import { fmtBytes, fmtDuration, fmtInt, fmtMs, fmtPct, fmtRate, fmtTime, fmtTokens } from "../lib/stats.js";

const WINDOWS = [
    [60, "1 分钟"], [300, "5 分钟"], [900, "15 分钟"], [3600, "1 小时"], [86400, "24 小时"],
];

function card(label, value, sub = "", extra = "") {
    return `<div class="card">
      <div class="card-label">${esc(label)}</div>
      <div class="card-value">${value}</div>
      <div class="card-sub">${sub}</div>
      ${extra}
    </div>`;
}

export async function mountDashboard(el) {
    let windowS = 300;
    let stopped = false;
    let loading = false;
    let timer = null;

    el.innerHTML = `<section class="page">
      <div class="page-head">
        <div><h1>服务概况</h1><p class="muted">router / worker 状态来自控制面与 router HTTP；token 账本统计范围为<b>经 UI 的请求</b>。</p></div>
        <div class="row">
          <label class="muted">时间窗
            <select id="dash-window">${WINDOWS.map(([v, t]) => `<option value="${v}" ${v === windowS ? "selected" : ""}>${t}</option>`).join("")}</select>
          </label>
          <button id="dash-refresh" class="btn">刷新</button>
        </div>
      </div>
      <div id="dash-banner"></div>
      <div id="dash-cards" class="cards"></div>
      <div class="grid2">
        <div class="panel"><h2>吞吐（窗口内）</h2><div id="dash-throughput" class="chart-row"></div></div>
        <div class="panel"><h2>设备组预算</h2><div id="dash-groups"></div></div>
      </div>
      <div class="panel"><h2>Workers</h2><div id="dash-workers" class="table-wrap"></div></div>
      <div class="panel"><h2>最近请求</h2><div id="dash-requests" class="table-wrap"></div></div>
      <div class="panel"><h2>工具 / MCP</h2><div id="dash-tools" class="chips"></div></div>
    </section>`;

    el.querySelector("#dash-window").addEventListener("change", (e) => {
        windowS = Number(e.target.value);
        load();
    });
    el.querySelector("#dash-refresh").addEventListener("click", () => load());

    async function load() {
        if (loading || stopped) return;
        loading = true;
        try {
            const [ov, usage, reqs] = await Promise.all([
                api(`/ui/api/overview?window=${windowS}`),
                api(`/ui/api/usage?window=${windowS}&bucket=${Math.max(1, Math.floor(windowS / 30))}`),
                api("/ui/api/requests?limit=20"),
            ]);
            if (!stopped) render(ov, usage, reqs);
        } catch (err) {
            if (!stopped) {
                el.querySelector("#dash-banner").innerHTML =
                    `<div class="banner bad">加载失败：${esc(err.message)} <button class="btn" id="dash-retry">重试</button></div>`;
                el.querySelector("#dash-retry")?.addEventListener("click", () => load());
            }
        } finally {
            loading = false;
        }
    }

    function render(ov, usage, reqs) {
        const u = ov.usage?.window || {};
        const life = ov.usage?.lifetime || {};
        const inflight = (ov.workers || []).reduce((a, w) => a + Number(w.control?.inflight || 0), 0);

        const series = usage.series || [];
        const promptSeries = series.map((s) => s.prompt_tokens);
        const completionSeries = series.map((s) => s.completion_tokens);
        const reqSeries = series.map((s) => s.requests);

        el.querySelector("#dash-banner").innerHTML = ov.router?.reachable
            ? ""
            : `<div class="banner warn">router 不可达${ov.router?.error ? "：" + esc(ov.router.error) : ""}，显示最后一次成功快照。</div>`;

        el.querySelector("#dash-cards").innerHTML = [
            card("请求数", fmtInt(u.requests), `本次运行 ${fmtInt(life.requests)}`, sparkline(reqSeries)),
            card("输入 token", fmtTokens(u.prompt_tokens), `本次运行 ${fmtTokens(life.prompt_tokens)}`, sparkline(promptSeries)),
            card("输出 token", fmtTokens(u.completion_tokens), `本次运行 ${fmtTokens(life.completion_tokens)}`, sparkline(completionSeries)),
            card("缓存 token", fmtTokens(u.cached_tokens), "前缀缓存复用的 prompt token"),
            card("缓存命中率", fmtPct(u.cache_hit_rate), "cached / prompt（token 加权）"),
            card("错误", fmtInt(u.errors), u.error_rate == null ? "" : `错误率 ${fmtPct(u.error_rate)}`),
            card("平均 prefill", u.avg_prefill_tps == null ? "--" : "≈ " + fmtRate(u.avg_prefill_tps),
                "Σprompt / ΣTTFT，含排队与网络"),
            card("平均 decode", fmtRate(u.avg_decode_tps), "token 加权"),
            card("TTFT 平均", fmtMs(u.avg_ttft_ms), "首 token 延迟"),
            card("当前并发", fmtInt(inflight), "控制面 inflight 之和"),
        ].join("");

        el.querySelector("#dash-throughput").innerHTML = `
          <div class="metric-line"><span>prompt</span><b>${fmtTokens(u.prompt_tokens)}</b>${sparkline(promptSeries, { width: 220, height: 36 })}</div>
          <div class="metric-line"><span>completion</span><b>${fmtTokens(u.completion_tokens)}</b>${sparkline(completionSeries, { width: 220, height: 36 })}</div>
          <div class="metric-line"><span>requests</span><b>${fmtInt(u.requests)}</b>${sparkline(reqSeries, { width: 220, height: 36 })}</div>
          <div class="muted small">序列按 ${usage.window?.seconds || windowS}s 窗口、服务端分桶。</div>`;

        const groups = Object.entries(ov.router?.device_groups || {});
        el.querySelector("#dash-groups").innerHTML = groups.length
            ? groups.map(([name, g]) => {
                const committed = Number(g.committed_mb || 0);
                const declared = Number(g.declared_device_mb || 0);
                return `<div class="group-row">
                  <div class="row spread"><b>${esc(name)}</b><span>${fmtInt(committed)} / ${declared ? fmtInt(declared) : "--"} MiB</span></div>
                  ${declared ? `<progress max="${declared}" value="${Math.min(committed, declared)}"></progress>` : ""}
                </div>`;
            }).join("")
            : `<p class="muted">${ov.router?.reachable ? "router 没有报告设备组。" : "router 不可达。"}</p>`;

        el.querySelector("#dash-workers").innerHTML = (ov.workers || []).length
            ? `<table><thead><tr>
                <th>模型</th><th>状态</th><th>设备组</th><th>设备</th><th>显存</th><th>KV</th>
                <th>前缀缓存</th><th>并发</th><th>uptime</th><th>重启</th><th>错误</th>
              </tr></thead><tbody>${ov.workers.map(workerRow).join("")}</tbody></table>`
            : `<p class="muted">没有模型。</p>`;

        el.querySelector("#dash-requests").innerHTML = reqs.length
            ? `<table><thead><tr><th>时间</th><th>模型</th><th>状态</th><th>输入</th><th>输出</th>
                <th>缓存</th><th>TTFT</th><th>decode</th><th>耗时</th><th>hook</th></tr></thead>
                <tbody>${reqs.map(requestRow).join("")}</tbody></table>`
            : `<p class="muted">窗口内没有经过 UI 的请求。</p>`;

        const tc = ov.tools?.counts || {};
        const mcp = Object.entries(ov.tools?.mcp_servers || {});
        el.querySelector("#dash-tools").innerHTML =
            Object.entries(tc).map(([k, v]) => `<span class="chip">${esc(k)}: ${fmtInt(v)}</span>`).join("") +
            mcp.map(([k, v]) => `<span class="chip ${v === "ready" ? "ok" : "warn"}">MCP ${esc(k)}: ${esc(v)}</span>`).join("") ||
            `<span class="muted">没有配置工具。</span>`;
    }

    function workerRow(w) {
        const ctl = w.control || {};
        const devices = ctl.devices || [];
        const used = devices.reduce((a, d) => a + Number(d.used_bytes || 0), 0);
        const total = devices.reduce((a, d) => a + Number(d.total_vram_bytes || 0), 0);
        const kv = ctl.kv || {};
        const pc = ctl.prefix_cache || {};
        return `<tr>
          <td><b>${esc(w.id)}</b>${w.advertised_id && w.advertised_id !== w.id ? `<div class="muted small">worker id: ${esc(w.advertised_id)}</div>` : ""}</td>
          <td>${badge(w.state)}</td>
          <td>${esc(w.device_group)}</td>
          <td>${devices.length ? esc(devices.map((d) => d.name || ("#" + d.index)).join(", ")) : `<span class="muted">--</span>`}</td>
          <td>${total ? `${fmtBytes(used)} / ${fmtBytes(total)}${bytesBar(used, total)}` : (ctl.reachable ? "无设备报告" : "--")}</td>
          <td>${kv.cap_bytes ? `${fmtBytes(kv.used_bytes)} / ${fmtBytes(kv.cap_bytes)}${bytesBar(kv.used_bytes, kv.cap_bytes)}` : "--"}</td>
          <td>${ctl.reachable ? `${fmtInt(pc.ram_records)} RAM / ${fmtInt(pc.disk_records)} disk / ${fmtBytes(pc.vram_bytes)}` : `<span class="muted">控制面不可用</span>`}</td>
          <td>${fmtInt(ctl.inflight)}</td>
          <td>${fmtDuration(ctl.uptime_s)}</td>
          <td>${fmtInt(w.restarts)}</td>
          <td class="err">${esc(w.last_error || ctl.error || "")}</td>
        </tr>`;
    }

    function requestRow(r) {
        const meta = `${fmtTokens(r.prompt_tokens)} → ${fmtTokens(r.completion_tokens)}`;
        return `<tr>
          <td>${fmtTime(r.t0)}</td>
          <td>${esc(r.model)}</td>
          <td>${badge(r.status === 200 ? "ok" : (r.status === 499 ? "cancelled" : String(r.status)))}</td>
          <td>${meta}</td>
          <td>${fmtTokens(r.cached_tokens)}</td>
          <td>${fmtMs(r.ttft_ms)}</td>
          <td>${fmtRate(r.decode_tps)}</td>
          <td>${fmtMs(r.duration_ms)}</td>
          <td>${fmtMs(r.hook_ms || null)}</td>
        </tr>`;
    }

    await load();
    timer = setInterval(() => {
        if (document.visibilityState === "visible") load();
    }, 1000);

    return () => {
        stopped = true;
        clearInterval(timer);
    };
}
