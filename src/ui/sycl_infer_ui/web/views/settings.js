import { api, getToken, setToken } from "../api.js";
import { esc } from "../lib/dom.js";
import { clear, getAll } from "../lib/db.js";
import { getTheme, setTheme } from "../lib/theme.js";

export async function mountSettings(el) {
    let cfg = {};
    try { cfg = await api("/ui/api/config"); } catch { /* the connection panel shows the error */ }
    const saved = JSON.parse(localStorage.getItem("si-ui-settings") || "{}");
    const theme = getTheme();

    el.innerHTML = `<section class="page narrow">
      <div class="page-head"><div><h1>设置</h1><p class="muted">聊天数据保存在本浏览器的 IndexedDB；服务端配置在 ui.json。</p></div></div>

      <div class="panel"><h2>外观</h2>
        <label class="field">主题
          <select id="set-theme">
            <option value="dark" ${theme === "dark" ? "selected" : ""}>深色</option>
            <option value="light" ${theme === "light" ? "selected" : ""}>浅色</option>
          </select>
        </label>
      </div>

      <div class="panel"><h2>聊天默认</h2>
        <div class="setting-row">
          <label class="check-row"><input type="checkbox" id="set-autorun" ${saved.autoRun ? "checked" : ""}> <span>自动运行工具</span></label>
          <p class="muted small">开启后，approval=ask 的工具也会在卡片上自动执行。bash 等危险工具不建议开启。</p>
        </div>
        <div class="setting-row">
          <label class="check-row"><input type="checkbox" id="set-autocontinue" ${saved.autoContinue ? "checked" : ""}> <span>工具结果自动继续</span></label>
          <p class="muted small">工具执行完后自动把结果发回模型，形成多轮工具循环（最多 8 轮）。</p>
        </div>
        <label class="field">重发历史时保留的图片数
          <input type="number" id="set-imagekeep" min="0" max="32" value="${Number(saved.imageKeep ?? 4)}">
        </label>
      </div>

      <div class="panel"><h2>连接</h2>
        <dl class="kv">
          <dt>router</dt><dd>${esc(cfg.router_url || "--")}</dd>
          <dt>UI 监听</dt><dd>${esc(cfg.listen || "--")}</dd>
          <dt>版本</dt><dd>${esc(cfg.version || "--")}</dd>
          <dt>控制面</dt><dd>${cfg.control_plane ? "可用" : "不可用（只显示 router 状态）"}</dd>
          <dt>鉴权</dt><dd>${cfg.requires_token ? "需要 UI token" : "不需要（仅本机）"}</dd>
        </dl>
        <label class="field">UI token（保存在 sessionStorage）
          <input type="password" id="set-token" value="${esc(getToken())}" placeholder="留空表示未设置">
        </label>
        <button class="btn" id="set-token-save">保存 token</button>
      </div>

      <div class="panel"><h2>本地数据</h2>
        <div class="row">
          <button class="btn" id="set-export">导出会话</button>
          <button class="btn danger" id="set-clear">清空本地会话</button>
        </div>
        <p class="muted small" id="set-data-msg"></p>
      </div>
    </section>`;

    el.querySelector("#set-theme").addEventListener("change", (e) => setTheme(e.target.value));
    const saveSettings = () => {
        localStorage.setItem("si-ui-settings", JSON.stringify({
            autoRun: el.querySelector("#set-autorun").checked,
            autoContinue: el.querySelector("#set-autocontinue").checked,
            imageKeep: Number(el.querySelector("#set-imagekeep").value || 0),
        }));
    };
    for (const id of ["#set-autorun", "#set-autocontinue", "#set-imagekeep"]) {
        el.querySelector(id).addEventListener("change", saveSettings);
    }
    el.querySelector("#set-token-save").addEventListener("click", () => {
        setToken(el.querySelector("#set-token").value.trim());
        el.querySelector("#set-data-msg").textContent = "token 已保存到本标签页。";
    });
    el.querySelector("#set-export").addEventListener("click", async () => {
        const conversations = await getAll("conversations");
        const messages = await getAll("messages");
        const blob = new Blob([JSON.stringify({ schema: "sycl-infer-chat/v1", exportedAt: new Date().toISOString(), conversations, messages }, null, 2)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "sycl-infer-chat-export.json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    el.querySelector("#set-clear").addEventListener("click", async () => {
        if (!confirm("清空本浏览器里的全部会话与消息？")) return;
        await clear("conversations");
        await clear("messages");
        el.querySelector("#set-data-msg").textContent = "已清空。";
    });
    return () => { };
}
