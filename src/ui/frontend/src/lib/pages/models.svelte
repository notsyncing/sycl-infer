<script lang="ts">
    import { onMount } from "svelte";
    import { toast } from "svelte-sonner";
    import RefreshCwIcon from "@lucide/svelte/icons/refresh-cw";
    import MessageSquareIcon from "@lucide/svelte/icons/message-square";
    import { api } from "$lib/api";
    import type { HookRefreshResult, HookSpec, McpServer, ToolSpec, UiConfig, Worker } from "$lib/types";
    import { fmtBytes, fmtDuration, fmtInt } from "$lib/stats";
    import { router } from "$lib/router.svelte";
    import { Alert, AlertDescription, AlertTitle } from "$lib/components/ui/alert/index.js";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import { Button } from "$lib/components/ui/button/index.js";
    import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "$lib/components/ui/card/index.js";
    import { Separator } from "$lib/components/ui/separator/index.js";
    import * as Table from "$lib/components/ui/table/index.js";
    import StateBadge from "$lib/components/app/state-badge.svelte";
    import BytesBar from "$lib/components/app/bytes-bar.svelte";

    let models = $state<Worker[]>([]);
    let tools = $state<ToolSpec[]>([]);
    let mcp = $state<{ servers: McpServer[]; tools: ToolSpec[] }>({ servers: [], tools: [] });
    let hooks = $state<HookSpec[]>([]);
    let cfg = $state<UiConfig>({});
    let error = $state("");
    let loading = $state(false);
    let refreshing = $state<Record<string, boolean>>({});
    let guard = false;

    async function load() {
        if (guard) return;
        guard = true;
        loading = true;
        try {
            const [m, t, mc, h, c] = await Promise.all([
                api<Worker[]>("/ui/api/models"),
                api<ToolSpec[]>("/ui/api/tools"),
                api<{ servers: McpServer[]; tools: ToolSpec[] }>("/ui/api/mcp").catch(() => ({ servers: [], tools: [] })),
                api<HookSpec[]>("/ui/api/hooks").catch(() => []),
                api<UiConfig>("/ui/api/config").catch(() => ({})),
            ]);
            models = m;
            tools = t;
            mcp = mc;
            hooks = h;
            cfg = c;
            error = "";
        } catch (err) {
            error = err instanceof Error ? err.message : String(err);
        } finally {
            loading = false;
            guard = false;
        }
    }

    onMount(() => {
        load();
        const timer = setInterval(() => {
            if (document.visibilityState === "visible") load();
        }, 3000);
        return () => clearInterval(timer);
    });

    async function refreshHooks(name = "") {
        const key = name || "*";
        refreshing = { ...refreshing, [key]: true };
        try {
            const res = await api<{ results: HookRefreshResult[]; ok: boolean }>("/ui/api/hooks/refresh", {
                method: "POST",
                body: name ? { name } : {},
            });
            for (const r of res.results) {
                if (r.ok) {
                    const declared = [...r.declared.hooks, ...r.declared.tools.map((t) => "tool:" + t)];
                    toast.success(`已刷新 ${r.name}${declared.length ? " · " + declared.join(", ") : ""}`);
                } else {
                    toast.error(`刷新 ${r.name} 失败：${r.error || "未知错误"}`);
                }
            }
            if (!res.results.length) toast.info("没有配置 hook");
            await load();
        } catch (err) {
            toast.error(err instanceof Error ? err.message : String(err));
        } finally {
            const next = { ...refreshing };
            delete next[key];
            refreshing = next;
        }
    }

    function fmtTime(mtime: number | null | undefined): string {
        if (!mtime) return "--";
        return new Date(mtime * 1000).toLocaleString();
    }

    function deviceTotals(w: Worker) {
        const devices = w.control?.devices || [];
        return {
            used: devices.reduce((a, d) => a + Number(d.used_bytes || 0), 0),
            total: devices.reduce((a, d) => a + Number(d.total_vram_bytes || 0), 0),
        };
    }

    const toolsBySource = $derived.by(() => {
        const out: Record<string, ToolSpec[]> = {};
        for (const t of tools) (out[t.source] ||= []).push(t);
        return out;
    });
</script>

<section class="flex flex-col gap-4">
    <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
            <h1 class="text-2xl font-semibold tracking-tight">模型与 Worker</h1>
            <p class="text-muted-foreground text-sm">生命周期由 router 管理；这里只读。</p>
        </div>
        <Button variant="outline" size="sm" onclick={load} disabled={loading}>
            <RefreshCwIcon class="size-4 {loading ? 'animate-spin' : ''}" /> 刷新
        </Button>
    </div>

    {#if error}
        <Alert variant="destructive">
            <AlertTitle>加载失败</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
        </Alert>
    {:else if !models.length}
        <Alert>
            <AlertTitle>router 没有返回模型</AlertTitle>
            <AlertDescription>
                检查 router 是否运行、地址是否为 {cfg.router_url || "配置的地址"}。
            </AlertDescription>
        </Alert>
    {/if}

    <div class="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
        {#each models as w}
            {@const mem = deviceTotals(w)}
            {@const ctl = w.control || {}}
            {@const kv = ctl.kv || {}}
            {@const pc = ctl.prefix_cache || {}}
            {@const devices = ctl.devices || []}
            <Card class="flex flex-col">
                <CardHeader>
                    <div class="flex items-start justify-between gap-3">
                        <div>
                            <CardTitle class="text-base">{w.id}</CardTitle>
                            <CardDescription>
                                {w.http || "无 HTTP 地址"} · pid {w.pid ?? "--"}{w.remote ? " · remote" : ""}
                            </CardDescription>
                        </div>
                        <StateBadge state={w.state} />
                    </div>
                </CardHeader>
                <CardContent class="flex flex-1 flex-col gap-3">
                    <dl class="grid grid-cols-[7.5rem_1fr] gap-x-3 gap-y-2 text-sm">
                        <dt class="text-muted-foreground">worker 内部 id</dt>
                        <dd class="truncate">{w.advertised_id || w.model?.id || "--"}</dd>

                        <dt class="text-muted-foreground">backend / 设备组</dt>
                        <dd>{w.backend || "--"} / {w.device_group}</dd>

                        <dt class="text-muted-foreground">上下文</dt>
                        <dd class="tabular-nums">
                            {fmtInt(w.model?.n_ctx)} · vocab {fmtInt(w.model?.n_vocab)} · layers {fmtInt(w.model?.n_layer)}
                        </dd>

                        <dt class="text-muted-foreground">显存</dt>
                        <dd>
                            {#if mem.total}
                                <div class="tabular-nums">{fmtBytes(mem.used)} / {fmtBytes(mem.total)}</div>
                                <BytesBar used={mem.used} total={mem.total} />
                            {:else}
                                --
                            {/if}
                            <div class="text-muted-foreground mt-1 text-xs">
                                预算 {fmtInt(w.budget?.vram_mb)} MiB · KV 上限 {fmtInt(w.budget?.kv_cap_mb)} MiB · slots {fmtInt(w.budget?.max_slots)}
                            </div>
                        </dd>

                        <dt class="text-muted-foreground">KV</dt>
                        <dd>
                            {#if kv.cap_bytes}
                                <div class="tabular-nums">{fmtBytes(kv.used_bytes)} / {fmtBytes(kv.cap_bytes)}</div>
                                <BytesBar used={kv.used_bytes} total={kv.cap_bytes} />
                                <div class="text-muted-foreground mt-1 text-xs tabular-nums">
                                    {fmtInt(kv.used_blocks)} / {fmtInt(kv.pool_blocks)} blocks
                                </div>
                            {:else}
                                --
                            {/if}
                        </dd>

                        <dt class="text-muted-foreground">前缀缓存</dt>
                        <dd>
                            {#if ctl.reachable}
                                {fmtBytes(pc.vram_bytes)} VRAM · {fmtInt(pc.ram_records)} RAM · {fmtInt(pc.disk_records)} disk
                            {:else}
                                <span class="text-muted-foreground">控制面不可用{ctl.error ? "：" + ctl.error : ""}</span>
                            {/if}
                        </dd>

                        <dt class="text-muted-foreground">运行</dt>
                        <dd class="tabular-nums">
                            {#if ctl.reachable}
                                uptime {fmtDuration(ctl.uptime_s)} · inflight {fmtInt(ctl.inflight)} · RSS {fmtBytes(ctl.rss_bytes)}
                            {:else}
                                --
                            {/if}
                        </dd>

                        <dt class="text-muted-foreground">重启 / 最后错误</dt>
                        <dd>
                            {fmtInt(w.restarts)}
                            {#if w.last_error}<div class="text-destructive mt-1 text-xs">{w.last_error}</div>{/if}
                        </dd>
                    </dl>

                    <Separator class="mt-auto" />
                    <div class="flex flex-wrap items-center gap-2">
                        <Button size="sm" onclick={() => router.navigate("/chat", { model: w.id })}>
                            <MessageSquareIcon class="size-4" /> 在聊天中使用
                        </Button>
                        {#if devices.length}
                            <span class="text-muted-foreground text-xs">{devices.map((d) => d.name || "#" + d.index).join(", ")}</span>
                        {/if}
                    </div>
                </CardContent>
            </Card>
        {/each}
    </div>

    <div class="grid gap-4 lg:grid-cols-2">
        <Card>
            <CardHeader><CardTitle>工具</CardTitle></CardHeader>
            <CardContent class="flex flex-col gap-4">
                {#each Object.entries(toolsBySource) as [src, list]}
                    <div class="flex flex-col gap-2">
                        <h3 class="text-sm font-medium">{src} <span class="text-muted-foreground">({list.length})</span></h3>
                        {#each list as t}
                            <div class="flex items-start justify-between gap-3 rounded-md border p-2.5">
                                <div class="min-w-0">
                                    <div class="flex items-center gap-1.5">
                                        <b class="text-sm">{t.name}</b>
                                        {#if t.server}<Badge variant="outline">{t.server}</Badge>{/if}
                                    </div>
                                    <p class="text-muted-foreground mt-0.5 text-xs">{t.description || ""}</p>
                                </div>
                                <StateBadge state={t.approval} />
                            </div>
                        {/each}
                    </div>
                {:else}
                    <p class="text-muted-foreground text-sm">没有可用工具。</p>
                {/each}
            </CardContent>
        </Card>

        <Card>
            <CardHeader>
                <CardTitle>MCP Servers</CardTitle>
                <CardDescription>stdio / streamable HTTP 连接状态。</CardDescription>
            </CardHeader>
            <CardContent>
                <Table.Root>
                    <Table.Header>
                        <Table.Row>
                            <Table.Head>Server</Table.Head>
                            <Table.Head>Transport</Table.Head>
                            <Table.Head>状态</Table.Head>
                            <Table.Head>工具</Table.Head>
                            <Table.Head>重连</Table.Head>
                            <Table.Head>错误</Table.Head>
                        </Table.Row>
                    </Table.Header>
                    <Table.Body>
                        {#each mcp.servers as s}
                            <Table.Row>
                                <Table.Cell><b>{s.name}</b></Table.Cell>
                                <Table.Cell>{s.transport}</Table.Cell>
                                <Table.Cell><StateBadge state={s.status} /></Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtInt(s.tools)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtInt(s.reconnects)}</Table.Cell>
                                <Table.Cell class="text-destructive max-w-48 truncate text-xs">{s.error || ""}</Table.Cell>
                            </Table.Row>
                        {:else}
                            <Table.Row>
                                <Table.Cell colspan={6} class="text-muted-foreground">没有配置 MCP server。</Table.Cell>
                            </Table.Row>
                        {/each}
                    </Table.Body>
                </Table.Root>
            </CardContent>
        </Card>
    </div>

    <Card>
        <CardHeader>
            <div class="flex flex-wrap items-start justify-between gap-3">
                <div>
                    <CardTitle>Hooks</CardTitle>
                    <CardDescription>已加载的 hook 脚本；修改脚本后点“刷新”即可生效，无需重启 UI。</CardDescription>
                </div>
                <Button variant="outline" size="sm" onclick={() => refreshHooks()} disabled={!!refreshing["*"]}>
                    <RefreshCwIcon class="size-4 {refreshing['*'] ? 'animate-spin' : ''}" /> 刷新全部
                </Button>
            </div>
        </CardHeader>
        <CardContent>
            <Table.Root>
                <Table.Header>
                    <Table.Row>
                        <Table.Head>名称</Table.Head>
                        <Table.Head>事件</Table.Head>
                        <Table.Head>脚本声明</Table.Head>
                        <Table.Head>模式</Table.Head>
                        <Table.Head>文件</Table.Head>
                        <Table.Head>匹配</Table.Head>
                        <Table.Head class="text-right">操作</Table.Head>
                    </Table.Row>
                </Table.Header>
                <Table.Body>
                    {#each hooks as h}
                        <Table.Row>
                            <Table.Cell><b>{h.name}</b></Table.Cell>
                            <Table.Cell>{(h.events || []).join(", ")}</Table.Cell>
                            <Table.Cell class="text-xs">
                                {#if h.declared?.hooks?.length || h.declared?.tools?.length}
                                    {[...h.declared.hooks, ...h.declared.tools.map((t) => "tool:" + t)].join(", ")}
                                {:else}
                                    <span class="text-muted-foreground">未探测</span>
                                {/if}
                            </Table.Cell>
                            <Table.Cell>
                                {h.mode}
                                <div class="text-muted-foreground text-xs">{fmtInt(h.timeout_ms)} ms 超时</div>
                            </Table.Cell>
                            <Table.Cell class="max-w-64 text-xs">
                                <div class="truncate font-mono" title={h.file?.path || h.path}>{h.file?.path || h.path}</div>
                                <div class="text-muted-foreground">
                                    {#if h.file?.exists}
                                        {fmtBytes(h.file.size)} · {fmtTime(h.file.mtime)}
                                    {:else}
                                        <span class="text-destructive">文件不存在</span>
                                    {/if}
                                </div>
                                {#if h.refreshed_at}
                                    <div class="text-muted-foreground">探测于 {new Date(h.refreshed_at).toLocaleString()}</div>
                                {/if}
                                {#if h.last_error}
                                    <div class="text-destructive mt-1 truncate" title={h.last_error}>{h.last_error}</div>
                                {/if}
                            </Table.Cell>
                            <Table.Cell>{[...(h.match_model || []), ...(h.match_path || [])].join(", ") || "全部 completion 请求"}</Table.Cell>
                            <Table.Cell class="text-right">
                                <Button variant="outline" size="sm" onclick={() => refreshHooks(h.name)} disabled={!!refreshing[h.name]}>
                                    <RefreshCwIcon class="size-4 {refreshing[h.name] ? 'animate-spin' : ''}" /> 刷新
                                </Button>
                            </Table.Cell>
                        </Table.Row>
                    {:else}
                        <Table.Row>
                            <Table.Cell colspan={7} class="text-muted-foreground">没有配置 hook。</Table.Cell>
                        </Table.Row>
                    {/each}
                </Table.Body>
            </Table.Root>
        </CardContent>
    </Card>
</section>
