<script lang="ts">
    import { onMount } from "svelte";
    import RefreshCwIcon from "@lucide/svelte/icons/refresh-cw";
    import { api } from "$lib/api";
    import type { Overview, RequestRecord, UsageResponse, Worker } from "$lib/types";
    import { fmtBytes, fmtDuration, fmtInt, fmtMs, fmtPct, fmtRate, fmtTime, fmtTokens } from "$lib/stats";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import { Button } from "$lib/components/ui/button/index.js";
    import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "$lib/components/ui/card/index.js";
    import * as Select from "$lib/components/ui/select/index.js";
    import * as Table from "$lib/components/ui/table/index.js";
    import { Alert, AlertDescription, AlertTitle } from "$lib/components/ui/alert/index.js";
    import { Skeleton } from "$lib/components/ui/skeleton/index.js";
    import StatCard from "$lib/components/app/stat-card.svelte";
    import StateBadge from "$lib/components/app/state-badge.svelte";
    import BytesBar from "$lib/components/app/bytes-bar.svelte";
    import Sparkline from "$lib/components/app/sparkline.svelte";

    const WINDOWS: [number, string][] = [
        [60, "1 分钟"],
        [300, "5 分钟"],
        [900, "15 分钟"],
        [3600, "1 小时"],
        [86400, "24 小时"],
    ];

    let windowS = $state(300);
    let ov = $state<Overview | null>(null);
    let usage = $state<UsageResponse | null>(null);
    let reqs = $state<RequestRecord[]>([]);
    let error = $state("");
    let loading = $state(false);
    let firstLoad = $state(true);

    let loading_guard = false;

    async function load() {
        if (loading_guard) return;
        loading_guard = true;
        loading = true;
        try {
            const [o, u, r] = await Promise.all([
                api<Overview>(`/ui/api/overview?window=${windowS}`),
                api<UsageResponse>(`/ui/api/usage?window=${windowS}&bucket=${Math.max(1, Math.floor(windowS / 30))}`),
                api<RequestRecord[]>("/ui/api/requests?limit=20"),
            ]);
            ov = o;
            usage = u;
            reqs = r;
            error = "";
        } catch (err) {
            error = err instanceof Error ? err.message : String(err);
        } finally {
            loading = false;
            firstLoad = false;
            loading_guard = false;
        }
    }

    onMount(() => {
        load();
        const timer = setInterval(() => {
            if (document.visibilityState === "visible") load();
        }, 1000);
        return () => clearInterval(timer);
    });

    const u = $derived(usage?.window?.summary || ov?.usage?.window || {});
    const life = $derived(usage?.lifetime || ov?.usage?.lifetime || {});
    const inflight = $derived((ov?.workers || []).reduce((a, w) => a + Number(w.control?.inflight || 0), 0));
    const series = $derived(usage?.series || []);
    const promptSeries = $derived(series.map((s) => s.prompt_tokens));
    const completionSeries = $derived(series.map((s) => s.completion_tokens));
    const reqSeries = $derived(series.map((s) => s.requests));

    function deviceTotals(w: Worker) {
        const devices = w.control?.devices || [];
        return {
            used: devices.reduce((a, d) => a + Number(d.used_bytes || 0), 0),
            total: devices.reduce((a, d) => a + Number(d.total_vram_bytes || 0), 0),
        };
    }
</script>

<section class="flex flex-col gap-4">
    <div class="flex flex-wrap items-start justify-between gap-3">
        <div>
            <h1 class="text-2xl font-semibold tracking-tight">服务概况</h1>
            <p class="text-muted-foreground text-sm">
                router / worker 状态来自控制面与 router HTTP；token 账本统计范围为<b>经 UI 的请求</b>。
            </p>
        </div>
        <div class="flex items-center gap-2">
            <Select.Root type="single" value={String(windowS)} onValueChange={(v) => { windowS = Number(v); load(); }}>
                <Select.Trigger class="w-32">
                    <Select.Value placeholder="时间窗" />
                </Select.Trigger>
                <Select.Content>
                    {#each WINDOWS as [v, t]}
                        <Select.Item value={String(v)}>{t}</Select.Item>
                    {/each}
                </Select.Content>
            </Select.Root>
            <Button variant="outline" size="sm" onclick={load} disabled={loading}>
                <RefreshCwIcon class="size-4 {loading ? 'animate-spin' : ''}" /> 刷新
            </Button>
        </div>
    </div>

    {#if error}
        <Alert variant="destructive">
            <AlertTitle>加载失败</AlertTitle>
            <AlertDescription class="flex items-center gap-3">
                {error}
                <Button variant="outline" size="sm" onclick={load}>重试</Button>
            </AlertDescription>
        </Alert>
    {/if}

    {#if ov && ov.router && ov.router.reachable === false}
        <Alert>
            <AlertTitle>router 不可达</AlertTitle>
            <AlertDescription>
                {ov.router.error || "显示最后一次成功快照。"}
            </AlertDescription>
        </Alert>
    {/if}

    {#if firstLoad && !ov}
        <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            {#each Array(10) as _}
                <Skeleton class="h-28 w-full" />
            {/each}
        </div>
    {:else}
        <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            <StatCard label="请求数" value={fmtInt(u.requests)} sub={`本次运行 ${fmtInt(life.requests)}`} series={reqSeries} />
            <StatCard label="输入 token" value={fmtTokens(u.prompt_tokens)} sub={`本次运行 ${fmtTokens(life.prompt_tokens)}`} series={promptSeries} />
            <StatCard label="输出 token" value={fmtTokens(u.completion_tokens)} sub={`本次运行 ${fmtTokens(life.completion_tokens)}`} series={completionSeries} />
            <StatCard label="缓存 token" value={fmtTokens(u.cached_tokens)} sub="前缀缓存复用的 prompt token" />
            <StatCard label="缓存命中率" value={fmtPct(u.cache_hit_rate)} sub="cached / prompt（token 加权）" />
            <StatCard label="错误" value={fmtInt(u.errors)} sub={u.error_rate == null ? "" : `错误率 ${fmtPct(u.error_rate)}`} />
            <StatCard
                label="平均 prefill"
                value={u.avg_prefill_tps == null ? "--" : "≈ " + fmtRate(u.avg_prefill_tps)}
                sub="Σprompt / ΣTTFT，含排队与网络"
            />
            <StatCard label="平均 decode" value={fmtRate(u.avg_decode_tps)} sub="token 加权" />
            <StatCard label="TTFT 平均" value={fmtMs(u.avg_ttft_ms)} sub="首 token 延迟" />
            <StatCard label="当前并发" value={fmtInt(inflight)} sub="控制面 inflight 之和" />
        </div>

        <div class="grid gap-4 lg:grid-cols-2">
            <Card>
                <CardHeader>
                    <CardTitle>吞吐（窗口内）</CardTitle>
                    <CardDescription>序列按 {usage?.window?.seconds || windowS}s 窗口、服务端分桶。</CardDescription>
                </CardHeader>
                <CardContent class="flex flex-col gap-3">
                    <div class="flex items-center justify-between gap-3">
                        <span class="text-muted-foreground w-24 text-sm">prompt</span>
                        <b class="tabular-nums">{fmtTokens(u.prompt_tokens)}</b>
                        <Sparkline values={promptSeries} width={220} height={36} />
                    </div>
                    <div class="flex items-center justify-between gap-3">
                        <span class="text-muted-foreground w-24 text-sm">completion</span>
                        <b class="tabular-nums">{fmtTokens(u.completion_tokens)}</b>
                        <Sparkline values={completionSeries} width={220} height={36} />
                    </div>
                    <div class="flex items-center justify-between gap-3">
                        <span class="text-muted-foreground w-24 text-sm">requests</span>
                        <b class="tabular-nums">{fmtInt(u.requests)}</b>
                        <Sparkline values={reqSeries} width={220} height={36} />
                    </div>
                </CardContent>
            </Card>

            <Card>
                <CardHeader>
                    <CardTitle>设备组预算</CardTitle>
                    <CardDescription>router 报告的已提交 / 声明显存。</CardDescription>
                </CardHeader>
                <CardContent class="flex flex-col gap-4">
                    {#each Object.entries(ov?.router?.device_groups || {}) as [name, g]}
                        {@const committed = Number(g.committed_mb || 0)}
                        {@const declared = Number(g.declared_device_mb || 0)}
                        <div class="flex flex-col gap-1.5">
                            <div class="flex items-center justify-between text-sm">
                                <b>{name}</b>
                                <span class="text-muted-foreground tabular-nums">
                                    {fmtInt(committed)} / {declared ? fmtInt(declared) : "--"} MiB
                                </span>
                            </div>
                            <BytesBar used={committed} total={declared} />
                        </div>
                    {:else}
                        <p class="text-muted-foreground text-sm">
                            {ov?.router?.reachable ? "router 没有报告设备组。" : "router 不可达。"}
                        </p>
                    {/each}
                </CardContent>
            </Card>
        </div>

        <Card>
            <CardHeader><CardTitle>Workers</CardTitle></CardHeader>
            <CardContent>
                <Table.Root>
                    <Table.Header>
                        <Table.Row>
                            <Table.Head>模型</Table.Head>
                            <Table.Head>状态</Table.Head>
                            <Table.Head>设备组</Table.Head>
                            <Table.Head>设备</Table.Head>
                            <Table.Head>显存</Table.Head>
                            <Table.Head>KV</Table.Head>
                            <Table.Head>前缀缓存</Table.Head>
                            <Table.Head>并发</Table.Head>
                            <Table.Head>uptime</Table.Head>
                            <Table.Head>重启</Table.Head>
                            <Table.Head>错误</Table.Head>
                        </Table.Row>
                    </Table.Header>
                    <Table.Body>
                        {#each ov?.workers || [] as w}
                            {@const mem = deviceTotals(w)}
                            {@const devices = w.control?.devices || []}
                            {@const kv = w.control?.kv || {}}
                            {@const pc = w.control?.prefix_cache || {}}
                            <Table.Row>
                                <Table.Cell>
                                    <b>{w.id}</b>
                                    {#if w.advertised_id && w.advertised_id !== w.id}
                                        <div class="text-muted-foreground text-xs">worker id: {w.advertised_id}</div>
                                    {/if}
                                </Table.Cell>
                                <Table.Cell><StateBadge state={w.state} /></Table.Cell>
                                <Table.Cell>{w.device_group}</Table.Cell>
                                <Table.Cell class="max-w-48 truncate">
                                    {devices.length ? devices.map((d) => d.name || "#" + d.index).join(", ") : "--"}
                                </Table.Cell>
                                <Table.Cell class="min-w-36">
                                    {#if mem.total}
                                        <div class="tabular-nums">{fmtBytes(mem.used)} / {fmtBytes(mem.total)}</div>
                                        <BytesBar used={mem.used} total={mem.total} />
                                    {:else if w.control?.reachable}
                                        <span class="text-muted-foreground">无设备报告</span>
                                    {:else}
                                        --
                                    {/if}
                                </Table.Cell>
                                <Table.Cell class="min-w-36">
                                    {#if kv.cap_bytes}
                                        <div class="tabular-nums">{fmtBytes(kv.used_bytes)} / {fmtBytes(kv.cap_bytes)}</div>
                                        <BytesBar used={kv.used_bytes} total={kv.cap_bytes} />
                                    {:else}
                                        --
                                    {/if}
                                </Table.Cell>
                                <Table.Cell>
                                    {#if w.control?.reachable}
                                        <div class="tabular-nums">{fmtInt(pc.ram_records)} RAM · {fmtInt(pc.disk_records)} disk</div>
                                        <div class="text-muted-foreground text-xs">{fmtBytes(pc.vram_bytes)} VRAM</div>
                                    {:else}
                                        <span class="text-muted-foreground">控制面不可用</span>
                                    {/if}
                                </Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtInt(w.control?.inflight)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtDuration(w.control?.uptime_s)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtInt(w.restarts)}</Table.Cell>
                                <Table.Cell class="text-destructive max-w-48 truncate text-xs">{w.last_error || w.control?.error || ""}</Table.Cell>
                            </Table.Row>
                        {:else}
                            <Table.Row>
                                <Table.Cell colspan={11} class="text-muted-foreground">没有模型。</Table.Cell>
                            </Table.Row>
                        {/each}
                    </Table.Body>
                </Table.Root>
            </CardContent>
        </Card>

        <Card>
            <CardHeader><CardTitle>最近请求</CardTitle></CardHeader>
            <CardContent>
                <Table.Root>
                    <Table.Header>
                        <Table.Row>
                            <Table.Head>时间</Table.Head>
                            <Table.Head>模型</Table.Head>
                            <Table.Head>状态</Table.Head>
                            <Table.Head>输入 → 输出</Table.Head>
                            <Table.Head>缓存</Table.Head>
                            <Table.Head>TTFT</Table.Head>
                            <Table.Head>decode</Table.Head>
                            <Table.Head>耗时</Table.Head>
                            <Table.Head>hook</Table.Head>
                        </Table.Row>
                    </Table.Header>
                    <Table.Body>
                        {#each reqs as r}
                            <Table.Row>
                                <Table.Cell class="tabular-nums">{fmtTime(r.t0)}</Table.Cell>
                                <Table.Cell>{r.model}</Table.Cell>
                                <Table.Cell>
                                    <StateBadge state={r.status === 200 ? "ok" : r.status === 499 ? "cancelled" : String(r.status)} />
                                </Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtTokens(r.prompt_tokens)} → {fmtTokens(r.completion_tokens)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtTokens(r.cached_tokens)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtMs(r.ttft_ms)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtRate(r.decode_tps)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtMs(r.duration_ms)}</Table.Cell>
                                <Table.Cell class="tabular-nums">{fmtMs(r.hook_ms || null)}</Table.Cell>
                            </Table.Row>
                        {:else}
                            <Table.Row>
                                <Table.Cell colspan={9} class="text-muted-foreground">窗口内没有经过 UI 的请求。</Table.Cell>
                            </Table.Row>
                        {/each}
                    </Table.Body>
                </Table.Root>
            </CardContent>
        </Card>

        <Card>
            <CardHeader><CardTitle>工具 / MCP</CardTitle></CardHeader>
            <CardContent class="flex flex-wrap gap-2">
                {#each Object.entries(ov?.tools?.counts || {}) as [k, v]}
                    <Badge variant="secondary">{k}: {fmtInt(v)}</Badge>
                {/each}
                {#each Object.entries(ov?.tools?.mcp_servers || {}) as [k, v]}
                    <Badge variant={v === "ready" ? "secondary" : "outline"} class={v === "ready" ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600"}>
                        MCP {k}: {v}
                    </Badge>
                {/each}
                {#if !Object.keys(ov?.tools?.counts || {}).length && !Object.keys(ov?.tools?.mcp_servers || {}).length}
                    <span class="text-muted-foreground text-sm">没有配置工具。</span>
                {/if}
            </CardContent>
        </Card>
    {/if}
</section>
