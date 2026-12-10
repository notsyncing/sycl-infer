<script lang="ts">
    import { onMount } from "svelte";
    import { toast } from "svelte-sonner";
    import DownloadIcon from "@lucide/svelte/icons/download";
    import Trash2Icon from "@lucide/svelte/icons/trash-2";
    import { api, getToken, setToken } from "$lib/api";
    import { clear, getAll } from "$lib/db";
    import type { UiConfig, UiSettings } from "$lib/types";
    import { setMode, mode } from "mode-watcher";
    import { Button } from "$lib/components/ui/button/index.js";
    import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "$lib/components/ui/card/index.js";
    import { Input } from "$lib/components/ui/input/index.js";
    import { Label } from "$lib/components/ui/label/index.js";
    import * as Select from "$lib/components/ui/select/index.js";
    import { Switch } from "$lib/components/ui/switch/index.js";
    import { Separator } from "$lib/components/ui/separator/index.js";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import * as Dialog from "$lib/components/ui/dialog/index.js";

    let cfg = $state<UiConfig>({});
    let saved = $state<UiSettings>({});
    let token = $state("");
    let dataMsg = $state("");
    let confirmClear = $state(false);

    onMount(async () => {
        token = getToken();
        try {
            saved = JSON.parse(localStorage.getItem("si-ui-settings") || "{}");
        } catch {
            saved = {};
        }
        try {
            cfg = await api<UiConfig>("/ui/api/config");
        } catch {
            /* the connection panel shows the placeholders */
        }
    });

    function saveSettings(patch: Partial<UiSettings>) {
        saved = { ...saved, ...patch };
        localStorage.setItem("si-ui-settings", JSON.stringify(saved));
    }

    function saveToken() {
        setToken(token.trim());
        toast.success(token.trim() ? "token 已保存到本标签页" : "已清除 token");
    }

    async function exportSessions() {
        const conversations = await getAll("conversations");
        const messages = await getAll("messages");
        const blob = new Blob(
            [JSON.stringify({ schema: "sycl-infer-chat/v1", exportedAt: new Date().toISOString(), conversations, messages }, null, 2)],
            { type: "application/json" }
        );
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "sycl-infer-chat-export.json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
        toast.success("已导出会话");
    }

    async function clearSessions() {
        await clear("conversations");
        await clear("messages");
        confirmClear = false;
        dataMsg = "已清空。";
        toast.success("已清空本地会话");
    }
</script>

<section class="mx-auto flex w-full max-w-3xl flex-col gap-4">
    <div>
        <h1 class="text-2xl font-semibold tracking-tight">设置</h1>
        <p class="text-muted-foreground text-sm">聊天数据保存在本浏览器的 IndexedDB；服务端配置在 ui.json。</p>
    </div>

    <Card>
        <CardHeader>
            <CardTitle>外观</CardTitle>
            <CardDescription>主题跟随系统，或强制浅色 / 深色。</CardDescription>
        </CardHeader>
        <CardContent class="grid gap-2">
            <Label for="set-theme">主题</Label>
            <Select.Root type="single" value={mode.current ?? "system"} onValueChange={(v) => setMode(v as "light" | "dark" | "system")}>
                <Select.Trigger id="set-theme" class="w-48">
                    <Select.Value placeholder="主题" />
                </Select.Trigger>
                <Select.Content>
                    <Select.Item value="system">跟随系统</Select.Item>
                    <Select.Item value="light">浅色</Select.Item>
                    <Select.Item value="dark">深色</Select.Item>
                </Select.Content>
            </Select.Root>
        </CardContent>
    </Card>

    <Card>
        <CardHeader>
            <CardTitle>聊天默认</CardTitle>
            <CardDescription>只影响这个浏览器。</CardDescription>
        </CardHeader>
        <CardContent class="flex flex-col gap-5">
            <div class="flex items-start justify-between gap-4">
                <div>
                    <Label for="set-autorun">自动运行工具</Label>
                    <p class="text-muted-foreground mt-0.5 text-xs">
                        开启后，approval=ask 的工具也会在卡片上自动执行。bash 等危险工具不建议开启。
                    </p>
                </div>
                <Switch id="set-autorun" checked={!!saved.autoRun} onCheckedChange={(v) => saveSettings({ autoRun: v })} />
            </div>
            <Separator />
            <div class="flex items-start justify-between gap-4">
                <div>
                    <Label for="set-autocontinue">工具结果自动继续</Label>
                    <p class="text-muted-foreground mt-0.5 text-xs">
                        工具执行完后自动把结果发回模型，形成多轮工具循环（最多 8 轮）。
                    </p>
                </div>
                <Switch id="set-autocontinue" checked={!!saved.autoContinue} onCheckedChange={(v) => saveSettings({ autoContinue: v })} />
            </div>
            <Separator />
            <div class="flex items-center justify-between gap-4">
                <div>
                    <Label for="set-imagekeep">重发历史时保留的图片数</Label>
                    <p class="text-muted-foreground mt-0.5 text-xs">更早的图片会用占位文本替代，节省上下文。</p>
                </div>
                <Input
                    id="set-imagekeep"
                    type="number"
                    min="0"
                    max="32"
                    class="w-24"
                    value={String(saved.imageKeep ?? 4)}
                    onchange={(e) => saveSettings({ imageKeep: Number((e.currentTarget as HTMLInputElement).value || 0) })}
                />
            </div>
        </CardContent>
    </Card>

    <Card>
        <CardHeader>
            <CardTitle>连接</CardTitle>
            <CardDescription>UI 进程与 router 的地址；token 只保存在本标签页。</CardDescription>
        </CardHeader>
        <CardContent class="flex flex-col gap-4">
            <dl class="grid grid-cols-[8rem_1fr] gap-x-4 gap-y-2 text-sm">
                <dt class="text-muted-foreground">router</dt><dd class="font-mono text-xs">{cfg.router_url || "--"}</dd>
                <dt class="text-muted-foreground">UI 监听</dt><dd class="font-mono text-xs">{cfg.listen || "--"}</dd>
                <dt class="text-muted-foreground">版本</dt><dd>{cfg.version || "--"}</dd>
                <dt class="text-muted-foreground">控制面</dt>
                <dd>
                    {#if cfg.control_plane}
                        <Badge variant="secondary" class="text-emerald-600 dark:text-emerald-400">可用</Badge>
                    {:else}
                        <Badge variant="outline">不可用（只显示 router 状态）</Badge>
                    {/if}
                </dd>
                <dt class="text-muted-foreground">鉴权</dt>
                <dd>{cfg.requires_token ? "需要 UI token" : "不需要（仅本机）"}</dd>
            </dl>
            <div class="grid gap-2">
                <Label for="set-token">UI token（保存在 sessionStorage）</Label>
                <div class="flex gap-2">
                    <Input id="set-token" type="password" bind:value={token} placeholder="留空表示未设置" />
                    <Button variant="outline" onclick={saveToken}>保存 token</Button>
                </div>
            </div>
        </CardContent>
    </Card>

    <Card>
        <CardHeader>
            <CardTitle>本地数据</CardTitle>
            <CardDescription>会话与消息只存在 IndexedDB。</CardDescription>
        </CardHeader>
        <CardContent class="flex flex-col gap-3">
            <div class="flex flex-wrap gap-2">
                <Button variant="outline" onclick={exportSessions}>
                    <DownloadIcon class="size-4" /> 导出会话
                </Button>
                <Dialog.Root bind:open={confirmClear}>
                    <Dialog.Trigger>
                        {#snippet child({ props })}
                            <Button variant="destructive" {...props}>
                                <Trash2Icon class="size-4" /> 清空本地会话
                            </Button>
                        {/snippet}
                    </Dialog.Trigger>
                    <Dialog.Content>
                        <Dialog.Header>
                            <Dialog.Title>清空本地会话？</Dialog.Title>
                            <Dialog.Description>将删除本浏览器里的全部会话与消息，无法撤销。</Dialog.Description>
                        </Dialog.Header>
                        <Dialog.Footer>
                            <Button variant="outline" onclick={() => (confirmClear = false)}>取消</Button>
                            <Button variant="destructive" onclick={clearSessions}>清空</Button>
                        </Dialog.Footer>
                    </Dialog.Content>
                </Dialog.Root>
            </div>
            {#if dataMsg}<p class="text-muted-foreground text-xs">{dataMsg}</p>{/if}
        </CardContent>
    </Card>
</section>
