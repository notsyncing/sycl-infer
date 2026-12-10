<script lang="ts">
    import * as Tabs from "$lib/components/ui/tabs/index.js";
    import { Input } from "$lib/components/ui/input/index.js";
    import { Label } from "$lib/components/ui/label/index.js";
    import { Textarea } from "$lib/components/ui/textarea/index.js";
    import { Checkbox } from "$lib/components/ui/checkbox/index.js";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import type { ChatStore } from "$lib/chat/chat-store.svelte";

    interface Props {
        store: ChatStore;
    }

    let { store }: Props = $props();

    const p = $derived(store.current?.params || {});

    function num(e: Event, key: "temperature" | "top_p" | "top_k" | "max_tokens" | "seed") {
        const raw = (e.currentTarget as HTMLInputElement).value;
        store.updateParams({ [key]: raw === "" ? undefined : Number(raw) });
    }
</script>

<Tabs.Root bind:value={store.inspectorTab} class="flex min-h-0 flex-col">
    <Tabs.List class="mx-3 mt-3">
        <Tabs.Trigger value="params">参数</Tabs.Trigger>
        <Tabs.Trigger value="tools">工具</Tabs.Trigger>
    </Tabs.List>

    <Tabs.Content value="params" class="flex min-h-0 flex-col gap-3 overflow-y-auto p-3">
        <div class="grid grid-cols-2 gap-2">
            <div class="grid gap-1">
                <Label for="p-temperature" class="text-xs">temperature</Label>
                <Input id="p-temperature" type="number" step="0.05" value={String(p.temperature ?? "")} onchange={(e) => num(e, "temperature")} />
            </div>
            <div class="grid gap-1">
                <Label for="p-topp" class="text-xs">top_p</Label>
                <Input id="p-topp" type="number" step="0.05" value={String(p.top_p ?? "")} onchange={(e) => num(e, "top_p")} />
            </div>
            <div class="grid gap-1">
                <Label for="p-topk" class="text-xs">top_k</Label>
                <Input id="p-topk" type="number" placeholder="模型默认" value={String(p.top_k ?? "")} onchange={(e) => num(e, "top_k")} />
            </div>
            <div class="grid gap-1">
                <Label for="p-max" class="text-xs">max_tokens</Label>
                <Input id="p-max" type="number" value={String(p.max_tokens ?? "")} onchange={(e) => num(e, "max_tokens")} />
            </div>
            <div class="col-span-2 grid gap-1">
                <Label for="p-seed" class="text-xs">seed</Label>
                <Input id="p-seed" type="number" placeholder="随机" value={String(p.seed ?? "")} onchange={(e) => num(e, "seed")} />
            </div>
        </div>
        <div class="grid gap-1">
            <Label for="p-system" class="text-xs">system prompt</Label>
            <Textarea
                id="p-system"
                rows={5}
                value={store.current?.systemPrompt || ""}
                oninput={(e) => {
                    if (!store.current) return;
                    store.current.systemPrompt = (e.currentTarget as HTMLTextAreaElement).value;
                    store.scheduleConversationSave();
                }}
            />
        </div>
        <p class="text-muted-foreground text-xs">未填写的字段使用模型 profile 的默认预设。</p>
    </Tabs.Content>

    <Tabs.Content value="tools" class="flex min-h-0 flex-col gap-2 overflow-y-auto p-3">
        {#each store.tools as t (t.name)}
            {@const selected = (store.current?.toolNames || []).includes(t.name)}
            <label class="hover:bg-muted/60 flex items-start gap-2 rounded-md border p-2">
                <Checkbox
                    checked={selected}
                    disabled={t.approval === "deny"}
                    onCheckedChange={(v) => store.toggleToolName(t.name, v === true)}
                    class="mt-0.5"
                />
                <span class="min-w-0">
                    <span class="flex flex-wrap items-center gap-1">
                        <b class="text-sm">{t.name}</b>
                        <Badge variant="outline">{t.source}{t.server ? ":" + t.server : ""}</Badge>
                    </span>
                    <span class="text-muted-foreground block text-xs">{t.description || ""}</span>
                </span>
            </label>
        {:else}
            <p class="text-muted-foreground text-sm">没有配置工具。</p>
        {/each}
    </Tabs.Content>
</Tabs.Root>
