<script lang="ts">
    import { onDestroy, onMount } from "svelte";
    import MenuIcon from "@lucide/svelte/icons/menu";
    import PanelRightIcon from "@lucide/svelte/icons/panel-right";
    import { ChatStore } from "$lib/chat/chat-store.svelte";
    import { router } from "$lib/router.svelte";
    import { fmtTokens } from "$lib/stats";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import { Button } from "$lib/components/ui/button/index.js";
    import * as Select from "$lib/components/ui/select/index.js";
    import * as Sheet from "$lib/components/ui/sheet/index.js";
    import ConversationList from "$lib/chat/conversation-list.svelte";
    import ChatThread from "$lib/chat/chat-thread.svelte";
    import ChatComposer from "$lib/chat/chat-composer.svelte";
    import ChatInspector from "$lib/chat/chat-inspector.svelte";

    const store = new ChatStore();
    let mobileListOpen = $state(false);
    let mobileInspectorOpen = $state(false);

    onMount(() => {
        void store.init(router.route.query.get("model") || "");
    });
    onDestroy(() => store.dispose());

    const context = $derived.by(() => {
        const nCtx = store.modelInfo?.model?.n_ctx;
        const used = store.lastUsage ? store.lastUsage.prompt + store.lastUsage.completion : null;
        return { nCtx, used, ratio: nCtx && used ? used / nCtx : null };
    });
</script>

<div class="flex h-[calc(100dvh-5.5rem)] min-h-[30rem] gap-3 md:h-[calc(100dvh-6.5rem)]">
    <aside class="hidden w-64 shrink-0 flex-col rounded-xl border p-2 md:flex lg:w-72">
        <ConversationList {store} />
    </aside>

    <section class="flex min-w-0 flex-1 flex-col overflow-hidden rounded-xl border">
        <header class="flex items-center gap-2 border-b px-3 py-2">
            <Button variant="ghost" size="icon" class="size-8 md:hidden" onclick={() => (mobileListOpen = true)} aria-label="会话列表">
                <MenuIcon class="size-4" />
            </Button>

            <Select.Root
                type="single"
                value={store.current?.model || ""}
                onValueChange={(v) => void store.setModel(v)}
            >
                <Select.Trigger class="h-8 w-44 sm:w-56">
                    <Select.Value placeholder="选择模型" />
                </Select.Trigger>
                <Select.Content>
                    {#each store.models as m}
                        <Select.Item value={m.id} disabled={m.state !== "up"}>
                            {m.id}{m.state !== "up" ? ` (${m.state})` : ""}
                        </Select.Item>
                    {:else}
                        <Select.Item value="">没有模型</Select.Item>
                    {/each}
                </Select.Content>
            </Select.Root>

            <Badge
                variant={context.ratio && context.ratio > 0.9 ? "destructive" : "outline"}
                class="text-muted-foreground hidden text-xs tabular-nums sm:inline-flex {context.ratio && context.ratio > 0.8 && context.ratio <= 0.9 ? 'text-amber-600' : ''}"
            >
                上下文 {context.nCtx ? `${context.used == null ? "≈" : "≈ " + fmtTokens(context.used)} / ${fmtTokens(context.nCtx)}` : "--"}
            </Badge>

            <div class="text-muted-foreground ml-auto hidden min-w-0 truncate text-xs lg:block">
                {store.current ? `${store.messages.length} 条消息` : "选择或新建一个会话"}
            </div>

            <Button
                variant="ghost"
                size="icon"
                class="size-8"
                onclick={() => {
                    if (window.innerWidth >= 1280) store.inspectorOpen = !store.inspectorOpen;
                    else mobileInspectorOpen = true;
                }}
                aria-label="参数/工具"
                title="参数/工具"
            >
                <PanelRightIcon class="size-4" />
            </Button>
        </header>

        {#if !store.ready}
            <div class="text-muted-foreground flex flex-1 items-center justify-center text-sm">加载中…</div>
        {:else}
            <ChatThread {store} />
            <ChatComposer {store} />
        {/if}

        {#if store.modelsError}
            <p class="text-destructive border-t px-3 py-1.5 text-xs">模型列表不可用：{store.modelsError}</p>
        {/if}
        {#if store.saveError}
            <p class="text-destructive border-t px-3 py-1.5 text-xs">本地保存失败：{store.saveError}</p>
        {/if}
    </section>

    {#if store.inspectorOpen}
        <aside class="hidden w-80 shrink-0 flex-col overflow-hidden rounded-xl border xl:flex">
            <ChatInspector {store} />
        </aside>
    {/if}
</div>

<Sheet.Root bind:open={mobileListOpen}>
    <Sheet.Content side="left" class="flex w-80 flex-col gap-3 p-3">
        <Sheet.Header class="p-0">
            <Sheet.Title>会话</Sheet.Title>
            <Sheet.Description class="sr-only">选择或管理会话</Sheet.Description>
        </Sheet.Header>
        <ConversationList {store} onselect={() => (mobileListOpen = false)} />
    </Sheet.Content>
</Sheet.Root>

<Sheet.Root bind:open={mobileInspectorOpen}>
    <Sheet.Content side="right" class="flex w-96 flex-col p-3 xl:hidden">
        <Sheet.Header class="p-0">
            <Sheet.Title>参数 / 工具</Sheet.Title>
            <Sheet.Description class="sr-only">模型参数与可用工具</Sheet.Description>
        </Sheet.Header>
        <ChatInspector {store} />
    </Sheet.Content>
</Sheet.Root>
