<script lang="ts">
    import PlusIcon from "@lucide/svelte/icons/plus";
    import PinIcon from "@lucide/svelte/icons/pin";
    import MoreHorizontalIcon from "@lucide/svelte/icons/more-horizontal";
    import { Button } from "$lib/components/ui/button/index.js";
    import { Input } from "$lib/components/ui/input/index.js";
    import * as DropdownMenu from "$lib/components/ui/dropdown-menu/index.js";
    import * as ScrollArea from "$lib/components/ui/scroll-area/index.js";
    import { cn } from "$lib/utils.js";
    import type { ChatStore } from "$lib/chat/chat-store.svelte";

    interface Props {
        store: ChatStore;
        onselect?: () => void;
    }

    let { store, onselect }: Props = $props();

    async function select(id: string) {
        await store.selectConversation(id);
        onselect?.();
    }
</script>

<div class="flex h-full min-h-0 flex-col gap-2">
    <Button class="w-full justify-start" onclick={() => { void store.newConversation(); onselect?.(); }}>
        <PlusIcon class="size-4" /> 新建会话
    </Button>
    <Input placeholder="搜索会话" bind:value={store.search} />
    <ScrollArea.Root class="min-h-0 flex-1">
            <div class="flex flex-col gap-1 pr-2">
                {#each store.filtered as c (c.id)}
                    <div
                        class={cn(
                            "group flex items-start gap-1 rounded-md border border-transparent px-2 py-1.5 transition-colors hover:bg-muted",
                            store.current?.id === c.id && "border-border bg-muted"
                        )}
                    >
                        <button class="min-w-0 flex-1 text-left" onclick={() => select(c.id)}>
                            <div class="flex items-center gap-1 truncate text-sm font-medium">
                                {#if c.pinned}<PinIcon class="size-3 shrink-0" />{/if}
                                <span class="truncate">{c.title || "新会话"}</span>
                            </div>
                            <div class="text-muted-foreground truncate text-xs">
                                {c.model || "未选择模型"} · {new Date(c.updatedAt).toLocaleString("zh-CN", { hour12: false })}
                            </div>
                        </button>
                        <DropdownMenu.Root>
                            <DropdownMenu.Trigger>
                                {#snippet child({ props })}
                                    <Button
                                        variant="ghost"
                                        size="icon"
                                        class="size-7 shrink-0 opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                                        {...props}
                                    >
                                        <MoreHorizontalIcon class="size-4" />
                                    </Button>
                                {/snippet}
                            </DropdownMenu.Trigger>
                            <DropdownMenu.Content align="end">
                                <DropdownMenu.Item onSelect={() => void store.togglePin(c.id)}>
                                    {c.pinned ? "取消置顶" : "置顶"}
                                </DropdownMenu.Item>
                                <DropdownMenu.Item onSelect={() => void store.renameConversation(c.id)}>
                                    重命名
                                </DropdownMenu.Item>
                                <DropdownMenu.Separator />
                                <DropdownMenu.Item variant="destructive" onSelect={() => void store.deleteConversation(c.id)}>
                                    删除
                                </DropdownMenu.Item>
                            </DropdownMenu.Content>
                        </DropdownMenu.Root>
                    </div>
                {:else}
                    <p class="text-muted-foreground px-2 py-4 text-sm">
                        {store.search ? "没有匹配的会话" : "还没有会话"}
                    </p>
                {/each}
            </div>
    </ScrollArea.Root>
</div>
