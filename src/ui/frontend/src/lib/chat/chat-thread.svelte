<script lang="ts">
    import BotIcon from "@lucide/svelte/icons/bot";
    import SparklesIcon from "@lucide/svelte/icons/sparkles";
    import { Alert, AlertDescription } from "$lib/components/ui/alert/index.js";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import * as Conversation from "$lib/components/ai-elements/conversation";
    import * as Message from "$lib/components/ai-elements/message";
    import * as Reasoning from "$lib/components/ai-elements/reasoning";
    import { Loader } from "$lib/components/ai-elements/loader";
    import { Response } from "$lib/components/ai-elements/response";
    import ToolCard from "./tool-card.svelte";
    import HookDiffBlock from "./hook-diff.svelte";
    import type { ChatStore } from "$lib/chat/chat-store.svelte";
    import type { ChatMessage } from "$lib/types";

    interface Props {
        store: ChatStore;
    }

    let { store }: Props = $props();

    function reasoningOf(m: ChatMessage): string {
        return (m.parts || []).find((p) => p.type === "reasoning")?.text || "";
    }

    function textOf(m: ChatMessage): string {
        return (m.parts || []).filter((p) => p.type === "text").map((p) => (p as { text: string }).text).join("");
    }

    function statsLine(m: ChatMessage): string {
        const u = m.usage || {};
        const t = m.timings || {};
        const parts: string[] = [];
        if (t.ttft_ms != null) parts.push(`TTFT ${(t.ttft_ms / 1000).toFixed(2)} s`);
        if (t.prefill_tps != null) parts.push(`prefill ≈ ${t.prefill_tps.toFixed(0)} tok/s`);
        if (t.decode_tps != null) parts.push(`decode ${t.decode_tps.toFixed(1)} tok/s`);
        if (u.prompt_tokens != null) parts.push(`${u.prompt_tokens} → ${u.completion_tokens} tok`);
        const cached = u.prompt_tokens_details?.cached_tokens ?? u.prompt_cache_hit_tokens;
        if (cached != null && u.prompt_tokens) parts.push(`缓存 ${cached} (${((cached / u.prompt_tokens) * 100).toFixed(0)}%)`);
        if (m.finishReason) parts.push(m.finishReason);
        return parts.join(" · ");
    }
</script>

<Conversation.Root class="min-h-0 flex-1">
    <Conversation.Content class="min-h-0 flex-1 gap-6 overflow-y-auto">
        {#each store.messages as msg (msg.id)}
            {#if msg.role === "user"}
                <Message.Root from="user">
                    <Message.Content>
                        {#each msg.parts || [] as p}
                            {#if p.type === "text"}
                                <p class="whitespace-pre-wrap">{p.text}</p>
                            {:else if p.type === "image"}
                                <img class="max-h-64 max-w-full rounded-md border object-contain" src={p.dataUrl} alt={p.name} />
                            {:else if p.type === "audio"}
                                <audio controls src={p.dataUrl}></audio>
                            {:else if p.type === "video"}
                                <!-- svelte-ignore a11y_media_has_caption -->
                                <video controls class="max-h-64 max-w-full rounded-md" src={p.dataUrl}></video>
                            {/if}
                        {/each}
                    </Message.Content>
                </Message.Root>
            {:else if msg.role === "tool"}
                <div class="bg-muted/40 rounded-lg border px-3 py-2">
                    <div class="text-muted-foreground mb-1 flex items-center gap-2 text-xs font-medium">
                        <SparklesIcon class="size-3.5" /> 工具结果 · {msg.name || msg.toolCallId || ""}
                    </div>
                    <pre class="max-h-64 overflow-auto text-xs whitespace-pre-wrap">{msg.content || ""}</pre>
                </div>
            {:else}
                {@const reasoning = reasoningOf(msg)}
                {@const text = textOf(msg)}
                {@const stats = statsLine(msg)}
                <Message.Root from="assistant">
                    <Message.Content>
                        <div class="text-muted-foreground flex items-center gap-2 text-xs">
                            <BotIcon class="size-3.5" /> assistant
                            {#if msg.hook}<Badge variant="outline">hook: {msg.hook}</Badge>{/if}
                            {#if msg.streaming}
                                <span class="flex items-center gap-1"><Loader class="size-3" /> 生成中</span>
                            {/if}
                        </div>

                        {#if msg.error}
                            <Alert variant="destructive">
                                <AlertDescription>{msg.error}</AlertDescription>
                            </Alert>
                        {/if}

                        {#if msg.hookDiffs?.length}
                            <div class="flex flex-col gap-2">
                                {#each msg.hookDiffs as hookDiff, i (i)}
                                    <HookDiffBlock hook={hookDiff} />
                                {/each}
                            </div>
                        {/if}

                        {#if reasoning}
                            <Reasoning.Root
                                class="bg-muted/50 rounded-lg border px-3 py-2"
                                isStreaming={!!msg.streaming}
                                defaultOpen={!!msg.streaming}
                                duration={Math.round((msg.timings?.reasoning_ms || 0) / 1000)}
                            >
                                <Reasoning.Trigger />
                                <Reasoning.Content class="md-prose mt-2" content={reasoning} />
                            </Reasoning.Root>
                        {/if}

                        {#if text}
                            <div data-slot="assistant-response" class="md-prose">
                                <Response content={text} />
                            </div>
                        {:else if msg.streaming && !reasoning}
                            <div class="text-muted-foreground flex items-center gap-2 text-sm">
                                <Loader class="size-4" /> 等待首个 token…
                            </div>
                        {/if}

                        {#each msg.toolCalls || [] as call, i (call.id || i)}
                            <ToolCard store={store} message={msg} {call} index={i} />
                        {/each}


                        {#if stats}
                            <div class="text-muted-foreground text-xs tabular-nums">{stats}</div>
                        {/if}
                    </Message.Content>
                </Message.Root>
            {/if}
        {:else}
            <Conversation.EmptyState
                title={store.current ? "开始对话" : "新建一个会话"}
                description="支持流式输出、思考过程、工具调用与图文消息。"
            />
        {/each}
    </Conversation.Content>
    <Conversation.ScrollButton />
</Conversation.Root>
