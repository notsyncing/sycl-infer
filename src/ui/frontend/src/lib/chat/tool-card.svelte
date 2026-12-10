<script lang="ts">
    import * as Tool from "$lib/components/ai-elements/tool";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import { Button } from "$lib/components/ui/button/index.js";
    import { Textarea } from "$lib/components/ui/textarea/index.js";
    import type { ChatStore } from "$lib/chat/chat-store.svelte";
    import type { ChatMessage, ToolCall } from "$lib/types";

    interface Props {
        store: ChatStore;
        message: ChatMessage;
        call: ToolCall;
        index: number;
    }

    let { store, message, call, index }: Props = $props();

    let open = $state(true);
    let editing = $state(false);
    let editedArgs = $state("");
    let manual = $state("");

    const spec = $derived(store.toolSpecFor(call.name));

    type ToolState = "input-streaming" | "input-available" | "output-available" | "output-error";
    const toolState = $derived<ToolState>(
        call.status === "ok"
            ? "output-available"
            : call.status === "error" || call.status === "denied"
              ? "output-error"
              : call.status === "running"
                ? "input-available"
                : "input-streaming"
    );

    const parsedInput = $derived.by(() => {
        try {
            return JSON.parse(call.arguments || "{}");
        } catch {
            return { raw: call.arguments || "" };
        }
    });

    const statusBadge = $derived(
        call.status === "ok"
            ? "secondary"
            : call.status === "error" || call.status === "denied"
              ? "destructive"
              : "outline"
    );

    function startEdit() {
        editedArgs = call.arguments || "{}";
        editing = !editing;
    }

    async function run() {
        await store.runTool(message.id, index, editing ? editedArgs : undefined);
        editing = false;
    }
</script>

<Tool.Root {open} onOpenChange={(v: boolean) => (open = v)}>
    <Tool.Header type={call.name || "tool"} state={toolState} />
    <Tool.Content>
        <div class="flex flex-wrap items-center gap-2 px-4 pb-1">
            <Badge variant="outline">
                {spec?.source ?? "unknown"}{spec?.server ? ":" + spec.server : ""}
            </Badge>
            <Badge variant={statusBadge as any}>{call.status}</Badge>
            <div class="ml-auto flex flex-wrap gap-1">
                <Button size="sm" variant="outline" onclick={startEdit}>{editing ? "收起参数" : "参数"}</Button>
                <Button size="sm" disabled={call.status !== "pending"} onclick={run}>运行</Button>
                <Button
                    size="sm"
                    variant="destructive"
                    disabled={call.status !== "pending"}
                    onclick={() => store.denyTool(message.id, index)}
                >
                    拒绝
                </Button>
            </div>
        </div>

        {#if editing}
            <div class="grid gap-2 px-4 pb-2">
                <Textarea class="font-mono text-xs" rows={8} bind:value={editedArgs} />
            </div>
        {:else}
            <Tool.Input input={parsedInput} />
        {/if}

        {#if call.result != null}
            <Tool.Output
                output={call.result}
                errorText={call.status === "error" || call.status === "denied" ? call.result : undefined}
            />
        {/if}

        {#if call.status === "error" || call.status === "denied"}
            <div class="flex flex-col gap-2 px-4 pb-4">
                <Textarea class="text-xs" placeholder="手工填写工具结果（可留空）" bind:value={manual} />
                <div>
                    <Button size="sm" variant="outline" onclick={() => store.manualToolResult(message.id, index, manual)}>
                        作为结果发送
                    </Button>
                </div>
            </div>
        {/if}
    </Tool.Content>
</Tool.Root>
