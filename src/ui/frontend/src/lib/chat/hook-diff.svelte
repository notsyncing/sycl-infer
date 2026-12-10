<script lang="ts">
    import ChevronDownIcon from "@lucide/svelte/icons/chevron-down";
    import GitCompareIcon from "@lucide/svelte/icons/git-compare";
    import { Badge } from "$lib/components/ui/badge/index.js";
    import * as Collapsible from "$lib/components/ui/collapsible/index.js";
    import type { HookDiff } from "$lib/types";
    import { cn } from "$lib/utils.js";

    interface Props {
        hook: HookDiff;
    }

    let { hook }: Props = $props();

    let open = $state(false);

    type Kind = "add" | "del" | "hunk" | "meta" | "ctx";
    interface Line {
        text: string;
        kind: Kind;
    }

    const lines = $derived<Line[]>(
        (hook.diff || "")
            .split("\n")
            .filter((text, i, all) => text !== "" || i < all.length - 1)
            .map((text): Line => {
                if (text.startsWith("+++") || text.startsWith("---")) return { text, kind: "meta" };
                if (text.startsWith("@@")) return { text, kind: "hunk" };
                if (text.startsWith("+")) return { text, kind: "add" };
                if (text.startsWith("-")) return { text, kind: "del" };
                return { text, kind: "ctx" };
            })
    );

    const lineClass: Record<Kind, string> = {
        add: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
        del: "bg-red-500/10 text-red-700 dark:text-red-300",
        hunk: "bg-blue-500/5 text-blue-600 dark:text-blue-400",
        meta: "text-muted-foreground font-semibold",
        ctx: "text-muted-foreground",
    };
</script>

<Collapsible.Root bind:open class="rounded-lg border">
    <Collapsible.Trigger class="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium">
        <GitCompareIcon class="size-3.5 shrink-0" />
        <span class="truncate">hook: {hook.name}</span>
        {#if hook.error}
            <Badge variant="destructive">error</Badge>
        {:else}
            <Badge variant="secondary" class="text-emerald-600 dark:text-emerald-400">请求已改写</Badge>
        {/if}
        {#if hook.ms != null}
            <Badge variant="outline" class="tabular-nums">{hook.ms.toFixed(1)} ms</Badge>
        {/if}
        <ChevronDownIcon class={cn("ml-auto size-3.5 shrink-0 transition-transform", open && "rotate-180")} />
    </Collapsible.Trigger>
    <Collapsible.Content>
        {#if hook.error}
            <p class="text-destructive border-t px-3 py-2 text-xs">{hook.error}</p>
        {:else}
            <pre class="overflow-x-auto border-t px-3 py-2 font-mono text-[11px] leading-relaxed">{#each lines as line, i (i)}<div class="{lineClass[line.kind]} whitespace-pre-wrap break-words">{line.text || " "}</div>{/each}</pre>
        {/if}
    </Collapsible.Content>
</Collapsible.Root>
