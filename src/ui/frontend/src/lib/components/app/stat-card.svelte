<script lang="ts">
    import type { Snippet } from "svelte";
    import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "$lib/components/ui/card/index.js";
    import Sparkline from "./sparkline.svelte";

    interface Props {
        label: string;
        value: string;
        sub?: string;
        series?: number[];
        children?: Snippet;
    }

    let { label, value, sub = "", series, children }: Props = $props();
</script>

<Card class="gap-2 py-4">
    <CardHeader class="px-4">
        <CardDescription class="text-xs font-medium tracking-wide uppercase">{label}</CardDescription>
        <div class="flex items-end justify-between gap-2">
            <CardTitle class="text-2xl font-semibold tabular-nums">{value}</CardTitle>
            {#if series && series.length > 1}
                <Sparkline values={series} width={72} height={24} />
            {/if}
        </div>
    </CardHeader>
    <CardContent class="px-4">
        {#if sub}<p class="text-muted-foreground text-xs">{sub}</p>{/if}
        {@render children?.()}
    </CardContent>
</Card>
