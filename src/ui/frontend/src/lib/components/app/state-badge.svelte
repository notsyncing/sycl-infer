<script lang="ts">
    import { Badge } from "$lib/components/ui/badge/index.js";

    interface Props {
        state?: string | null;
        class?: string;
    }

    let { state, class: className = "" }: Props = $props();

    const label = $derived(String(state || "unknown").toLowerCase());
    const kind = $derived.by(() => {
        if (["up", "ready", "ok", "online", "connected"].includes(label)) return "ok";
        if (["loading", "starting", "restarting", "degraded", "warn", "pending"].includes(label)) return "warn";
        if (["down", "failed", "error", "stopping", "offline"].includes(label)) return "bad";
        return "muted";
    });
</script>

{#if kind === "ok"}
    <Badge variant="secondary" class="border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 {className}">{label}</Badge>
{:else if kind === "warn"}
    <Badge variant="secondary" class="border-amber-500/30 bg-amber-500/10 text-amber-600 dark:text-amber-400 {className}">{label}</Badge>
{:else if kind === "bad"}
    <Badge variant="destructive" class={className}>{label}</Badge>
{:else}
    <Badge variant="outline" class="text-muted-foreground {className}">{label}</Badge>
{/if}
