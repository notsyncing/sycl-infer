<script lang="ts">
    import { Progress } from "$lib/components/ui/progress/index.js";

    interface Props {
        used?: number | null;
        total?: number | null;
        class?: string;
    }

    let { used, total, class: className = "" }: Props = $props();

    const pct = $derived(total ? Math.max(0, Math.min(100, (Number(used) / Number(total)) * 100)) : 0);
    const tone = $derived(
        pct > 90
            ? "[&>[data-slot=progress-indicator]]:bg-destructive"
            : pct > 75
              ? "[&>[data-slot=progress-indicator]]:bg-amber-500"
              : ""
    );
</script>

{#if total}
    <Progress value={pct} class="h-1.5 {tone} {className}" />
{/if}
