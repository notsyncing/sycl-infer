<script lang="ts">
    import { onMount } from "svelte";
    import { api } from "$lib/api";

    let reachable = $state<boolean | null>(null);
    let timer: ReturnType<typeof setInterval> | undefined;

    async function poll() {
        try {
            const h = await api<{ router_reachable: boolean }>("/health");
            reachable = !!h.router_reachable;
        } catch {
            reachable = false;
        }
    }

    onMount(() => {
        poll();
        timer = setInterval(poll, 3000);
        return () => clearInterval(timer);
    });

    const label = $derived(reachable == null ? "router: …" : reachable ? "router: up" : "router: unreachable");
</script>

<span
    class="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium {reachable === true
        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
        : reachable === false
          ? 'border-destructive/30 bg-destructive/10 text-destructive'
          : 'text-muted-foreground'}"
>
    <span
        class="size-1.5 rounded-full {reachable === true
            ? 'bg-emerald-500'
            : reachable === false
              ? 'bg-destructive'
              : 'bg-muted-foreground animate-pulse'}"
    ></span>
    {label}
</span>
