<script lang="ts">
    import { toggleMode } from "mode-watcher";
    import SunIcon from "@lucide/svelte/icons/sun";
    import MoonIcon from "@lucide/svelte/icons/moon";
    import { Button } from "$lib/components/ui/button/index.js";
    import { mode } from "mode-watcher";
</script>

<Button variant="ghost" size="icon" onclick={() => toggleMode()} aria-label="切换主题" title="切换主题">
    {#if mode.current === "dark"}
        <SunIcon class="size-4" />
    {:else}
        <MoonIcon class="size-4" />
    {/if}
</Button>
