<script lang="ts">
    import { onMount } from "svelte";
    import { ModeWatcher } from "mode-watcher";
    import BoxesIcon from "@lucide/svelte/icons/boxes";
    import LayoutDashboardIcon from "@lucide/svelte/icons/layout-dashboard";
    import MessageSquareIcon from "@lucide/svelte/icons/message-square";
    import SettingsIcon from "@lucide/svelte/icons/settings";
    import { Toaster } from "$lib/components/ui/sonner/index.js";
    import { router } from "$lib/router.svelte";
    import { cn } from "$lib/utils.js";
    import RouterChip from "$lib/components/app/router-chip.svelte";
    import ThemeToggle from "$lib/components/app/theme-toggle.svelte";
    import Dashboard from "$lib/pages/dashboard.svelte";
    import Models from "$lib/pages/models.svelte";
    import Chat from "$lib/pages/chat.svelte";
    import Settings from "$lib/pages/settings.svelte";

    const NAV = [
        { path: "/dashboard", label: "概况", icon: LayoutDashboardIcon },
        { path: "/models", label: "模型", icon: BoxesIcon },
        { path: "/chat", label: "聊天", icon: MessageSquareIcon },
        { path: "/settings", label: "设置", icon: SettingsIcon },
    ];

    onMount(() => router.start());

    const path = $derived(router.route.path);
</script>

<ModeWatcher />
<div class="bg-background text-foreground flex min-h-dvh flex-col">
    <header class="bg-background/80 sticky top-0 z-40 border-b backdrop-blur">
        <div class="mx-auto flex h-14 w-full max-w-[1600px] items-center gap-3 px-4 md:px-6">
            <a href="#/dashboard" class="mr-1 flex items-center gap-2 font-semibold tracking-tight">
                <span class="bg-primary text-primary-foreground grid size-6 place-items-center rounded-md text-[11px] font-bold">si</span>
                <span class="hidden sm:inline">sycl-infer</span>
            </a>
            <nav class="flex items-center gap-0.5">
                {#each NAV as item}
                    <a
                        href={"#" + item.path}
                        class={cn(
                            "inline-flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm font-medium transition-colors",
                            path === item.path
                                ? "bg-secondary text-secondary-foreground"
                                : "text-muted-foreground hover:bg-muted hover:text-foreground"
                        )}
                        aria-current={path === item.path ? "page" : undefined}
                    >
                        <item.icon class="size-4" />
                        <span class="hidden sm:inline">{item.label}</span>
                    </a>
                {/each}
            </nav>
            <div class="ml-auto flex items-center gap-2">
                <RouterChip />
                <ThemeToggle />
            </div>
        </div>
    </header>

    <main class="mx-auto w-full max-w-[1600px] flex-1 p-4 md:p-6">
        {#if path === "/models"}
            <Models />
        {:else if path === "/chat"}
            <Chat />
        {:else if path === "/settings"}
            <Settings />
        {:else}
            <Dashboard />
        {/if}
    </main>
</div>
<Toaster position="top-center" richColors closeButton />
