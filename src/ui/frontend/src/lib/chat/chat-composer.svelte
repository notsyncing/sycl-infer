<script lang="ts">
    import PaperclipIcon from "@lucide/svelte/icons/paperclip";
    import SendIcon from "@lucide/svelte/icons/send";
    import SquareIcon from "@lucide/svelte/icons/square";
    import XIcon from "@lucide/svelte/icons/x";
    import ImageIcon from "@lucide/svelte/icons/image";
    import AudioLinesIcon from "@lucide/svelte/icons/audio-lines";
    import VideoIcon from "@lucide/svelte/icons/video";
    import { Button } from "$lib/components/ui/button/index.js";
    import { Switch } from "$lib/components/ui/switch/index.js";
    import { Label } from "$lib/components/ui/label/index.js";
    import { Textarea } from "$lib/components/ui/textarea/index.js";
    import { toast } from "svelte-sonner";
    import type { MediaPart } from "$lib/types";
    import type { ChatStore } from "$lib/chat/chat-store.svelte";

    interface Props {
        store: ChatStore;
    }

    let { store }: Props = $props();

    let text = $state("");
    let pending = $state<MediaPart[]>([]);
    let dragging = $state(false);
    let textarea = $state<HTMLTextAreaElement | null>(null);
    let fileInput = $state<HTMLInputElement | null>(null);

    const MAX_FILE = 20 * 1024 * 1024;
    const MAX_TOTAL = 48 * 1024 * 1024;

    const MIME: Record<string, string> = {
        png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", gif: "image/gif",
        webp: "image/webp", bmp: "image/bmp", wav: "audio/wav", mp3: "audio/mpeg",
        ogg: "audio/ogg", flac: "audio/flac", m4a: "audio/mp4", mp4: "video/mp4",
        webm: "video/webm", mov: "video/quicktime", mkv: "video/x-matroska",
    };

    function kindOf(file: File): MediaPart["type"] | null {
        const t = file.type || "";
        if (t.startsWith("image/")) return "image";
        if (t.startsWith("audio/")) return "audio";
        if (t.startsWith("video/")) return "video";
        const ext = (file.name.split(".").pop() || "").toLowerCase();
        if (["png", "jpg", "jpeg", "gif", "webp", "bmp"].includes(ext)) return "image";
        if (["wav", "mp3", "ogg", "flac", "m4a"].includes(ext)) return "audio";
        if (["mp4", "webm", "mov", "mkv"].includes(ext)) return "video";
        return null;
    }

    function addFile(file: File): Promise<void> {
        const kind = kindOf(file);
        if (!kind) return Promise.resolve();
        if (file.size > MAX_FILE) {
            store.saveError = "单个附件不能超过 20 MiB";
            return Promise.resolve();
        }
        const total = pending.reduce((a, p) => a + p.size, 0) + file.size;
        if (total > MAX_TOTAL) {
            store.saveError = "单次请求的附件总量不能超过 48 MiB";
            return Promise.resolve();
        }
        const ext = (file.name.split(".").pop() || "").toLowerCase();
        const mime = file.type || MIME[ext] || "application/octet-stream";
        return new Promise((resolve) => {
            const reader = new FileReader();
            reader.onload = () => {
                pending = [...pending, { type: kind, dataUrl: String(reader.result), mime, name: file.name, size: file.size }];
                resolve();
            };
            reader.onerror = () => resolve();
            reader.readAsDataURL(file);
        });
    }

    async function addFiles(files: FileList | File[] | null | undefined) {
        if (!files) return;
        for (const f of Array.from(files)) await addFile(f);
    }

    function onPaste(e: ClipboardEvent) {
        const files = [...(e.clipboardData?.files || [])];
        if (!files.length) return;
        e.preventDefault();
        void addFiles(files);
    }

    function onDrop(e: DragEvent) {
        e.preventDefault();
        dragging = false;
        void addFiles(e.dataTransfer?.files);
    }

    function removeFile(i: number) {
        pending = pending.filter((_, j) => j !== i);
    }

    async function send() {
        if (store.generating) {
            // Keep the text: silently swallowing Enter is what makes a second
            // message look lost.
            toast.info("正在生成回复，请等待完成或先停止生成。");
            return;
        }
        const t = text;
        const files = pending;
        if (!t.trim() && !files.length) return;
        text = "";
        pending = [];
        if (fileInput) fileInput.value = "";
        await store.send(
            t,
            files.map((f) => ({ url: f.dataUrl, mediaType: f.mime, filename: f.name, size: f.size }))
        );
    }

    function onKeydown(e: KeyboardEvent) {
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
            e.preventDefault();
            void send();
        }
    }

    $effect(() => {
        if (!textarea) return;
        textarea.style.height = "auto";
        textarea.style.height = Math.min(textarea.scrollHeight, 200) + "px";
    });
</script>

<div
    class="border-t p-3"
    role="region"
    aria-label="消息输入"
    ondragover={(e) => { e.preventDefault(); dragging = true; }}
    ondragleave={() => (dragging = false)}
    ondrop={onDrop}
>
    <div
        class="bg-card flex flex-col gap-2 rounded-xl border p-2 shadow-sm transition-colors {dragging
            ? 'border-primary ring-primary/30 ring-2'
            : 'focus-within:border-ring focus-within:ring-ring/20 focus-within:ring-2'}"
    >
        {#if pending.length}
            <div class="flex flex-wrap gap-2 px-1 pt-1">
                {#each pending as p, i (i)}
                    <div class="bg-muted group relative flex items-center gap-2 rounded-md border px-2 py-1 text-xs">
                        {#if p.type === "image"}
                            <img src={p.dataUrl} alt={p.name} class="size-8 rounded object-cover" />
                        {:else if p.type === "audio"}
                            <AudioLinesIcon class="size-4" />
                        {:else}
                            <VideoIcon class="size-4" />
                        {/if}
                        <span class="max-w-40 truncate">{p.name}</span>
                        <button
                            type="button"
                            class="hover:bg-background rounded-full p-0.5"
                            aria-label={`移除 ${p.name}`}
                            onclick={() => removeFile(i)}
                        >
                            <XIcon class="size-3" />
                        </button>
                    </div>
                {/each}
            </div>
        {/if}

        <Textarea
            bind:ref={textarea}
            bind:value={text}
            rows={1}
            placeholder="输入消息… (Enter 发送，Shift+Enter 换行)"
            class="max-h-48 min-h-10 resize-none border-none bg-transparent shadow-none focus-visible:ring-0 dark:bg-transparent"
            onkeydown={onKeydown}
            onpaste={onPaste}
        />

        <div class="flex items-center gap-2">
            <input
                bind:this={fileInput}
                type="file"
                accept="image/*,audio/*,video/*"
                multiple
                class="hidden"
                onchange={(e) => { void addFiles((e.currentTarget as HTMLInputElement).files); (e.currentTarget as HTMLInputElement).value = ""; }}
            />
            <Button
                variant="ghost"
                size="icon"
                class="size-8"
                onclick={() => fileInput?.click()}
                aria-label="添加图片/音频/视频"
                title="添加图片/音频/视频"
            >
                <PaperclipIcon class="size-4" />
            </Button>
            <div class="flex items-center gap-2">
                <Switch
                    id="thinking-toggle"
                    checked={store.thinking}
                    onCheckedChange={(v) => store.updateParams({ thinking: v })}
                />
                <Label for="thinking-toggle" class="text-muted-foreground text-xs">思考</Label>
            </div>
            <div class="text-muted-foreground ml-auto hidden items-center gap-1 text-xs sm:flex">
                <ImageIcon class="size-3.5" /> 支持图片 / 音频 / 视频
            </div>
            {#if store.generating}
                <Button variant="destructive" size="icon" class="size-8" onclick={() => store.stop()} aria-label="停止生成">
                    <SquareIcon class="size-4" />
                </Button>
            {:else}
                <Button size="icon" class="size-8" onclick={send} aria-label="发送" disabled={!text.trim() && !pending.length}>
                    <SendIcon class="size-4" />
                </Button>
            {/if}
        </div>
    </div>
</div>
