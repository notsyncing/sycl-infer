<script lang="ts">
    interface Props {
        values: number[];
        width?: number;
        height?: number;
        class?: string;
    }

    let { values, width = 120, height = 28, class: className = "" }: Props = $props();

    const path = $derived.by(() => {
        const vals = values.length ? values.map((v) => Number(v) || 0) : [0];
        const max = Math.max(...vals, 1);
        const step = vals.length > 1 ? width / (vals.length - 1) : width;
        const pts = vals.map((v, i) => {
            const x = i * step;
            const y = height - (v / max) * (height - 2) - 1;
            return `${x.toFixed(2)},${y.toFixed(2)}`;
        });
        return `M${pts.join(" L")}`;
    });
</script>

<svg
    class="text-primary/80 {className}"
    {width}
    {height}
    viewBox="0 0 {width} {height}"
    preserveAspectRatio="none"
    aria-hidden="true"
>
    <path d={path} fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
</svg>
