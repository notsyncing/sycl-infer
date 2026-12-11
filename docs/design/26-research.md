# Research-only FFN capture API (`sycl_infer_research.h`)

This describes the interpretability C API added under `research/`.  It is
**deliberately not part of the inference API**: a normal consumer includes only
`<sycl_infer/sycl_infer.h>` and never sees these symbols.  The header states the
isolation explicitly, the implementation lives outside `src/`, and the test
(`research/test_capi_ffn.cpp`) lives there too.  It links into the same
`libsycl_infer` shared object, so only the include is separate.

## The three layers

| layer | C entry points | needs a model handle? |
|---|---|---|
| capture | `syi_model_capture_ffn` | yes — a generative `syi_model` (a BERT embedding handle is rejected) |
| pattern | `syi_ffn_pattern_create` / `syi_ffn_pattern_top` / `syi_ffn_pattern_destroy` | no — pure host-side math over a captured tensor |
| similarity | `syi_ffn_similarity` | no — turns a pattern into an `[n_texts][n_texts]` `double` matrix |

`include/sycl_infer/sycl_infer_research.h` declares each options struct with a
`struct_size` and `abi_version` and provides an `*_options_init` function, so a
caller compiled against a different struct layout fails with `SYI_UNSUPPORTED`
rather than reading past the struct.  Every library allocation is released with
`syi_free`.

The Python twin is `sycl_infer.research` (`capture_ffn`, `FFNPattern`,
`similarity`, `concept_similarity`).  It is a separate module: importing
`sycl_infer` does not import it.

A fourth, unsupervised layer is exposed from `sycl_infer.research` alongside
the capture/pattern/similarity API.  **All of its math is in C++**
(`research/ffn_concepts.cpp`, behind `syi_ffn_concepts_*` / `syi_ffn_shared` in
the research header); the Python functions in `research.py` are ctypes shims
that only marshal buffers.  There is no numpy dependency anywhere.  It answers
a different question: given a batch of inputs, *which concepts do they share
and with what probability*, without any concept labels.  See *Unsupervised
shared concepts* below.

## Capture (`research/ffn_capture.cpp`)

`syi_model_capture_ffn` is the in-process twin of the `PF_DUMP_FFN` diagnostic.
Each input text is encoded verbatim (no chat template) and prefilled in one
chunk; a text longer than the model's prefill chunk (32 tokens) is rejected.
`options.layer` selects `[0, n_layer)` or `-1` for every layer, and
`token_slot` selects a zero-based token index or `-1` for the last real token.

The result is row-major `[text][layer][gate half (n_ff) || up half (n_ff)]`,
`n_texts * n_layers * 2 * n_ff` floats.  Engine support is deliberately small:
four state fields, one copy in the layer loop, and a forced direct replay
(no recorded command graph) while the capture runs.  A capture is **not**
thread-safe against generation on the same model handle — submit nothing during
it.

## Pattern and similarity (`research/ffn_pattern.cpp`)

The method, per layer:

1. z-score each FFN neuron across the batch of texts (`zscore=1`, the default;
   with a single text the raw activation values are used);
2. take each text's top-`K` neuron ids (`K` defaults to `dim/28`, about 128 for
   `dim = 3584`; `half` selects the gate half, up half, or both);
3. pairwise overlap is the shared fraction of two texts' id sets; its
   enrichment over the chance level `K/dim` maps to
   `score = clip(1 - 1/enrichment, 0, 1)`;
4. the score is averaged over the selected layers.  The diagonal is exactly 1.

A larger batch gives a more stable z-score.  `syi_ffn_pattern_top` can export
the raw ids and z values as flat `[text][layer][K]` arrays, so the similarity
step can be re-run with a different layer subset or chance baseline without a
second capture.

## Unsupervised shared concepts (`research/ffn_concepts.cpp`)

The similarity layer above answers "are these inputs related?" with a single
number.  This layer answers "which *concepts* do they share, and with what
probability?" with no labels and no supervision.  **The algorithm is entirely
C++** (host-side, multi-threaded matrix math, no oneDNN/SYCL): NMF fit,
projection, geometric-mean sharing and BC calibration live in
`research/ffn_concepts.cpp`, exposed through `syi_ffn_concepts_*` and
`syi_ffn_shared` in the research header.  The corresponding Python functions
in `python/sycl_infer/research.py` are ctypes shims with no algorithm and no
third-party dependency; the only engine input is the activation tensor from
`capture_ffn`.  Keep the math on the C++ side — a Python reimplementation is
not an acceptable substitute.

**Fit** (`learn_concepts(activations, words, labels=None, ...)`): a diverse
*background* vocabulary (words and its captured activations, one per input) is
z-scored per neuron and clipped at zero on each of several layers (default
`[2,5,11,19]`; gate half only), the layers are concatenated, and sparse NMF
(`K=24`, L1=0.03, 600 iters) yields `H` — a `concept x neuron` dictionary — and
`W` — how strongly each background word expresses each concept.  Concept labels
are derived *after* the fit from the background words with the largest `W[:,k]`
(optional `labels` supply a category name for auto-naming only; they never
enter the factorization).  A fixed `seed` makes the fit deterministic.

**Infer** (`shared_concepts`, `shared_concept_matrix`, `discover_shared_concepts`):
a new activation batch is projected onto the fixed `H` inside C++ (multiplicative
updates) and normalized per text into a concept distribution `p(t)`.  Each
background concept also has a **chance level** — its mean activation across the
background vocabulary.  A concept counts as shared only when *every* input
expresses it above chance:

```
excess[k]      = max(0, min_t p_t[k] - chance[k])
shared_total   = sum_k excess[k]          # overall shared magnitude
probability[k] = excess[k] / shared_total # meaningful only if shared_total is large
```

`probability` is near 1 only for a concept genuinely shared by all inputs;
`shared_total` is the reliable signal — it is ~0.3–0.8 for near pairs and ~0
for unrelated ones.  The Bhattacharyya coefficient `BC = sum sqrt(prod_t p_t)`
and its background z-score `overlap_z` are still reported for whole-set
similarity.  `discover_shared_concepts` is the one-shot capture + fit + overlaps
wrapper.

**Why excess and not the geometric mean:** an earlier version ranked concepts by
the normalized geometric mean `sqrt(p_i*p_j)/BC`.  For a *dissimilar* pair this
is actively misleading: `剪刀/猫` shared almost nothing (BC 0.15), yet the
geometric-mean list reported `动物 0.68` — because the cat expressed 动物 at 0.79
and the scissors at 0.014, which `sqrt(p_i*p_j)` renormalized into a top result.
Excess-over-chance fixes this: `剪刀/白菜` → `shared_total = 0`, `猫/狗` → 0.77.
The geometric mean is retained only as the BC similarity score, never to
rank or weight individual concepts.

**Why the geometric mean, and why a background vocabulary:** `q` is high for a
concept only when *every* input expresses it; it degrades gracefully to `p(t)`
for a single input and is symmetric and normalized.  Concept identity is only
defined relative to the background — there is no absolute concept space.  A
small background makes NMF unstable: on Qwen3.5-0.8B, ~200+ semantically diverse
words gave 22/24 pure concepts stable across five seeds, while 180 words or `K`
mismatched to the vocabulary collapsed the purity.  The background must be
captured with `layer=-1` and `token_slot=-1`; with the per-prompt slot fix,
inputs of differing token lengths each contribute their own last-token
activation.

**Measured on Qwen3.5-0.8B** (232-word background, `K=24`, layers 2/5/11/19):
`苹果/梨` → fruit 0.79 (BC 0.55, z +1.7), `猫/狗` → animal 0.72 (BC 0.96,
z +3.9), `红/蓝` → color 0.97 (BC 0.83, z +3.2), `桌子/椅子` → furniture 0.89
(BC 0.89, z +3.5), `父/母` → kinship 0.60 (BC 0.87, z +3.4), while
`苹果/石头` has BC 0.37 (z +0.8) and a diffuse distribution.  Concept purity is
an empirical property of the background, not a guarantee; `python/tests/test_concepts.py`
(model-backed, CPU) checks determinism, normalization, auto-labels, pairwise
symmetry, and that near pairs overlap more than far pairs.

### Why one concept dominates — and why finer decomposition did not help

The shared distribution `q` above concentrates on a single concept for most
pairs: e.g. `苹果/梨` → fruit 0.79, the rest ≈ 0.  `shared_concepts` *does*
return top-N; the concentration is a property of the data, not the API.  We
tried to obtain several *significant* common concepts by changing the
decomposition.  All of the following were measured on Qwen3.5-0.8B (captures
under `dev/`, 232-word and a 179-word attribute-orthogonal background) and
**all failed to produce a second significant shared concept**:

* **Finer K** (48 / 64 / 96 / 128) with L1 = 0: entropy stays ≈ 1.2–1.4, the
  extra components are noise; no second concept above 0.1.
* **PCA components** as concept axes (signed / absolute projection): entropy
  rises to 2.9–3.5, but every `q[k]` falls below 0.1 — the axes are mathematical,
  not semantic, so nothing is both significant and nameable.
* **Neuron k-means** (cluster the 14336 gate features, per-word strength =
  mass in a cluster): same — entropy 3.7, no significant shared cluster.
* **No per-word normalization / raw min or geometric joint strength** and
  **per-concept column normalization**: the dominant concept scales up but the
  runner-up stays near zero; `苹果` raw W is C(round)=6.4 + C(yellow)=1.1 while
  `梨` is C(round)=4.1 + C(drink)=4.1 — they genuinely overlap on one axis.
* **Per-layer NMF** (K=12 at layers 0/2/5/8/11/15/19/23): different layers
  give different *instances* of the same class (萝卜/菠菜/西瓜, all fruit/veg),
  not different semantic facets.
* **Attribute-orthogonal vocabulary** (22 groups: shape/taste/color/function/
  material): NMF does isolate attributes (round/sweet/square/cold/metal/...),
  but a given word still loads on only 1–2 of them, so a pair again shares one.

The decisive evidence is nearest-neighbour overlap in the activation space:
`猫/狗` share 23/30 neighbours and `红/蓝` 21/30 (clean single facets), while
`苹果/梨` share only 11/30 and `梨`'s neighbours mix in 羊/肉/熊/茶 — even the
one shared concept is impure.

**A larger model does not fix it.** We repeated the full experiment on
`Qwen3.5-4B-Q4_K_M` (`ggml-org`, 32 layers, `n_ff=9216`, same 232-word
background, K=24, layers 2/5/11/19). Entropy per word rose from ≈1.2 to ≈1.8
and more concepts clear 5% of `q`, but a semantic check shows only the *first*
concept label actually matches both inputs: `苹果/梨` → fruit 0.89 (the rest
are 是非/哺乳/亲属 noise), `猫/狗` → animal 0.38 (the rest 饮品/电器/水产),
`桌子/椅子` → furniture 0.78, `父/母` → kinship 0.60.  A negative pair
`苹果/石头` also shows three >5% concepts with *conflicting* labels, so the
extra mass is noise, not shared semantics.  4B's last-token FFN activation
still encodes one dominant facet per token.

**A different signal source does not fix it either.**  We added
`syi_model_capture_hidden` (`research/ffn_capture.cpp`, engine hook `x_cap_out`
in `graph.cpp`) to capture the per-token residual stream `d_x` at every layer's
input — a richer signal than the single FFN vector.  On GPU (see below) we
captured 231 single-token words and repeated the K=24 / layers 2/5/11/19 NMF.
Concept purity rose slightly (22/24), but sharing stayed single-faceted:
`苹果/梨` → fruit 0.999, `红/蓝` → color 0.996, `桌子/椅子` → furniture 0.883.
The pairs that showed multiple >5% concepts (`猫/狗`, `父/母`) had noise labels
(鸟类/水产/电器/方位), and the negative pair `苹果/石头` showed three — so the
extra mass is noise, exactly as with the FFN signal.  Per-token expansion also
cannot help here: 231/232 words in the vocabulary tokenize to a single token,
so a word's hidden state has no per-token spread to exploit.

**Confirmed at 27B / 35B scale.**  On a separate Arc 140V (Lunar Lake) host, we
captured `capture_hidden` activations for a 168-word background from
`Qwen3.6-35B-A3B` (MoE, 40 layers, `n_embd=2048`) in CPU mode and ran the same
K=24 NMF over the last 8 layers.  Result: `苹果/梨` → fruit 0.93, `猫/狗` →
animal 0.79, `红/蓝` → color 0.80, `桌/椅` → furniture 1.00, `父/母` → kinship
0.62; the secondary concepts are again noise (电器/颜色/方位 labels on unrelated
pairs).  (Pure-GPU 27B fails with DEVICE_LOST/OOM on a single 16 GB card; the
35B hybrid GPU/CPU layer-map generates fast but the research capture helpers
assume a single device and hit DEVICE_LOST, so large-model captures run on CPU.)

**Conclusion: multiple significant common concepts are not attainable from this
family's token representations**, regardless of signal source (last-token FFN or
residual stream), factorization, or model size (0.8B / 4B / 35B-A3B tested).  A
genuinely multi-faceted result would need a model whose token embeddings
separate attributes, or a *sentence-level* input where a concept is distributed
over many tokens.  Do not re-run the algorithm/signal variations above.

**Can sharing rise to a superordinate concept like "object/entity"?**  We tested
two ways on the 179-word attribute vocabulary.  (1) *Coarser NMF* (K=4/6/8)
never produces an "entity vs property" split — the components stay concrete
mixtures (wooden-objects / vegetables / animals / hot-cold).  (2) *Concept-level
grouping*: mapping the 24 concepts onto hand-defined superclasses (entity /
property / action) fails for the very pair it was meant to help — `剪刀` is
encoded as C(能切, "can-cut", a function), not as an entity, so its entity mass
(0.04) is below the background chance (0.19) and `剪刀/猫` share nothing at the
entity level either.  The model simply does not encode "this is a physical
object" as a separable signal in its token activation; `剪刀` *is* "the thing
that cuts".  A real concept hierarchy would require either an external lexical
ontology (not unsupervised) or a model whose representations separate syntax/
ontology from use.  Do not pursue superclass aggregation on these activations.

**Activation-chain trace + literature check (why no earlier/later layer helps).**
We traced the entity signal at every layer 0–23 of the 0.8B FFN activations:
`剪刀`'s entity-layer overlap with `猫` is 0 at all 24 layers (max 0.05 at L12);
its top concept is 能切/方/木质/长 (function/shape) in every layer, never an
entity class.  The relevant literature suggests three places a hypernym
("is-a") signal can live, and we checked the ones reachable here:

* *Representation geometry* — "Hierarchical Concept Geometry in Language
  Models" (arXiv 2605.23821) shows hypernymy emerges in the **leading
  eigenvectors of the embedding/unembedding Gram matrix**, demonstrated on
  Gemma 2B.  We added `syi_model_embedding` (dequantized `tok_embd` rows) and
  ran the same analysis on the 0.8B tied embedding: singular values are flat
  (top PC only 5.6% variance), leading PCs are concrete mixtures (furniture /
  fruit / animals / drinks), and raw-embedding cosine puts `剪刀` next to 刀片/刀
  and `猫` next to 狗/鱼 — still no "object" branch.  At 0.8B scale the spectral
  hierarchy has not formed.
* *Layer position* — "Conceptual Hierarchies within LLMs" (ACL Findings 2026)
  finds fine-grained concepts stored before coarse ones (activation patching,
  61–78%), suggesting superordinates live in **later layers**; the per-layer
  trace above covers all layers and still finds nothing.
* *Neuron/expert sets* — "Analyze the Neurons, not the Embeddings" (2502.15090)
  finds subordinate concepts share neuron/expert sets with their hypernym
  (animal 42%, furniture 70% overlap), but superordinate↔subordinate links are
  *weaker* than subordinate↔subordinate ones; TaxoSAE (2610.31894) and the
  Lattice Representation Hypothesis (2603.01227) recover hierarchies only by
  **training a taxonomy-aware readout** (stacked SAEs / linear attribute
  directions with thresholds) — i.e. injecting the is-a structure, which is
  supervised and out of scope for the unsupervised premise here.

Bottom line: the hypernym signal documented in the literature needs either a
larger model with a developed embedding spectrum or a supervised taxonomy
readout.  Neither is available under the current unsupervised / 0.8B–35B
setup, so "object" as a shared superconcept remains unattainable *from the
activation signal*.

**Asking the model directly — nuanced result.**  A third path bypasses activation
reverse-engineering entirely: prompt the model for the hypernym.  On
`Qwen3.6-35B-A3B`, a direct question ("猫和狗的共同上位概念是什么？") gives
correct, specific answers — 猫/狗 → 哺乳动物, 苹果/梨 → 水果.  For `剪刀/猫`
it answers *"它们没有生物学或逻辑上的共同点……不属于同一个更通用的自然概念
类别"* — i.e. it **defaults to "no shared hypernym"**, matching the activation
finding (shared_total ≈ 0) and our earlier "物体" hypothesis seeming wrong.

**But the superclass exists in the model — it just is not the default answer.**
When the question explicitly offers 物体 ("剪刀和猫都属于物体这个概念吗？"),
the model agrees with a sound justification (*"都具有占据体积和质量的具体
形态"*).  It is not blindly sycophantic: offered an absurd pairing (`剪刀/正义`
as 物体) it refuses (*"正义是抽象的道德或法律概念"*).  Asked to compare, it says
物体/实体 *is* a hypernym of 剪刀/猫 but differs from 水果→苹果 in nature; asked
why it first said "none", it explains that 动物 and 工具 are *"具有实质意义的
单一上位概念"* that cannot cover both, while 物体 is too broad to be informative.
This is exactly Rosch's **basic-level category** effect: the model reasons at
the informative basic level by default and only reaches the abstract superclass
when prompted.  The 0.8B model, by contrast, answers 剪刀/猫 → 生物/动物 (wrong),
consistent with its noisy small-model representation.

**Implication: the limitation is about *default granularity*, not missing
knowledge.**  The hierarchy is in the model's language behavior (promptable) but
not separable in its token activations (FFN/embedding NMF found no such axis).

### Implemented: verbal candidates + member-direction verification

We built the practical hybrid and it works.  A capable model (35B) first names
candidate hypernyms verbally; the activation side then *verifies* them.  The
crucial design point: **do not anchor a concept on the abstract category word
itself**.  When 水果/颜色/饮品/交通工具 are added to the vocabulary as anchor
words, NMF clusters all such abstract category words into one "meta-concept"
dimension (e.g. C(水果/蔬菜/食物/交通工具)) with no discriminative power — verifying
against that anchor gives `excess=0` for every true pair.

Instead, a concept direction is the **mean L2-normalized FFN activation of its
member words** (fruit = apple/pear/banana/...), i.e. the subordinates that
actually share the neurons.  For a query pair, support is the lower of the two
inputs' projections onto that direction, z-scored against all texts; a candidate
is supported when both inputs score above background (z ≳ 1).  This is the
mechanism reported by "Analyze the Neurons, not the Embeddings" (2502.15090).
`syi_ffn_verify` / `research.verify_candidates` implement it in C++.

**Measured on 0.8B (125-word vocabulary incl. hypernym anchors), candidates from
35B:** all six correct pairings verified — 苹果/梨[水果] +1.96, 猫/狗[宠物]
+2.71, 红/蓝[颜色] +2.97, 桌/椅[家具] +3.19, 咖啡/茶[饮品] +3.06,
汽车/火车[交通工具] +3.11 — and both mismatched controls rejected
(剪刀/猫[水果] −0.17, 猫/苹果[水果] −0.11).  The activation signal cannot
*discover* the hypernym on its own, but it cleanly confirms a verbally proposed
one.  This is the recommended workflow; see `python/tests/test_concepts.py`
(`verify_candidates`) and `research/test_capi_ffn.cpp` (`syi_ffn_verify`).

### Implemented: broad superclasses directly from the model (broad_concept)

For **broad** superclasses (物体/实体/存在物) — which activation NMF provably
cannot recover and which `verify_candidates` cannot even score meaningfully
(their "members" are everything) — the only source is the model's language
ability.  `research.broad_concept(model, a, b)` returns the concept plus its
**generation confidence** = `exp(mean token logprob)` of the category name.
Logprobs come from the engine's streaming `submit`/`next` API; the prompt/parse
glue lives in the Python ctypes shim (no research math there).

The prompt is **few-shot** and covers two cases in one call: (1) if one input is
itself a category of the other (红色/颜色, 苹果/水果, 桌子/物体), return that
exact category word; (2) otherwise (剪刀/猫, 苹果/梨, 正义/三角形), return the
broadest common hypernym.  Four in-prompt examples teach both cases.  Several
alternatives were measured and rejected: a strict single-noun zero-shot prompt
gave the broadest hypernym but skipped category words already present in the
input (桌子/物体 → 家具, 猫/动物 → 生物); automatic is-a routing was unreliable
(苹果/梨 misdetected as an instance/category pair); a "verbatim" reinforced
prompt fixed one case but broke another (剪刀/猫 → 动物).  The few-shot prompt
was the only one to get all cases right.  Model-*reported* confidence is never
used — unreliable on exactly the "shared" judgment.

**Measured on 35B-A3B — 12/12 correct** with generation confidence: 红色/颜色 →
颜色 (0.898), 苹果/水果 → 水果 (0.616), 桌子/物体 → 物体 (0.617), 猫/动物 →
动物 (0.740), 愤怒/情绪 → 情绪 (0.656), 直角/角 → 角 (0.551), 苹果/梨 → 水果
(0.590), 红/蓝 → 颜色 (0.632), 剪刀/猫 → 物体 (0.719), 汽车/火车 → 交通工具
(0.590), 正义/三角形 → 概念 (0.644), 猫/狗 → 动物 (0.558).  The 0.8B model is
unreliable (e.g. 剪刀/猫 → 工具), confirming a capable model is required.  This
is the recommended path for broad shared superclasses with a probability, while
`verify_candidates` remains the objective activation check for *specific*
candidate concepts.

### Recommended end-to-end workflow

1. `broad_concept(model, a, b)` → broad superclass + generation confidence
   (model-driven, the only way to get 物体/实体/存在物).
2. `concept_depth(model, word)` → iterative hypernym chain + depth, a *rough*
   breadth proxy (see below).
3. If a specific candidate concept needs an objective activation check,
   `verify_candidates(...)` → z-score support from member directions.
4. Do NOT expect NMF on FFN/embeddings to discover broad hypernyms — measured
   and rejected across K/PCA/k-means/layers/embedding-spectrum/models.

### concept_depth (semantic level depth) — useful chain, imperfect score

`research.concept_depth(model, word)` repeatedly asks for the *immediate*
hypernym and follows the chain until a root (物体/实体/存在物/概念/...) is hit,
the answer repeats, or a step cap is reached.  The **chain output** is the useful
part; `depth = len(chain) - 1` is only a rough breadth proxy.  Measured on
35B-A3B:

```
角    depth=5: 角 → 几何图形 → 图形 → 视觉元素 → 视觉符号 → 符号
数    depth=3: 数 → 数量 → 属性 → 特征
水果  depth=2: 水果 → 食物 → 食品        颜色 depth=2: 颜色 → 属性 → 特征
情绪  depth=2: 情绪 → 心理现象 → 心理活动  家具 depth=2: 家具 → 物品 → 物体
动物  depth=2: 动物 → 生物 → 生命体       物体/实体/存在物/概念 depth=1
```

The ordering is sensible (元级 shallow, 底层 deep), but depth is **not a
calibrated score**: chains terminate at different roots (食品/特征/生命体/事物)
and sometimes early (交通工具 → 运输工具, depth 1), so values are not directly
comparable.  Use the chain qualitatively, not depth numerically.

We also tested two true *fit* measures; both fail on the broad superclasses the
user cares about: **bidirectional entailment** (`P(是|X∈Z) ∧ P(是|Y∈Z)`) and
**contrastive fit** (`P(是|target) − mean P(是|unrelated)`).  On specific
hypernyms they work (水果/颜色/情绪 contrast +0.24…+0.31; wrong 记忆/磁铁→物体
−0.33), but on meta-level hypernyms the model cannot answer "正义属于概念吗"
reliably (contrast −0.29 despite being correct).  Generation logprob measures
certainty, not fit.  **No reliable numeric fit for broad superclasses was found**;
`concept_depth`'s chain is the most useful available signal.

### GPU research configuration (Iris Xe / adl-p)

GPU capture is ~100x faster than CPU and is the practical way to run these
experiments: build `cmake -S . -B build-aot-adlp -DSYCL_INFER_AOT=ON
-DSYCL_INFER_AOT_DEVICE=adl-p -DSYCL_INFER_AOT_JOBS=2` (compile `-j3` to avoid
OOM), then run with `ONEAPI_DEVICE_SELECTOR=level_zero:gpu PF_GEMM_DNNL=0`.
`PF_GEMM_DNNL=0` is **required**: oneDNN's `dnnl_gemm::warmup()` hangs in
`queue.wait()` (a GEM_WAIT on this Level Zero driver) during engine
construction — a JIT binary hangs identically, so this is not an AOT issue.
With it, 0.8B runs ~0.13 s/token and `capture_hidden` 231 words in ~20 s.
The 4B model cannot run on this card at all (a kernel requests a work-group
larger than the 512-item Iris Xe limit), so GPU experiments use 0.8B.

## The C API plane (RPC)

The same probes are also served to other processes by the worker's **C API
plane** (`--capi-port`, `src/server/capi_rpc.cpp`), next to the OpenAI API and
the control plane but with its own port, token and protocol version.  A UI hook
runs in a different process than the worker that holds the model, so this is
how it probes the loaded model instead of loading a second copy.  The plane's
protocol, method table (the `research.*` methods are the C API above) and
configuration are documented in [09-server.md §9](09-server.md); the caller
side is `sycl_infer_ui.plugin.capi` in the UI.

Captures are only safe on a quiesced worker: the capture helpers reset the
engine's per-slot recurrent/conv state and prefix-cache tracking, so the plane
calls `scheduler::quiesce(wait_ms)` (close admission, wait for active sequences,
capture, resume) before any `research.*` capture.

## Verification

`research/test_capi_ffn.cpp` (model-backed, CPU, 0.8B) checks: geometry,
determinism (two captures are byte-identical), finite values, top-id export,
and that semantically near words score higher than far words.  It is kept next
to the research sources in CMake's `test_capi_ffn` target, not under `tests/`,
to keep the research path isolated from the product test surface.

`tests/server/test_capi_rpc.cpp` (model-backed, CPU, 0.8B) drives the C API
plane over its socket protocol: the token handshake, generation (blocking,
streaming and batched), the research methods' geometry, the similarity
matrix's shape and symmetry, and the quiesce contract (a capture on a busy
worker is refused with `wait_ms: 0`, waits with a positive one, and admission
resumes afterwards).

## Invariants

* Do not move the header's contents into `sycl_infer.h` — that would make a
  research probe part of the supported inference ABI.
* Do not add a research entry point to the Python `__init__` re-exports; callers
  import `sycl_infer.research` explicitly.
* Keep all research algorithm code in C++ (`research/*.cpp`); the Python
  `research.py` module is a ctypes shim only.  Do not add a third-party Python
  dependency (numpy, sklearn) for research math, and do not reimplement NMF or
  the sharing score in Python.
* The capture must use the same gate/up packing order as the engine's FFN
  output; reordering it silently invalidates any comparison against
  `PF_DUMP_FFN`.
* The C API plane is not the control plane: do not add lifecycle, memory or
  shutdown methods to it, and do not let one plane's token open the other.
  They are different jobs with different trust.
* Never run a capture without quiescing the scheduler first.  The capture
  helpers reset engine-wide per-slot state; `e.mtx` alone makes that
  race-free, not correct.
