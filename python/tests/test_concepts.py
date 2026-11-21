"""End-to-end test for unsupervised concept discovery (model-backed, CPU).

    SYCL_INFER_LIB=/path/to/build/libsycl_infer.so.1.0.0 \
        python3 python/tests/test_concepts.py /path/to/Qwen3.5-0.8B-Q4_K_M.gguf

The concept math (NMF, projection, geometric-mean sharing) runs entirely in the
C++ library; this module only checks the ctypes binding, determinism, and that
related inputs share more than unrelated ones.  No third-party dependency.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sycl_infer  # noqa: E402
from sycl_infer import research  # noqa: E402
from sycl_infer.research import capture_ffn, capture_hidden  # noqa: E402

BACKGROUND = {
    "水果": "苹果 梨 香蕉 葡萄 橘子 西瓜 桃子 草莓 樱桃 芒果".split(),
    "动物": "猫 狗 老虎 兔子 狮子 大象 猴子 熊 马 牛 羊 猪 鸟 鹰 鸽子 鱼 鲨鱼 鲸鱼".split(),
    "颜色": "红 蓝 绿 黄 黑 白 紫 橙 灰 棕".split(),
    "亲属": "父 母 兄 弟 姐 妹 爷爷 奶奶 儿子 女儿".split(),
    "情绪": "喜 怒 哀 乐 爱 恨 怕 忧 惊 愁".split(),
    "饮品": "茶 咖啡 牛奶 果汁 水 酒 可乐 汤".split(),
    "家具": "桌子 椅子 床 柜 沙发 书架 凳子 箱子".split(),
    "电器": "冰箱 电视 手机 电脑 洗衣机 空调 灯 电话".split(),
    "交通": "汽车 火车 飞机 船 自行车 公交车 地铁 摩托车".split(),
    "地点": "房子 城市 国家 道路 学校 医院 公园 商店".split(),
    "时间": "昨天 今天 明天 早晨 晚上 上午 下午 春天 冬天 夏天".split(),
    "方位": "上 下 左 右 前 后 内 外 中 东 西 南 北".split(),
    "文艺": "电影 歌曲 音乐 小说 绘画 戏剧 舞蹈 诗歌".split(),
    "自然": "天空 树木 花 草 石头 河流 海洋 太阳 月亮 山".split(),
    "大小": "大 小 多 少 长 短 高 低 重 轻".split(),
    "是非": "是 非 有 无 真 假 对 错 能 会".split(),
}
QUERIES = ["猫", "狗", "苹果", "梨", "石头", "红", "蓝"]


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test_concepts.py <model.gguf>")
        return 2
    model = sycl_infer.Model(
        sys.argv[1], device="cpu", max_seq=128, max_slots=1, n_blocks=32,
        kv_cap_mb=128, cpu_threads=4, prefix_cache=False,
    )
    words = [w for ws in BACKGROUND.values() for w in ws]
    labels = [name for name, ws in BACKGROUND.items() for _ in ws]

    acts = capture_ffn(model, words, layer=-1, token_slot=-1)
    assert acts.n_texts == len(words) and acts.n_layers > 1
    concepts = research.learn_concepts(acts, words, labels, n_concepts=16, seed=1)
    assert concepts.n_concepts == 16 and concepts.n_layers == acts.n_layers
    print(f"concepts fitted: K={concepts.n_concepts}, layers captured={acts.n_layers}")

    # determinism: same seed -> same shared probabilities
    conc2 = research.learn_concepts(acts, words, labels, n_concepts=16, seed=1)
    qacts = capture_ffn(model, QUERIES, layer=-1, token_slot=-1)
    r1 = research.shared_concepts(concepts, qacts, [0, 1], top=5)
    r2 = research.shared_concepts(conc2, qacts, [0, 1], top=5)
    assert [c.probability for c in r1.concepts] == [c.probability for c in r2.concepts], \
        "fixed seed must be deterministic"

    near = research.shared_concepts(concepts, qacts, [0, 1], top=5)   # 猫/狗
    far = research.shared_concepts(concepts, qacts, [2, 4], top=5)    # 苹果/石头
    for r in (near, far):
        probs = [c.probability for c in r.concepts]
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= x <= 1.0 for x in probs)
        assert r.overlap > 0.0
    print(f"猫/狗: overlap={near.overlap:.3f} z={near.overlap_z:+.2f} "
          f"top={[(c.label, round(c.probability, 2)) for c in near.concepts[:3]]}")
    print(f"苹果/石头: overlap={far.overlap:.3f} z={far.overlap_z:+.2f} "
          f"top={[(c.label, round(c.probability, 2)) for c in far.concepts[:3]]}")
    assert near.overlap > far.overlap, (near.overlap, far.overlap)

    multi = research.shared_concepts(concepts, qacts, [0, 1, 3], top=4)  # 猫/狗/梨
    assert multi.indices == (0, 1, 3) and len(multi.concepts) == 4
    assert sum(c.probability for c in multi.concepts) <= 1.0 + 1e-6

    mat = research.shared_concept_matrix(concepts, qacts, top=2)
    assert len(mat) == len(QUERIES) and len(mat[0]) == len(QUERIES)
    assert abs(mat[2][4].overlap - mat[4][2].overlap) < 1e-12  # symmetric

    # convenience one-shot
    concepts2, mat2 = research.discover_shared_concepts(
        model, words[:40], QUERIES[:3], n_concepts=8, top=2)
    assert len(mat2) == 3 and concepts2.n_concepts == 8
    print("discover_shared_concepts OK")

    # per-token residual-stream (d_x) capture: equal-token-count short words
    h = capture_hidden(model, ["苹", "梨", "猫", "狗"])
    assert h.shape[0] == 4 and h.shape[1] > 0 and h.shape[2] > 0 and h.shape[3] > 0
    assert all(x == x for x in h.data[:100])  # finite
    print(f"capture_hidden shape={h.shape}")

    # verify_candidates: model-proposed hypernyms checked via member directions
    vwords = ("苹果 梨 香蕉 葡萄 橘子 西瓜 桃 草莓 樱桃 芒果 "           # fruit
              "猫 狗 兔 鸟 鱼 龟 鼠 马 牛 羊 "                              # animal
              "剪刀 刀 斧 锯 锤 钳 尺 笔 钥匙 "                             # tool
              "红 蓝 绿 黄 黑 白 紫 橙 灰 棕").split()                      # color
    vacts = capture_ffn(model, vwords, layer=-1, token_slot=-1)
    vidx = {w: i for i, w in enumerate(vwords)}
    vlabels = (["水果"] * 10 + ["动物"] * 10 + ["工具"] * 9 + ["颜色"] * 10)
    vc = research.learn_concepts(vacts, vwords, vlabels, n_concepts=10, seed=1)
    groups = [[i for i in range(len(vwords)) if vlabels[i] == lab]
              for lab in ("水果", "动物")]
    pairs = [(vidx["苹果"], vidx["梨"]), (vidx["猫"], vidx["狗"]),
             (vidx["苹果"], vidx["猫"])]
    scores = research.verify_candidates(vc, vacts, groups, pairs)
    assert len(scores) == 3 and all(len(r) == 2 for r in scores)
    assert scores[0][0] > 1.0 and scores[1][1] > 1.0, scores  # correct pairings
    assert scores[2][0] < 1.0, scores  # cross-category rejected
    print(f"verify_candidates OK: {[round(r[0], 2) for r in scores]}")

    # broad_concept: model-driven broad superclass + generation confidence.
    # 0.8B lacks discrimination but the API/logprob plumbing must still work.
    bc = research.broad_concept(model, "剪刀", "猫")
    assert isinstance(bc, research.BroadConcept)
    assert isinstance(bc.text, str) and 0.0 <= bc.confidence <= 1.0
    print(f"broad_concept: {bc.text!r} conf={bc.confidence:.3f}")

    # concept_depth: iterative hypernym chain (0.8B may repeat input -> depth 0,
    # so assert structure only; the meaningful chains were measured on 35B).
    cd = research.concept_depth(model, "水果", max_steps=3)
    assert isinstance(cd, research.ConceptDepth)
    assert cd.chain[0] == "水果" and cd.depth == len(cd.chain) - 1
    print(f"concept_depth: chain={' -> '.join(cd.chain)} (depth={cd.depth})")

    model.close()
    print("test_concepts OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
