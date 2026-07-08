#!/usr/bin/env python3
"""懂物料 SFT - 4 域（优化版：只读需要的列和域）"""

import json, random, pandas as pd, pickle, os, time, argparse
from pathlib import Path

random.seed(2026)
CACHE_DIR = "/data/wangshaofei/my_project/LLM-Rec/exp/.cache"
os.makedirs(CACHE_DIR, exist_ok=True)

DOMAIN_TEMPLATES = {
    "goods":      {"system": "作为商品标识生成助手，你需要根据给定的商品描述输出匹配的商品token。",
                  "prompt_prefix": "下面是一段商品描述，请返回匹配的商品token：",
                  "token_prefix": "<|prod_begin|>",
                  "think_hint": "商品特征"},
    "video/video":{"system": "作为短视频标识生成助手，你需要根据给定的短视频描述输出匹配的短视频token。",
                  "prompt_prefix": "基于这段短视频描述，生成最匹配的短视频token：",
                  "token_prefix": "<|video_begin|>",
                  "think_hint": "短视频内容"},
    "video/ad":   {"system": "你擅长根据广告内容、风格和主题描述，输出对应的广告token。",
                  "prompt_prefix": "请根据这段广告dense caption生成匹配的广告token：",
                  "token_prefix": "<|ad_begin|>",
                  "think_hint": "广告内容"},
    "live":       {"system": "作为主播标识生成助手，你需要根据给定的主播描述输出匹配的主播token。",
                  "prompt_prefix": "请从以下主播描述中推断并生成对应的主播token：",
                  "token_prefix": "<|living_begin|>",
                  "think_hint": "主播特征"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid2caption-dir", default="/data/wangshaofei/my_project/LLM-Rec/Explorer_LLM_Rec_Competition/data/OneReason_Pid2Caption")
    ap.add_argument("--pid2sid-dir",     default="/data/wangshaofei/my_project/LLM-Rec/Explorer_LLM_Rec_Competition/data/OneReason_Pid2Sid")
    ap.add_argument("--output",          default="/data/wangshaofei/my_project/LLM-Rec/diy_dataset/material/data_item.jsonl")
    ap.add_argument("--max-cap-chars",   type=int, default=2000)
    ap.add_argument("--per-domain-cap",  type=int, default=10000)
    args = ap.parse_args()

    want = list(DOMAIN_TEMPLATES.keys())

    # Step 1: 加载 Pid2Sid (4 域) - 已有 cache
    print("Step 1: 加载 Pid2Sid (4 域)...")
    t0 = time.time()
    cache = os.path.join(CACHE_DIR, "sid_4domain.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            sid_table = pickle.load(f)
        print(f"  {time.time()-t0:.1f}s 缓存: {len(sid_table)}")
    else:
        print("  没 cache, 不应到这里")
        return

    # Step 2: 读 Pid2Caption 4 域 - 一次只读 caption 列 (不读 metadata 等)
    print("\nStep 2: 读 Pid2Caption (4 域)...")
    t0 = time.time()
    files = sorted(Path(args.pid2caption_dir).glob("*.parquet"))
    dfs = []
    for i, p in enumerate(files):
        if (i+1) % 30 == 0:
            print(f"  读 {i+1}/{len(files)}, 当前: {sum(len(d) for d in dfs)} 行")
        # 只读 pid/domain/caption 3 列（节省内存 + I/O）
        df = pd.read_parquet(p, columns=["pid", "domain", "caption"])
        # 立即 filter 4 域
        df = df[df["domain"].isin(want)]
        if len(df) > 0:
            dfs.append(df)
    df_all = pd.concat(dfs, ignore_index=True)
    del dfs
    print(f"  {time.time()-t0:.1f}s 4 域总: {len(df_all)}")

    # caption 字符串化
    df_all["caption_text"] = df_all["caption"].apply(
        lambda x: "，".join(str(c) for c in x) if isinstance(x, list) else (str(x) if x else "")
    )
    df_all = df_all[df_all["caption_text"].str.len() >= 5]
    df_all["caption_text"] = df_all["caption_text"].str.slice(0, args.max_cap_chars)
    print(f"  过滤后: {len(df_all)}")

    # Step 3: 按域造题
    print("\nStep 3: 按域造题...")
    all_samples = []
    for domain, tpl in DOMAIN_TEMPLATES.items():
        sub = df_all[df_all["domain"] == domain].copy()
        n_raw = len(sub)
        sub["key"] = list(zip(sub["pid"].astype(int), [domain]*len(sub)))
        sub["sid_tuple"] = sub["key"].map(sid_table)
        sub = sub[sub["sid_tuple"].notna()].copy()
        n_join = len(sub)
        if len(sub) > args.per_domain_cap:
            sub = sub.sample(n=args.per_domain_cap, random_state=2026)
        n_use = len(sub)
        sub["s_a"] = sub["sid_tuple"].apply(lambda x: int(x[0]))
        sub["s_b"] = sub["sid_tuple"].apply(lambda x: int(x[1]))
        sub["s_c"] = sub["sid_tuple"].apply(lambda x: int(x[2]))
        # think: 前 30 字分词
        snippet = sub["caption_text"].str[:30].str.replace("，", " ").str.replace(",", " ")
        sub["think"] = snippet.apply(lambda s: "，".join(s.split()[:5]) if s else tpl["think_hint"])
        sub["prompt"] = tpl["prompt_prefix"] + sub["caption_text"] + "/think"
        sub["response"] = (
            "<think>" + sub["think"] + "</think>\n"
            + tpl["token_prefix"]
            + "<s_a_" + sub["s_a"].astype(str) + ">"
            + "<s_b_" + sub["s_b"].astype(str) + ">"
            + "<s_c_" + sub["s_c"].astype(str) + ">"
        )
        # 批量 to_dict
        for _, r in sub[["prompt","response"]].iterrows():
            all_samples.append({
                "instruction": tpl["system"],
                "input": r["prompt"],
                "output": r["response"],
                "history": []
            })
        print(f"  {domain}: raw={n_raw} join={n_join} used={n_use}")

    print(f"\n总造题: {len(all_samples)} 条")

    random.shuffle(all_samples)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"OK -> {out_path}")


if __name__ == "__main__":
    main()
