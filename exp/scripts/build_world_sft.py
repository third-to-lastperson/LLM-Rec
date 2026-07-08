#!/usr/bin/env python3
"""
从 OneReason_General 造懂世界 SFT 训练数据
输出: diy_dataset/general/data_world.jsonl (Alpaca 格式)

设计原则（按用户"不能乱改"的逻辑）:
  - 不去 think 标签（保持跟 seed 一致）
  - 不改写问题（开放问答就开放问答）
  - 只解析 messages，转 Alpaca 格式
"""

import json
import re
import random
import pandas as pd
from pathlib import Path
import argparse

random.seed(2026)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir",
                        default="/data/wangshaofei/my_project/LLM-Rec/Explorer_LLM_Rec_Competition/data/OneReason_General")
    parser.add_argument("--output",
                        default="/data/wangshaofei/my_project/LLM-Rec/diy_dataset/general/data_world.jsonl")
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--max-input-chars", type=int, default=6000)
    parser.add_argument("--max-output-chars", type=int, default=6000)
    args = parser.parse_args()

    files = sorted(Path(args.input_dir).glob("*.parquet"))
    print(f"找到 {len(files)} 个 parquet")
    print(f"目标: 抽 {args.n_samples} 条")

    all_samples = []
    n_with_think = 0

    for f in files:
        df = pd.read_parquet(f, columns=["uuid", "messages"])
        for _, row in df.iterrows():
            try:
                msgs = json.loads(row["messages"])
                if len(msgs) != 2:
                    continue
                if msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
                    continue

                user_text = msgs[0]["content"][0]["text"].strip()
                asst_text = msgs[1]["content"][0]["text"].strip()

                if not user_text or not asst_text:
                    continue
                if len(user_text) > args.max_input_chars:
                    continue
                if len(asst_text) > args.max_output_chars:
                    continue

                if "<think>" in asst_text:
                    n_with_think += 1

                all_samples.append({
                    "instruction": "",
                    "input": user_text,
                    "output": asst_text,
                    "history": []
                })
            except Exception:
                continue

    total = len(all_samples)
    print(f"过滤后可用样本: {total} (含 think {n_with_think} = {n_with_think/max(1,total)*100:.1f}%)")

    if total > args.n_samples:
        sampled = random.sample(all_samples, args.n_samples)
    else:
        sampled = all_samples

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in sampled:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"OK 写出 {len(sampled)} 条 -> {out_path}")


if __name__ == "__main__":
    main()
