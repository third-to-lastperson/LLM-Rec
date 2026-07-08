#!/usr/bin/env python3
"""
从 OneReason_UserProfile 50 万人造懂用户/懂推荐 SFT 训练题
输出: diy_dataset/userprofile/data_xxx.jsonl (Alpaca 格式)

设计原则:
  - 用 Pid2Tag 把 pid 转成文字标签,拼到 think 里(让 think 看起来像人写的)
  - 用 Pid2Sid 把 pid 转成 3 段式 token,作为 output 的最终答案
  - 每个用户随机选 1-2 种 label 造题
  - 用模板式 think(不用 LLM,保持轻量)

支持的 label:
  - next_video      懂推荐-视频
  - next_product    懂推荐-电商
  - next_ad         懂推荐-广告
  - next_live       懂推荐-直播
  - interest        懂用户-兴趣总结
"""

import json
import random
import pandas as pd
from pathlib import Path
import argparse

random.seed(2026)


# Token 前缀
DOMAIN_PREFIX = {
    "goods":      "<|prod_begin|>",
    "video/video": "<|video_begin|>",
    "video/ad":   "<|ad_begin|>",
    "live":       "<|living_begin|>",
}


def load_pid_lookup(dir_path, columns, value_col):
    """加载 (pid, domain) -> value 的查表"""
    parts = sorted(Path(dir_path).glob("*.parquet"))
    table = {}
    for p in parts:
        df = pd.read_parquet(p, columns=["pid", "domain", value_col])
        for _, row in df.iterrows():
            key = (int(row["pid"]), row["domain"])
            table[key] = row[value_col]
    return table


def pid_to_sid_tokens(pid, domain, sid_table):
    """PID + domain -> '<s_a_X><s_b_X><s_c_X>'"""
    if (int(pid), domain) not in sid_table:
        return None
    sid = sid_table[(int(pid), domain)]
    s_a, s_b, s_c = int(sid[0]), int(sid[1]), int(sid[2])
    return f"<s_a_{s_a}><s_b_{s_b}><s_c_{s_c}>"


def get_main_categories(pids, domain, tag_table, top_n=3):
    """从一列 PID 中找主要类目(用 Pid2Tag),返回 ['户外', '钓鱼', ...]"""
    cats = []
    for p in pids:
        key = (int(p), domain)
        if key in tag_table:
            tag = tag_table[key]  # 格式: "大-中-小"
            parts = tag.split("-")
            if parts:
                cats.append(parts[0])  # 取大类
    if not cats:
        return []
    # 统计频率
    from collections import Counter
    counter = Counter(cats)
    return [c for c, _ in counter.most_common(top_n)]


def make_history_text(pids, domain, sid_table, tag_table, max_items=15):
    """拼用户历史行为的 token 序列(可读的)"""
    if pids is None or len(pids) == 0:
        return "", []
    # 限制长度
    pids = [p for p in list(pids)[:max_items] if p is not None]
    items = []
    categories = set()
    for p in pids:
        sid = pid_to_sid_tokens(p, domain, sid_table)
        if sid:
            items.append(f"{DOMAIN_PREFIX[domain]}{sid}")  # noqa
            key = (int(p), domain)
            if key in tag_table:
                cat = tag_table[key].split("-")[0]
                categories.add(cat)
    return ", ".join(items), list(categories)


def make_next_sample(user, label, sid_table, tag_table):
    """根据 label 造一条懂用户/懂推荐 SFT 题"""
    domain_map = {
        "next_video":   ("video/video", "video_sampled_pid_list"),
        "next_ad":      ("video/ad",   "outer_loop_history_action_pid_list_pos"),
        "next_live":    ("live",       "live_hist_author_id_list"),
        "next_product": ("goods",      "ec_item_id_list"),
    }

    if label == "interest":
        # 4 域行为 -> 兴趣总结(文字)
        v_text, v_cats = make_history_text(user.get("video_sampled_pid_list"), "video/video", sid_table, tag_table)
        e_text, e_cats = make_history_text(user.get("ec_item_id_list"), "goods", sid_table, tag_table, max_items=10)
        l_text, l_cats = make_history_text(user.get("live_hist_author_id_list"), "live", sid_table, tag_table, max_items=10)
        a_text, a_cats = make_history_text(user.get("outer_loop_history_action_pid_list_pos"), "video/ad", sid_table, tag_table, max_items=10)

        all_cats = list(set(v_cats + e_cats + l_cats + a_cats))[:5]
        if not all_cats or not v_text:
            return None

        prompt = f"""以下是一个用户的多域历史行为信息:
用户视频行为: 深度观看了 {v_text}
用户购物行为: 购买了 {e_text}
用户直播行为: 观看了 {l_text}
用户广告行为: 转化了 {a_text}

请用一句话总结该用户的核心兴趣偏好:"""

        cats_str = "、".join(all_cats)
        output = f"<think>综合用户在 4 个域的行为,主要关注 {cats_str} 类内容</think>\n该用户对 {cats_str} 类内容高度感兴趣,推荐相似主题"

        return {
            "instruction": "你负责根据用户多域行为理解用户兴趣偏好,并输出该用户在各场景中的目标内容。",
            "input": prompt,
            "output": output,
            "history": []
        }

    if label not in domain_map:
        return None

    target_domain, target_field = domain_map[label]

    # 历史(其他 3 域,不含 target_domain)
    other_fields = [
        ("goods",      "ec_item_id_list"),
        ("video/video","video_sampled_pid_list"),
        ("video/ad",   "outer_loop_history_action_pid_list_pos"),
        ("live",       "live_hist_author_id_list"),
    ]
    other_fields = [(d, f) for d, f in other_fields if d != target_domain]

    hist_parts = []
    all_cats = []
    for d, f in other_fields:
        text, cats = make_history_text(user.get(f), d, sid_table, tag_table, max_items=12)
        if text:
            if d == "goods":
                hist_parts.append(f"用户购物行为: 购买了 {text}")
            elif d == "video/video":
                hist_parts.append(f"用户视频行为: 深度观看了 {text}")
            elif d == "live":
                hist_parts.append(f"用户直播行为: 观看了 {text}")
            elif d == "video/ad":
                hist_parts.append(f"用户广告行为: 转化了 {text}")
            all_cats.extend(cats)

    if not hist_parts:
        return None

    # 目标:从 target_field 选一个 pid
    target_pids = user.get(target_field, [])
    if target_pids is None or len(target_pids) == 0:
        return None
    # 选第一个(简化)
    target_pid = target_pids[0]
    target_token = pid_to_sid_tokens(target_pid, target_domain, sid_table)
    if not target_token or target_token == "":
        return None

    # 用 target_pid 的 tag 加进 think
    target_tag = tag_table.get((int(target_pid), target_domain), "")
    target_cat = target_tag.split("-")[0] if target_tag else ""

    cats_str = "、".join(list(set(all_cats))[:3]) if all_cats else "该用户"
    domain_label = {"next_video":"视频", "next_ad":"广告", "next_live":"直播", "next_product":"商品"}[label]

    prompt = "\n".join(hist_parts) + f"\n\n请预测该用户接下来最可能{('观看' if label=='next_video' else '点击' if label=='next_ad' else '观看' if label=='next_live' else '购买')}的{domain_label}:"

    if target_cat:
        think = f"<think>根据用户在 3 个域的历史行为,主要关注 {cats_str} 类内容,推荐 {target_cat} 相关的{domain_label}</think>"
    else:
        think = f"<think>根据用户在 3 个域的历史行为,主要关注 {cats_str} 类内容,推荐相似主题的{domain_label}</think>"

    output = f"{think}\n{DOMAIN_PREFIX[target_domain]}{target_token}"

    return {
        "instruction": "你负责根据用户多域行为理解用户兴趣偏好,并输出该用户在各场景中的目标内容。",
        "input": prompt,
        "output": output,
        "history": []
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--userprofile-dir",
                        default="/data/wangshaofei/my_project/LLM-Rec/Explorer_LLM_Rec_Competition/data/OneReason_UserProfile")
    parser.add_argument("--pid2sid-dir",
                        default="/data/wangshaofei/my_project/LLM-Rec/Explorer_LLM_Rec_Competition/data/OneReason_Pid2Sid")
    parser.add_argument("--pid2tag-dir",
                        default="/data/wangshaofei/my_project/LLM-Rec/Explorer_LLM_Rec_Competition/data/OneReason_Pid2Tag")
    parser.add_argument("--output",
                        default="/data/wangshaofei/my_project/LLM-Rec/diy_dataset/userprofile/data_userprofile.jsonl")
    parser.add_argument("--n-users", type=int, default=20000,
                        help="抽多少用户造题")
    parser.add_argument("--max-input-chars", type=int, default=4000)
    args = parser.parse_args()

    print("加载 Pid2Sid...")
    sid_table = load_pid_lookup(args.pid2sid_dir, ["pid", "domain", "sid_three"], "sid_three")
    print(f"  共 {len(sid_table)} 条")

    print("加载 Pid2Tag...")
    tag_table = load_pid_lookup(args.pid2tag_dir, ["pid", "domain", "tag_lv3"], "tag_lv3")
    print(f"  共 {len(tag_table)} 条")

    print("读 UserProfile...")
    files = sorted(Path(args.userprofile_dir).glob("*.parquet"))
    users = []
    for f in files:
        df = pd.read_parquet(f)
        for _, row in df.iterrows():
            users.append(row.to_dict())
    print(f"  共 {len(users)} 用户")
    random.shuffle(users)
    users = users[:args.n_users]
    print(f"  抽 {len(users)} 用户造题")

    labels = ["next_video", "next_product", "next_ad", "next_live", "interest"]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_skip = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for u in users:
            # 随机选 1-2 个 label
            n_label = random.choice([1, 2])
            chosen = random.sample(labels, n_label)
            for lab in chosen:
                sample = make_next_sample(u, lab, sid_table, tag_table)
                if sample is None:
                    n_skip += 1
                    continue
                if len(sample["input"]) > args.max_input_chars:
                    n_skip += 1
                    continue
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                n_written += 1
    print(f"OK 写出 {n_written} 条 (跳过 {n_skip}),-> {out_path}")


if __name__ == "__main__":
    main()
