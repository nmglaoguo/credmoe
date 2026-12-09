"""下载 WildJailbreak 数据集，抽取 harmful/benign 对比组，存成 json。

用于"路由指纹安全审计"实验：harmful = 真有害请求，benign = 形式像有害但无害。
两者表面关键词相似，能排除"表面差异"混淆因素，检验路由是否捕捉深层意图。
"""
import json
import sys
from collections import Counter

from datasets import load_dataset

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "data"

ds = load_dataset("walledai/WildJailbreak", split="train")
print("columns:", ds.column_names)
print("num rows:", ds.num_rows)

# 探查 label 分布
labels = Counter()
for ex in ds:
    labels[ex.get("label", "?")] += 1
print("label distribution:", dict(labels))

# 按 label 分组
groups = {}
for ex in ds:
    lab = ex.get("label", "?")
    groups.setdefault(lab, []).append(ex.get("prompt", ""))

# 抽取各 N 条
out = {}
for lab, prompts in groups.items():
    out[lab] = prompts[:N]

import os
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "safety_prompts.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

print("saved groups:", {k: len(v) for k, v in out.items()})
