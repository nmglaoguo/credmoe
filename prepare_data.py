"""下载并准备正式训练语料（wikitext-103）。

输出：<out_dir>/wikitext103.txt（out_dir 默认为 ./data）
- 每行一段，约 512 token（约 1600 字符）分块
- 过滤空行，供 train_lm.py 的 load_dataset("text") 直接加载
"""
import os
import sys

from datasets import load_dataset

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(OUT_DIR, exist_ok=True)

# 1) 探测并下载 wikitext-103 raw
ds = None
for name in ["Salesforce/wikitext", "wikitext"]:
    try:
        ds = load_dataset(name, "wikitext-103-raw-v1", split="train")
        print("[OK] loaded:", name, "| rows =", len(ds))
        break
    except Exception as e:
        print("[FAIL]", name, "->", str(e)[:160])

if ds is None:
    raise SystemExit("无法加载 wikitext-103，请检查网络/数据集 ID")

# 2) 过滤空行
texts = [t for t in ds["text"] if t and t.strip()]
print("[OK] 非空行数:", len(texts))

# 3) 拼接所有文本，按 ~1600 字符分块（约 512 token）
all_text = "\n".join(texts)
print("[OK] 总字符数:", len(all_text))

CHUNK = 1600
chunks = []
for i in range(0, len(all_text), CHUNK):
    chunk = all_text[i:i + CHUNK].strip()
    if len(chunk) > 200:  # 丢弃过短的尾部
        chunks.append(chunk)
print("[OK] 分块数:", len(chunks))

# 4) 写出 txt（每行一块，内部换行替换为空格）
out = os.path.join(OUT_DIR, "wikitext103.txt")
with open(out, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(c.replace("\n", " ") + "\n")
print("[OK] saved:", out, "| 大小:", round(os.path.getsize(out) / 1e6, 1), "MB")

# 5) 粗估 token 数（英文约 1 token ≈ 4 字符）
print("[OK] 估算 token 数(约):", round(len(all_text) / 4 / 1e6, 1), "M")
