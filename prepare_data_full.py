"""Prepare the full Wikitext-103 training set and the official validation split.

Usage:
  python prepare_data_full.py --out_dir data

Outputs:
  wikitext103_train_full.txt  all training chunks (1600 characters each)
  wikitext103_valid.txt      chunks of the official validation split (never used for training)
"""
import argparse
import os

from datasets import load_dataset


def chunk(text, size=1600, min_len=200):
    out = []
    for i in range(0, len(text), size):
        c = text[i:i + size].strip()
        if len(c) > min_len:
            out.append(c.replace("\n", " "))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for split, name in (("train", "wikitext103_train_full.txt"), ("validation", "wikitext103_valid.txt")):
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
        texts = [t for t in ds["text"] if t and t.strip()]
        chunks = chunk("\n".join(texts))
        path = os.path.join(a.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(chunks) + "\n")
        print(f"{split}: {len(texts)} lines -> {len(chunks)} chunks -> {path}")


if __name__ == "__main__":
    main()
