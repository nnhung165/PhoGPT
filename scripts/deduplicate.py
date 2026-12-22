#!/usr/bin/env python3
"""P2.2: Lọc trùng lặp 2 tầng (Exact SHA-256 -> Near-Dedup MinHash LSH)."""

import argparse
import hashlib
import os
import re

import pandas as pd
from datasketch import MinHash, MinHashLSH
from tqdm.auto import tqdm

WORD_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]+"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Deduplicate cleaned Vietnamese poems.")
    parser.add_argument("--input-path", type=str, default="data/cleaned/cleaned_poems.parquet")
    parser.add_argument("--output-path", type=str, default="data/cleaned/dedup_poems.parquet")
    parser.add_argument("--threshold", type=float, default=0.85, help="Ngưỡng Jaccard MinHash LSH.")
    parser.add_argument("--num-perm", type=int, default=64, help="Số hoán vị MinHash (64 tối ưu RAM/tốc độ).")
    parser.add_argument("--shingle-size", type=int, default=3, help="Kích thước n-gram từ.")
    return parser.parse_args()


def normalize_for_hash(text: str) -> str:
    return " ".join(WORD_RE.findall(text.lower()))


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    df = pd.read_parquet(args.input_path)
    records = df.to_dict(orient="records")
    print(f"Đầu vào lọc trùng : {len(records):,} bài")

    # Tầng 1: Exact Deduplication
    seen_hashes = set()
    exact_unique = []
    for rec in records:
        h = hashlib.sha256(normalize_for_hash(rec["content"]).encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            exact_unique.append(rec)

    print(
        f"Sau Exact Dedup   : {len(exact_unique):,} bài "
        f"(loại {len(records) - len(exact_unique):,})"
    )

    # Tầng 2: Near-Deduplication (MinHash LSH)
    lsh = MinHashLSH(threshold=args.threshold, num_perm=args.num_perm)
    dedup_records = []
    k = args.shingle_size

    for rec in tqdm(exact_unique, desc="Near-Dedup (MinHash)"):
        words = WORD_RE.findall(rec["content"].lower())
        shingles = (
            {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
            if len(words) >= k
            else set(words)
        )
        m = MinHash(num_perm=args.num_perm)
        for sh in shingles:
            m.update(sh.encode("utf-8"))

        if not lsh.query(m):
            lsh.insert(rec["poem_id"], m)
            dedup_records.append(rec)

    print(
        f"Sau Near Dedup    : {len(dedup_records):,} bài "
        f"(loại {len(exact_unique) - len(dedup_records):,})"
    )

    out_df = pd.DataFrame(dedup_records)
    out_df.to_parquet(args.output_path, index=False)
    print(f"Đã lưu tập sau lọc trùng tại: {args.output_path}")


if __name__ == "__main__":
    main()
