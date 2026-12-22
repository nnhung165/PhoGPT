#!/usr/bin/env python3
"""Chia tập Train / Validation / Test (90% / 5% / 5%) theo bài thơ gốc để chống Data Leakage."""

import argparse
import json
import os
import random

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Split deduplicated poems into train/val/test.")
    parser.add_argument("--input-path", type=str, default="data/cleaned/dedup_poems.parquet")
    parser.add_argument("--output-dir", type=str, default="data/cleaned")
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_parquet(args.input_path)
    records = df.to_dict(orient="records")
    random.Random(args.seed).shuffle(records)

    n = len(records)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)

    splits = {
        "train_poems.jsonl": records[:n_train],
        "val_poems.jsonl": records[n_train : n_train + n_val],
        "test_poems.jsonl": records[n_train + n_val :],
    }

    for fname, rows in splits.items():
        out_path = os.path.join(args.output_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Đã lưu {out_path}: {len(rows):,} bài ({len(rows) / n * 100:.2f}%)")


if __name__ == "__main__":
    main()
