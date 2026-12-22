#!/usr/bin/env python3
"""P1: Tải và khảo sát raw poetry dataset từ Hugging Face."""

import argparse
import os
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Download raw Vietnamese poetry dataset.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="Libosa2707/vietnamese-poem",
        help="Hugging Face dataset repo ID.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="data/raw/vietnamese_poem_raw.parquet",
        help="Đường dẫn lưu file parquet đầu ra.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Tên split cần tải (mặc định: 'train' hoặc split đầu tiên).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    print(f"Đang tải dataset: {args.dataset}")
    ds = load_dataset(args.dataset)
    print("Splits có sẵn:", ds)

    split_name = args.split or ("train" if "train" in ds else list(ds.keys())[0])
    raw_ds = ds[split_name]

    print(f"\nSplit đang dùng : {split_name}")
    print(f"Tổng số dòng    : {len(raw_ds):,}")
    print(f"Tên các cột     : {raw_ds.column_names}")

    print("\n=== 3 MẪU ĐẦU TIÊN ===")
    for i in range(min(3, len(raw_ds))):
        print(f"\n--- Mẫu {i} ---")
        for k, v in raw_ds[i].items():
            preview = str(v)[:200].replace("\n", " \\n ")
            print(f"  {k}: {preview}")

    raw_ds.to_parquet(args.output_path)
    print(f"\nĐã lưu raw dataset tại: {args.output_path}")


if __name__ == "__main__":
    main()
