#!/usr/bin/env python3
"""Hỗ trợ lọc tay thủ công trên Google Sheets:
- Mode 'export': Trích tập con ưu tiên (thơ gọn, ưu tiên 7 chữ) ra file CSV (UTF-8-SIG) có cột `keep`.
- Mode 'apply' : Đọc lại file CSV đã lọc tay trên Google Sheets và xuất file parquet sạch cho bước split.
"""

import argparse
import os
import re
import unicodedata

import pandas as pd

KEEP_TRUE_VALUES = {"1", "true", "yes", "y", "keep", "giu", "giữ", "x"}


def parse_args():
    parser = argparse.ArgumentParser(description="Export/apply manual Google Sheets poem review.")
    sub = parser.add_subparsers(dest="mode", required=True)

    exp = sub.add_parser("export", help="Xuất mẫu ưu tiên ra CSV để lọc tay trên Google Sheets.")
    exp.add_argument("--input-path", type=str, default="data/cleaned/dedup_poems.parquet")
    exp.add_argument("--output-csv", type=str, default="data/cleaned/manual_review.csv")
    exp.add_argument("--sample-size", type=int, default=3500, help="Tổng số bài xuất để duyệt tay.")
    exp.add_argument("--max-lines", type=int, default=16, help="Ưu tiên bài gọn (mặc định <= 16 dòng).")
    exp.add_argument("--seed", type=int, default=42)

    app = sub.add_parser("apply", help="Nạp lại file CSV đã lọc tay và xuất parquet.")
    app.add_argument("--reviewed-csv", type=str, default="data/cleaned/manual_review.csv")
    app.add_argument("--dedup-parquet", type=str, default="data/cleaned/dedup_poems.parquet")
    app.add_argument("--output-parquet", type=str, default="data/cleaned/curated_poems.parquet")
    return parser.parse_args()


def sample_priority_poems(df: pd.DataFrame, sample_size: int, max_lines: int, seed: int) -> pd.DataFrame:
    """Lấy mẫu có ưu tiên thơ ngắn gọn hàm súc và tỷ lệ cao thơ 7 chữ (Mục 3.1 plan.md)."""
    pool = df[df["num_lines"] <= max_lines].copy()
    if len(pool) < sample_size:
        pool = df.copy()

    if "genre" not in pool.columns:
        return pool.sample(n=min(sample_size, len(pool)), random_state=seed)

    # Tỷ lệ mục tiêu ưu tiên thơ 7 chữ (đặc biệt bát cú 8x7 & tứ tuyệt 4x7)
    quotas = {
        "7 chu": int(sample_size * 0.55),
        "luc bat": int(sample_size * 0.20),
        "8 chu": int(sample_size * 0.15),
        "5 chu": int(sample_size * 0.08),
        "4 chu": int(sample_size * 0.02),
    }

    parts = []
    used_ids = set()

    for genre, target in quotas.items():
        sub = pool[pool["genre"] == genre]
        if sub.empty or target <= 0:
            continue

        if genre == "7 chu" and {"is_bat_cu_like", "is_tu_tuyet_like"}.issubset(sub.columns):
            # Trong nhóm 7 chữ, ưu tiên 70% là 8x7 / 4x7, 30% còn lại là 7 chữ khác
            classic_7 = sub[sub["is_bat_cu_like"] | sub["is_tu_tuyet_like"]]
            other_7 = sub[~(sub["is_bat_cu_like"] | sub["is_tu_tuyet_like"])]
            n_classic = min(len(classic_7), int(target * 0.70))
            n_other = min(len(other_7), target - n_classic)
            picked = pd.concat(
                [
                    classic_7.sample(n=n_classic, random_state=seed),
                    other_7.sample(n=n_other, random_state=seed),
                ],
                ignore_index=True,
            )
        else:
            picked = sub.sample(n=min(len(sub), target), random_state=seed)

        parts.append(picked)
        used_ids.update(picked["poem_id"].tolist())

    selected = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=pool.columns)

    # Bù thêm nếu chưa đủ sample_size
    remaining = sample_size - len(selected)
    if remaining > 0:
        rest = pool[~pool["poem_id"].isin(used_ids)]
        if not rest.empty:
            extra = rest.sample(n=min(remaining, len(rest)), random_state=seed)
            selected = pd.concat([selected, extra], ignore_index=True)

    return selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def export_csv(args):
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    df = pd.read_parquet(args.input_path)
    selected = sample_priority_poems(df, args.sample_size, args.max_lines, args.seed)

    export_df = pd.DataFrame(
        {
            "poem_id": selected["poem_id"],
            "genre": selected["genre"] if "genre" in selected.columns else "",
            "num_lines": selected["num_lines"],
            "keep": 1,  # Mặc định = 1; khi duyệt trên Google Sheets chỉ cần đổi sang 0 ở bài muốn bỏ
            "topic_hint": "",  # Tùy chọn: ghi chú chủ đề nếu muốn, không bắt buộc
            "content": selected["content"],
        }
    )

    # Dùng utf-8-sig để Google Sheets/Excel hiển thị chuẩn 100% dấu tiếng Việt
    export_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"Đã xuất {len(export_df):,} bài ra: {args.output_csv}")
    if "genre" in selected.columns:
        print("\nPhân bố thể loại trong file duyệt tay:")
        print(selected["genre"].value_counts())


def normalize_edited_poem(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def apply_review(args):
    os.makedirs(os.path.dirname(os.path.abspath(args.output_parquet)), exist_ok=True)

    rev_df = pd.read_csv(args.reviewed_csv, dtype=str, keep_default_na=False)
    if "keep" not in rev_df.columns or "poem_id" not in rev_df.columns:
        raise ValueError("File CSV phải có đủ cột 'poem_id' và 'keep'.")

    keep_mask = rev_df["keep"].str.strip().str.lower().isin(KEEP_TRUE_VALUES)
    kept_rev = rev_df[keep_mask].copy()
    print(f"Tổng dòng trong CSV  : {len(rev_df):,}")
    print(f"Giữ lại (keep=1)     : {len(kept_rev):,} ({len(kept_rev) / max(len(rev_df), 1) * 100:.2f}%)")
    print(f"Loại bỏ (keep=0)     : {len(rev_df) - len(kept_rev):,}")

    base_df = pd.read_parquet(args.dedup_parquet)
    meta_cols = [c for c in base_df.columns if c not in {"content"}]
    merged = kept_rev[["poem_id", "content"] + (["topic_hint"] if "topic_hint" in kept_rev.columns else [])].merge(
        base_df[meta_cols], on="poem_id", how="left"
    )

    merged["content"] = merged["content"].apply(normalize_edited_poem)
    merged = merged[merged["content"].str.len() > 0].drop_duplicates(subset=["poem_id"]).reset_index(drop=True)

    if "topic_hint" in merged.columns:
        merged["topic_hint"] = merged["topic_hint"].str.strip()

    merged.to_parquet(args.output_parquet, index=False)
    print(f"Đã lưu tập lọc tay tại: {args.output_parquet} ({len(merged):,} bài)")


def main():
    args = parse_args()
    if args.mode == "export":
        export_csv(args)
    else:
        apply_review(args)


if __name__ == "__main__":
    main()
