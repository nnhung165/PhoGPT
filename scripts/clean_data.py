#!/usr/bin/env python3
"""P2.1: Chuẩn hóa Unicode NFC, loại bỏ HTML/metadata, lọc văn bản không phải thơ và thơ chất lượng thấp."""

import argparse
import html
import json
import os
import re
import unicodedata
from collections import Counter

import pandas as pd
from tqdm.auto import tqdm

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
META_LINE_RE = re.compile(
    r"^\s*(tác giả|tg|nguồn|sưu tầm|st|thể loại|ngày đăng|bài đăng|trích|copyright)\s*[:\-–].*$",
    re.IGNORECASE,
)
SEP_LINE_RE = re.compile(r"^[\-\*\_\=\~\.\•\#\s]{3,}$")
ONLY_NUM_RE = re.compile(r"^\s*\d+[\.\)\-]*\s*$")
# Tập đầy đủ chữ cái tiếng Việt ở dạng chuẩn hóa NFC
VI_LETTER_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]"
)
WORD_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]+"
)
ALLOWED_PUNCT = set(".,;:!?\"'()[]-–—…/\n ")


def parse_args():
    parser = argparse.ArgumentParser(description="Clean and filter Vietnamese poetry dataset.")
    parser.add_argument("--input-path", type=str, default="data/raw/vietnamese_poem_raw.parquet")
    parser.add_argument("--output-path", type=str, default="data/cleaned/cleaned_poems.parquet")
    parser.add_argument("--report-path", type=str, default="data/cleaned/clean_report.json")
    parser.add_argument("--text-col", type=str, default=None, help="Tên cột nội dung (mặc định tự phát hiện).")
    parser.add_argument("--min-lines", type=int, default=4)
    parser.add_argument("--max-lines", type=int, default=40)
    parser.add_argument("--max-words-per-line", type=int, default=14)
    parser.add_argument("--min-avg-words", type=float, default=3.5)
    parser.add_argument("--max-avg-words", type=float, default=11.0)
    return parser.parse_args()


def clean_text(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFC", html.unescape(raw))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = HTML_TAG_RE.sub("", text)
    text = URL_RE.sub("", text)

    cleaned_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        if META_LINE_RE.match(line) or SEP_LINE_RE.match(line) or ONLY_NUM_RE.match(line):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def evaluate_poem(text: str, args):
    """Kiểm tra tiêu chí thơ sạch. Trả về (ly_do_loai_hoac_None, metrics_dict)."""
    if not text:
        return "empty", None

    non_empty_lines = [ln for ln in text.split("\n") if ln.strip()]
    num_lines = len(non_empty_lines)

    if num_lines < args.min_lines:
        return "too_few_lines", None
    if num_lines > args.max_lines:
        return "too_many_lines", None

    word_counts = [len(WORD_RE.findall(ln)) for ln in non_empty_lines]
    if any(wc == 0 for wc in word_counts):
        return "non_word_line", None

    max_wc = max(word_counts)
    avg_wc = sum(word_counts) / num_lines
    if max_wc > args.max_words_per_line or avg_wc < args.min_avg_words or avg_wc > args.max_avg_words:
        return "not_poem_structure", None

    compact = re.sub(r"\s+", "", text)
    if len(compact) < 30:
        return "too_short_chars", None

    vi_letters = len(VI_LETTER_RE.findall(compact))
    allowed_chars = vi_letters + sum(1 for ch in compact if ch in ALLOWED_PUNCT)
    if vi_letters / len(compact) < 0.78 or allowed_chars / len(compact) < 0.95:
        return "noisy_or_non_vi", None

    letters_only = "".join(VI_LETTER_RE.findall(text))
    if letters_only and sum(c.isupper() for c in letters_only) / len(letters_only) > 0.6:
        return "mostly_uppercase", None

    norm_lines = [ln.lower() for ln in non_empty_lines]
    if len(set(norm_lines)) / num_lines < 0.70:
        return "repetitive_lines", None

    ratio_7 = sum(1 for wc in word_counts if wc == 7) / num_lines
    metrics = {
        "num_lines": num_lines,
        "avg_words_per_line": round(avg_wc, 2),
        "is_7_chu": ratio_7 >= 0.75,
        "is_bat_cu_like": (num_lines == 8 and ratio_7 >= 0.75),
        "is_tu_tuyet_like": (num_lines == 4 and ratio_7 >= 0.75),
    }
    return None, metrics


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.report_path)), exist_ok=True)

    df = pd.read_parquet(args.input_path)
    candidates = ["content", "text", "poem", "body"]
    text_col = args.text_col or next((c for c in candidates if c in df.columns), df.columns[0])
    title_col = next((c for c in ["title", "name", "tieu_de"] if c in df.columns), None)
    genre_col = next((c for c in ["genre", "category", "type", "the_tho"] if c in df.columns), None)
    print(f"Cột được dùng: text_col={text_col}, title_col={title_col}, genre_col={genre_col}")

    stats = Counter()
    kept_records = []
    dropped_samples = {}

    for idx, row in tqdm(enumerate(df.to_dict(orient="records")), total=len(df), desc="Cleaning"):
        cleaned = clean_text(row.get(text_col, ""))
        reason, metrics = evaluate_poem(cleaned, args)
        if reason is not None:
            stats[reason] += 1
            if len(dropped_samples.setdefault(reason, [])) < 5:
                dropped_samples[reason].append(cleaned[:300])
            continue

        stats["kept"] += 1
        rec = {
            "poem_id": f"poem_{idx:06d}",
            "content": cleaned,
            **metrics,
        }
        if title_col and isinstance(row.get(title_col), str):
            rec["title"] = unicodedata.normalize("NFC", row[title_col]).strip()
        if genre_col and isinstance(row.get(genre_col), str):
            rec["genre"] = unicodedata.normalize("NFC", row[genre_col]).strip()
        kept_records.append(rec)

    out_df = pd.DataFrame(kept_records)
    out_df.to_parquet(args.output_path, index=False)

    report = {
        "total_input": len(df),
        "text_col": text_col,
        "title_col": title_col,
        "genre_col": genre_col,
        "stats": dict(stats),
        "dropped_samples": dropped_samples,
    }
    with open(args.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== THỐNG KÊ PHỄU LỌC ===")
    print(f"Tổng đầu vào : {len(df):,}")
    for k, v in stats.most_common():
        print(f"  {k:22s}: {v:,} ({v / len(df) * 100:.2f}%)")
    print(f"\nĐã lưu tập sạch tại : {args.output_path}")
    print(f"Đã lưu báo cáo tại  : {args.report_path}")


if __name__ == "__main__":
    main()
