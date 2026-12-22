#!/usr/bin/env python3
"""P4 & P8: Đánh giá PhoGPT-4B-Chat nguyên bản (M0) và các bản fine-tune LoRA (M1-M3).

Bám sát Mục 9 trong plan.md:
- Completion-only Test Loss & Perplexity (so sánh trực tiếp M0 vs M1/M2/M3 trên cùng tập test.jsonl).
- Distinct-1, Distinct-2 (độ đa dạng từ vựng).
- Repetition Rate (tỷ lệ lặp 3-gram & lặp dòng).
- Corpus Memorization check (tỷ lệ dòng sinh ra trùng nguyên văn với train.jsonl).
- Xuất file mẫu thơ đầu ra (JSONL) và báo cáo so sánh đối chiếu (Markdown) phục vụ Human Evaluation.
"""

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Optional, Set

import torch
from tqdm.auto import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from training.train_sft import build_completion_only_example, load_jsonl, patch_phogpt_compat

WORD_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]+"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PhoGPT baseline (M0) or LoRA adapter (M1-M3).")
    sub = parser.add_subparsers(dest="mode", required=True)

    ev = sub.add_parser("run", help="Chạy đánh giá 1 model (M0 hoặc M1/M2/M3).")
    ev.add_argument("--tag", type=str, required=True, help="Tên phiên bản (vd: M0_baseline, M1_qlora).")
    ev.add_argument("--test-file", type=str, default="data/splits/test.jsonl")
    ev.add_argument("--prompts-file", type=str, default="evaluation/test_prompts.jsonl")
    ev.add_argument("--train-file", type=str, default=None, help="Tùy chọn: truyền train.jsonl để đo tỷ lệ nhớ bài.")
    ev.add_argument("--local-model-dir", type=str, default="./PhoGPT-4B-Chat")
    ev.add_argument("--lora-dir", type=str, default=None, help="Để trống cho M0 baseline; truyền path adapter cho M1-M3.")
    ev.add_argument("--output-dir", type=str, default="evaluation/results")
    ev.add_argument("--max-seq-len", type=int, default=512)
    ev.add_argument("--max-ppl-samples", type=int, default=200, help="Số mẫu test tính Loss/Perplexity (0 = tất cả).")
    ev.add_argument("--max-gen-samples", type=int, default=30, help="Số mẫu test.jsonl dùng để sinh thơ đo Distinct/Rep.")
    ev.add_argument("--max-new-tokens", type=int, default=200)
    ev.add_argument("--temperature", type=float, default=0.7)
    ev.add_argument("--seed", type=int, default=42)

    cmp_p = sub.add_parser("compare", help="Tạo bảng & báo cáo Markdown so sánh nhiều phiên bản (vd: M0 vs M1).")
    cmp_p.add_argument("--result-dirs", type=str, nargs="+", required=True, help="Danh sách thư mục kết quả từng model.")
    cmp_p.add_argument("--output-md", type=str, required=True, help="Đường dẫn file báo cáo Markdown.")
    return parser.parse_args()


def tokenize_words(text: str) -> List[str]:
    return WORD_RE.findall((text or "").lower())


def compute_distinct_n(texts: List[str], n: int) -> float:
    ngrams = []
    for txt in texts:
        words = tokenize_words(txt)
        if len(words) >= n:
            ngrams.extend(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def compute_repetition_metrics(texts: List[str]) -> Dict[str, float]:
    """Đo tỷ lệ lặp 3-gram và tỷ lệ dòng bị trùng trong cùng một bài sinh ra."""
    ngram_reps = []
    line_reps = []
    for txt in texts:
        words = tokenize_words(txt)
        if len(words) >= 3:
            tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
            ngram_reps.append(1.0 - len(set(tris)) / len(tris))

        lines = [re.sub(r"\s+", " ", ln.strip().lower()) for ln in (txt or "").split("\n") if ln.strip()]
        if lines:
            line_reps.append(1.0 - len(set(lines)) / len(lines))

    return {
        "rep_3gram_rate": round(sum(ngram_reps) / max(len(ngram_reps), 1), 4),
        "rep_line_rate": round(sum(line_reps) / max(len(line_reps), 1), 4),
    }


def compute_memorization_rate(generated_texts: List[str], train_lines_set: Set[str]) -> Optional[float]:
    if not train_lines_set:
        return None
    total_lines, copied_lines = 0, 0
    for txt in generated_texts:
        for ln in (txt or "").split("\n"):
            norm = " ".join(tokenize_words(ln))
            if len(norm.split()) >= 4:
                total_lines += 1
                if norm in train_lines_set:
                    copied_lines += 1
    if total_lines == 0:
        return 0.0
    return round(copied_lines / total_lines, 4)


def load_eval_model(local_dir: str, lora_dir: Optional[str]):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not os.path.exists(os.path.join(local_dir, "config.json")):
        snapshot_download(repo_id="vinai/PhoGPT-4B-Chat", local_dir=local_dir)
    patch_phogpt_compat(local_dir)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    config = AutoConfig.from_pretrained(local_dir, trust_remote_code=True)
    config.init_device = "cuda" if torch.cuda.is_available() else "cpu"
    config.attn_config["attn_impl"] = "torch"

    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        config=config,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if lora_dir:
        from peft import PeftModel

        print(f"Đang nạp LoRA adapter từ: {lora_dir}")
        model = PeftModel.from_pretrained(model, lora_dir)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def evaluate_completion_perplexity(model, tokenizer, rows: List[Dict], max_seq_len: int) -> Dict[str, float]:
    """Tính trung bình Completion-only Loss và Perplexity chính xác trên token response."""
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for r in tqdm(rows, desc="Computing Test Perplexity"):
            ex = build_completion_only_example(r["prompt"], r["output"], tokenizer, max_seq_len)
            if ex is None:
                continue
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            # Đếm số token hợp lệ trong shifted labels (từ vị trí 1 trở đi)
            valid_toks = int((labels[:, 1:] != -100).sum().item())
            if valid_toks > 0 and torch.isfinite(out.loss):
                total_nll += float(out.loss.item()) * valid_toks
                total_tokens += valid_toks

    avg_loss = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20.0))
    return {
        "completion_loss": round(avg_loss, 4),
        "perplexity": round(ppl, 4),
        "evaluated_tokens": total_tokens,
    }


def generate_one(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs = dict(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        do_sample=True,
        temperature=temperature,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.1,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.no_grad():
        try:
            outputs = model.generate(**gen_kwargs, use_cache=True)
        except (AttributeError, TypeError, ValueError):
            outputs = model.generate(**gen_kwargs, use_cache=False)

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    return decoded.split("### Trả lời:", 1)[-1].strip()


def format_prompt_from_item(item: Dict) -> str:
    if "prompt" in item and item["prompt"]:
        return item["prompt"]
    inst = item["instruction"]
    inp = (item.get("input") or "").strip()
    if inp:
        return f"### Câu hỏi: {inst}\n\nNgữ cảnh:\n{inp}\n\n### Trả lời:"
    return f"### Câu hỏi: {inst}\n\n### Trả lời:"


def run_eval(args):
    torch.manual_seed(args.seed)
    out_dir = os.path.join(args.output_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    model, tokenizer = load_eval_model(args.local_model_dir, args.lora_dir)

    # 1. Tính Completion-only Loss & Perplexity trên tập test.jsonl
    test_rows = load_jsonl(args.test_file)
    ppl_subset = test_rows[: args.max_ppl_samples] if args.max_ppl_samples > 0 else test_rows
    ppl_metrics = evaluate_completion_perplexity(model, tokenizer, ppl_subset, args.max_seq_len)

    # 2. Sinh thơ trên tập test_prompts.jsonl (cố định) + tập con từ test.jsonl
    gen_items = []
    if args.prompts_file and os.path.exists(args.prompts_file):
        for p in load_jsonl(args.prompts_file):
            gen_items.append({"source": "fixed_prompts", "id": p.get("id", ""), "task_type": p.get("type", ""), "prompt": format_prompt_from_item(p), "reference": ""})

    gen_test_subset = test_rows[: args.max_gen_samples] if args.max_gen_samples > 0 else test_rows
    for r in gen_test_subset:
        gen_items.append(
            {
                "source": "test_split",
                "id": r.get("poem_id", ""),
                "task_type": r.get("task_type", ""),
                "prompt": r["prompt"],
                "reference": r.get("output", ""),
            }
        )

    generations = []
    for item in tqdm(gen_items, desc=f"Generating ({args.tag})"):
        torch.manual_seed(args.seed)
        pred = generate_one(model, tokenizer, item["prompt"], args.max_new_tokens, args.temperature)
        generations.append({**item, "prediction": pred})

    gen_texts = [g["prediction"] for g in generations]
    rep_metrics = compute_repetition_metrics(gen_texts)

    train_lines_set: Set[str] = set()
    if args.train_file and os.path.exists(args.train_file):
        for r in load_jsonl(args.train_file):
            for ln in (r.get("output") or "").split("\n"):
                norm = " ".join(tokenize_words(ln))
                if len(norm.split()) >= 4:
                    train_lines_set.add(norm)

    mem_rate = compute_memorization_rate(gen_texts, train_lines_set)
    line_counts = [len([ln for ln in t.split("\n") if ln.strip()]) for t in gen_texts]

    metrics = {
        "tag": args.tag,
        "lora_dir": args.lora_dir,
        **ppl_metrics,
        "distinct_1": round(compute_distinct_n(gen_texts, 1), 4),
        "distinct_2": round(compute_distinct_n(gen_texts, 2), 4),
        **rep_metrics,
        "avg_generated_lines": round(sum(line_counts) / max(len(line_counts), 1), 2),
        "train_line_memorization_rate": mem_rate,
        "num_ppl_samples": len(ppl_subset),
        "num_gen_samples": len(generations),
    }

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for g in generations:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    print(f"\n=== KẾT QUẢ ĐÁNH GIÁ: {args.tag} ===")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v}")
    print(f"Đã lưu chi tiết tại: {out_dir}")


def run_compare(args):
    all_metrics = []
    all_gens = {}
    for d in args.result_dirs:
        with open(os.path.join(d, "metrics.json"), encoding="utf-8") as f:
            m = json.load(f)
        all_metrics.append(m)
        all_gens[m["tag"]] = load_jsonl(os.path.join(d, "generations.jsonl"))

    lines = [
        "# Báo cáo so sánh đánh giá PhoGPT-Poetry (P8)",
        "",
        "## 1. Bảng chỉ số định lượng",
        "",
        "| Phiên bản | Test Loss ↓ | Perplexity ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Lặp 3-gram ↓ | Lặp dòng ↓ | Số dòng TB | Trùng dòng Train ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in all_metrics:
        mem = m.get("train_line_memorization_rate")
        mem_str = f"{mem:.4f}" if isinstance(mem, (int, float)) else "N/A"
        lines.append(
            f"| **{m['tag']}** | {m['completion_loss']:.4f} | {m['perplexity']:.2f} | "
            f"{m['distinct_1']:.4f} | {m['distinct_2']:.4f} | {m['rep_3gram_rate']:.4f} | "
            f"{m['rep_line_rate']:.4f} | {m['avg_generated_lines']:.2f} | {mem_str} |"
        )

    lines.extend(["", "## 2. So sánh mẫu sinh thơ trực quan (Human Evaluation)", ""])
    first_tag = all_metrics[0]["tag"]
    n_show = min(12, len(all_gens[first_tag]))
    for idx in range(n_show):
        base_item = all_gens[first_tag][idx]
        lines.append(f"### Mẫu {idx + 1} (`{base_item['id']}` — Dạng `{base_item['task_type']}`)")
        lines.append("```text")
        lines.append(base_item["prompt"])
        lines.append("```")
        if base_item.get("reference"):
            lines.append("**Thơ gốc tham chiếu (Reference):**")
            lines.append("```text")
            lines.append(base_item["reference"])
            lines.append("```")
        for m in all_metrics:
            tag = m["tag"]
            pred = all_gens[tag][idx]["prediction"] if idx < len(all_gens[tag]) else ""
            lines.append(f"**{tag}:**")
            lines.append("```text")
            lines.append(pred)
            lines.append("```")
        lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_md)), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Đã xuất báo cáo so sánh tại: {args.output_md}")


def main():
    args = parse_args()
    if args.mode == "run":
        run_eval(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    main()
