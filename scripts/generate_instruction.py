#!/usr/bin/env python3
"""P3: Reverse Instruction Generation (Poem -> Topic/Instruction) & dựng Instruction Dataset.

Bám sát Mục 4–6 trong plan.md:
- Chạy độc lập trên từng split (train / val / test) đã chia theo poem_id -> 0% Data Leakage.
- Giai đoạn 1 (annotate): Dùng Teacher LLM (Qwen2.5-7B/14B-Instruct, batched trên Colab GPU)
  sinh ngược: quality_score (1-5), topic (Dạng A), instruction_b (Dạng B), instruction_c (Dạng C).
  Có lưu checkpoint liên tục theo từng batch để resume an toàn nếu Colab ngắt.
- Giai đoạn 2 (build): Lọc quality_score, loại bỏ tuyệt đối từ khóa luật thơ (Mục 4.4),
  chia tỷ lệ 30% A / 40% B / 30% C, giữ nguyên chữ thường cho thơ đầu ra,
  và xuất chuẩn định dạng PhoGPT-4B-Chat (Mục 5).
"""

import argparse
import json
import os
import random
import re
from collections import Counter

from tqdm.auto import tqdm

# Các từ khóa luật thơ KHÔNG được phép xuất hiện trong instruction (Mục 4.4 plan.md)
FORBIDDEN_RULE_PATTERNS = [
    r"\bthất ngôn\b",
    r"\bbát cú\b",
    r"\btứ tuyệt\b",
    r"\blục bát\b",
    r"\bsong thất\b",
    r"\bđường luật\b",
    r"\bbằng trắc\b",
    r"\bthanh bằng\b",
    r"\bthanh trắc\b",
    r"\bgieo vần\b",
    r"\bvần bằng\b",
    r"\bvần trắc\b",
    r"\bniêm\b",
    r"\bđối ngẫu\b",
    r"\b\d+\s*(chữ|tiếng|câu|dòng)\b",
    r"\b(bốn|năm|sáu|bảy|tám)\s*(chữ|tiếng|câu|dòng)\b",
]
FORBIDDEN_RULE_RE = re.compile("|".join(FORBIDDEN_RULE_PATTERNS), re.IGNORECASE)

SYSTEM_PROMPT = (
    "Bạn là chuyên gia văn học Việt Nam chuyên xây dựng dữ liệu huấn luyện sinh thơ. "
    "Nhiệm vụ của bạn là đọc một bài thơ tiếng Việt và suy ngược lại chủ đề, chỉ dẫn viết thơ, "
    "và chấm điểm chất thơ.\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. Chỉ tập trung vào CHỦ ĐỀ, HÌNH ẢNH, CẢM XÚC, BỐI CẢNH, PHONG CÁCH diễn đạt.\n"
    "2. TUYỆT ĐỐI KHÔNG nhắc đến thể thơ, số câu, số chữ/tiếng, lục bát, thất ngôn, bát cú, "
    "tứ tuyệt, Đường luật, bằng trắc, gieo vần, niêm, đối hay từ loại.\n"
    "3. Chỉ trả về DUY NHẤT một JSON hợp lệ, không giải thích thêm, với đúng 4 khóa:\n"
    '   - "quality_score": số nguyên từ 1 đến 5 (1-2: vè/lủng củng/sáo rỗng; 3: trung bình; '
    "4: khá giàu hình ảnh, mượt mà; 5: rất giàu chất thơ, súc tích, gợi cảm).\n"
    '   - "topic": cụm danh từ chủ đề ngắn gọn 2–6 từ (ví dụ: "mùa thu quê hương", "nỗi nhớ người xa").\n'
    '   - "instruction_b": một câu chỉ dẫn tự nhiên bằng tiếng Việt yêu cầu viết đoạn thơ theo nội dung, '
    "cảm xúc và hình ảnh của bài thơ (không chép nguyên văn câu thơ, không nhắc luật/số chữ).\n"
    '   - "instruction_c": một câu chỉ dẫn ngắn gọn yêu cầu viết tiếp đoạn thơ theo đúng chủ đề '
    '(ví dụ: "Viết tiếp đoạn thơ về cảnh đêm trăng nơi quê nhà.").'
)

B_TEMPLATES_FALLBACK = [
    "Hãy viết một đoạn thơ về {topic}, sử dụng ngôn ngữ cô đọng và giàu hình ảnh.",
    "Viết một bài thơ mang cảm xúc lắng đọng về chủ đề {topic}.",
    "Sáng tác một đoạn thơ giàu chất trữ tình về {topic}.",
]

C_TEMPLATES_FALLBACK = [
    "Viết tiếp đoạn thơ về chủ đề {topic}.",
    "Hãy tiếp nối đoạn thơ sau theo mạch cảm xúc về {topic}.",
]


def parse_args():
    parser = argparse.ArgumentParser(description="P3: Reverse Instruction Generation for PhoGPT Poetry.")
    sub = parser.add_subparsers(dest="mode", required=True)

    # Mode 1: Annotate raw split poems with Teacher LLM
    ann = sub.add_parser("annotate", help="Chạy Teacher LLM sinh ngược topic/instruction + quality_score.")
    ann.add_argument("--input-jsonl", type=str, required=True, help="File *_poems.jsonl từ bước P2.")
    ann.add_argument("--output-jsonl", type=str, required=True, help="File *_annotated.jsonl lưu checkpoint.")
    ann.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ann.add_argument("--batch-size", type=int, default=0, help="0 = tự chọn theo VRAM GPU.")
    ann.add_argument("--load-in-4bit", action="store_true", help="Ép bật 4-bit quantization (tự bật trên T4).")
    ann.add_argument("--max-poems", type=int, default=0, help="Giới hạn số bài xử lý (0 = xử lý toàn bộ file).")
    ann.add_argument("--max-new-tokens", type=int, default=220)
    ann.add_argument("--seed", type=int, default=42)

    # Mode 2: Build final PhoGPT SFT dataset (30% A / 40% B / 30% C)
    bld = sub.add_parser("build", help="Từ *_annotated.jsonl tạo file SFT chuẩn format PhoGPT-4B-Chat.")
    bld.add_argument("--input-jsonl", type=str, required=True, help="File *_annotated.jsonl.")
    bld.add_argument("--output-jsonl", type=str, required=True, help="File SFT đầu ra (train/validation/test.jsonl).")
    bld.add_argument("--min-quality", type=int, default=3, help="Điểm chất thơ tối thiểu (1-5).")
    bld.add_argument("--max-output-lines", type=int, default=16, help="Số dòng tối đa cho mỗi output thơ.")
    bld.add_argument("--max-samples", type=int, default=0, help="Giới hạn số mẫu đầu ra (0 = giữ tất cả).")
    bld.add_argument(
        "--samples-per-poem",
        type=int,
        default=1,
        choices=[1, 3],
        help="1 = mỗi bài 1 dạng theo tỷ lệ 30/40/30; 3 = tạo đủ cả A, B, C cho mỗi bài (dùng khi ít bài).",
    )
    bld.add_argument("--ratio-a", type=float, default=0.30)
    bld.add_argument("--ratio-b", type=float, default=0.40)
    bld.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: str):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_json_object(raw_text: str):
    """Trích xuất JSON an toàn từ output của Teacher LLM."""
    text = raw_text.strip()
    # Bỏ markdown code fence nếu có
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Tìm block {...} đầu tiên
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def sanitize_instruction(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip("'")
    return text


def has_forbidden_rule_terms(text: str) -> bool:
    return bool(FORBIDDEN_RULE_RE.search(text or ""))


def build_user_prompt(poem: dict) -> str:
    content = poem["content"]
    # Nếu bài quá dài, lấy 16 dòng đầu để Teacher đọc nhanh và tập trung ý chính
    lines = [ln for ln in content.split("\n") if ln.strip()]
    snippet = "\n".join(lines[:16])
    hint = (poem.get("topic_hint") or "").strip()
    hint_line = f"\nGợi ý chủ đề có sẵn (tham khảo): {hint}" if hint else ""
    return f"Bài thơ:\n{snippet}{hint_line}\n\nHãy trả về JSON đúng 4 khóa theo quy tắc."


def load_teacher_model(model_name: str, force_4bit: bool, requested_bs: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA (T4 / L4 / A100) trên Colab để chạy chế độ annotate.")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    is_14b = "14b" in model_name.lower() or "14B" in model_name
    use_4bit = force_4bit or (vram_gb < 19.0) or (is_14b and vram_gb < 34.0)

    if requested_bs > 0:
        batch_size = requested_bs
    elif vram_gb >= 35.0:
        batch_size = 16 if is_14b else 32
    elif vram_gb >= 20.0:
        batch_size = 8 if is_14b else 16
    else:
        batch_size = 8

    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Model: {model_name}")
    print(f"Chế độ: {'4-bit NF4' if use_4bit else 'bfloat16'} | batch_size={batch_size}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_kwargs = {"device_map": "auto"}

    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        model_kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    return model, tokenizer, batch_size


def run_annotate(args):
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    poems = load_jsonl(args.input_jsonl)
    if args.max_poems > 0:
        poems = poems[: args.max_poems]

    existing = load_jsonl(args.output_jsonl)
    done_ids = {r["poem_id"] for r in existing}
    pending = [p for p in poems if p["poem_id"] not in done_ids]

    print(f"Tổng bài đầu vào : {len(poems):,}")
    print(f"Đã có checkpoint : {len(done_ids):,}")
    print(f"Còn cần xử lý    : {len(pending):,}")

    if not pending:
        print("Tất cả bài thơ đã được annotate xong!")
        return

    model, tokenizer, batch_size = load_teacher_model(args.model_name, args.load_in_4bit, args.batch_size)
    ok_count, fail_count = 0, 0

    with open(args.output_jsonl, "a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(pending), batch_size), desc="Annotating"):
            batch = pending[start : start + batch_size]
            prompts = []
            for p in batch:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(p)},
                ]
                prompts.append(
                    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                )

            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
                model.device
            )
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            gen_tokens = outputs[:, input_len:]
            decoded_list = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for poem, raw_out in zip(batch, decoded_list):
                parsed = extract_json_object(raw_out)
                if parsed is None:
                    fail_count += 1
                    record = {
                        **poem,
                        "parse_ok": False,
                        "quality_score": 0,
                        "topic": "",
                        "instruction_b": "",
                        "instruction_c": "",
                        "raw_teacher_output": raw_out[:500],
                    }
                else:
                    ok_count += 1
                    try:
                        qscore = int(parsed.get("quality_score", 3))
                    except (TypeError, ValueError):
                        qscore = 3
                    qscore = max(1, min(5, qscore))

                    record = {
                        **poem,
                        "parse_ok": True,
                        "quality_score": qscore,
                        "topic": sanitize_instruction(parsed.get("topic", "")),
                        "instruction_b": sanitize_instruction(parsed.get("instruction_b", "")),
                        "instruction_c": sanitize_instruction(parsed.get("instruction_c", "")),
                    }

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"\nHoàn tất annotate! Parse thành công: {ok_count:,} | Lỗi JSON: {fail_count:,}")
    print(f"Đã lưu tại: {args.output_jsonl}")


def trim_poem_lines(content: str, max_lines: int) -> str:
    """Giữ bài thơ gọn trong max_lines dòng (ưu tiên cắt theo khổ nếu vượt ngưỡng)."""
    lines = content.split("\n")
    non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(non_empty_indices) <= max_lines:
        return content.strip()

    # Cắt ở dòng thứ max_lines (chọn bội số 4 gần nhất để không cụt giữa khổ)
    cut_target = max(4, (max_lines // 4) * 4)
    last_idx = non_empty_indices[min(cut_target, len(non_empty_indices)) - 1]
    return "\n".join(lines[: last_idx + 1]).strip()


def split_context_continuation(content: str, rng: random.Random):
    """Tách bài thơ thành (context, continuation) cho Dạng C mà không cắt giữa dòng."""
    non_empty = [ln.strip() for ln in content.split("\n") if ln.strip()]
    n = len(non_empty)
    if n < 4:
        return None, None

    # Chọn điểm cắt tự nhiên: 1-2 dòng cho bài 4 dòng; 2 hoặc 4 dòng cho bài dài hơn
    if n <= 4:
        k = rng.choice([1, 2])
    elif n <= 8:
        k = rng.choice([2, 4])
    else:
        k = rng.choice([2, 4])

    context = "\n".join(non_empty[:k])
    continuation = "\n".join(non_empty[k:])
    return context, continuation


def format_phogpt_sample(poem_id: str, task_type: str, instruction: str, inp: str, output: str, quality_score: int):
    """Đóng gói mẫu đúng format Mục 4 & Mục 5 trong plan.md (giữ nguyên chữ thường cho output thơ)."""
    if task_type == "C" and inp:
        prompt = f"### Câu hỏi: {instruction}\n\nNgữ cảnh:\n{inp}\n\n### Trả lời:"
    else:
        prompt = f"### Câu hỏi: {instruction}\n\n### Trả lời:"

    # Giữ nguyên output chữ thường như đã chốt để đồng bộ với Khối 0/2
    clean_output = output.strip()
    return {
        "poem_id": poem_id,
        "task_type": task_type,
        "quality_score": quality_score,
        "instruction": instruction,
        "input": inp,
        "output": clean_output,
        "prompt": prompt,
        "text": f"{prompt} {clean_output}",
    }


def make_task_sample(row: dict, task_type: str, max_output_lines: int, rng: random.Random):
    topic = sanitize_instruction(row.get("topic", ""))
    inst_b = sanitize_instruction(row.get("instruction_b", ""))
    inst_c = sanitize_instruction(row.get("instruction_c", ""))

    # Bỏ qua nếu topic trống hoặc chứa từ khóa luật thơ bị cấm (Mục 4.4)
    if not topic or has_forbidden_rule_terms(topic):
        return None

    # Nếu instruction B/C lỡ nhắc luật thơ -> dùng fallback sạch từ topic
    if not inst_b or has_forbidden_rule_terms(inst_b):
        inst_b = rng.choice(B_TEMPLATES_FALLBACK).format(topic=topic)
    if not inst_c or has_forbidden_rule_terms(inst_c):
        inst_c = rng.choice(C_TEMPLATES_FALLBACK).format(topic=topic)

    poem_text = trim_poem_lines(row["content"], max_output_lines)
    qscore = int(row.get("quality_score", 3))

    if task_type == "A":
        # Viết hoa chữ cái đầu chủ đề ngắn cho tự nhiên (output thơ vẫn giữ nguyên chữ thường)
        topic_display = topic[0].upper() + topic[1:] if topic else topic
        return format_phogpt_sample(row["poem_id"], "A", topic_display, "", poem_text, qscore)

    if task_type == "B":
        return format_phogpt_sample(row["poem_id"], "B", inst_b, "", poem_text, qscore)

    if task_type == "C":
        ctx, cont = split_context_continuation(poem_text, rng)
        if not ctx or not cont:
            return None
        return format_phogpt_sample(row["poem_id"], "C", inst_c, ctx, cont, qscore)

    return None


def run_build(args):
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    rng = random.Random(args.seed)

    rows = load_jsonl(args.input_jsonl)
    valid = [
        r
        for r in rows
        if r.get("parse_ok", False) and int(r.get("quality_score", 0)) >= args.min_quality
    ]
    rng.shuffle(valid)

    samples = []
    skipped = 0

    if args.samples_per_poem == 3:
        for row in valid:
            for t in ("A", "B", "C"):
                s = make_task_sample(row, t, args.max_output_lines, rng)
                if s is not None:
                    samples.append(s)
                else:
                    skipped += 1
    else:
        n = len(valid)
        n_a = int(round(n * args.ratio_a))
        n_b = int(round(n * args.ratio_b))
        task_plan = ["A"] * n_a + ["B"] * n_b + ["C"] * max(0, n - n_a - n_b)
        rng.shuffle(task_plan)

        for row, t in zip(valid, task_plan):
            s = make_task_sample(row, t, args.max_output_lines, rng)
            if s is not None:
                samples.append(s)
            else:
                skipped += 1

    rng.shuffle(samples)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    type_counts = Counter(s["task_type"] for s in samples)
    q_counts = Counter(s["quality_score"] for s in samples)

    print(f"=== KẾT QUẢ DỰNG SFT DATASET ({args.output_jsonl}) ===")
    print(f"Đầu vào annotated : {len(rows):,}")
    print(f"Đạt quality >= {args.min_quality}  : {len(valid):,}")
    print(f"Bị loại (lỗi/luật): {skipped:,}")
    print(f"Tổng mẫu SFT xuất : {len(samples):,}")
    for t in ("A", "B", "C"):
        c = type_counts[t]
        pct = (c / len(samples) * 100) if samples else 0.0
        print(f"  Dạng {t}: {c:,} ({pct:.1f}%)")
    print("Phân bố quality_score:", dict(sorted(q_counts.items())))


def main():
    args = parse_args()
    if args.mode == "annotate":
        run_annotate(args)
    else:
        run_build(args)


if __name__ == "__main__":
    main()
