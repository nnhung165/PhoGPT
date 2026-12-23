#!/usr/bin/env python3
"""P5-P7: Fine-tune vinai/PhoGPT-4B-Chat bằng SFT + QLoRA 4-bit với Completion-only CLM Loss.

Bám sát Mục 5 & Mục 7 trong plan.md:
- Tự vá tương thích PhoGPT (MPT + ALiBi) trên Colab Python 3.13 + transformers==4.48.3.
- Kiểm tra và tự phát hiện đúng `target_modules` thực tế của PhoGPT trước khi gắn LoRA.
- Áp dụng Completion-only CLM Loss chính xác theo ranh giới token:
  Instruction/Prompt tokens -> -100 | Response + EOS tokens -> token_id | Padding -> -100.
- Hỗ trợ lưu checkpoint & resume trực tiếp trên Google Drive.
"""

import argparse
import glob
import json
import os
import shutil
import sys
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import yaml

# Đảm bảo import được từ thư mục gốc repo khi chạy `python training/train_sft.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune PhoGPT-4B-Chat with QLoRA + Completion-only Loss.")
    parser.add_argument("--config", type=str, default="configs/qlora_config.yaml")
    parser.add_argument("--train-file", type=str, default="data/splits/train.jsonl")
    parser.add_argument("--val-file", type=str, default="data/splits/validation.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/phogpt-qlora-m1")
    parser.add_argument("--local-model-dir", type=str, default="./PhoGPT-4B-Chat")
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Tự động tiếp tục từ checkpoint mới nhất trong output-dir.")
    parser.add_argument("--inspect-only", action="store_true", help="Chỉ kiểm tra kiến trúc linear modules của PhoGPT rồi thoát.")
    return parser.parse_args()


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def patch_phogpt_compat(local_dir: str):
    """Vá tương thích PhoGPT (MPT + ALiBi) trên transformers==4.48.3."""
    import transformers.models.llama.modeling_llama as llama_mod
    from transformers.dynamic_module_utils import HF_MODULES_CACHE

    if not hasattr(llama_mod, "LlamaDynamicNTKScalingRotaryEmbedding"):
        llama_mod.LlamaDynamicNTKScalingRotaryEmbedding = llama_mod.LlamaRotaryEmbedding
    if not hasattr(llama_mod, "LlamaLinearScalingRotaryEmbedding"):
        llama_mod.LlamaLinearScalingRotaryEmbedding = llama_mod.LlamaRotaryEmbedding

    triton_file = os.path.join(local_dir, "flash_attn_triton.py")
    if not os.path.exists(triton_file):
        open(triton_file, "w").close()

    mod_name = os.path.basename(os.path.abspath(local_dir))
    cache_mod_dir = os.path.join(HF_MODULES_CACHE, "transformers_modules", mod_name)
    os.makedirs(cache_mod_dir, exist_ok=True)
    for py_file in glob.glob(os.path.join(local_dir, "*.py")):
        shutil.copy2(py_file, cache_mod_dir)


def detect_linear_target_modules(model: nn.Module) -> List[str]:
    """Kiểm tra kiến trúc thực tế của PhoGPT để lấy danh sách tên lớp Linear hợp lệ cho LoRA."""
    import bitsandbytes as bnb

    linear_types = (nn.Linear, bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)
    found = set()
    for name, module in model.named_modules():
        if isinstance(module, linear_types):
            leaf = name.split(".")[-1]
            if leaf not in {"lm_head", "wte", "embed_tokens"}:
                found.add(leaf)
    return sorted(found)


def build_completion_only_example(prompt: str, output: str, tokenizer, max_seq_len: int):
    """Tokenize tách biệt prompt và output để gán labels=-100 chính xác cho toàn bộ prompt."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    eos_id = tokenizer.eos_token_id
    output_ids = tokenizer.encode(" " + output.strip(), add_special_tokens=False)
    if eos_id is not None and (not output_ids or output_ids[-1] != eos_id):
        output_ids = output_ids + [eos_id]

    input_ids = prompt_ids + output_ids
    labels = [-100] * len(prompt_ids) + output_ids

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    # Bỏ qua mẫu nếu prompt quá dài khiến không còn token response nào để tính loss
    if not any(lbl != -100 for lbl in labels):
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class CompletionOnlyDataset(torch.utils.data.Dataset):
    def __init__(self, rows: List[Dict], tokenizer, max_seq_len: int):
        self.examples = []
        skipped = 0
        for r in rows:
            ex = build_completion_only_example(r["prompt"], r["output"], tokenizer, max_seq_len)
            if ex is None:
                skipped += 1
            else:
                self.examples.append(ex)
        if skipped > 0:
            print(f"[Cảnh báo] Đã bỏ {skipped} mẫu quá dài vượt quá max_seq_len={max_seq_len}.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


@dataclass
class CompletionOnlyDataCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def find_latest_checkpoint(output_dir: str):
    if not os.path.isdir(output_dir):
        return None
    ckpts = []
    for name in os.listdir(output_dir):
        if name.startswith("checkpoint-"):
            full = os.path.join(output_dir, name)
            if os.path.isdir(full):
                try:
                    step = int(name.split("-")[-1])
                    ckpts.append((step, full))
                except ValueError:
                    pass
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    quant_cfg = cfg["quantization"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]

    max_seq_len = args.max_seq_len or train_cfg["max_seq_len"]
    num_epochs = args.epochs or train_cfg["num_train_epochs"]
    lr = args.lr or float(train_cfg["learning_rate"])
    batch_size = args.batch_size or train_cfg["per_device_train_batch_size"]
    grad_accum = args.grad_accum or train_cfg["gradient_accumulation_steps"]
    lora_r = args.lora_r or lora_cfg["r"]
    lora_alpha = args.lora_alpha or lora_cfg["lora_alpha"]
    save_steps = args.save_steps or train_cfg["save_steps"]
    eval_steps = args.eval_steps or train_cfg["eval_steps"]

    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA (T4 / L4 / A100) để fine-tune PhoGPT bằng QLoRA.")

    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)} | Precision: {'bf16' if use_bf16 else 'fp16'}")

    # 1. Tải model về thư mục local trên Colab (tránh lỗi dynamic module)
    local_dir = args.local_model_dir
    if not os.path.exists(os.path.join(local_dir, "config.json")):
        print(f"Đang tải {model_cfg['name']} về {local_dir} ...")
        snapshot_download(repo_id=model_cfg["name"], local_dir=local_dir)
    patch_phogpt_compat(local_dir)

    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(local_dir, trust_remote_code=True)
    config.attn_config["attn_impl"] = model_cfg.get("attn_impl", "torch")
    config.use_cache = False  # Tắt KV cache khi train với gradient checkpointing

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        config=config,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # 2. Kiểm tra kiến trúc thực tế của PhoGPT để chốt target_modules cho LoRA (Mục 7.1)
    detected_modules = detect_linear_target_modules(model)
    print("Các lớp Linear thực tế phát hiện trong PhoGPT:", detected_modules)
    if args.inspect_only:
        return

    configured_targets = lora_cfg.get("target_modules", [])
    valid_targets = [m for m in configured_targets if m in detected_modules]
    target_modules = valid_targets if valid_targets else detected_modules
    print("Sử dụng LoRA target_modules:", target_modules)

    supports_gc = bool(getattr(model, "supports_gradient_checkpointing", False))
    print(f"Gradient checkpointing: {'bật' if supports_gc else 'tắt (MPTForCausalLM không hỗ trợ)'}")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=supports_gc)
    if supports_gc and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 3. Chuẩn bị dataset với Completion-only Loss
    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    train_ds = CompletionOnlyDataset(train_rows, tokenizer, max_seq_len)
    val_ds = CompletionOnlyDataset(val_rows, tokenizer, max_seq_len)
    print(f"Dataset sẵn sàng: train={len(train_ds):,} | val={len(val_ds):,} | max_seq_len={max_seq_len}")

    # Kiểm tra nhanh 1 mẫu đầu tiên để xác nhận masking -100 hoạt động đúng
    sample0 = train_ds[0]
    n_prompt_masked = sum(1 for x in sample0["labels"] if x == -100)
    n_resp_active = sum(1 for x in sample0["labels"] if x != -100)
    print(f"Kiểm tra Completion-only mẫu 0: prompt_masked={n_prompt_masked} tokens | response_loss={n_resp_active} tokens")

    os.makedirs(args.output_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=train_cfg.get("logging_steps", 20),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=train_cfg.get("save_total_limit", 3),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=supports_gc,
        report_to="tensorboard",
        logging_dir=os.path.join(args.output_dir, "tb_logs"),
        seed=train_cfg.get("seed", 42),
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CompletionOnlyDataCollator(pad_token_id=tokenizer.pad_token_id),
    )

    resume_ckpt = find_latest_checkpoint(args.output_dir) if args.resume else None
    if resume_ckpt:
        print(f"Tiếp tục huấn luyện từ checkpoint: {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    # 4. Lưu adapter LoRA cuối cùng (best checkpoint) và log tổng kết
    final_dir = os.path.join(args.output_dir, "final_adapter")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    eval_metrics = trainer.evaluate()
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model": model_cfg["name"],
                "target_modules": target_modules,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "learning_rate": lr,
                "epochs": num_epochs,
                "final_eval": eval_metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nHoàn tất fine-tune! Adapter tốt nhất đã lưu tại: {final_dir}")
    print("Validation metrics:", eval_metrics)


if __name__ == "__main__":
    main()
