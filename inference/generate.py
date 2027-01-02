#!/usr/bin/env python3
"""Inference: Sinh văn bản thơ theo chủ đề bằng PhoGPT-4B-Chat (có hỗ trợ nạp LoRA adapter)."""

import argparse
import glob
import os
import shutil

import torch
import transformers.models.llama.modeling_llama as llama_mod
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import HF_MODULES_CACHE

PROMPT_TEMPLATE = "### Câu hỏi: {instruction}\n\n### Trả lời:"


def patch_phogpt_compat(local_dir: str):
    """Vá tương thích PhoGPT (MPT + ALiBi) trên transformers==4.48.3 và Python 3.13."""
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


def load_model(model_repo: str = "vinai/PhoGPT-4B-Chat", local_dir: str = "./PhoGPT-4B-Chat", lora_dir: str = None):
    if not os.path.exists(os.path.join(local_dir, "config.json")):
        snapshot_download(repo_id=model_repo, local_dir=local_dir)
    patch_phogpt_compat(local_dir)

    if lora_dir and not os.path.exists(os.path.join(lora_dir, "adapter_config.json")):
        raise FileNotFoundError(
            f"Không tìm thấy adapter_config.json trong '{lora_dir}'. "
            "Hãy kiểm tra lại RUN_NAME và chắc chắn Cell 5 đã chạy xong tới bước lưu final_adapter."
        )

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

        model = PeftModel.from_pretrained(model, lora_dir)
        model = model.to(dtype=dtype)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate_poem(
    model,
    tokenizer,
    instruction: str,
    context: str = "",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    full_instruction = f"{instruction}\n\nNgữ cảnh:\n{context}" if context else instruction
    prompt = PROMPT_TEMPLATE.format(instruction=full_instruction)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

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
        pad_token_id=pad_id,
    )

    with torch.no_grad():
        try:
            outputs = model.generate(**gen_kwargs, use_cache=True)
        except (AttributeError, TypeError, ValueError):
            outputs = model.generate(**gen_kwargs, use_cache=False)

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    if "### Trả lời:" in decoded:
        result = decoded.split("### Trả lời:", 1)[-1].strip()
    else:
        gen_only = outputs[0][inputs["input_ids"].shape[1] :]
        result = tokenizer.decode(gen_only, skip_special_tokens=True).strip()
    return result


def main():
    parser = argparse.ArgumentParser(description="Sinh thơ theo chủ đề với PhoGPT.")
    parser.add_argument("--instruction", type=str, required=True)
    parser.add_argument("--context", type=str, default="")
    parser.add_argument("--local-dir", type=str, default="./PhoGPT-4B-Chat")
    parser.add_argument("--lora-dir", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    model, tokenizer = load_model(local_dir=args.local_dir, lora_dir=args.lora_dir)
    print(generate_poem(model, tokenizer, args.instruction, args.context, args.max_new_tokens, args.temperature))


if __name__ == "__main__":
    main()
