# PhoGPT-Poetry — Khối 1: Sinh văn bản thơ tiếng Việt theo chủ đề

Dự án fine-tune [**`vinai/PhoGPT-4B-Chat`**](https://huggingface.co/vinai/PhoGPT-4B-Chat) bằng **Supervised Fine-tuning (SFT) + QLoRA 4-bit** để sinh văn bản mang phong cách thơ tiếng Việt theo chủ đề, chỉ dẫn hoặc ngữ cảnh nối tiếp.

> Tài liệu thiết kế và lộ trình chi tiết xem tại [`plan.md`](./plan.md).

## 1. Phạm vi của Khối 1

Dự án tách bạch **ngữ nghĩa / chất thơ (Khối 1)** với **luật thơ (Khối 0 & Khối 2 — Rule Embedding / Constrained Decoding)**:

- **Khối 1 đảm nhiệm:** bám sát chủ đề, hiểu prompt, ngôn ngữ giàu hình ảnh, diễn đạt cô đọng có chất thơ, duy trì liên kết ngữ nghĩa khi sinh tiếp.
- **Khối ngoài đảm nhiệm:** số tiếng/câu (8×7), bằng trắc, gieo vần, niêm, đối, ràng buộc từ loại.

## 2. Cấu trúc thư mục

```text
PhoGPT/
├── configs/
│   └── qlora_config.yaml               # Cấu hình QLoRA 4-bit & hyperparameters SFT
├── data/                               # Dữ liệu lớn lưu trên Google Drive (được ignore khỏi Git)
│   ├── raw/
│   ├── cleaned/
│   ├── instruction/
│   └── splits/
├── scripts/
│   ├── download_data.py                # P1: Tải & khảo sát Libosa2707/vietnamese-poem
│   ├── clean_data.py                   # P2.1: Chuẩn hóa NFC, bỏ HTML/metadata, lọc cấu trúc thơ
│   ├── deduplicate.py                  # P2.2: Lọc trùng 2 tầng (Exact SHA-256 + MinHash LSH)
│   ├── manual_review.py                # Hỗ trợ lọc tay bằng Google Sheets (export / apply)
│   ├── split_dataset.py                # Chia Train/Val/Test (90/5/5) theo poem_id chống leakage
│   └── generate_instruction.py         # P3: Reverse Instruction Generation (A 30% / B 40% / C 30%)
├── training/
│   ├── train_sft.py                    # P5-P7: Fine-tune QLoRA 4-bit + Completion-only Loss
│   └── train_dapt.py                   # Mở rộng (M4): Continued Pretraining trên PhoGPT-4B Base
├── evaluation/
│   ├── evaluate.py                     # P4 & P8: Loss/Perplexity, Distinct-1/2, Repetition, Compare
│   └── test_prompts.jsonl              # Bộ prompt cố định kiểm thử 3 dạng A/B/C
├── inference/
│   └── generate.py                     # Sinh thơ với PhoGPT-4B-Chat (+ tùy chọn LoRA adapter)
├── notebooks/
│   ├── 01_preprocess_poetry.ipynb      # Colab (CPU): P1–P2 + lọc tay Google Sheets + chia split
│   ├── 02_build_instructions.ipynb     # Colab (L4/A100/T4): P3 Reverse Instruction Generation
│   └── 03_train_and_eval_phogpt.ipynb  # Colab (L4/A100/T4): P4 Baseline, P5–P7 QLoRA, P8 Compare
├── plan.md                             # Kế hoạch kiến trúc & lộ trình triển khai P1–P9
├── requirements.txt                    # Thư viện cho preprocessing, training & inference
├── fine-tuning-phogpt.yaml             # Cấu hình full fine-tuning gốc của VinAI (llm-foundry)
└── sample_instruction_following_dataset/
```

## 3. Luồng làm việc khuyến nghị (Ubuntu + GitHub + Google Colab + Google Drive)

- **Code & cấu hình:** chỉnh sửa trên máy local và đẩy lên GitHub. Dữ liệu lớn (`data/*`, `checkpoints/*`, `output/`) được loại trừ qua [`.gitignore`](./.gitignore).
- **Dữ liệu & checkpoint:** lưu bền vững trên Google Drive tại `/content/drive/MyDrive/PhoGPT-Poetry/`.
- **Trên Google Colab:** mở trực tiếp các notebook trong `notebooks/` qua **File → Open notebook → GitHub**. Mỗi lần cập nhật code mới, chạy `!git -C /content/PhoGPT pull` trên Colab là đồng bộ ngay.

## 4. Hướng dẫn triển khai theo giai đoạn

### P1–P2: Tiền xử lý dữ liệu (`notebooks/01_preprocess_poetry.ipynb` — Runtime CPU)

1. Mở [`notebooks/01_preprocess_poetry.ipynb`](./notebooks/01_preprocess_poetry.ipynb) trên Colab với runtime **CPU** (không tốn GPU).
2. Chạy lần lượt:
   - `scripts/download_data.py`: tải [`Libosa2707/vietnamese-poem`](https://huggingface.co/datasets/Libosa2707/vietnamese-poem) về Drive.
   - `scripts/clean_data.py`: chuẩn hóa Unicode NFC, loại HTML/URL/metadata, lọc văn bản không phải thơ và thơ chất lượng thấp.
   - `scripts/deduplicate.py`: lọc trùng 2 tầng (Exact SHA-256 → Near-Dedup MinHash LSH `threshold=0.85`).
3. *(Tùy chọn lọc tay)* Chạy `scripts/manual_review.py export` để xuất file CSV (UTF-8-SIG, ưu tiên thơ gọn và thơ 7 chữ) → duyệt trên **Google Sheets** (cột `keep`: `1` giữ / `0` bỏ) → nạp lại bằng `scripts/manual_review.py apply`.
4. Chạy `scripts/split_dataset.py` để chia **90% Train / 5% Validation / 5% Test** theo `poem_id` **trước khi tạo Instruction** nhằm tránh Data Leakage.

### P3: Xây dựng Instruction Dataset (`notebooks/02_build_instructions.ipynb` — Runtime GPU)

1. Mở [`notebooks/02_build_instructions.ipynb`](./notebooks/02_build_instructions.ipynb) trên Colab với **L4 / A100** (hoặc **T4**).
2. Chạy `scripts/generate_instruction.py annotate` sử dụng Teacher LLM (`Qwen/Qwen2.5-7B-Instruct` hoặc `Qwen/Qwen2.5-14B-Instruct`, batched inference, tự lưu checkpoint lên Drive sau mỗi batch) để sinh ngược `topic`, `instruction_b`, `instruction_c` và chấm `quality_score` (1–5).
3. Chạy `scripts/generate_instruction.py build` độc lập trên `train`, `val`, `test` để:
   - Lọc theo `quality_score`, chặn tuyệt đối từ khóa luật thơ trong instruction.
   - Giữ nguyên chữ thường cho thơ đầu ra (đồng bộ Khối 0/2).
   - Tạo đúng tỷ lệ **30% Dạng A (Chủ đề → Thơ) / 40% Dạng B (Chỉ dẫn → Thơ) / 30% Dạng C (Chủ đề + Ngữ cảnh → Sinh tiếp)** theo format của PhoGPT-4B-Chat:

```text
### Câu hỏi: Viết tiếp đoạn thơ về cảnh đêm trăng nơi quê nhà.

Ngữ cảnh:
trăng treo lặng lẽ bên thềm vắng

### Trả lời: gió thoảng hương cau khắp lối về
```

### P4–P8: Đánh giá Baseline (M0), Fine-tune QLoRA & So sánh (`notebooks/03_train_and_eval_phogpt.ipynb` — Runtime GPU)

> **Điều kiện trước khi chạy:** Đồng ý điều khoản truy cập gated repo tại [vinai/PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat) và tạo Hugging Face Access Token quyền **Read**.

1. Mở [`notebooks/03_train_and_eval_phogpt.ipynb`](./notebooks/03_train_and_eval_phogpt.ipynb) với **L4 GPU** hoặc **A100 GPU**.
2. Chạy **Cell 1** để cài đặt môi trường tương thích (`transformers==4.48.3`, `peft`, `bitsandbytes`, `einops`) → **bấm `Runtime → Restart session`**.
3. **P4 (Baseline M0):** Chạy `evaluation/evaluate.py run --tag M0_baseline` trên `test.jsonl` và `evaluation/test_prompts.jsonl`.
4. **P5–P7 (Fine-tune QLoRA):**
   - Kiểm tra kiến trúc thực tế bằng `training/train_sft.py --inspect-only` (xác nhận 4 lớp Linear: `['Wqkv', 'down_proj', 'out_proj', 'up_proj']`).
   - Huấn luyện với `training/train_sft.py` (4-bit NF4, **Completion-only CLM Loss** gán `labels=-100` cho phần prompt và padding, hỗ trợ `--resume` từ checkpoint trên Drive).
   - Đổi `RUN_NAME` theo từng mốc thực nghiệm: `M1_qlora` (1K–3K mẫu) → `M2_qlora` (5K–10K mẫu) → `M3_qlora` (20K–50K mẫu).
5. **P8 (Đánh giá & So sánh):** Chạy `evaluation/evaluate.py run` cho bản fine-tune và `evaluation/evaluate.py compare` để xuất báo cáo Markdown so sánh trực tiếp **Test Loss, Perplexity, Distinct-1/2, Repetition Rate, Memorization Rate** và mẫu thơ đối chiếu cạnh nhau.

### Sinh thơ nhanh bằng CLI (`inference/generate.py`)

```bash
python inference/generate.py \
    --local-dir ./PhoGPT-4B-Chat \
    --lora-dir checkpoints/M1_qlora/final_adapter \
    --instruction "Hãy viết một đoạn thơ về nỗi nhớ quê hương lúc chiều tà, ngôn ngữ cô đọng và giàu hình ảnh." \
    --max-new-tokens 180 \
    --temperature 0.7
```

## 5. Lưu ý kỹ thuật khi chạy PhoGPT trên Google Colab (Python 3.13)

Các bản vá tương thích sau đã được tích hợp sẵn trong `training/train_sft.py`, `evaluation/evaluate.py` và `inference/generate.py`:

- **Phiên bản `transformers`:** Ghim **`transformers==4.48.3`** (có sẵn wheel `tokenizers` cho Python 3.13, tránh lỗi build Rust và tránh lỗi `is_flax_available` của `transformers` v5).
- **Dynamic module `flash_attn_triton.py`:** Tải toàn bộ repo bằng `snapshot_download` về local, đảm bảo có `flash_attn_triton.py` trong thư mục cache của `transformers`, và đặt `config.attn_config["attn_impl"] = "torch"`.
- **RoPE imports trong `modeling_mpt.py`:** Tự động vá 2 tên lớp `LlamaDynamicNTKScalingRotaryEmbedding` và `LlamaLinearScalingRotaryEmbedding` (PhoGPT dùng **ALiBi**, không sử dụng 2 lớp này).
- **Gradient Checkpointing:** `MPTForCausalLM` không hỗ trợ `gradient_checkpointing` (`supports_gradient_checkpointing=False`); `train_sft.py` tự động phát hiện và tắt cờ này (dư VRAM trên L4 24GB / A100 40GB với QLoRA 4-bit).

## 6. Ghi nhận & Trích dẫn mô hình gốc (VinAI PhoGPT)

Dự án này được xây dựng dựa trên mô hình mã nguồn mở **PhoGPT** của **VinAI Research** ([`VinAIResearch/PhoGPT`](https://github.com/VinAIResearch/PhoGPT)). Khi công bố kết quả hoặc tích hợp vào phần mềm, vui lòng trích dẫn báo cáo kỹ thuật gốc:

```bibtex
@article{PhoGPT,
title     = {{PhoGPT: Generative Pre-training for Vietnamese}},
author    = {Dat Quoc Nguyen and Linh The Nguyen and Chi Tran and Dung Ngoc Nguyen and Dinh Phung and Hung Bui},
journal   = {arXiv preprint},
volume    = {arXiv:2311.02945},
year      = {2023}
}
```

**Giới hạn lưu ý:** PhoGPT có thể sinh nội dung sai lệch sự thật hoặc chưa tối ưu ở các tác vụ suy luận phức tạp. Xem thêm điều khoản giấy phép tại [`LICENSE`](./LICENSE).
