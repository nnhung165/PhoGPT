# Kế hoạch Fine-tune PhoGPT – Khối 1: Sinh văn bản thơ tiếng Việt

Đây là kế hoạch đã trao đổi ngày 16/12, với định hướng giữ khối sinh văn bản và khối luật thơ độc lập với nhau.

## 1. Mục tiêu

Fine-tune PhoGPT để mô hình có khả năng sinh văn bản mang phong cách thơ tiếng Việt dựa trên một chủ đề hoặc câu prompt đầu vào.

| Yêu cầu | Khối 1 đảm nhiệm |
|---|:---:|
| Sinh văn bản theo chủ đề | ✓ |
| Hiểu nội dung prompt | ✓ |
| Sử dụng ngôn ngữ giàu hình ảnh | ✓ |
| Diễn đạt súc tích, cô đọng, có chất thơ | ✓ |
| Duy trì tính liên kết ngữ nghĩa | ✓ |
| Sinh đúng 8 câu, mỗi câu 7 tiếng | ✗ |
| Tuân thủ luật bằng trắc | ✗ |
| Tuân thủ luật gieo vần | ✗ |
| Tuân thủ luật niêm, đối | ✗ |
| Sinh đúng từ loại tại từng vị trí | ✗ |

Các ràng buộc về hình thức thơ thất ngôn bát cú sẽ do những khối luật và cơ chế Constrained Decoding xử lý.

## 2. Lựa chọn mô hình

| Mô hình | Đặc điểm | Đánh giá cho project |
|---|---|---|
| `vinai/PhoGPT-4B` | Base model | Phù hợp nếu muốn continued pretraining chuyên sâu |
| `vinai/PhoGPT-4B-Chat` | Mô hình đã được instruction-tuning | Phù hợp với đầu vào là chủ đề hoặc prompt |

**Lựa chọn ban đầu: `vinai/PhoGPT-4B-Chat`.**

Phương pháp huấn luyện: **Supervised Fine-tuning (SFT) kết hợp QLoRA**.

Ở giai đoạn đầu, chưa cần thực hiện Continued Pretraining. Chỉ bổ sung bước này nếu kết quả SFT cho thấy mô hình chưa học được phong cách và vốn từ thơ tiếng Việt đủ tốt.

## 3. Dataset huấn luyện

### 3.1. Nguồn dữ liệu

| Dataset | Quy mô tham khảo | Mục đích |
|---|---:|---|
| [Libosa2707/vietnamese-poem](https://huggingface.co/datasets/Libosa2707/vietnamese-poem) *(đã triển khai chính)* | ~171K bài gốc → **155.611 bài sạch sau lọc & dedup** | Corpus thơ chính (có sẵn nhãn `genre`: `luc bat` 79.107, `7 chu` 37.765 gồm 16.238 bài 8×7 và 4.744 bài 4×7, `8 chu` 31.350, `5 chu` 6.409, `4 chu` 980) |
| [bigscience-data/roots_vi_vietnamese_poetry](https://huggingface.co/datasets/bigscience-data/roots_vi_vietnamese_poetry) | 171.188 bài | Nguồn mở rộng bổ sung (cần lọc trùng với `Libosa2707/vietnamese-poem`) |
| [truongpdd/vietnamese_poetry](https://huggingface.co/datasets/truongpdd/vietnamese_poetry) | Khoảng 171.000 mẫu | Corpus thơ có phân loại thể thơ (cần kiểm tra trùng lặp) |
| Thi Viện / Wikisource tiếng Việt | Chưa xác định | Bổ sung thơ cổ, thơ Đường luật |

Hai dataset đầu tiên có khả năng trùng lặp đáng kể, cần kiểm tra trước khi kết hợp.

Không nhất thiết chỉ sử dụng thơ thất ngôn bát cú, bởi khối 1 cần học ngôn ngữ thơ nói chung, không phải học luật của một thể thơ cụ thể.

Tuy nhiên, nên ưu tiên dữ liệu:

- Thơ thất ngôn bát cú.
- Thơ thất ngôn tứ tuyệt.
- Thơ cổ điển Việt Nam.
- Thơ có cách diễn đạt ngắn gọn, hàm súc.
- Thơ giàu hình ảnh, có tính biểu tượng.
- Thơ hiện đại có chất lượng ngôn ngữ tốt.

### 3.2. Tiền xử lý dữ liệu

```text
Raw Poetry Dataset
        │
        ▼
Chuẩn hóa Unicode NFC
        │
        ▼
Loại bỏ HTML, metadata thừa
        │
        ▼
Loại bỏ dữ liệu trùng lặp
        │
        ▼
Lọc văn bản không phải thơ
        │
        ▼
Lọc thơ chất lượng thấp
        │
        ▼
Phân loại chủ đề
        │
        ▼
Chia Train / Validation / Test
        │
        ▼
Tạo dữ liệu Instruction – Response
```

Cần giữ nguyên dấu tiếng Việt, dấu câu (nếu có) và cấu trúc xuống dòng có ý nghĩa của bài thơ.

**Ghi nhận thực tế từ `Libosa2707/vietnamese-poem`:**
- Toàn bộ bài thơ trong corpus gốc ở dạng **chữ thường (lowercase)** và **không có dấu câu** → quyết định **giữ nguyên chữ thường** cho phần `output` để đồng bộ trực tiếp với Khối 0 / Khối 2 (Constrained Decoding đếm tiếng & kiểm luật).
- Hỗ trợ thêm bước **lọc tay thủ công qua Google Sheets** (`scripts/manual_review.py export/apply`) ngay sau bước lọc trùng và **trước** khi chia Train/Val/Test, ưu tiên bài gọn (`<= 16` dòng) và tỷ lệ cao thơ 7 chữ.
- Ở bước P3 (`scripts/generate_instruction.py`), Teacher LLM (`Qwen/Qwen2.5-7B-Instruct` hoặc `Qwen/Qwen2.5-14B-Instruct` chạy batched trên GPU Colab) đồng thời sinh ngược `topic`, `instruction_b`, `instruction_c` và chấm điểm chất thơ `quality_score` (1–5), có bộ lọc regex chặn tuyệt đối từ khóa luật thơ trong instruction.

## 4. Xây dựng Instruction Dataset

Corpus thơ thông thường chỉ chứa nội dung thơ, trong khi PhoGPT-4B-Chat cần dữ liệu dạng **Instruction – Response** để thực hiện SFT.

Do đó, cần sử dụng phương pháp **Reverse Instruction Generation**: từ một bài thơ có sẵn, tạo ngược lại chủ đề hoặc prompt phù hợp với nội dung bài thơ.

\[
\text{Poem} \rightarrow \text{Topic/Instruction}
\]

Sau đó tạo cặp dữ liệu:

\[
(\text{Instruction},\text{Poem})
\]

### 4.1. Dạng A – Chủ đề → Thơ (30%)

Huấn luyện mô hình sinh thơ từ một chủ đề ngắn.

```json
{
    "instruction": "Mùa thu",
    "input": "",
    "output": "Gió thu lay nhẹ bóng chiều tà\nLá úa rơi đầy trước hiên nhà"
}
```

### 4.2. Dạng B – Chỉ dẫn → Thơ (40%)

Huấn luyện mô hình hiểu các yêu cầu về nội dung, cảm xúc và phong cách diễn đạt.

```json
{
    "instruction": "Hãy viết một đoạn thơ về nỗi nhớ quê hương, sử dụng ngôn ngữ cô đọng và giàu hình ảnh.",
    "input": "",
    "output": "Khói chiều vương nhẹ mái nhà tranh\nBến cũ đò xưa nước vẫn xanh"
}
```

### 4.3. Dạng C – Chủ đề + Ngữ cảnh → Sinh tiếp thơ (30%)

Đây là dạng dữ liệu quan trọng đối với kiến trúc sinh thơ tuần tự của project.

```json
{
    "instruction": "Viết tiếp đoạn thơ về cảnh đêm trăng nơi quê nhà.",
    "input": "Trăng treo lặng lẽ bên thềm vắng",
    "output": "Gió thoảng hương cau khắp lối về"
}
```

Mô hình học cách sinh tiếp nội dung dựa trên những câu thơ đã có, đảm bảo tính liên kết trong toàn bài.

### 4.4. Tỷ lệ dữ liệu

| Dạng dữ liệu | Tỷ lệ | Dataset 20.000 mẫu |
|---|---:|---:|
| Chủ đề → Thơ | 30% | 6.000 |
| Chỉ dẫn → Thơ | 40% | 8.000 |
| Chủ đề + Ngữ cảnh → Sinh tiếp | 30% | 6.000 |
| **Tổng** | **100%** | **20.000** |

Không đưa các nhãn POS, vần, thanh, bằng trắc hay vị trí luật vào instruction ở giai đoạn này.

## 5. Format dữ liệu cho PhoGPT

Sử dụng định dạng hội thoại của PhoGPT-4B-Chat.

```text
### Câu hỏi: Viết một đoạn thơ về mùa thu với cảm xúc hoài niệm.

### Trả lời: Lá vàng rơi nhẹ bên thềm cũ
Gió lạnh mang theo những nhớ thương
```

Đối với dạng sinh tiếp:

```text
### Câu hỏi: Viết tiếp đoạn thơ theo chủ đề quê hương.

Ngữ cảnh:
Chiều buông khói tỏa bên triền núi

### Trả lời: Bến nước con đò đợi khách xa
```

Trong quá trình huấn luyện, áp dụng **Completion-only Loss**, nghĩa là chỉ tính loss trên phần câu trả lời của mô hình.

```text
Instruction tokens  → labels = -100
Response tokens     → labels = token_id
Padding tokens      → labels = -100
```

Hàm mất mát Causal Language Modeling:

\[
\mathcal{L}(\theta)
=
-\frac{1}{N}
\sum_{t=1}^{N}
\log P_{\theta}(y_t\mid x,y_{<t})
\]

Trong đó \(x\) là prompt và ngữ cảnh, \(y\) là nội dung thơ cần sinh, \(N\) là số token mục tiêu hợp lệ.

## 6. Quy mô dataset

Không cần xây dựng ngay một instruction dataset quá lớn. Nên triển khai theo từng phiên bản.

| Phiên bản | Số lượng mẫu | Mục đích |
|---|---:|---|
| Prototype | 1.000–3.000 | Kiểm tra pipeline huấn luyện |
| Version 1 | 5.000–10.000 | Xây dựng baseline |
| Version 2 | 20.000–50.000 | Huấn luyện mô hình chính |
| Mở rộng | Trên 50.000 | Thực nghiệm bổ sung nếu cần |

Tỷ lệ chia dữ liệu:

| Tập dữ liệu | Tỷ lệ |
|---|---:|
| Train | 90% |
| Validation | 5% |
| Test | 5% |

**Lưu ý:** Chia dataset theo bài thơ gốc trước khi tạo các mẫu instruction. Nếu một bài thơ được dùng để tạo nhiều prompt khác nhau, tất cả các mẫu đó phải thuộc cùng một tập dữ liệu để tránh Data Leakage.

## 7. Phương pháp Fine-tuning: QLoRA

Thay vì cập nhật toàn bộ tham số PhoGPT-4B-Chat, sử dụng QLoRA để giảm yêu cầu tài nguyên phần cứng.

```text
PhoGPT-4B-Chat
        │
        ▼
4-bit Quantization (NF4)
        │
        ▼
Freeze Base Model
        │
        ▼
Inject LoRA Adapters
        │
        ▼
Supervised Fine-tuning
        │
        ▼
PhoGPT Poetry Adapter
```

Với LoRA, trọng số của lớp được biểu diễn:

\[
W'=W+\frac{\alpha}{r}BA
\]

Trong đó \(W\) là trọng số mô hình gốc được đóng băng, \(A,B\) là hai ma trận tham số huấn luyện, \(r\) là LoRA rank và \(\alpha\) là hệ số scaling.

### 7.1. Hyperparameters đề xuất

| Hyperparameter | Giá trị |
|---|---|
| Base model | `vinai/PhoGPT-4B-Chat` |
| Training method | SFT + QLoRA |
| Quantization | 4-bit |
| Quantization type | NF4 |
| LoRA rank | 16 hoặc 32 |
| LoRA alpha | 32 hoặc 64 |
| LoRA dropout | 0.05 |
| Learning rate | \(1\times10^{-4}\) |
| Epochs | 2–3 |
| Max sequence length | 512 |
| Micro batch size | 1–4 |
| Gradient accumulation | 8–16 |
| Optimizer | Paged AdamW 8-bit |
| Loss function | Completion-only CLM Loss |

Đây là các thông số khởi điểm, cần điều chỉnh dựa trên validation loss và kết quả sinh thơ.

`target_modules` của LoRA đã được kiểm chứng trực tiếp trên kiến trúc thực tế `MPTForCausalLM` của `vinai/PhoGPT-4B-Chat`: **`['Wqkv', 'out_proj', 'up_proj', 'down_proj']`** (tự động xác nhận bởi `training/train_sft.py --inspect-only`).

**Lưu ý kỹ thuật đã xác minh khi chạy QLoRA trên Google Colab:**
- `MPTForCausalLM` không hỗ trợ `gradient_checkpointing` (`supports_gradient_checkpointing=False`); `training/train_sft.py` tự động tắt cờ này và chọn `bf16` trên L4/A100 (`fp16` trên T4).
- Sử dụng `attn_impl: torch`, `transformers==4.48.3` (tương thích Python 3.13 trên Colab) và `Trainer` chuẩn kèm **Completion-only tokenization/masking tường minh** (không phụ thuộc `DataCollatorForCompletionOnlyLM` của `trl`).

### 7.2. Thư viện sử dụng

| Thư viện | Chức năng |
|---|---|
| PyTorch | Huấn luyện mô hình |
| Transformers | Load PhoGPT và tokenizer |
| Datasets | Quản lý dataset |
| PEFT | LoRA, QLoRA |
| BitsAndBytes | Quantization |
| TRL | Supervised Fine-tuning |
| Accelerate | Quản lý tài nguyên huấn luyện |
| TensorBoard / WandB | Theo dõi quá trình huấn luyện |

## 8. Continued Pretraining (giai đoạn mở rộng)

Chưa triển khai ngay mà chỉ xem xét khi SFT không đạt yêu cầu.

Nếu cần Continued Pretraining, pipeline đầy đủ sẽ là:

```text
PhoGPT-4B (Base Model)
        │
        ▼
Corpus thơ tiếng Việt
        │
        ▼
Domain-Adaptive Pretraining (DAPT)
        │
        ▼
PhoGPT-Poetry-Base
        │
        ▼
Instruction Dataset
        │
        ▼
Supervised Fine-tuning
        │
        ▼
PhoGPT-Poetry-Instruct
```

| Tiêu chí | Continued Pretraining | SFT |
|---|---|---|
| Dữ liệu | Corpus thơ thô | Instruction – Response |
| Học vốn từ thơ | Có | Có |
| Học phong cách thơ | Có | Có |
| Học thực hiện prompt | Không trực tiếp | Có |
| Chi phí huấn luyện | Cao hơn | Thấp hơn |
| Mức độ ưu tiên | Giai đoạn mở rộng | Giai đoạn chính |

## 9. Đánh giá mô hình

Do khối 1 chỉ chịu trách nhiệm sinh nội dung, không sử dụng tỷ lệ đúng luật thơ làm tiêu chí chính để đánh giá fine-tuning.

| Tiêu chí | Phương pháp đánh giá |
|---|---|
| Khả năng bám sát chủ đề | Semantic Similarity và đánh giá con người |
| Khả năng hiểu prompt | Instruction Following |
| Tính cô đọng | Đánh giá thủ công |
| Chất thơ | Human Evaluation |
| Tính tự nhiên | Fluency Evaluation |
| Tính liên kết giữa các câu | Semantic Coherence |
| Độ đa dạng từ vựng | Distinct-1, Distinct-2 |
| Mức độ lặp từ | Repetition Rate |
| Khả năng mô hình hóa ngôn ngữ | Validation Loss, Perplexity |
| Khả năng ghi nhớ dữ liệu huấn luyện | Kiểm tra trùng lặp với corpus |

### Các phiên bản thực nghiệm

| Model | Phương pháp | Dataset |
|---|---|---|
| M0 | PhoGPT-4B-Chat nguyên bản | Không |
| M1 | SFT + QLoRA | 3.000 mẫu |
| M2 | SFT + QLoRA | 10.000 mẫu |
| M3 | SFT + QLoRA | 20.000–50.000 mẫu |
| M4 (mở rộng) | DAPT + SFT | Corpus thơ + Instruction Dataset |

So sánh các phiên bản trên cùng một tập test để xác định hiệu quả của fine-tuning.

## 10. Cấu trúc thư mục triển khai

```text
PhoGPT/
├── data/
│   ├── raw/
│   ├── cleaned/
│   ├── instruction/
│   └── splits/
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
│
├── notebooks/
│   ├── 01_preprocess_poetry.ipynb
│   ├── 02_build_instructions.ipynb
│   └── 03_train_and_eval_phogpt.ipynb
│
├── scripts/
│   ├── download_data.py
│   ├── clean_data.py
│   ├── deduplicate.py
│   ├── manual_review.py
│   ├── split_dataset.py
│   └── generate_instruction.py
│
├── training/
│   ├── train_sft.py
│   └── train_dapt.py
│
├── configs/
│   └── qlora_config.yaml
│
├── evaluation/
│   ├── evaluate.py
│   └── test_prompts.jsonl
│
├── inference/
│   └── generate.py
│
├── checkpoints/
├── .gitignore
├── requirements.txt
├── plan.md
└── README.md
```

## 11. Kế hoạch triển khai theo giai đoạn

| Giai đoạn | Công việc | Kết quả đầu ra | Trạng thái |
|---|---|---|---|
| P1 | Thu thập corpus thơ (`Libosa2707/vietnamese-poem`) | Raw Dataset | Hoàn thành |
| P2 | Làm sạch, chuẩn hóa, lọc trùng (+ lọc tay Google Sheets) | Clean Dataset (155.611 bài) & Splits | Hoàn thành |
| P3 | Phân loại chủ đề, Reverse Instruction Generation (Qwen2.5) | Instruction Dataset (A/B/C) | Hoàn thành |
| P4 | Đánh giá PhoGPT nguyên bản (M0) | Baseline (`M0_baseline`) | Đã có code & notebook |
| P5 | Fine-tune thử nghiệm 1.000–3.000 mẫu (M1) | Prototype (`M1_qlora`) | Đang thực hiện |
| P6 | Fine-tune 5.000–10.000 mẫu (M2) | Model V1 (`M2_qlora`) | Chờ kết quả P5 |
| P7 | Fine-tune 20.000–50.000 mẫu (M3) | Model V2 (`M3_qlora`) | Chờ kết quả P6 |
| P8 | Đánh giá, so sánh mô hình (M0 vs M1–M3) | Evaluation Report (`.md`) | Đã có script `evaluate.py compare` |
| P9 | Tích hợp khối luật thơ (Rule Embedding + Constrained Decoding) | Integrated System | Chưa triển khai |

## 12. Tích hợp vào kiến trúc hệ thống sinh thơ

Theo hướng kiến trúc Rule Embedding chạy song song đã thảo luận gần đây, PhoGPT sau fine-tuning sẽ được sử dụng như sau:

```text
           Chủ đề / Prompt
                  │
                  ▼
        ┌──────────────────┐
        │ PhoGPT-4B-Chat   │
        │ + Poetry LoRA    │
        │                  │
        │ Khối 1           │
        └────────┬─────────┘
                 │
          Semantic Logits
                 │
                 │       Khối 2: Phân tích luật
                 │                 │
                 │                 ▼
                 │          Rule Embedding
                 │                 │
                 │          Rule Compatibility
                 │                 │
                 ▼                 ▼
        ┌──────────────────────────────┐
        │         Logit Fusion         │
        └──────────────┬───────────────┘
                       │
                       ▼
        ┌──────────────────────────────┐
        │ Khối 0: Hard Constraints     │
        │ + Generation State Manager   │
        └──────────────┬───────────────┘
                       │
                       ▼
                 Token đầu ra
```

Khi tích hợp, PhoGPT có thể giữ nguyên trọng số đã fine-tune. Nhánh Rule Embedding có thể được phát triển và huấn luyện độc lập.

---

## 13. Tổng kết phương án

| Thành phần | Lựa chọn |
|---|---|
| **Model** | PhoGPT-4B-Chat |
| **Fine-tuning** | Supervised Fine-tuning |
| **PEFT** | QLoRA 4-bit |
| **Dataset chính** | Vietnamese Poetry Corpus |
| **Phương pháp tạo dataset** | Reverse Instruction Generation |
| **Instruction Dataset mục tiêu** | 20.000–50.000 mẫu |
| **Loss** | Completion-only Causal LM Loss |
| **Continued Pretraining** | Chưa thực hiện ở giai đoạn đầu |
| **Nhiệm vụ của PhoGPT** | Ngữ nghĩa, chủ đề, phong cách thơ |
| **Nhiệm vụ của các khối ngoài** | Số tiếng, vần, thanh, niêm, đối, từ loại |
| **Phương pháp tích hợp** | Parallel Logit Fusion + Constrained Decoding |

**Trọng tâm hiện tại: P4–P8 — chạy đánh giá Baseline (M0), fine-tune QLoRA (M1 → M3) bằng [`notebooks/03_train_and_eval_phogpt.ipynb`](./notebooks/03_train_and_eval_phogpt.ipynb), và đối chiếu kết quả trước khi tích hợp Khối luật thơ (P9).**