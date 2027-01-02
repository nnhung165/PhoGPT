#!/usr/bin/env python3
"""Sinh thơ Thất Ngôn Bát Cú sử dụng PhoGPT-4B-Chat + LoRA adapter đã train.

Không cần Constrained Decoding ở tầng logit: tận dụng khả năng sinh thơ theo chủ đề
và sinh tiếp theo ngữ cảnh (Dạng C) của model đã train, kết hợp Best-of-K sampling
và bộ chấm điểm nhanh số tiếng (8x7), luật Bằng-Trắc (nhị-tứ-lục, niêm, đối) và vần bằng.
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import torch

WORD_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]+"
)

# Dấu thanh trong dạng Unicode NFD
TONE_MARKS = {"\u0300", "\u0301", "\u0309", "\u0303", "\u0323"}
TRAC_MARKS = {"\u0301", "\u0309", "\u0303", "\u0323"}  # sắc, hỏi, ngã, nặng

# Mẫu thanh (vị trí 2, 4, 6, 7 - tính 1-indexed) cho 8 câu Thất Ngôn Bát Cú vần bằng
# Luật Bằng (tiếng 2 câu 1 = B) và Luật Trắc (tiếng 2 câu 1 = T)
PATTERNS_BT = {
    "luat_bang": [
        {2: "B", 4: "T", 6: "B", 7: "B"},  # Câu 1 (vần bằng)
        {2: "T", 4: "B", 6: "T", 7: "B"},  # Câu 2 (vần bằng)
        {2: "T", 4: "B", 6: "T", 7: "T"},  # Câu 3
        {2: "B", 4: "T", 6: "B", 7: "B"},  # Câu 4 (vần bằng)
        {2: "B", 4: "T", 6: "B", 7: "T"},  # Câu 5
        {2: "T", 4: "B", 6: "T", 7: "B"},  # Câu 6 (vần bằng)
        {2: "T", 4: "B", 6: "T", 7: "T"},  # Câu 7
        {2: "B", 4: "T", 6: "B", 7: "B"},  # Câu 8 (vần bằng)
    ],
    "luat_trac": [
        {2: "T", 4: "B", 6: "T", 7: "B"},  # Câu 1 (vần bằng)
        {2: "B", 4: "T", 6: "B", 7: "B"},  # Câu 2 (vần bằng)
        {2: "B", 4: "T", 6: "B", 7: "T"},  # Câu 3
        {2: "T", 4: "B", 6: "T", 7: "B"},  # Câu 4 (vần bằng)
        {2: "T", 4: "B", 6: "T", 7: "T"},  # Câu 5
        {2: "B", 4: "T", 6: "B", 7: "B"},  # Câu 6 (vần bằng)
        {2: "B", 4: "T", 6: "B", 7: "T"},  # Câu 7
        {2: "T", 4: "B", 6: "T", 7: "B"},  # Câu 8 (vần bằng)
    ],
}

RHYME_LINE_INDICES = {0, 1, 3, 5, 7}  # Câu 1, 2, 4, 6, 8 (0-indexed)
STRICT_RHYME_INDICES = {1, 3, 5, 7}   # Câu 2, 4, 6, 8 bắt buộc gieo vần
ONSETS = ("ngh", "ng", "nh", "ch", "tr", "th", "ph", "kh", "gh", "qu")
VOWELS = set("aăâeêioôơuưy")


def get_words(line: str) -> List[str]:
    return WORD_RE.findall(unicodedata.normalize("NFC", line or ""))


def get_tone(word: str) -> str:
    """Trả về 'B' (bằng: ngang/huyền) hoặc 'T' (trắc: sắc/hỏi/ngã/nặng)."""
    nfd = unicodedata.normalize("NFD", word.lower())
    return "T" if any(ch in TRAC_MARKS for ch in nfd) else "B"


def strip_tone(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word.lower())
    no_tone = "".join(ch for ch in nfd if ch not in TONE_MARKS)
    return unicodedata.normalize("NFC", no_tone)


def extract_rhyme(word: str) -> str:
    """Trích phần vần (không thanh điệu) của một tiếng tiếng Việt."""
    s = strip_tone(word)
    if not s:
        return ""

    if s.startswith("gi"):
        s = s[2:] if (len(s) > 2 and s[2] in VOWELS) else s[1:]
    elif s.startswith("qu"):
        s = s[2:]
    else:
        for onset in ONSETS:
            if s.startswith(onset):
                s = s[len(onset) :]
                break
        else:
            if s and s[0] not in VOWELS:
                s = s[1:]

    # Chuẩn hóa âm đệm o/u trong vần thơ Đường luật (hoa~nhà, xuân~gần, huyền~miền)
    if len(s) >= 2 and s[0] in ("o", "u") and s[1] in set("aăâeêy"):
        s = s[1:]
    if s.startswith("yê"):
        s = "iê" + s[2:]
    if s == "y":
        s = "i"
    return s


def rhymes_match(word1: str, word2: str) -> bool:
    r1, r2 = extract_rhyme(word1), extract_rhyme(word2)
    return bool(r1) and r1 == r2


def score_line(
    line: str,
    line_idx: int,
    rule_name: str,
    target_rhyme_word: Optional[str],
    used_lines: List[str],
) -> Tuple[float, Dict]:
    """Chấm điểm 1 câu thơ cho vị trí line_idx (0..7) theo luật Thất Ngôn Bát Cú."""
    words = get_words(line)
    n_words = len(words)
    pattern = PATTERNS_BT[rule_name][line_idx]

    info = {
        "words": n_words,
        "bt_hits": 0,
        "bt_total": 4,
        "rhyme_ok": None,
        "end_word": words[-1] if words else "",
        "rhyme": extract_rhyme(words[-1]) if words else "",
    }

    if n_words == 0:
        return -100.0, info

    score = 0.0
    # 1. Đúng 7 tiếng là tiêu chí quan trọng nhất
    if n_words == 7:
        score += 10.0
    else:
        score -= abs(n_words - 7) * 5.0

    # 2. Kiểm tra luật Bằng - Trắc ở vị trí 2, 4, 6, 7
    if n_words >= 7:
        hits = 0
        for pos, expected in pattern.items():
            actual = get_tone(words[pos - 1])
            if actual == expected:
                hits += 1
                score += 2.5 if pos == 7 else 2.0
            else:
                score -= 2.0 if pos == 7 else 1.5
        info["bt_hits"] = hits

    # 3. Kiểm tra gieo vần bằng (câu 2, 4, 6, 8 và khuyến khích câu 1)
    if line_idx in RHYME_LINE_INDICES and n_words >= 1:
        end_w = words[-1]
        if target_rhyme_word:
            matched = rhymes_match(end_w, target_rhyme_word)
            info["rhyme_ok"] = matched
            if matched and get_tone(end_w) == "B":
                # Tránh gieo trùng nguyên từ cuối câu trước
                if strip_tone(end_w) == strip_tone(target_rhyme_word):
                    score += 1.0
                else:
                    score += 8.0
            else:
                score -= 6.0 if line_idx in STRICT_RHYME_INDICES else 1.0
        else:
            # Câu gieo vần đầu tiên (câu 1 hoặc câu 2): thưởng nếu kết bằng thanh Bằng
            if get_tone(end_w) == "B":
                score += 3.0

    # 4. Phạt lặp câu / lặp từ bất thường
    norm_line = " ".join(w.lower() for w in words)
    prev_norms = {" ".join(w.lower() for w in get_words(ln)) for ln in used_lines}
    if norm_line in prev_norms:
        score -= 25.0

    if n_words >= 4:
        uniq_ratio = len(set(w.lower() for w in words)) / n_words
        if uniq_ratio < 0.65:
            score -= 8.0

    # Phạt trùng từ cuối với các câu gieo vần trước đó
    if line_idx in STRICT_RHYME_INDICES and words:
        prev_end_words = {
            get_words(ln)[-1].lower()
            for i, ln in enumerate(used_lines)
            if i in RHYME_LINE_INDICES and get_words(ln)
        }
        if words[-1].lower() in prev_end_words:
            score -= 5.0

    return score, info


def analyze_poem(lines: List[str], rule_name: Optional[str] = None) -> Dict:
    """Phân tích và chấm điểm toàn bài 8 câu Thất Ngôn Bát Cú."""
    clean_lines = [ln.strip() for ln in lines if ln.strip()][:8]
    if not clean_lines:
        return {"rule": rule_name or "luat_trac", "total_score": -999.0, "details": []}

    # Tự chọn luật (bằng/trắc) đạt điểm cao hơn nếu chưa chỉ định
    candidate_rules = [rule_name] if rule_name in PATTERNS_BT else ["luat_bang", "luat_trac"]
    best_result = None

    for rname in candidate_rules:
        # Lấy vần chuẩn từ câu 2 (hoặc câu 1 nếu chưa có câu 2)
        anchor_word = None
        if len(clean_lines) >= 2 and get_words(clean_lines[1]):
            anchor_word = get_words(clean_lines[1])[-1]
        elif get_words(clean_lines[0]):
            anchor_word = get_words(clean_lines[0])[-1]

        total = 0.0
        details = []
        for idx, ln in enumerate(clean_lines):
            # Khi chấm câu 2 (idx=1), so vần với câu 1 nếu câu 1 cũng kết thanh Bằng
            ref = None
            if idx == 1 and get_words(clean_lines[0]) and get_tone(get_words(clean_lines[0])[-1]) == "B":
                ref = get_words(clean_lines[0])[-1]
            elif idx in {3, 5, 7}:
                ref = anchor_word

            sc, info = score_line(ln, idx, rname, ref, clean_lines[:idx])
            total += sc
            details.append({"line_no": idx + 1, "text": ln, "score": round(sc, 2), **info})

        if len(clean_lines) < 8:
            total -= (8 - len(clean_lines)) * 15.0

        res = {
            "rule": rname,
            "total_score": round(total, 2),
            "anchor_rhyme": extract_rhyme(anchor_word) if anchor_word else "",
            "exact_7_words": sum(1 for d in details if d["words"] == 7),
            "bt_hits": sum(d["bt_hits"] for d in details),
            "bt_total": len(clean_lines) * 4,
            "rhyme_hits": sum(1 for d in details if d["rhyme_ok"] is True),
            "details": details,
        }
        if best_result is None or res["total_score"] > best_result["total_score"]:
            best_result = res

    return best_result


def _clean_generated_lines(raw_text: str) -> List[str]:
    text = raw_text.split("### Trả lời:", 1)[-1]
    text = text.split("### Câu hỏi:", 1)[0]
    lines = []
    for ln in text.strip().split("\n"):
        ln = re.sub(r"^[\d\.\-\*\)\s]+", "", ln).strip()
        if ln and len(get_words(ln)) >= 4:
            lines.append(ln)
    return lines


def _sample_candidates(
    model,
    tokenizer,
    prompt: str,
    num_candidates: int = 8,
    max_new_tokens: int = 36,
    temperature: float = 0.8,
) -> List[str]:
    """Sinh song song num_candidates ứng viên trong 1 batch trên GPU."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    gen_kwargs = dict(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        do_sample=True,
        temperature=temperature,
        top_k=50,
        top_p=0.92,
        repetition_penalty=1.12,
        num_return_sequences=num_candidates,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
    )

    with torch.no_grad():
        try:
            outputs = model.generate(**gen_kwargs, use_cache=True)
        except (AttributeError, TypeError, ValueError):
            outputs = model.generate(**gen_kwargs, use_cache=False)

    prompt_len = inputs["input_ids"].shape[1]
    results = []
    for seq in outputs:
        gen_text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        results.append(gen_text.strip())
    return results


def generate_that_ngon_bat_cu(
    model,
    tokenizer,
    topic: str,
    style_note: str = "ngôn ngữ cô đọng, giàu hình ảnh và cảm xúc lắng đọng",
    rule_name: str = "auto",
    mode: str = "line_by_line",
    num_candidates: int = 10,
    temperature: float = 0.8,
    capitalize_lines: bool = True,
) -> Dict:
    """Sinh bài thơ Thất Ngôn Bát Cú (8 câu x 7 tiếng) bằng model đã fine-tune.

    - mode='line_by_line': Sinh từng câu 1..8 bằng Dạng C (Context -> Next line) kết hợp
      Best-of-K chọn câu đúng 7 tiếng + Bằng-Trắc + Vần bằng (khuyên dùng).
    - mode='full_poem': Sinh N bài hoàn chỉnh rồi chọn bài đạt điểm Thất Ngôn Bát Cú cao nhất.
    """
    if mode == "full_poem":
        prompt = (
            f"### Câu hỏi: Hãy viết một đoạn thơ về chủ đề {topic}, {style_note}.\n\n"
            f"### Trả lời:"
        )
        raw_cands = _sample_candidates(
            model,
            tokenizer,
            prompt,
            num_candidates=max(4, num_candidates),
            max_new_tokens=180,
            temperature=temperature,
        )
        best_lines, best_report = [], None
        fixed_rule = rule_name if rule_name in PATTERNS_BT else None
        for raw in raw_cands:
            lines = _clean_generated_lines(raw)[:8]
            rep = analyze_poem(lines, rule_name=fixed_rule)
            if best_report is None or rep["total_score"] > best_report["total_score"]:
                best_lines, best_report = lines, rep
        formatted = format_poem_output(best_lines, capitalize_lines)
        return {"poem": formatted, "lines": best_lines, "report": best_report}

    # --- Chế độ line_by_line (khuyên dùng) ---
    chosen_lines: List[str] = []
    active_rule = rule_name if rule_name in PATTERNS_BT else None
    anchor_rhyme_word: Optional[str] = None

    for idx in range(8):
        if idx == 0:
            prompt = (
                f"### Câu hỏi: Hãy viết một đoạn thơ về chủ đề {topic}, {style_note}.\n\n"
                f"### Trả lời:"
            )
            max_toks = 36
        else:
            ctx = "\n".join(chosen_lines)
            prompt = (
                f"### Câu hỏi: Viết tiếp đoạn thơ về chủ đề {topic}.\n\n"
                f"Ngữ cảnh:\n{ctx}\n\n"
                f"### Trả lời:"
            )
            max_toks = 32

        raw_cands = _sample_candidates(
            model,
            tokenizer,
            prompt,
            num_candidates=num_candidates,
            max_new_tokens=max_toks,
            temperature=temperature,
        )

        # Thu thập câu đầu tiên hợp lệ từ mỗi ứng viên (thêm câu thứ 2 nếu câu 1 không đủ 7 tiếng)
        candidate_lines = []
        for raw in raw_cands:
            extracted = _clean_generated_lines(raw)
            if extracted:
                candidate_lines.append(extracted[0])
                if len(extracted) > 1 and len(get_words(extracted[0])) != 7:
                    candidate_lines.append(extracted[1])

        if not candidate_lines:
            break

        # Chấm điểm từng ứng viên
        best_line = candidate_lines[0]
        best_score = -1e9
        best_rule_for_line = active_rule or "luat_trac"

        rules_to_try = [active_rule] if active_rule else ["luat_bang", "luat_trac"]
        for cand in set(candidate_lines):
            for rname in rules_to_try:
                ref = anchor_rhyme_word if idx in STRICT_RHYME_INDICES else None
                sc, _ = score_line(cand, idx, rname, ref, chosen_lines)
                if sc > best_score:
                    best_score = sc
                    best_line = cand
                    best_rule_for_line = rname

        chosen_lines.append(best_line)

        # Chốt luật Bằng/Trắc từ câu 1 (nếu đang để 'auto')
        if idx == 0 and active_rule is None:
            w1 = get_words(best_line)
            if len(w1) >= 2:
                active_rule = "luat_bang" if get_tone(w1[1]) == "B" else "luat_trac"
            else:
                active_rule = best_rule_for_line

        # Chốt vần bằng chuẩn từ câu 2 (hoặc câu 1 nếu câu 1 kết thanh Bằng)
        w_cur = get_words(best_line)
        if idx == 0 and w_cur and get_tone(w_cur[-1]) == "B":
            anchor_rhyme_word = w_cur[-1]
        elif idx == 1 and w_cur and get_tone(w_cur[-1]) == "B":
            anchor_rhyme_word = w_cur[-1]

    report = analyze_poem(chosen_lines, rule_name=active_rule)
    formatted = format_poem_output(chosen_lines, capitalize_lines)
    return {"poem": formatted, "lines": chosen_lines, "report": report}


def format_poem_output(lines: List[str], capitalize_lines: bool = True) -> str:
    out = []
    for ln in lines:
        ln = ln.strip()
        if capitalize_lines and ln:
            ln = ln[0].upper() + ln[1:]
        out.append(ln)
    return "\n".join(out)


def format_report_text(result: Dict) -> str:
    rep = result["report"]
    rule_label = "Luật Bằng (vần bằng)" if rep["rule"] == "luat_bang" else "Luật Trắc (vần bằng)"
    header = [
        f"Thể luật : {rule_label} | Vần chính: -{rep.get('anchor_rhyme', '')}",
        f"Số câu 7 tiếng : {rep['exact_7_words']}/8 | Bằng-Trắc (2-4-6-7): {rep['bt_hits']}/{rep['bt_total']} | Khớp vần: {rep['rhyme_hits']}",
        "-" * 65,
    ]
    rows = []
    for d in rep["details"]:
        rhyme_tag = ""
        if d["rhyme_ok"] is True:
            rhyme_tag = f" [vần -{d['rhyme']} ✓]"
        elif d["rhyme_ok"] is False:
            rhyme_tag = f" [vần -{d['rhyme']} ✗]"
        rows.append(
            f"Câu {d['line_no']} ({d['words']} tiếng | BT {d['bt_hits']}/4){rhyme_tag}: {d['text']}"
        )
    return "\n".join(header + rows)
