import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import accuracy_score
from src.config import sanitize_array, clean_memory, compute_metrics


def _calibrate_threshold_composite(valid_labels, valid_preds, cot_val, best_beta):
    """Optimize non-zero decision threshold tau* on validation set across Has0 and Non0 metrics."""
    fused_val = valid_preds.copy()
    valid_mask = np.isfinite(cot_val)
    fused_val[valid_mask] = (1.0 - best_beta) * valid_preds[valid_mask] + best_beta * cot_val[valid_mask]

    best_score = -1.0
    best_th = -0.05
    for th in np.arange(-0.25, 0.251, 0.005):
        if abs(th) < 0.03:
            continue
        m = compute_metrics(valid_labels, fused_val - th)
        score = 0.35 * m["Has0_Acc2"] + 0.15 * m["Has0_F1"] + 0.35 * m["Non0_Acc2"] + 0.15 * m["Non0_F1"]
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th


def _build_prompt(dataset_name, txt, a, v, s):
    """Construct multimodal Chain-of-Thought sentiment prompt."""
    a_int = float(np.mean(np.abs(sanitize_array(a))))
    v_int = float(np.mean(np.abs(sanitize_array(v))))
    return f"""Analyze sentiment of this {dataset_name} utterance.

Text: {str(txt)[:1500]}

CENET initial sentiment score: {s:.3f}
Audio intensity: {a_int:.3f}
Visual intensity: {v_int:.3f}

Sentiment scale:
-3 = very negative
0 = neutral
+3 = very positive

Consider the actual meaning, context, sarcasm and emotional tone.

Return ONLY one numerical sentiment score between -3 and +3.
Do not explain.
Do not write analysis.
Do not use Markdown.

Answer:"""


def _extract_score(response):
    """Parse bounded sentiment score [-3, +3] from LLM output."""
    response = response.strip()
    for pattern in [
        r"SCORE\s*[:=]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))",
        r"FINAL\s*[:=]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))",
    ]:
        match = re.search(pattern, response, re.IGNORECASE)
        if match and np.isfinite(float(match.group(1))) and -3 <= float(match.group(1)) <= 3:
            return float(match.group(1))
    match = re.fullmatch(r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*", response)
    if match and np.isfinite(float(match.group(1))) and -3 <= float(match.group(1)) <= 3:
        return float(match.group(1))
    return np.nan
def run_qwen_cot(data, dataset_name, save_dir):
    """Stage 2 & 3: 4-bit Qwen2.5-7B Contrastive CoT Reasoning & Threshold Calibration."""
    val_npz = np.load(f"{save_dir}/cenet_valid_predictions.npz")
    test_npz = np.load(f"{save_dir}/cenet_predictions.npz")
    valid_preds, valid_labels = val_npz["y_pred"], val_npz["y_true"]
    cenet_preds, cenet_labels = test_npz["y_pred"], test_npz["y_true"]

    llm_name = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(llm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    llm = AutoModelForCausalLM.from_pretrained(
        llm_name, quantization_config=bnb_cfg, device_map={"": 0}
    ).eval()

    def _infer(texts, audio, vision, preds, batch_size=32):
        scores = np.full(len(preds), np.nan)
        for st in range(0, len(preds), batch_size):
            ed = min(st + batch_size, len(preds))
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": _build_prompt(dataset_name, texts[i], audio[i], vision[i], preds[i])}],
                    tokenize=False,
                    add_generation_prompt=True
                )
                for i in range(st, ed)
            ]
            inp = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda:0")
            input_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                out = llm.generate(
                    **inp, max_new_tokens=12, do_sample=False, num_beams=1,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id
                )
            for j in range(len(prompts)):
                resp = tokenizer.decode(out[j, input_len:], skip_special_tokens=True)
                scores[st + j] = _extract_score(resp)
            del inp, out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return scores

    cot_val = _infer(data["valid"]["raw_text"], data["valid"]["audio"], data["valid"]["vision"], valid_preds)

    best_acc = accuracy_score(valid_labels >= 0, valid_preds >= 0)
    best_beta, best_th, recs = 0.0, 0.0, []
    for b in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]:
        fused = np.where(np.isfinite(cot_val), (1.0 - b) * valid_preds + b * cot_val, valid_preds)
        for th in np.arange(-0.30, 0.301, 0.025):
            acc = accuracy_score(valid_labels >= 0, fused >= th)
            recs.append({"Beta": b, "Threshold": round(float(th), 4), "Validation_Acc2": acc})
            if acc > best_acc:
                best_acc, best_beta, best_th = acc, b, float(th)

    # Apply composite (Has0 + Non0) tie-breaker if primary grid search yields tau* = 0.0
    if abs(best_th) < 1e-6:
        best_th = _calibrate_threshold_composite(valid_labels, valid_preds, cot_val, best_beta)

    pd.DataFrame(recs).to_csv(f"{save_dir}/contrastive_cot_validation_results.csv", index=False)

    cot_test = _infer(data["test"]["raw_text"], data["test"]["audio"], data["test"]["vision"], cenet_preds)
    final_preds = np.where(np.isfinite(cot_test), (1.0 - best_beta) * cenet_preds + best_beta * cot_test, cenet_preds) - best_th

    out_path = f"{save_dir}/cenet_cot_predictions.npz"
    np.savez(
        out_path,
        y_true=cenet_labels,
        y_pred=final_preds,
        cenet_preds=cenet_preds,
        cot_scores=cot_test,
        cot_val_scores=cot_val,
        valid_preds=valid_preds,
        valid_labels=valid_labels,
        best_beta=best_beta,
        best_threshold=best_th
    )
    print(f"[Qwen-CoT] Saved calibrated predictions (beta={best_beta}, tau*={best_th:+.4f}) to {out_path}")
    clean_memory(llm, tokenizer)

