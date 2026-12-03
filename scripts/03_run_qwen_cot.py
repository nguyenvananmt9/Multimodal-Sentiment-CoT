import os
import re
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEVICE, LLM_MODEL_NAME, DATASET_CONFIGS, get_paths
from src.dataset import load_multimodal_data
from src.metrics import compute_metrics

def summarize_nonverbal(audio_arr, vision_arr):
    a_energy = float(np.linalg.norm(np.nan_to_num(audio_arr), axis=-1).mean())
    v_motion = float(np.linalg.norm(np.nan_to_num(vision_arr), axis=-1).mean())
    a_desc = "high vocal intensity" if a_energy > 1.2 else ("moderate vocal tone" if a_energy > 0.6 else "calm/flat vocal tone")
    v_desc = "expressive facial movement" if v_motion > 1.5 else ("subtle facial cues" if v_motion > 0.7 else "neutral facial expression")
    return f"Audio cue: {a_desc} (norm={a_energy:.2f}); Visual cue: {v_desc} (norm={v_motion:.2f})."

def query_qwen_cot(qwen_model, qwen_tokenizer, text, nonverbal_desc):
    prompt = (
        "You are an expert multimodal sentiment analyst. Analyze the following utterance step-by-step:\n"
        f"Utterance: \"{text}\"\n"
        f"Non-verbal context: {nonverbal_desc}\n"
        "Step 1 (Positive Rationale): Arguments why sentiment could be positive.\n"
        "Step 2 (Negative Rationale): Arguments why sentiment could be negative.\n"
        "Step 3 (Contrastive Synthesis): Weigh verbal and non-verbal cues to output a final sentiment score in [-3.0, +3.0].\n"
        "Format the final line strictly as: FINAL_SCORE: <float>"
    )
    messages = [{"role": "user", "content": prompt}]
    chat_text = qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = qwen_tokenizer([chat_text], return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        generated = qwen_model.generate(**inputs, max_new_tokens=160, do_sample=False)
    output_ids = generated[0][inputs.input_ids.shape[1]:]
    response = qwen_tokenizer.decode(output_ids, skip_special_tokens=True)

    match = re.search(r"FINAL_SCORE:\s*([+-]?\d+(?:\.\d+)?)", response)
    score = float(np.clip(float(match.group(1)), -3.0, 3.0)) if match else 0.0
    return score, response.strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mosi", choices=["mosi", "mosei"])
    parser.add_argument("--beta", type=float, default=0.25, help="Transfer weight beta (used directly for MOSEI)")
    parser.add_argument("--tau", type=float, default=0.30, help="Transfer threshold tau (used directly for MOSEI)")
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    paths = get_paths(args.dataset)
    data = load_multimodal_data(paths["data_path"])

    test_cenet_file = "cenet_predictions.npz" if os.path.exists(os.path.join(paths["pred_dir"], "cenet_predictions.npz")) else "5_hybrid_cenet.npz"
    test_cenet = np.load(os.path.join(paths["pred_dir"], test_cenet_file))["preds"].reshape(-1)

    print(f"[{cfg['name']}] Loading {LLM_MODEL_NAME}...")
    qwen_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    qwen_model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto"
    )
    qwen_model.eval()

    best_beta, best_tau = args.beta, args.tau
    if args.dataset == "mosi":
        val_cenet = np.load(os.path.join(paths["pred_dir"], "cenet_valid_predictions.npz"))["preds"].reshape(-1)
        val_cot_scores = [query_qwen_cot(qwen_model, qwen_tokenizer, str(txt), summarize_nonverbal(a, v))[0]
                          for txt, a, v in zip(data["valid"]["raw_text"], data["valid"]["audio"], data["valid"]["vision"])]
        val_cot_scores = np.array(val_cot_scores)
        val_labels = np.asarray(data["valid"]["regression_labels"]).reshape(-1)

        grid_rows, best_acc = [], -1.0
        for beta in [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]:
            for tau in [0.0, 0.2, 0.3, 0.4, 0.5]:
                gate = (np.abs(val_cenet) < tau).astype(float) if tau > 0 else np.ones_like(val_cenet)
                fused = (1.0 - beta * gate) * val_cenet + (beta * gate) * val_cot_scores
                m = compute_metrics(val_labels, fused)
                grid_rows.append({"beta": beta, "tau": tau, **m})
                if m["Has0_Acc2"] > best_acc:
                    best_acc, best_beta, best_tau = m["Has0_Acc2"], beta, tau
        pd.DataFrame(grid_rows).to_csv(os.path.join(paths["results_dir"], "contrastive_cot_validation_results.csv"), index=False)
        print(f"MOSI Grid Search selected: beta*={best_beta}, tau*={best_tau}")
    else:
        print(f"MOSEI Zero-Shot Hyperparameter Transfer: using beta={best_beta}, tau={best_tau}")

    test_cot_scores, test_rationales = [], []
    for txt, a, v in zip(data["test"]["raw_text"], data["test"]["audio"], data["test"]["vision"]):
        sc, rat = query_qwen_cot(qwen_model, qwen_tokenizer, str(txt), summarize_nonverbal(a, v))
        test_cot_scores.append(sc)
        test_rationales.append(rat)
    test_cot_scores = np.array(test_cot_scores)
    test_labels = np.asarray(data["test"]["regression_labels"]).reshape(-1)

    gate_test = (np.abs(test_cenet) < best_tau).astype(float) if best_tau > 0 else np.ones_like(test_cenet)
    final_preds = (1.0 - best_beta * gate_test) * test_cenet + (best_beta * gate_test) * test_cot_scores

    np.savez(
        os.path.join(paths["pred_dir"], "cenet_cot_predictions.npz"),
        preds=final_preds, cenet_preds=test_cenet, cot_scores=test_cot_scores,
        labels=test_labels, rationales=np.array(test_rationales, dtype=object),
        best_beta=best_beta, best_tau=best_tau,
    )
    print(f"[DONE] Hybrid CENET + Contrastive CoT complete for {cfg['name']}.")

if __name__ == "__main__":
    main()
