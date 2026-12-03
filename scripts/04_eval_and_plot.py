import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATASET_CONFIGS, get_paths
from src.metrics import compute_metrics

def load_npz_pair(pred_dir, candidate_names):
    for name in candidate_names:
        p = os.path.join(pred_dir, name)
        if os.path.exists(p):
            d = np.load(p, allow_pickle=True)
            y_pred = d["preds"] if "preds" in d else d[list(d.keys())[0]]
            y_true = d["labels"] if "labels" in d else d["y_true"]
            return y_true, y_pred
    return None, None

def plot_grouped_bar(df, col_has0, col_non0, ylabel, title, save_prefix):
    plt.figure(figsize=(10, 5), dpi=300)
    x = np.arange(len(df))
    width = 0.35
    plt.bar(x - width/2, df[col_has0], width, label=f"Has0 {ylabel.split()[0]} (%)", color="#4C72B0")
    plt.bar(x + width/2, df[col_non0], width, label=f"Non0 {ylabel.split()[0]} (%)", color="#55A868")
    plt.xticks(x, df["Method"], rotation=20, ha="right", fontsize=9)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(max(50, min(df[col_has0].min(), df[col_non0].min()) - 5), 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}.png", dpi=300)
    plt.savefig(f"{save_prefix}.pdf")
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mosi", choices=["mosi", "mosei"])
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    paths = get_paths(args.dataset)
    pred_dir = paths["pred_dir"]

    model_candidates = [
        ("Early Fusion (EF-DNN)", ["early_fusion_predictions.npz", "1_early_fusion.npz"]),
        ("Early Fusion + Multi-Step CoT", ["early_fusion_cot_predictions.npz", "2_early_fusion_cot.npz"]),
        ("Late Fusion (LF-DNN)", ["late_fusion_predictions.npz", "3_late_fusion.npz"]),
        ("Late Fusion + PEAR-CoT + CMFF", ["pear_cot_cmff_optimized_predictions.npz", "4_late_fusion_cot.npz"]),
        ("Hybrid Fusion (CENET)", ["cenet_predictions.npz", "5_hybrid_cenet.npz"]),
        ("Hybrid CENET + Contrastive CoT (Ours)", ["cenet_cot_predictions.npz", "qwen_text_cot_mosei.npz"]),
    ]

    rows = []
    for label, files in model_candidates:
        y_true, y_pred = load_npz_pair(pred_dir, files)
        if y_true is not None:
            m = compute_metrics(y_true, y_pred)
            rows.append({"Method": label, **{k: round(v, 4) for k, v in m.items()}})

    df = pd.DataFrame(rows)
    print(f"\n=== {cfg['name']} Main Evaluation Results ===")
    print(df.to_string(index=False))

    out_csv = os.path.join(paths["table_dir"], f"reproduced_main_results_{args.dataset.lower()}.csv")
    df.to_csv(out_csv, index=False)

    if len(df) >= 2:
        plot_grouped_bar(
            df, "Has0_Acc2", "Non0_Acc2", "Accuracy (%)",
            f"{cfg['name']} Acc-2 Comparison Across Fusion & CoT Paradigms",
            os.path.join(paths["figure_dir"], f"acc2_comparison_{args.dataset}")
        )
        plot_grouped_bar(
            df, "Has0_F1", "Non0_F1", "F1-Score (%)",
            f"{cfg['name']} F1-Score Comparison Across Fusion & CoT Paradigms",
            os.path.join(paths["figure_dir"], f"f1_comparison_{args.dataset}")
        )

    print(f"[DONE] Saved evaluation summary and both Acc-2 & F1 figures to {paths['results_dir']}.")

if __name__ == "__main__":
    main()
