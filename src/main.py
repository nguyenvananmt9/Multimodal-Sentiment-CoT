import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_multimodal_data, clean_memory
from src.models import EFDNN, LateFusionModel
from src.trainers import train_simple_baseline, train_early_fusion_cot, train_late_fusion_cot, train_cenet
from src.cot_reasoner import run_qwen_cot
from src.evaluation import build_all_tables


def main():
    parser = argparse.ArgumentParser(description="Four-Stage Contrastive CoT Multimodal Sentiment Analysis")
    parser.add_argument("--dataset", type=str, default="CMU-MOSI", choices=["CMU-MOSI", "CMU-MOSEI"])
    parser.add_argument("--step", type=str, default="eval", choices=["1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "eval", "all"])
    parser.add_argument("--save_dir", type=str, default="./results/CMU-MOSI/tables")
    parser.add_argument("--fig_dir", type=str, default="./results/CMU-MOSI/figures")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, dims, bert_name = load_multimodal_data(args.dataset)

    steps = ["1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "eval"] if args.step == "all" else [args.step]
    for st in steps:
        if st == "1.1":
            train_simple_baseline(
                EFDNN(dims).to(device), "EF-DNN", data, f"{args.save_dir}/early_fusion_predictions.npz", device, 10
            )
        elif st == "1.2":
            train_early_fusion_cot(data, dims, args.save_dir, device)
        elif st == "1.3":
            train_simple_baseline(
                LateFusionModel(dims).to(device), "LF-DNN", data, f"{args.save_dir}/late_fusion_predictions.npz", device, 8
            )
        elif st == "1.4":
            train_late_fusion_cot(data, dims, args.save_dir, device)
        elif st == "1.5":
            train_cenet(data, dims, bert_name, args.save_dir, device)
        elif st == "1.6":
            run_qwen_cot(data, args.dataset, args.save_dir)
        elif st == "eval":
            build_all_tables(data, dims, bert_name, args.save_dir, args.fig_dir, device)
        clean_memory()


if __name__ == "__main__":
    main()

