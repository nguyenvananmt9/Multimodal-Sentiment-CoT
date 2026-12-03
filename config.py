import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BERT_MODEL_NAME = "bert-base-uncased"
LLM_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

DATASET_CONFIGS = {
    "mosi": {
        "name": "CMU-MOSI",
        "text_dim": 768,
        "audio_dim": 5,
        "vision_dim": 20,
        "data_path": os.path.join(BASE_DIR, "data", "mosi", "unaligned_50.pkl"),
    },
    "mosei": {
        "name": "CMU-MOSEI",
        "text_dim": 768,
        "audio_dim": 74,
        "vision_dim": 35,
        "data_path": os.path.join(BASE_DIR, "data", "mosei", "unaligned_50.pkl"),
    },
}

def get_paths(dataset_name):
    ds = dataset_name.lower()
    if ds not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose 'mosi' or 'mosei'.")
    res_dir = os.path.join(BASE_DIR, "results", ds)
    paths = {
        "data_path": DATASET_CONFIGS[ds]["data_path"],
        "results_dir": res_dir,
        "pred_dir": os.path.join(res_dir, "predictions"),
        "table_dir": os.path.join(res_dir, "tables"),
        "figure_dir": os.path.join(res_dir, "figures"),
        "ckpt_path": os.path.join(res_dir, "best_cenet.pt"),
    }
    for k in ["results_dir", "pred_dir", "table_dir", "figure_dir"]:
        os.makedirs(paths[k], exist_ok=True)
    return paths
