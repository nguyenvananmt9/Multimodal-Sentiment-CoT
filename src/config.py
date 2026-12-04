import os
import gc
import ctypes
import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error

DATASET_CONFIGS = {
    "CMU-MOSI": {
        "path": "/content/drive/MyDrive/CMU-MOSI/Processed/Processed/unaligned_50.pkl",
        "dims": (768, 5, 20),
        "bert_name": "bert-base-uncased"
    },
    "CMU-MOSEI": {
        "path": "/content/drive/MyDrive/CMU-MOSIE/compact_data",
        "dims": (768, 74, 35),
        "bert_name": "bert-base-uncased"
    }
}


def clean_memory(*objs):
    """Explicitly release CPU RAM and GPU VRAM to prevent OOM across pipeline stages."""
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def set_seed(seed=42, deterministic=False):
    """Set random seeds across Python, NumPy, and PyTorch for full reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def sanitize_array(x):
    """Clean NaN, Inf, and OpenFace/COVAREP sentinel values."""
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.where(np.abs(arr) > 1e4, 0.0, arr)


def load_multimodal_data(dataset_name):
    """Load CMU-MOSI or CMU-MOSEI multimodal splits and detect (T, A, V) feature dimensions."""
    clean_memory()
    cfg = DATASET_CONFIGS[dataset_name]
    if dataset_name == "CMU-MOSEI" and os.path.isdir(cfg["path"]):
        data = {}
        for split in ["train", "valid", "test"]:
            npz = np.load(os.path.join(cfg["path"], f"{split}.npz"), allow_pickle=True, mmap_mode="r")
            data[split] = {k: npz[k] for k in npz.files}
    else:
        with open(cfg["path"], "rb") as f:
            data = pickle.load(f, encoding="latin1")

    dims = (
        int(np.asarray(data["train"]["text"]).shape[-1]),
        int(np.asarray(data["train"]["audio"]).shape[-1]),
        int(np.asarray(data["train"]["vision"]).shape[-1]),
    )
    return data, dims, cfg["bert_name"]


class MmapSafeDataset(Dataset):
    """Low-RAM dataset loader for pre-extracted (text, audio, vision) features."""
    def __init__(self, split_dict):
        self.text = split_dict["text"]
        self.audio = split_dict["audio"]
        self.vision = split_dict["vision"]
        self.labels = split_dict["regression_labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(sanitize_array(self.text[idx])),
            torch.from_numpy(sanitize_array(self.audio[idx])),
            torch.from_numpy(sanitize_array(self.vision[idx])),
            torch.from_numpy(sanitize_array(self.labels[idx])).reshape(1),
        )


class BertMultimodalDataset(Dataset):
    """Dataset loader for Hybrid CENET using raw BERT token IDs with audio and visual sequences."""
    def __init__(self, split_data):
        self.text_bert = split_data["text_bert"]
        self.audio = split_data["audio"]
        self.vision = split_data["vision"]
        self.labels = split_data["regression_labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.as_tensor(np.asarray(self.text_bert[idx]), dtype=torch.long),
            torch.from_numpy(sanitize_array(self.audio[idx])),
            torch.from_numpy(sanitize_array(self.vision[idx])),
            torch.tensor(float(sanitize_array(self.labels[idx])), dtype=torch.float32),
        )


def get_feature_loaders(data_dict, batch_size=128, seed=1115, use_generator=True):
    """Create train, valid, and test DataLoaders for feature-based baselines."""
    gen = torch.Generator().manual_seed(seed) if use_generator else None
    return (
        DataLoader(MmapSafeDataset(data_dict["train"]), batch_size=batch_size, shuffle=True, generator=gen, num_workers=0),
        DataLoader(MmapSafeDataset(data_dict["valid"]), batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(MmapSafeDataset(data_dict["test"]),  batch_size=batch_size, shuffle=False, num_workers=0),
    )


def compute_metrics(y_true, y_pred):
    """Compute all 10 standard multimodal sentiment analysis evaluation metrics."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    th0, ph0 = (y_true >= 0).astype(int), (y_pred >= 0).astype(int)
    mask = y_true != 0
    tn0, pn0 = (y_true[mask] > 0).astype(int), (y_pred[mask] > 0).astype(int)

    return {
        "Has0_Acc2": accuracy_score(th0, ph0) * 100,
        "Has0_F1":   f1_score(th0, ph0, average="binary", zero_division=0) * 100,
        "Has0_Prec": precision_score(th0, ph0, average="binary", zero_division=0) * 100,
        "Has0_Rec":  recall_score(th0, ph0, average="binary", zero_division=0) * 100,
        "Non0_Acc2": accuracy_score(tn0, pn0) * 100,
        "Non0_F1":   f1_score(tn0, pn0, average="binary", zero_division=0) * 100,
        "Non0_Prec": precision_score(tn0, pn0, average="binary", zero_division=0) * 100,
        "Non0_Rec":  recall_score(tn0, pn0, average="binary", zero_division=0) * 100,
        "MAE":       mean_absolute_error(y_true, y_pred),
        "Corr":      pearsonr(y_true, y_pred)[0] if (np.std(y_true) > 0 and np.std(y_pred) > 0) else np.nan,
    }

