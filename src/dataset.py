import os
import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset, DataLoader

def set_seed(seed=42, deterministic=False):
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

def load_multimodal_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset file not found at '{data_path}'. "
            "Please place the preprocessed 'unaligned_50.pkl' file in that folder."
        )
    with open(data_path, "rb") as f:
        return pickle.load(f, encoding="latin1")

def get_feature_loaders(data_dict, batch_size=128, seed=1115, use_generator=True):
    def _make_dataset(split):
        t = torch.tensor(np.nan_to_num(np.asarray(data_dict[split]["text"], dtype=np.float32)))
        a = torch.tensor(np.nan_to_num(np.asarray(data_dict[split]["audio"], dtype=np.float32)))
        v = torch.tensor(np.nan_to_num(np.asarray(data_dict[split]["vision"], dtype=np.float32)))
        y = torch.tensor(np.nan_to_num(np.asarray(data_dict[split]["regression_labels"], dtype=np.float32))).reshape(-1, 1)
        return TensorDataset(t, a, v, y)

    gen = torch.Generator().manual_seed(seed) if use_generator else None
    train_loader = DataLoader(_make_dataset("train"), batch_size=batch_size, shuffle=True, generator=gen)
    valid_loader = DataLoader(_make_dataset("valid"), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(_make_dataset("test"),  batch_size=batch_size, shuffle=False)
    return train_loader, valid_loader, test_loader

class BertMultimodalDataset(Dataset):
    def __init__(self, split_data):
        self.text_bert = torch.as_tensor(np.asarray(split_data["text_bert"]), dtype=torch.long)
        self.audio = torch.as_tensor(np.asarray(split_data["audio"]), dtype=torch.float32)
        self.vision = torch.as_tensor(np.asarray(split_data["vision"]), dtype=torch.float32)
        self.labels = torch.as_tensor(np.asarray(split_data["regression_labels"]), dtype=torch.float32).reshape(-1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.text_bert[idx], self.audio[idx], self.vision[idx], self.labels[idx]
