import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEVICE, DATASET_CONFIGS, get_paths
from src.dataset import set_seed, load_multimodal_data, get_feature_loaders, BertMultimodalDataset
from src.models import EFDNN, LateFusionModel, CENET

def train_feature_model(model, train_loader, valid_loader, test_loader, epochs=50, lr=1e-3, patience=10):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    best_loss, wait, best_state = float("inf"), 0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for t, a, v, y in train_loader:
            t, a, v, y = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(t, a, v), y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for t, a, v, y in valid_loader:
                t, a, v, y = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE), y.to(DEVICE)
                val_loss += criterion(model(t, a, v), y).item() * y.size(0)
        val_loss /= len(valid_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for t, a, v, y in test_loader:
            t, a, v = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE)
            preds.append(model(t, a, v).cpu().numpy())
            trues.append(y.numpy())
    return np.concatenate(preds).reshape(-1), np.concatenate(trues).reshape(-1)

def train_cenet(data, cfg, paths, epochs=15, batch_size=32, lr=2e-5):
    set_seed(42)
    train_loader = DataLoader(BertMultimodalDataset(data["train"]), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(BertMultimodalDataset(data["valid"]), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(BertMultimodalDataset(data["test"]),  batch_size=batch_size, shuffle=False)

    model = CENET(audio_dim=cfg["audio_dim"], vision_dim=cfg["vision_dim"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.L1Loss()
    best_loss, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        for tb, a, v, y in train_loader:
            tb, a, v, y = tb.to(DEVICE), a.to(DEVICE), v.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(tb, a, v), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for tb, a, v, y in valid_loader:
                tb, a, v, y = tb.to(DEVICE), a.to(DEVICE), v.to(DEVICE), y.to(DEVICE)
                val_loss += criterion(model(tb, a, v), y).item() * y.size(0)
        val_loss /= len(valid_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}
            torch.save(best_state, paths["ckpt_path"])

    model.load_state_dict(best_state)
    model.eval()

    def _predict(loader):
        preds, trues = [], []
        with torch.no_grad():
            for tb, a, v, y in loader:
                tb, a, v = tb.to(DEVICE), a.to(DEVICE), v.to(DEVICE)
                preds.append(model(tb, a, v).cpu().numpy())
                trues.append(y.numpy())
        return np.concatenate(preds).reshape(-1), np.concatenate(trues).reshape(-1)

    val_p, val_y = _predict(valid_loader)
    test_p, test_y = _predict(test_loader)
    np.savez(os.path.join(paths["pred_dir"], "cenet_valid_predictions.npz"), preds=val_p, labels=val_y)
    np.savez(os.path.join(paths["pred_dir"], "cenet_predictions.npz"), preds=test_p, labels=test_y)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mosi", choices=["mosi", "mosei"])
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    paths = get_paths(args.dataset)
    data = load_multimodal_data(paths["data_path"])
    train_loader, valid_loader, test_loader = get_feature_loaders(data)

    print(f"[{cfg['name']}] Training Early Fusion (EF-DNN)...")
    set_seed(42)
    ef_p, ef_y = train_feature_model(EFDNN(cfg["text_dim"], cfg["audio_dim"], cfg["vision_dim"]), train_loader, valid_loader, test_loader)
    np.savez(os.path.join(paths["pred_dir"], "early_fusion_predictions.npz"), preds=ef_p, labels=ef_y)

    print(f"[{cfg['name']}] Training Late Fusion (LF-DNN)...")
    set_seed(42)
    lf_p, lf_y = train_feature_model(LateFusionModel(cfg["text_dim"], cfg["audio_dim"], cfg["vision_dim"]), train_loader, valid_loader, test_loader)
    np.savez(os.path.join(paths["pred_dir"], "late_fusion_predictions.npz"), preds=lf_p, labels=lf_y)

    print(f"[{cfg['name']}] Training Hybrid Fusion (CENET)...")
    train_cenet(data, cfg, paths)
    print(f"[DONE] Baseline training complete for {cfg['name']}.")

if __name__ == "__main__":
    main()
