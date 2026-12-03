import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEVICE, DATASET_CONFIGS, get_paths
from src.dataset import set_seed, load_multimodal_data, get_feature_loaders
from src.models import EarlyFusionCoT, PEARCoT_CMFF

def train_early_fusion_cot(cfg, train_loader, valid_loader, test_loader, paths, epochs=50, lr=1e-3):
    set_seed(42)
    model = EarlyFusionCoT(cfg["text_dim"], cfg["audio_dim"], cfg["vision_dim"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    best_loss, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        for t, a, v, y in train_loader:
            t, a, v, y = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE), y.to(DEVICE).squeeze(-1)
            optimizer.zero_grad()
            final_pred, step_preds, _ = model(t, a, v)
            step_loss = sum(criterion(sp, y) for sp in step_preds) / len(step_preds)
            loss = criterion(final_pred, y) + 0.3 * step_loss
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for t, a, v, y in valid_loader:
                t, a, v, y = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE), y.to(DEVICE).squeeze(-1)
                fp, _, _ = model(t, a, v)
                val_loss += nn.L1Loss()(fp, y).item() * y.size(0)
        val_loss /= len(valid_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for t, a, v, y in test_loader:
            t, a, v = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE)
            fp, _, _ = model(t, a, v)
            preds.append(fp.cpu().numpy())
            trues.append(y.numpy().squeeze(-1))
    np.savez(os.path.join(paths["pred_dir"], "early_fusion_cot_predictions.npz"),
             preds=np.concatenate(preds), labels=np.concatenate(trues))

def train_pear_cot(cfg, train_loader, valid_loader, test_loader, paths, epochs=50, lr=1e-3):
    set_seed(42)
    model = PEARCoT_CMFF(cfg["text_dim"], cfg["audio_dim"], cfg["vision_dim"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    best_loss, best_state = float("inf"), None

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
                val_loss += nn.L1Loss()(model(t, a, v), y).item() * y.size(0)
        val_loss /= len(valid_loader.dataset)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for t, a, v, y in test_loader:
            t, a, v = t.to(DEVICE), a.to(DEVICE), v.to(DEVICE)
            preds.append(model(t, a, v).cpu().numpy().reshape(-1))
            trues.append(y.numpy().reshape(-1))
    np.savez(os.path.join(paths["pred_dir"], "pear_cot_cmff_optimized_predictions.npz"),
             preds=np.concatenate(preds), labels=np.concatenate(trues))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mosi", choices=["mosi", "mosei"])
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    paths = get_paths(args.dataset)
    data = load_multimodal_data(paths["data_path"])
    train_loader, valid_loader, test_loader = get_feature_loaders(data)

    print(f"[{cfg['name']}] Training EarlyFusionCoT...")
    train_early_fusion_cot(cfg, train_loader, valid_loader, test_loader, paths)

    print(f"[{cfg['name']}] Training PEAR-CoT-CMFF...")
    train_pear_cot(cfg, train_loader, valid_loader, test_loader, paths)
    print(f"[DONE] Neural CoT training complete for {cfg['name']}.")

if __name__ == "__main__":
    main()
