import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from src.config import set_seed, get_feature_loaders, BertMultimodalDataset, clean_memory
from src.models import EFDNN, LateFusionModel, EarlyFusionCoT, PEARCoT_CMFF, CENET


def train_simple_baseline(model, name, data, save_path, device, patience=10):
    """Train EF-DNN or LF-DNN baseline with L1 loss and early stopping."""
    set_seed(1115, deterministic=False)
    tr_l, va_l, te_l = get_feature_loaders(data, batch_size=128, seed=1115, use_generator=True)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-2)

    best_loss, best_st, wait = float("inf"), None, 0
    for epoch in range(1, 101):
        model.train()
        for t, a, v, y in tr_l:
            optimizer.zero_grad()
            loss = criterion(model(t.to(device), a.to(device), v.to(device)), y.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        v_loss, n = 0.0, 0
        with torch.no_grad():
            for t, a, v, y in va_l:
                v_loss += criterion(model(t.to(device), a.to(device), v.to(device)), y.to(device)).item() * y.size(0)
                n += y.size(0)

        if v_loss / n < best_loss:
            best_loss, best_st, wait = v_loss / n, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_st)
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for t, a, v, y in te_l:
            preds.extend(model(t.to(device), a.to(device), v.to(device)).cpu().numpy().reshape(-1))
            labels.extend(y.numpy().reshape(-1))

    np.savez(save_path, y_true=np.asarray(labels), y_pred=np.asarray(preds))
    print(f"[{name}] Saved predictions to {save_path}", flush=True)
    clean_memory(model, optimizer, tr_l, va_l, te_l)


def train_early_fusion_cot(data, dims, save_dir, device):
    """Train Early Fusion + Multi-Step Recurrent CoT."""
    set_seed(1115, deterministic=False)
    tr_l, va_l, te_l = get_feature_loaders(data, batch_size=128, seed=1115, use_generator=False)
    model = EarlyFusionCoT(dims=dims).to(device)
    crit = nn.SmoothL1Loss(beta=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-6)

    best_mae, best_st, wait = float("inf"), None, 0
    for epoch in range(1, 21):
        model.train()
        for t, a, v, y in tr_l:
            opt.zero_grad(set_to_none=True)
            fp, sp, _ = model(t.to(device), a.to(device), v.to(device))
            tgt = y.to(device).reshape(-1)
            loss = crit(fp, tgt) + 0.1 * sum(crit(p, tgt) for p in sp) / 3.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_l, n = 0.0, 0
        with torch.no_grad():
            for t, a, v, y in va_l:
                v_l += crit(model(t.to(device), a.to(device), v.to(device))[0], y.to(device).reshape(-1)).item() * y.size(0)
                n += y.size(0)

        val_loss = v_l / n
        scheduler.step(val_loss)
        if val_loss < best_mae:
            best_mae, best_st, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 8:
                break

    model.load_state_dict(best_st)
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for t, a, v, y in te_l:
            preds.extend(model(t.to(device), a.to(device), v.to(device))[0].cpu().numpy().reshape(-1))
            labels.extend(y.numpy().reshape(-1))

    out_path = f"{save_dir}/early_fusion_cot_predictions.npz"
    np.savez(out_path, y_true=np.asarray(labels), y_pred=np.asarray(preds))
    print(f"[Early Fusion + CoT] Saved predictions to {out_path}", flush=True)
    clean_memory(model, opt, tr_l, va_l, te_l)
def train_late_fusion_cot(data, dims, save_dir, device):
    """Train PEAR-CoT + CMFF Late Fusion baseline with validation threshold optimization."""
    from sklearn.metrics import f1_score

    set_seed(42, deterministic=True)
    tr_l, va_l, te_l = get_feature_loaders(data, batch_size=32, seed=42, use_generator=False)
    model = PEARCoT_CMFF(dims=dims).to(device)
    crit = nn.SmoothL1Loss(beta=0.8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    best_sc, best_th, best_st, wait = -1.0, 0.0, None, 0
    for epoch in range(1, 21):
        model.train()
        for t, a, v, y in tr_l:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(t.to(device), a.to(device), v.to(device)), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for t, a, v, y in va_l:
                vp.extend(model(t.to(device), a.to(device), v.to(device)).cpu().numpy().reshape(-1))
                vt.extend(y.numpy().reshape(-1))
        vp, vt = np.asarray(vp), np.asarray(vt)

        # Optimize Has-0 and Non-0 thresholds on validation set
        mask_n0 = vt != 0
        th_h, best_ha = 0.0, -1.0
        th_n, best_na = 0.0, -1.0
        for th in np.linspace(-0.35, 0.35, 141):
            ha = accuracy_score(vt >= 0, vp >= th)
            if ha > best_ha:
                best_ha, th_h = ha, float(th)
            na = accuracy_score(vt[mask_n0] > 0, vp[mask_n0] >= th)
            if na > best_na:
                best_na, th_n = na, float(th)

        h_acc = accuracy_score(vt >= 0, vp >= th_h)
        h_f1 = f1_score(vt >= 0, vp >= th_h, zero_division=0)
        n_acc = accuracy_score(vt[mask_n0] > 0, vp[mask_n0] >= th_n)
        n_f1 = f1_score(vt[mask_n0] > 0, vp[mask_n0] >= th_n, zero_division=0)
        sc = 0.35 * h_acc + 0.35 * n_acc + 0.15 * h_f1 + 0.15 * n_f1

        scheduler.step(sc)
        if sc > best_sc:
            best_sc, best_th, best_st, wait = sc, th_h, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 8:
                break

    model.load_state_dict(best_st)
    model.eval()
    tp, tt = [], []
    with torch.no_grad():
        for t, a, v, y in te_l:
            tp.extend(model(t.to(device), a.to(device), v.to(device)).cpu().numpy().reshape(-1))
            tt.extend(y.numpy().reshape(-1))

    tp = np.asarray(tp) - best_th
    out_path = f"{save_dir}/pear_cot_cmff_optimized_predictions.npz"
    np.savez(out_path, y_true=np.asarray(tt), y_pred=tp, best_threshold=best_th)
    print(f"[PEAR-CoT + CMFF] Saved predictions (tau*={best_th:+.4f}) to {out_path}", flush=True)
    clean_memory(model, opt, tr_l, va_l, te_l)


def train_cenet(data, dims, bert_name, save_dir, device):
    """Train Stage 1 Hybrid CENET backbone and cache model checkpoint."""
    set_seed(42, deterministic=True)
    g = torch.Generator().manual_seed(42)
    tr_l = DataLoader(BertMultimodalDataset(data["train"]), batch_size=16, shuffle=True, generator=g, num_workers=0)
    va_l = DataLoader(BertMultimodalDataset(data["valid"]), batch_size=16, shuffle=False, num_workers=0)
    te_l = DataLoader(BertMultimodalDataset(data["test"]),  batch_size=16, shuffle=False, num_workers=0)

    model = CENET(dims=dims, model_name=bert_name).to(device)
    crit = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    def _eval(ldr):
        model.eval()
        ls, n, p, l = 0.0, 0, [], []
        with torch.no_grad():
            for tb, a, v, y in ldr:
                out = model(tb.to(device), a.to(device), v.to(device))
                ls += crit(out, y.to(device)).item() * y.size(0)
                n += y.size(0)
                p.extend(out.cpu().numpy())
                l.extend(y.cpu().numpy())
        return ls / n, np.asarray(p), np.asarray(l)

    best_mse, best_st = float("inf"), None
    for epoch in range(1, 21):
        model.train()
        for tb, a, v, y in tr_l:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(tb.to(device), a.to(device), v.to(device)), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        vmse, _, _ = _eval(va_l)
        sched.step(vmse)
        print(f"[CENET] Epoch {epoch:02d}/20 | Val MSE: {vmse:.4f}", flush=True)
        if vmse < best_mse:
            best_mse, best_st = vmse, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_st)
    torch.save(best_st, f"{save_dir}/cenet_robustness_ckpt.pt")
    _, vp, vl = _eval(va_l)
    _, tp, tl = _eval(te_l)
    np.savez(f"{save_dir}/cenet_valid_predictions.npz", y_true=vl, y_pred=vp)
    np.savez(f"{save_dir}/cenet_predictions.npz", y_true=tl, y_pred=tp)
    print(f"[CENET] Saved checkpoint and predictions to {save_dir}", flush=True)
    clean_memory(model, opt, tr_l, va_l, te_l)

