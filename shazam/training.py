
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from . import features as F
from .models import build_model, count_parameters



def load_windows(name):
    """data/dataset/<name>.npz 를 dict 로 읽는다. name: trainval / test"""
    path = C.DATASET_DIR / f"{name}.npz"
    if not path.exists():
        raise SystemExit(f"[오류] {path} 가 없습니다. 먼저 python scripts/p2_create_dataset.py 를 실행하세요.")
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def load_videos():
    return pd.read_csv(C.DATASET_DIR / "videos.csv", encoding="utf-8-sig")


def select(data, mask):
    return {k: v[mask] for k, v in data.items()}


def aug_mask(data, aug_names):

    codes = [F.AUG_CODES["orig"]] + [F.AUG_CODES[a] for a in aug_names]
    return np.isin(data["aug"], codes)


def make_xy(data, cfg):
    X = F.build_features(data, norm=cfg["norm"], body=cfg["body"], hands=cfg["hands"], vel=cfg["vel"],
                         upright=cfg.get("upright", False))
    return X, data["y"].astype(np.int64)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_proba(model, X, device=None, batch_size=512):

    device = device or get_device()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits = model(torch.from_numpy(X[i:i + batch_size]).to(device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(C.CLASSES)), dtype=np.float32)


def train_model(cfg, X_train, y_train, X_val=None, y_val=None, seed=0, device=None, verbose=False):
 
    device = device or get_device()
    set_seed(seed)
    model = build_model(cfg, feat_dim=X_train.shape[2], num_classes=len(C.CLASSES),
                        seq_length=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                        batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    has_val = X_val is not None and len(X_val) > 0
    if has_val:
        Xv, yv = torch.from_numpy(X_val).to(device), torch.from_numpy(y_val).to(device)

    history = []
    best = {"val_acc": -1.0, "epoch": 0, "state": None}
    for epoch in range(cfg["epochs"]):
        model.train()
        loss_sum, correct = 0.0, 0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()            # 1
            logits = model(X)                # 2
            loss = criterion(logits, y)      # 3
            loss.backward()                  # 4
            optimizer.step()                 # 5
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
        row = {"epoch": epoch + 1, "train_loss": loss_sum / len(y_train),
               "train_acc": correct / len(y_train)}

        if has_val:
            model.eval()
            with torch.no_grad():
                logits = model(Xv)
                row["val_loss"] = criterion(logits, yv).item()
                row["val_acc"] = (logits.argmax(dim=1) == yv).float().mean().item()
            if row["val_acc"] > best["val_acc"]:
                best = {"val_acc": row["val_acc"], "epoch": epoch + 1,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(row)
        if verbose:
            msg = (f"Epoch {epoch + 1:02d}/{cfg['epochs']} | Train Loss: {row['train_loss']:.4f} | "
                   f"Train Acc: {row['train_acc']:.3f}")
            if has_val:
                msg += f" | Val Loss: {row['val_loss']:.4f} | Val Acc: {row['val_acc']:.3f}"
            print(msg)

    if best["state"] is None:      
        best = {"val_acc": float("nan"), "epoch": cfg["epochs"],
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return model, history, best


def save_checkpoint(path, state, cfg, feat_dim, threshold, video_threshold=None, extra=None):
    """threshold: 1초 윈도우의 '모름' 기준 / video_threshold: 영상 전체(윈도우 평균)의 '모름' 기준."""
    path.parent.mkdir(parents=True, exist_ok=True)
    video_threshold = threshold if video_threshold is None else video_threshold
    torch.save({"state_dict": state, "cfg": cfg, "feat_dim": int(feat_dim), "classes": C.CLASSES,
                "seq_length": C.SEQ_LENGTH, "threshold": float(threshold),
                "video_threshold": float(video_threshold), "extra": extra or {}}, path)


def load_checkpoint(name, device=None):
    device = device or get_device()
    path = C.CKPT_DIR / f"{name}.pth"
    if not path.exists():
        raise SystemExit(f"[오류] {path} 가 없습니다. 먼저 python scripts/p3_train.py --exp {name} 를 실행하세요.")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["cfg"], ckpt["feat_dim"], len(ckpt["classes"]), ckpt["seq_length"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ckpt.setdefault("video_threshold", ckpt["threshold"])
    return model, ckpt


def confusion_matrix(y_true, y_pred, n_classes=None):
    """행 = 정답, 열 = 예측. cm[i, j] = 정답이 i 인데 j 라고 예측한 개수."""
    n = n_classes or len(C.CLASSES)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def metrics_from_cm(cm):
    total = cm.sum()
    tp = np.diag(cm).astype(float)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"accuracy": float(tp.sum() / total) if total else 0.0,
            "macro_f1": float(f1.mean()), "recall": recall.tolist(), "precision": precision.tolist()}


def video_level(probs, vid):
    return {int(v): probs[vid == v].mean(axis=0) for v in np.unique(vid)}


THRESHOLD_GRID = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def threshold_table(probs, y, grid=None):

    grid = grid or THRESHOLD_GRID
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    rows = []
    for tau in grid:
        answered = conf >= tau
        correct = int((pred[answered] == y[answered]).sum())
        wrong = int(answered.sum()) - correct
        rows.append({"tau": tau, "coverage": float(answered.mean()) if len(y) else 0.0,
                     "acc_answered": correct / max(1, int(answered.sum())),
                     "score": (correct - wrong) / max(1, len(y))})
    return rows


def choose_threshold(probs, y, grid=None):
    rows = threshold_table(probs, y, grid)
    best = max(rows, key=lambda r: (r["score"], -r["tau"])) 
    return best["tau"], rows


__all__ = ["load_windows", "load_videos", "select", "aug_mask", "make_xy", "set_seed", "get_device",
           "predict_proba", "train_model", "save_checkpoint", "load_checkpoint", "confusion_matrix",
           "metrics_from_cm", "video_level", "threshold_table", "choose_threshold",
           "count_parameters", "THRESHOLD_GRID"]
