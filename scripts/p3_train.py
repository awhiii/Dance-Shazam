
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import experiments as E               # noqa: E402
from shazam import plots                          # noqa: E402
from shazam import training as T                  # noqa: E402
from shazam.sources import safe_console           # noqa: E402


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    C.ensure_dirs()
    name, cfg = E.resolve(args.exp)
    device = T.get_device()
    print(f"Device: {device}")
    print(f"실험: {name}  ({E.describe(cfg)})")

    data = T.load_windows("trainval")
    videos = T.load_videos()
    train_ids = videos.loc[videos["split"] == "train", "vid"].to_numpy()
    val_ids = videos.loc[videos["split"] == "val", "vid"].to_numpy()

    train = T.select(data, np.isin(data["vid"], train_ids) & T.aug_mask(data, cfg["aug"]))
    val = T.select(data, np.isin(data["vid"], val_ids) & T.aug_mask(data, []))
    if len(train["y"]) == 0 or len(val["y"]) == 0:
        raise SystemExit("[오류] train 또는 val 윈도우가 없습니다. data/sources.csv 의 split 을 확인하세요.")

    X_train, y_train = T.make_xy(train, cfg)
    X_val, y_val = T.make_xy(val, cfg)
    print(f"입력 텐서: X_train {X_train.shape}, X_val {X_val.shape}  (윈도우 수, 30프레임, 특징 수)")

    model, history, best = T.train_model(cfg, X_train, y_train, X_val, y_val,
                                         seed=args.seed, device=device, verbose=True)
    print(f"파라미터 수: {T.count_parameters(model):,}")
    print(f"\nTraining completed. Best validation accuracy: {best['val_acc']:.3f} (epoch {best['epoch']})")

    final = E.read_final() if name.startswith("final") else {}
    threshold = final.get("threshold", 0.5)                      
    video_threshold = final.get("video_threshold", threshold)    
    T.save_checkpoint(C.CKPT_DIR / f"{name}.pth", best["state"], cfg, X_train.shape[2], threshold,
                      video_threshold, extra={"best_epoch": best["epoch"], "val_acc": best["val_acc"], "seed": args.seed})

    best_model, _ = T.load_checkpoint(name, device)
    probs = T.predict_proba(best_model, X_val, device)
    cm = T.confusion_matrix(y_val, probs.argmax(axis=1))
    out = C.RESULT_DIR / "train" / name
    out.mkdir(parents=True, exist_ok=True)
    plots.plot_curves([history], out / "curves.png", title=f"{name}: learning curves (train vs val)")
    plots.plot_confusion(cm, out / "val_confusion.png", title=f"{name}: validation windows",
                         subtitle=f"accuracy {T.metrics_from_cm(cm)['accuracy']:.1%}")
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"저장: checkpoints/{name}.pth, results/train/{name}/curves.png, val_confusion.png")


if __name__ == "__main__":
    main()
